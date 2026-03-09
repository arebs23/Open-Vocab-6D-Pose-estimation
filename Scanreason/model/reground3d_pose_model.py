from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BitsAndBytesConfig, CLIPVisionModel

from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_PATCH_TOKEN)

from .llava.model.language_model.llava_llama import (LlavaLlamaForCausalLM,
                                                     LlavaLlamaModel)
from embodiedscan.models.data_preprocessors.data_preprocessor import Det3DDataPreprocessor
from .sparse_featfusion_grounder.build_sparse_featfusion_grounder import build_sparse_featfusion_grounder, build_pointnet_grounder, build_pointnet_pose_grounder
from typing import Tuple, Dict, Any
import math


# === POSE-SPECIFIC UTILITY FUNCTIONS ===

def quaternion_geodesic_loss(q_pred, q_gt, eps=1e-6):
    """Geodesic loss between quaternions.
    
    Args:
        q_pred: Predicted quaternions (B, 4) as [qx, qy, qz, qw]
        q_gt: Ground truth quaternions (B, 4) as [qx, qy, qz, qw]
        eps: Small value to avoid numerical issues
        
    Returns:
        Mean geodesic distance in radians
    """
    # Normalize quaternions to unit length
    q_pred = F.normalize(q_pred, dim=-1)
    q_gt = F.normalize(q_gt, dim=-1)
    
    # Handle quaternion double cover (q and -q represent same rotation)
    cos = torch.abs(torch.sum(q_pred * q_gt, dim=-1))
    
    # Geodesic distance in radians
    theta = 2 * torch.acos(torch.clamp(cos, -1+eps, 1-eps))
    return theta.mean()


def pose_loss(pred, gt, w_pos=1.0, w_ori=1.0):
    """Combined pose loss for translation + rotation.
    
    Args:
        pred: Predicted poses (B, 7) as [tx, ty, tz, qx, qy, qz, qw]
        gt: Ground truth poses (B, 7) as [tx, ty, tz, qx, qy, qz, qw]
        w_pos: Weight for translation loss
        w_ori: Weight for rotation loss
        
    Returns:
        tuple: (total_loss, translation_loss, rotation_loss)
    """
    pos_pred, ori_pred = pred[..., :3], pred[..., 3:]
    pos_gt, ori_gt = gt[..., :3], gt[..., 3:]

    # Translation loss (MSE in meters)
    mse_pos = F.mse_loss(pos_pred, pos_gt)
    
    # Rotation loss (geodesic distance)
    geo_ori = quaternion_geodesic_loss(ori_pred, ori_gt)
    
    total_loss = w_pos * mse_pos + w_ori * geo_ori
    return total_loss, mse_pos, geo_ori


def translation_rotation_errors(pose_pred: torch.Tensor,
                                pose_gt: torch.Tensor,
                                deg: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute translation and rotation errors for evaluation.
    
    Args:
        pose_pred: Predicted poses (B, 7) = (tx,ty,tz,qx,qy,qz,qw)
        pose_gt: Ground truth poses (B, 7) = (tx,ty,tz,qx,qy,qz,qw)
        deg: Whether to return rotation errors in degrees
        
    Returns:
        tuple: (translation_error, rotation_error)
            - translation_error: (B,) L2 distance in meters
            - rotation_error: (B,) geodesic distance in degrees/radians
    """
    assert pose_pred.shape == pose_gt.shape and pose_pred.shape[-1] == 7
    
    t_pred, q_pred = pose_pred[..., :3], pose_pred[..., 3:]
    t_gt, q_gt = pose_gt[..., :3], pose_gt[..., 3:]

    # Translation error (L2 norm)
    e_t = (t_pred - t_gt).norm(dim=-1)
    
    # Rotation error (geodesic distance)
    q_pred_norm = q_pred / (q_pred.norm(dim=-1, keepdim=True) + 1e-6)
    q_gt_norm = q_gt / (q_gt.norm(dim=-1, keepdim=True) + 1e-6)
    
    cos = (q_pred_norm * q_gt_norm).sum(dim=-1).abs().clamp(max=1 - 1e-6)
    e_r = 2.0 * torch.acos(cos)
    
    if deg:
        e_r = e_r * 180.0 / math.pi
        
    return e_t, e_r


def pose_recall(e_t: torch.Tensor, e_r: torch.Tensor,
                t_thresh: float, r_thresh: float) -> torch.Tensor:
    """Compute pose recall at given thresholds.
    
    Args:
        e_t: Translation errors (B,)
        e_r: Rotation errors (B,)
        t_thresh: Translation threshold in meters
        r_thresh: Rotation threshold in degrees
        
    Returns:
        Fraction of poses with both errors below thresholds
    """
    return ((e_t < t_thresh) & (e_r < r_thresh)).float().mean()

class ReGround3DPoseMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(ReGround3DPoseMetaModel, self).__init__(config)

        self.config = config
        if not hasattr(self.config, "train_pose_decoder"):
            self.config.train_pose_decoder = kwargs["train_pose_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            self.initialize_reground3d_pose_modules(self.config)

    def initialize_reground3d_pose_modules(self, config):
        # ReGround3D
        self.visual_model = build_pointnet_pose_grounder(self.vision_pretrained)
                               # pose_dim=getattr(config, 'pose_dim', 7),
                               # num_classes=getattr(config, 'num_pose_classes', 1))
        # self.visual_model = build_sparse_featfusion_grounder(self.vision_pretrained)
        for param in self.visual_model.parameters():
            param.requires_grad = False
        if config.train_pose_decoder:
            self.visual_model.train()
            for param in self.visual_model.parameters():
                param.requires_grad = True
            print("Pose decoder set to trainable mode")
            # self.visual_model.decoder.train()
            # self.visual_model.feat_map.train()
            # self.visual_model.bbox_head.train()
            # for param in self.visual_model.decoder.parameters():
            #     param.requires_grad = True
            # for param in self.visual_model.feat_map.parameters():
            #     param.requires_grad = True
            # for param in self.visual_model.bbox_head.parameters():
            #     param.requires_grad = True

        # Projection layer
        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True


class ReGround3DPoseModel(ReGround3DPoseMetaModel, LlavaLlamaModel):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(ReGround3DPoseModel, self).__init__(config, **kwargs)

        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.video_tower = self.config.mm_video_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False


class ReGround3DPoseForCausalLM(LlavaLlamaForCausalLM):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        if not hasattr(config, "train_pose_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14-336"
            )
            config.mm_video_tower = kwargs.get(
                "video_tower", "SpatialAwareModule"
            )
            config.video_info_file = kwargs.pop("video_info_file", None)
            self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
            self.pose_loss_weight = kwargs.pop("pose_loss_weight", None)
        else:
            config.mm_vision_tower = config.vision_tower
            config.mm_video_tower = config.video_tower
            
        self.pose_token_idx = kwargs.pop("pose_token_idx")

        super().__init__(config)

        self.model = ReGround3DPoseModel(config, **kwargs)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

        self.data_preprocessor = Det3DDataPreprocessor(
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            pad_mask=False,
        )

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        return self.model_forward(**kwargs)
    
    def model_forward(
        self,
        points: List[torch.FloatTensor],
        images: List[torch.FloatTensor],
        images_clip: torch.FloatTensor,
        depths: torch.FloatTensor,
        poses: torch.FloatTensor,
        intrinsics: torch.FloatTensor,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor,
        attention_mask: torch.LongTensor,
        offset: torch.LongTensor,
        data_samples,
        inference: bool = False,
        **kwargs,
    ):
        # image_embeddings = self.get_visual_embs(images)
        # batch_size = image_embeddings.shape[0]
          # Normalize inference flag: default to not self.training
        user_flag = kwargs.pop('inference', None)
        if user_flag is None:
            inference = not self.training
        else:
            inference = bool(user_flag)
        batch_size = images_clip.shape[0]
        assert batch_size == len(offset) - 1

        grounder_targets= dict()

        # print('clip shape:', len(images_clip), 'points image shape:', len(images))
        grounder_targets['inputs'] = dict(img=images, points=points)  # could be empty list
        grounder_targets['data_samples'] = data_samples
        # print('len datasamples:', len(data_samples))

        pose_token_mask = input_ids[:, 1:] == self.pose_token_idx
      # (B, S)
        # hack for IMAGE_TOKEN_INDEX (we suppose that there is only one image, and it is in the front)
        pose_token_mask = torch.cat([
            pose_token_mask,
            torch.zeros((pose_token_mask.shape[0], 1)).bool().cuda(),
        ], dim=1)  # (B, S)
        pose_token_mask = torch.cat(
            [torch.zeros((pose_token_mask.shape[0], 1151)).bool().cuda(), pose_token_mask],
            dim=1,
        )
        if inference:
            assert images_clip.shape[0] == 1
            output = super().forward(
                images=images_clip,
                depths=depths,
                poses=poses,
                intrinsics=intrinsics,
                attention_mask=attention_mask,
                input_ids=input_ids,
                output_hidden_states=True,
            )
            output_hidden_states = output.hidden_states
        else:
            # image features is list of feature tensor
            output = super().forward(
                images=images_clip,
                depths=depths,
                poses=poses,
                intrinsics=intrinsics,
                attention_mask=attention_mask,
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=True,
            )
            output_hidden_states = output.hidden_states   

        # === TEXT FEATURE EXTRACTION ===
        hidden_states = []

        assert len(self.model.text_hidden_fcs) == 1
       
        hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states[-1]))   # (bs, S, C')
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)  # (bs, S, C)

       
        pose_embeddings = last_hidden_state[pose_token_mask]  # (num_pose_token, S)
      

        assert len(pose_embeddings) == len(images)  


        pose_embeddings = pose_embeddings.unsqueeze(1)  # (num_pose_token, 1, 256)
        # print(grounder_inputs)
        
        # print(f"pred_embeddings: {pred_embeddings.shape} on device: {pred_embeddings.device}")
          # === LOSS INITIALIZATION ===
        if not inference:
            model_output = output
            output = model_output.logits
            ce_loss = model_output.loss
            ce_loss = ce_loss * self.ce_loss_weight
            # Initialize pose-specific losses
            cls_loss = torch.tensor(0).to(dtype=ce_loss.dtype, device=ce_loss.device)
            pose_loss_total   = torch.tensor(0., device=images_clip.device)
    


        if len(grounder_targets['inputs']['img']) > 0:
            self.data_preprocessor.to(self.model.device)
            grounder_inputs = self.data_preprocessor(grounder_targets)
            # self.model.visual_model.to(torch.float32)
            if not inference:
                grounder_output = self.model.visual_model.loss(grounder_inputs['inputs'], grounder_inputs['data_samples'], pose_embeddings)
                for key, value in grounder_output.items():
                    if 'loss_pose' in key:
                        pose_loss_total += value.squeeze(0)
                    elif 'loss_cls' in key:
                        cls_loss += value.squeeze(0)
            else:
                grounder_output = self.model.visual_model.predict(grounder_inputs['inputs'], grounder_inputs['data_samples'], pose_embeddings)
                predictions = []
                for i, pred in enumerate(grounder_output):
                    det_anno = dict()
                    gt_anno = dict()
                    det_anno["poses_3d"] = pred.pred_instances_3d.poses_3d
                    det_anno["scores_3d"] = pred.pred_instances_3d.scores_3d
                    det_anno["labels_3d"] = pred.pred_instances_3d.labels_3d    # Class labels
                    
                    # Ground truth poses
                    if hasattr(data_samples[i].gt_instances_3d, 'poses_3d'):
                        gt_anno["gt_poses_3d"] = data_samples[i].gt_instances_3d.poses_3d
                    else:
                          # Fallback: convert bboxes to poses if needed
                        gt_anno["gt_bboxes_3d"] = data_samples[i].gt_instances_3d.bboxes_3d
                    predictions.append((gt_anno, det_anno))
                # pred_bboxes_3d = grounder_output[0].pred_instances_3d.bboxes_3d
                # pred_scores_3d = grounder_output[0].pred_instances_3d.scores_3d
                return predictions

        # === FINAL LOSS COMPUTATION ===
        if not inference:
            # Normalize losses
            cls_loss = cls_loss / 4
            pose_loss_total = pose_loss_total / 4                             # CHANGED: pose loss
            
            det_loss = cls_loss + pose_loss_total                             # CHANGED: pose loss
            det_loss = det_loss * self.pose_loss_weight                       # CHANGED: pose loss weight

            total_loss = ce_loss + det_loss

            return {
                "loss": total_loss,
                "ce_loss": ce_loss,
                "cls_loss": cls_loss,
                "pose_loss": pose_loss_total,                                 # CHANGED: pose los                     # NEW: component losses
                "det_loss": det_loss,
            }

    def evaluate(
        self,
        points: List[torch.FloatTensor],
        images: List[torch.FloatTensor],
        images_clip: torch.FloatTensor,
        depths: torch.FloatTensor,
        poses: torch.FloatTensor,
        intrinsics: torch.FloatTensor,
        input_ids: torch.LongTensor,
        data_samples,
        max_new_tokens=32,
        tokenizer=None,
    ):
        with torch.no_grad():
            outputs = self.generate(
                input_ids,
                images=images_clip,
                depths=depths,
                poses=poses,
                intrinsics=intrinsics,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                output_hidden_states=True,
                return_dict_in_generate=True
            )
            output_hidden_states = outputs.hidden_states[-1]
            output_ids = outputs.sequences

          
            # hack for IMAGE_TOKEN_INDEX (we suppose that there is only one image, and it is in the front)
            pose_token_mask = output_ids[:, 1:] == self.pose_token_idx
            
            pose_token_mask = torch.cat(
                [
                    torch.zeros((pose_token_mask.shape[0], 1151)).bool().cuda(),
                    pose_token_mask,
                ],
                dim=1,
            )

            hidden_states = []

            assert len(self.model.text_hidden_fcs) == 1
            hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states))

            last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)
            pose_embeddings = last_hidden_state[pose_token_mask]
            pose_embeddings = pose_embeddings.unsqueeze(1)  # (num_pose_token, 1, 256)
            grounder_targets= dict()

            grounder_targets['inputs'] = dict(img=images, points=points)  # could be empty list
            grounder_targets['data_samples'] = data_samples
            self.data_preprocessor.to(self.model.device)
            grounder_inputs = self.data_preprocessor(grounder_targets)
            grounder_output = self.model.visual_model.predict(grounder_inputs['inputs'], grounder_inputs['data_samples'], pose_embeddings)

        return output_ids, grounder_output
