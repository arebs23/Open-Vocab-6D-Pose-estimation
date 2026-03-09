# Copyright (c) OpenRobotLab. All rights reserved.
from typing import Tuple, Union

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmengine import ConfigDict
from mmengine.model import BaseModule, ModuleList
from torch import Tensor

from embodiedscan.utils import ConfigType, OptConfigType

try:
    from fairscale.nn.checkpoint import checkpoint_wrapper
except Exception:
    checkpoint_wrapper = None
    
class PositionEmbeddingLearned(BaseModule):
    """"Absolute pose embedding learned"""
    def __init__(self, input_channel, embed_dims=256):
        super().__init__()
        self.postional_embedding_head = nn.Sequential(
            nn.Conv1d(input_channel, embed_dims, kernel_size=1),
            nn.BatchNorm1d(embed_dims),
            nn.ReLU(inplace=True),
            nn.Conv1d(embed_dims, embed_dims, kernel_size=1),
        )
    
    def forward(self, xyz):
        """
        Args:
            xyz (Tensor): Input point cloud of shape (B, N, C).
        
        Returns:
            Tensor: Positional encoding of shape (B, embed_dims, N).
        """
        xyz = xyz.transpose(1, 2).contiguous()
        position_embedding = self.postional_embedding_head(xyz)
        return position_embedding.transpose(1, 2).contiguous()
    
    
class SparseFeatureFusionTransformerDecoderLayer(BaseModule):
    def __init__(self,
                 self_attn_cfg: OptConfigType= dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True,
                 ),
                 cross_attn_cfg: OptConfigType= dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True,
                 ),
                 cross_attn_text_cfg: OptConfigType= dict(
                     embed_dims=256,
                     num_heads=8,
                     dropout=0.0,
                     batch_first=True,
                 ),
                 ffn_cfg: OptConfigType= dict(
                     embed_dims=256,
                     feedforward_channels=1024,
                     num_fcs=2,
                     ffn_drop=0.0,
                     act_cfg=dict(type='ReLU'),
                 ),
                 norm_cfg: ConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        
        self.cross_attn_text_cfg = cross_attn_text_cfg
        self.self_attn_cfg = self_attn_cfg
        self.cross_attn_cfg = cross_attn_cfg
        
        if 'batch_first' not in self.cross_attn_text_cfg:
            self.cross_attn_text_cfg['batch_first'] = True
        if 'batch_first' not in self.self_attn_cfg:
            self.self_attn_cfg['batch_first'] = True
        else:
            assert self.self_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        if 'batch_first' not in self.cross_attn_cfg:
            self.cross_attn_cfg['batch_first'] = True
        else:
            assert self.cross_attn_cfg['batch_first'] is True, 'First \
            dimension of all DETRs in mmdet is `batch`, \
            please set `batch_first` flag.'

        self.ffn_cfg = ffn_cfg
        self.norm_cfg = norm_cfg    
        self._init_layers()
        
        
    
    def _init_layers(self):
        """Initialize self_attn, cross_attn, ffn and norms."""
        self.self_attn = MultiheadAttention(**self.self_attn_cfg)
        self.cross_attn = MultiheadAttention(**self.cross_attn_cfg)
        self.cross_attn_text = MultiheadAttention(**self.cross_attn_text_cfg)
        self.embed_dims = self.self_attn.embed_dims
        self.ffn = FFN(**self.ffn_cfg)

        norms_list = [
            build_norm_layer(self.norm_cfg, self.self_attn.embed_dims)[1]
            for _ in range(4)
        ]
        self.norms = ModuleList(norms_list)
        self.self_posembed = PositionEmbeddingLearned(3, self.embed_dims)
    
    
    def forward(self,
                query: Tensor,
                key: Tensor = None,
                value: Tensor = None,
                query_pos: Tensor = None,
                key_pos: Tensor = None,
                self_attn_mask: Tensor = None,
                cross_attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                memory_text: Tensor = None,
                text_attention_mask: Tensor = None,
                **kwargs) -> Tensor:
        """Implements decoder layer in Grounding DINO transformer.

        Args:
            query (Tensor): The input query, has shape (bs, num_queries, dim).
            key (Tensor, optional): The input key, has shape (bs, num_keys,
                dim). If `None`, the `query` will be used. Defaults to `None`.
            value (Tensor, optional): The input value, has the same shape as
                `key`, as in `nn.MultiheadAttention.forward`. If `None`, the
                `key` will be used. Defaults to `None`.
            query_pos (Tensor, optional): The positional encoding for `query`,
                has the same shape as `query`. If not `None`, it will be added
                to `query` before forward function. Defaults to `None`.
            key_pos (Tensor, optional): The positional encoding for `key`, has
                the same shape as `key`. If not `None`, it will be added to
                `key` before forward function. If None, and `query_pos` has the
                same shape as `key`, then `query_pos` will be used for
                `key_pos`. Defaults to None.
            self_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            cross_attn_mask (Tensor, optional): ByteTensor mask, has shape
                (num_queries, num_keys), as in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor, optional): The `key_padding_mask` of
                `self_attn` input. ByteTensor, has shape (bs, num_value).
                Defaults to None.
            memory_text (Tensor): Memory text. It has shape (bs, len_text,
                text_embed_dims).
            text_attention_mask (Tensor): Text token mask. It has shape (bs,
                len_text).

        Returns:
            Tensor: forwarded results, has shape (bs, num_queries, dim).
        """

        # self attention  dropout is down in the self_attn layer
        query = self.self_attn(query=query,
                               key=query,
                               value=query,
                               query_pos=query_pos,
                               key_pos=query_pos,
                               attn_mask=self_attn_mask,
                               **kwargs)
        query = self.norms[0](query)
        # cross attention between query and text
        query = self.cross_attn_text(query=query,
                                     query_pos=query_pos,
                                     key=memory_text,
                                     value=memory_text,
                                     key_padding_mask=text_attention_mask)
        query = self.norms[1](query)
        # cross attention between query and point cloud
        query = self.cross_attn(query=query,
                                key=key,
                                value=value,
                                query_pos=query_pos,
                                key_pos=key_pos,
                                attn_mask=cross_attn_mask,
                                key_padding_mask=key_padding_mask,
                                **kwargs)
        query = self.norms[2](query)
        query = self.ffn(query)
        query = self.norms[3](query)

        return query
    


class SparseFeatureFusionPoseTransformerDecoder(BaseModule):
    """Transformer Decoder for 6-DOF Pose Estimation.
    
    Modified from original decoder to handle poses instead of bounding boxes.
    
    Args:
        num_layers (int): Number of decoder layers.
        layer_cfg (:obj:`ConfigDict` or dict): Config of each decoder layer.
        post_norm_cfg (:obj:`ConfigDict` or dict, optional): Config of the
            post normalization layer. Defaults to `LN`.
        return_intermediate (bool, optional): Whether to return outputs of
            intermediate layers. Defaults to `True`.
        pose_dim (int): Dimension of pose representation. Defaults to 7 for quaternion.
        init_cfg (:obj:`ConfigDict` or dict, optional): Initialization config.
    """

    def __init__(self,
                 num_layers: int,
                 layer_cfg: ConfigType,
                 post_norm_cfg: OptConfigType = dict(type='LN'),
                 return_intermediate: bool = True,
                 pose_dim: int = 7,  # NEW: pose dimension parameter
                 init_cfg: Union[dict, ConfigDict] = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.layer_cfg = layer_cfg
        self.num_layers = num_layers
        self.post_norm_cfg = post_norm_cfg
        self.return_intermediate = return_intermediate
        self.pose_dim = pose_dim  # NEW: store pose dimension
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize decoder layers."""
        self.layers = ModuleList([
            SparseFeatureFusionTransformerDecoderLayer(**self.layer_cfg)
            for _ in range(self.num_layers)
        ])
        self.embed_dims = self.layers[0].embed_dims
        if self.post_norm_cfg is not None:
            raise ValueError('There is not post_norm in '
                             f'{self._get_name()}')
        
        # MODIFIED: Use pose_dim instead of hardcoded 9 for bboxes
        self.self_posembed = PositionEmbeddingLearned(self.pose_dim, self.embed_dims)
        self.cross_posembed = PositionEmbeddingLearned(3, self.embed_dims)
        self.norm = nn.LayerNorm(self.embed_dims)

    def forward(self, 
                query: Tensor, 
                key: Tensor, 
                value: Tensor,
                key_padding_mask: Tensor, 
                self_attn_mask: Tensor,
                cross_attn_mask: Tensor, 
                query_coords: Tensor,
                key_coords: Tensor, 
                pred_poses: Tensor,           # CHANGED: pred_poses instead of pred_bboxes
                text_feats: Tensor,
                text_attention_mask: Tensor, 
                pose_head: nn.Module,         # CHANGED: pose_head instead of bbox_head
                **kwargs) -> Tuple[Tensor]:
        """Forward function of Pose Transformer decoder.

        Args:
            query (Tensor): Input query, shape (bs, num_queries, dim).
            key (Tensor): Input key, shape (bs, num_keys, dim).
            value (Tensor): Input values, shape (bs, num_value, dim).
            key_padding_mask (Tensor): Key padding mask.
            self_attn_mask (Tensor): Self attention mask.
            cross_attn_mask (Tensor): Cross attention mask.
            query_coords (Tensor): Query coordinates, shape (bs, num_queries, 3).
            key_coords (Tensor): Key coordinates, shape (bs, num_keys, 3).
            pred_poses (Tensor): Initial pose predictions, shape (bs, num_queries, pose_dim).
            text_feats (Tensor): Text features, shape (bs, text_len, dim).
            text_attention_mask (Tensor): Text attention mask.
            pose_head (nn.Module): Pose estimation head module.

        Returns:
            tuple[Tensor]: Output queries and pose predictions
            
            - query (Tensor): Output embeddings with shape (num_layers, bs, num_queries, dim)
              if return_intermediate, else (bs, num_queries, dim).
            - pred_poses (Tensor): Pose predictions with shape (num_layers, bs, num_queries, pose_dim)
              if return_intermediate, else (bs, num_queries, pose_dim).
        """
        intermediate = []
        intermediate_poses = []  # CHANGED: poses instead of bboxes
        
        for lid, layer in enumerate(self.layers):
            # Generate positional embeddings from current pose predictions
            query_pos = self.self_posembed(pred_poses)
            key_pos = self.cross_posembed(key_coords)
            
            # Forward through transformer layer
            query = layer(query=query,
                          key=key,
                          value=value,
                          query_pos=query_pos,
                          key_pos=key_pos,
                          memory_text=text_feats,
                          self_attn_mask=self_attn_mask,
                          cross_attn_mask=cross_attn_mask,
                          key_padding_mask=key_padding_mask,
                          text_attention_mask=text_attention_mask,
                          **kwargs)

            # MODIFIED: Use pose head instead of bbox head
            if pose_head is not None:
                # Get pose predictions from current layer
                if hasattr(pose_head, 'pose_branches'):
                    pose_preds = pose_head.pose_branches[lid](query)  # (bs, num_query, pose_dim)
                else:
                    # Fallback to reg_branches for compatibility
                    pose_preds = pose_head.reg_branches[lid](query)
                
                # Normalize quaternions if using quaternion representation
                if hasattr(pose_head, '_normalize_quaternion'):
                    pose_preds = pose_head._normalize_quaternion(pose_preds)
                
                # Convert pose predictions to reference poses
                if hasattr(pose_head, '_pose_pred_to_pose'):
                    new_pred_poses = pose_head._pose_pred_to_pose(query_coords, pose_preds)
                else:
                    # Simple approach: use pose predictions directly
                    # Assuming pose_preds are already in the correct format (translation + quaternion)
                    new_pred_poses = pose_preds.clone()
                    # Update translation part with query coordinates if needed
                    if pose_preds.size(-1) >= 3:
                        new_pred_poses[..., :3] = pose_preds[..., :3] + query_coords
                
                # Update poses for next layer
                pred_poses = new_pred_poses.detach().clone()

            # Store intermediate results if required
            if self.return_intermediate:
                intermediate.append(self.norm(query))
                intermediate_poses.append(new_pred_poses)

        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_poses)

        return query, new_pred_poses