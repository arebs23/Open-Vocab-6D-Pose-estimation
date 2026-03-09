import glob
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask
from transformers import CLIPImageProcessor
import transformers
from model.llava import conversation as conversation_lib
from model.llava.constants import (DEFAULT_IMAGE_TOKEN, IGNORE_INDEX,
                                   IMAGE_TOKEN_INDEX)
from model.llava.mm_utils import tokenizer_image_token

from .conversation import get_default_conv_template
from .visual_grounding_dataset import VGDataset, PoseDataset
from .utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                    DEFAULT_IMAGE_TOKEN)
from .vqa_3d_dataset import VQA3DDataset
from model.llava.model.multimodal_encoder.video_processor import RGBDVideoProcessor
from mmcv.transforms import Resize

def collate_fn(
    batch, tokenizer=None, conv_type="llava_v1", use_mm_start_end=True, local_rank=-1
):
    video_path_list = []
    images_list = []
    points_list = []
    images_clip_list = []
    depth_list = []
    pose_list = []
    intrinsic_list = []
    conversation_list = []
    data_sample_list = []
    questions_list = []
    offset_list = [0]
    # cnt = 0
    box_cnt = 0
    inferences = []
    for (
        video_path,
        video_dict,
        scene_dict,
        conversation,
        data_sample,
        question,
        inference,
    ) in batch:
        video_path_list.append(video_path)
        images_clip_list.append(video_dict['images'])  # (V, 3, 336, 336)
        depth_list.append(video_dict['depth_images']) # (V, 336, 336)
        pose_list.append(video_dict['poses']) # (V, 4, 4)
        intrinsic_list.append(video_dict['intrinsic']) # (V, 4, 4)
        conversation_list.append(conversation)
        if len(data_sample.gt_instances_3d) > 0:
            images_list.append(scene_dict['imgs'])
            points_list.append(scene_dict['points'])
            data_sample_list.append(data_sample)
        questions_list.append(question)
        # cnt += len(conversations)
        box_cnt += len(data_sample.gt_instances_3d)
        offset_list.append(box_cnt)
        inferences.append(inference)

    if use_mm_start_end:
        # replace <image> token  to <im_start><image><im_end>
        for i in range(len(conversation_list)):
            replace_token = DEFAULT_IMAGE_TOKEN
            replace_token = (
                DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            )
            conversation_list[i] = conversation_list[i].replace(
                DEFAULT_IMAGE_TOKEN, replace_token
            )
    input_ids = [
        tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        for prompt in conversation_list
    ]
    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )  # 填充到一个 batch 最长的 token length   (B, MAX, C)
    attention_mask = input_ids.ne(tokenizer.pad_token_id)  # ne = not equal

    conv = conversation_lib.default_conversation.copy()
    targets = input_ids.clone()

    if conv_type == "llava_v1":
        sep = conv.sep + conv.roles[1] + ": "   #  ASSISTANT:
    else:
        sep = "[/INST] "
    # 这里是给 input_ids 加 label
    for conversation, target in zip(conversation_list, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())  # total token lens
        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX

        for rou in rounds:
            if not rou:
                break

            # split only on the first sep
            parts = rou.split(sep, 1)
            if len(parts) != 2:
                # no assistant turn here—just skip masking, but advance cur_len
                token_count = len(tokenizer(rou).input_ids)
                cur_len += token_count
                continue

            # now safe to treat parts[0] as the instruction
            parts[0] += sep
            if DEFAULT_IMAGE_TOKEN in conversation:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len:cur_len + instruction_len] = IGNORE_INDEX
            cur_len += round_len

        target[cur_len:] = IGNORE_INDEX

        # 对于 system message 和 question 的部分都是设为了 ignore_index, answer 部分保留了原本的 token id

        # if False:
        #     z = target.clone()
        #     z = torch.where(z == IGNORE_INDEX, tokenizer.unk_token_id, z)
        #     if local_rank == 0:
        #         print(
        #             "conversation: ",
        #             conversation,
        #             "tokenizer.decode(z): ",
        #             tokenizer.decode(z),
        #         )

        # if cur_len < tokenizer.model_max_length:
        #     assert cur_len == total_len
        # if cur_len < tokenizer.model_max_length:
        #     assert cur_len <= total_len, f"cur_len {cur_len} > total_len {total_len}"


    if inferences[0] == False:
        # 因为这里目前的长度不代表最终的token长度，1 个 image_token_idx 会被替换成 256 个 image token
        # 这里是为了防止最终长度超过 max_length
        truncate_len = tokenizer.model_max_length - 1151

        if input_ids.shape[1] > truncate_len:
            input_ids = input_ids[:, :truncate_len]
            targets = targets[:, :truncate_len]
            attention_mask = attention_mask[:, :truncate_len]

    # print('conversation_list:', conversation_list)
    return {
        "video_paths": video_path_list,
        "images": images_list,  # list of (V, 3, H, W)
        "points": points_list, # list of points in the batch
        "images_clip": torch.stack(images_clip_list, dim=0),  # (B, V, 3, 336, 336)
        'depths': torch.stack(depth_list, dim=0),
        'poses': torch.stack(pose_list, dim=0),
        'intrinsics': torch.stack(intrinsic_list, dim=0),
        "input_ids": input_ids,
        "labels": targets,
        "attention_mask": attention_mask,
        "data_samples": data_sample_list,
        "offset": torch.LongTensor(offset_list),
        "questions_list": questions_list,
        "inference": inferences[0],
        "conversation_list": conversation_list,
    }


    
class Hybrid3DDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        video_folder,
        video_info_file,
        json_folder,
        vision_tower,
        tokenizer=None,
        samples_per_epoch=500 * 8 * 2 * 10,
        precision: str = "fp32",
        image_size: int = 336,
        num_classes_per_sample: int = 1,
        exclude_val=False,
        num_frames=20,
        dataset="vqa3d||vg||pose3d",
        sample_rate=[0, 1],
        vqa3d_data="scanqa||sqa3d",
        vg_data="scanrefer||sr3d||nr3d",
        pose3d_data="realsense",
        explanatory=0.1,
    ):
        self.exclude_val = exclude_val
        self.dataset = dataset
        self.samples_per_epoch = samples_per_epoch
        self.explanatory = explanatory
        self.num_classes_per_sample = num_classes_per_sample
        sample_rate = np.array(sample_rate)
        self.sample_rate = sample_rate / sample_rate.sum()

        self.video_folder = video_folder
        self.video_info_file = video_info_file
        self.json_folder = json_folder
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.precision = precision
        self.video_processor = RGBDVideoProcessor(vision_tower, video_info_file, num_frames=num_frames)
        self.resize = Resize(scale=(480, 480), keep_ratio=False)

        self.datasets = dataset.split("||")

        self.all_datasets = []
        for dataset in self.datasets:
            if dataset == "vg":
                self.all_datasets.append(
                    VGDataset(
                        data=vg_data,
                        video_folder=video_folder,
                        json_folder=json_folder,
                        video_processor=self.video_processor,
                        resize=self.resize,
                        precision=precision,
                        image_size=image_size,
                        num_classes_per_sample=num_classes_per_sample,
                        exclude_val=exclude_val,
                        num_frames=num_frames
                    )
                )
            elif dataset == "vqa3d":
                self.all_datasets.append(
                    VQA3DDataset(
                        data=vqa3d_data,
                        video_folder=video_folder,
                        json_folder=json_folder,
                        video_processor=self.video_processor,
                        resize=self.resize,
                        samples_per_epoch=samples_per_epoch,
                        precision=precision,
                        image_size=image_size,
                        num_classes_per_sample=num_classes_per_sample,
                        exclude_val=exclude_val,
                        num_frames=num_frames
                    )
                )
            elif dataset == "pose3d":
                self.all_datasets.append(
                    PoseDataset(
                        data=pose3d_data,
                        video_folder=video_folder,
                        json_folder=json_folder,
                        video_processor=self.video_processor,
                        resize=self.resize,
                        samples_per_epoch=samples_per_epoch,
                        precision=precision,
                        image_size=image_size,
                        num_classes_per_sample=num_classes_per_sample,
                        exclude_val=exclude_val,
                        num_frames=num_frames
                    )
                )

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        ind = np.random.choice(list(range(len(self.datasets))), p=self.sample_rate)
        data = self.all_datasets[ind]
        print(data)
        inference = False
        sample = data[idx]         # <-- here, idx came straight from DataLoader
        return sample
        








if __name__ == "__main__":

    from functools import partial

    from utils.visual_grounding_dataset import PoseDataset
    from model.llava.model.multimodal_encoder.video_processor import RGBDVideoProcessor
    from mmcv.transforms import Resize
    import textwrap, torch
    import mmengine, json
    info = mmengine.load("/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json")
    print(type(info), len(info))         # should say  <class 'dict'>, <num_scenes>
    print(next(iter(info)))              # should print 'scene_0090/realsense'

    video_root   = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet"                      # scenes*
    json_root    = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations"
    # pose_json    = f"{json_root}/llava3d_scannet_graspnet_train_pose.json"   # ← option A name
    vision_tower = "openai/clip-vit-large-patch14-336"
    scene_info = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json"


    vp   = RGBDVideoProcessor(vision_tower, scene_info, num_frames=8)
    print(vp)
    ds   = PoseDataset(
            data="realsense",                # ← same token you used for the file name
            video_folder=video_root,
            json_folder=json_root,
            video_processor=vp,
            resize=Resize(scale=(480,480), keep_ratio=False),
            num_frames=8,
            num_classes_per_sample=1,
    )

    print("Dataset length:", len(ds))
    sample = ds[1]

    video_path, video_dict, scene_dict, conv, datasample, question= sample

    print(textwrap.shorten(conv, width=200, placeholder=" …"))
    # print("pose tensor :", pose_t, pose_t.shape)
    print("video path :", video_path)
    print(question)
    print("scene_dict:shape", scene_dict)
    print("conversation:", conv)
    print("datasample:", datasample)
    for k,v in video_dict.items():
        if torch.is_tensor(v):
            print(" ", k, v.shape)
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene_dict["points"][:, :3])

    # if you have colors (Nx3, normalized 0–1 range ideally)
    if scene_dict["points"].shape[1] >= 6:
        colors = scene_dict["points"][:, 3:6]
        # Open3D expects float colors in [0,1]
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud("points_2.ply", pcd)
    version = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/LLAVA_3D"
    # from torch.utils.data import DataLoader
    #  # Create model
    # tokenizer = transformers.AutoTokenizer.from_pretrained(
    #     version,
    #     cache_dir=None,
    #     model_max_length=2048,
    #     padding_side="right",
    #     use_fast=False,
    #     legacy=True
    # )
    # pose3d_dataset = Hybrid3DDataset(
    #     video_folder     = video_root,   # "/.../graspnet"
    #     video_info_file  = scene_info,   # "/.../embodiedscan_infos_graspnet_pose.json"  <-- PATH
    #     json_folder      = json_root,    # "/.../annotations"                           <-- FOLDER
    #     vision_tower     = vision_tower,
    #     tokenizer        = tokenizer,
    #     dataset          = "pose3d",     # only pose3d
    #     sample_rate      = [1],
    #     pose3d_data      = "realsense",
    #     num_frames       = 8,            # match what you used in the vp test above
    #     image_size       = 336,
    #     precision        = "fp32",
    #     exclude_val      = False,
    # )

    # data_loader = DataLoader(
    #     pose3d_dataset,
    #     batch_size=4,
    #     shuffle=True,
    #     collate_fn=partial(collate_fn,tokenizer=tokenizer),
    # )
    # val_sampler = torch.utils.data.distributed.DistributedSampler(
    #         pose3d_dataset, shuffle=False, drop_last=False
    #     )
    # data_loader = DataLoader(
    #         pose3d_dataset,
    #         batch_size=4,
    #         shuffle=False,
    #         num_workers=4,
    #         pin_memory=False,
    #         sampler=val_sampler,
    #         collate_fn=partial(
    #             collate_fn,
    #             tokenizer=tokenizer,

    #         ),
    #     )


    # for batch in data_loader:
    #     print(batch)
    #     print("images_clip :", batch["images_clip"].shape)   # (B, V, 3, 336, 336)
    #     print("depths      :", batch["depths"].shape)        # (B, V, 336, 336)
    #     print("poses       :", batch["poses"].shape)         # (B, V, 4, 4)
    #     print("intrinsics  :", batch["intrinsics"].shape)    # (B, V, 4, 4)
    #     print("data_samples:", batch["data_samples"])  # (B, 7)
    #     print("input_ids   :", batch["input_ids"].shape)
    #     print("labels      :", batch["labels"].shape)
    #     break

