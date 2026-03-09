#!/bin/bash
deepspeed pose_train.py \
    --version /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/LLAVA_3D \
    --dataset_dir /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet \
    --info_file /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json \
    --annos_dir /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations \
    --num_frames 16 \
    --num_sample_tokens 1152 \
    --exp_name regroundpose3d-7b \
    --no_eval \
    --steps_per_epoch 1000 \
    --epochs 8 \
    --save_every_steps 500 \
  



# deepspeed scripts/pose_train.py \
#   --exp_name regroundpose3d-7b-10k \
#   --batch_size 1 --grad_accumulation_steps 16 \
#   --steps_per_epoch 1000 --epochs 10 \
#   --precision bf16 --lr 1e-4 \
#   --dataset_dir /path/to/graspnet \
#   --info_file  /path/to/embodiedscan_infos_graspnet_pose.json \
#   --annos_dir  /path/to/annotations \
#   --num_frames 16 --num_sample_tokens 896 \
#   --print_freq 100 \
#   --save_every 2 \