#!/bin/bash
# python merge_lora_weights_and_save_hf_model.py \
#     --weight="runs/reground3d-7b/ckpt_model/pytorch_model.bin" \
#     --save_path="./ReGround3D-7B"


python merge_lora_weights_and_save_pose_hf_model.py \
    --weight="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/scripts/runs/regroundpose3d-7b/step_ckpts/pytorch_model_step002100.bin" \
    --save_path="./ReGround3D-7B_002100"
