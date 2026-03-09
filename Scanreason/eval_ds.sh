# #!/bin/bash
# JSON_FOLDER="./data/annotations"
# VIDEO_FOLDER="./data/video"
# INFO_FILE="./data/embodiedscan_infos_full_llava-3d.json"

# python eval_ds.py \
#     --version ReGround3D-7B \
#     --dataset_dir ${VIDEO_FOLDER} \
#     --info_file ${INFO_FILE} \
#     --annos_dir ${JSON_FOLDER} \
#     --num_frames 20 \




python pose_eval.py \
  --version /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/scripts/ReGround3D-7B_1200\
  --dataset_dir /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet \
  --info_file   /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json \
  --annos_dir   /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations \
  --precision fp32 \
  --num_frames 16 \
  

