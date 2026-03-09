import argparse
import os
import shutil
import sys
import time
from functools import partial

import deepspeed
import numpy as np
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter
from deepspeed.runtime.zero.stage3 import estimate_zero3_model_states_mem_needs_all_live

# UPDATED: Import your pose model instead of original
from model.reground3d_pose_model import ReGround3DPoseForCausalLM  # Your pose model

from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
                        



def parse_args(args):
    parser = argparse.ArgumentParser(description="merge lora weights and save model with hf format")
   
    parser.add_argument(
        "--version", 
        default="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/LLAVA_3D"
    )
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)
    parser.add_argument(
        "--precision",
        default="fp32",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for inference",
    )
    parser.add_argument("--image_size", default=336, type=int, help="image size")
    parser.add_argument("--model_max_length", default=2048, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument(
        "--vision-tower", default="openai/clip-vit-large-patch14-336", type=str
    )
    parser.add_argument(
        "--video-tower", default="SpatialAwareModule", type=str
    )
    
    video_root   = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet"                      # scenes*
    json_root    = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations"
    scene_info = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json"


    # Dataset arguments
    parser.add_argument("--dataset", default="pose3d", type=str)
    parser.add_argument("--sample_rates", default="1", type=str)
    parser.add_argument("--pose_data", default="realsense", type=str)
    parser.add_argument("--num_frames", default=20, type=int, help="frame number")
    parser.add_argument("--num_sample_tokens", default=1152, type=int, help="sample token number")
    # parser.add_argument("--pose_data", default="sqa3d||scanqa", type=str)
    parser.add_argument("--dataset_dir", default=video_root, type=str)
    parser.add_argument("--info_file", default=scene_info, type=str)
    parser.add_argument("--annos_dir", default=json_root, type=str)
    
   
      
   
    # UPDATED: Pose-specific model arguments
    parser.add_argument("--vision_pretrained", 
                       default="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/scanrefer_det_53.7_new.pth", type=str)
    parser.add_argument("--video_info_file", 
                       default=scene_info, type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--pose_dim", default=7, type=int)              # NEW: pose dimension
    parser.add_argument("--num_pose_classes", default=1, type=int)      # NEW: number of pose classes
    

    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--local-rank", default=0, type=int, help="node rank")
    parser.add_argument("--train_pose_decoder", action="store_true", default=True)  # CHANGED: pose decoder
    parser.add_argument("--use_mm_start_end", action="store_true", default=False)
    
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    
    # NEW: Pose evaluation thresholds
    parser.add_argument("--weight", default="", type=str, required=True)
    parser.add_argument("--save_path", default="./reground3d_model", type=str, required=True)
    
    return parser.parse_args(args)


def main(args):
    args = parse_args(args)
    os.makedirs(args.vis_save_path, exist_ok=True)
    # parse explicit epoch list once
    
    # Create tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    
    # Add pose-specific tokens
    num_added_tokens = tokenizer.add_tokens("[POSE]")  # Your pose token
    
     # args.loc_token_idx = tokenizer("[LOC]", add_special_tokens=False).input_ids[0]
    args.pose_token_idx = tokenizer.convert_tokens_to_ids("[POSE]")

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )

    # UPDATED: Pose model arguments
    model_args = {
        "train_pose_decoder": args.train_pose_decoder,     # CHANGED: pose decoder
        "out_dim": args.out_dim,                
        "num_frames": args.num_frames,
        "num_sample_tokens": args.num_sample_tokens,
        "pose_token_idx": args.pose_token_idx,             # NEW: pose token
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "video_tower": args.video_tower,
        "video_info_file": args.video_info_file,
        "use_mm_start_end": args.use_mm_start_end,
    }
    
    # Set precision
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half
        
    # UPDATED: Create pose model
    model = ReGround3DPoseForCausalLM.from_pretrained(
        args.version, torch_dtype=torch_dtype, low_cpu_mem_usage=True, **model_args
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # Initialize vision modules
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=args.local_rank)
    video_tower = model.get_model().get_video_tower()
    video_tower.to(dtype=torch_dtype, device=args.local_rank)
    model.get_model().initialize_reground3d_pose_modules(model.get_model().config)

    
    

    # Setup LoRA
    lora_r = args.lora_r
    if lora_r > 0:
        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if (
                    isinstance(module, cls)
                    and all([
                        x not in name
                        for x in [
                            "visual_model",
                            "vision_tower", 
                            "video_tower",
                            "mm_projector",
                            "text_hidden_fcs",
                        ]
                    ])
                    and any([x in name for x in lora_target_modules])
                ):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))

        lora_alpha = args.lora_alpha
        lora_dropout = args.lora_dropout
        lora_target_modules = find_linear_layers(model, args.lora_target_modules.split(","))
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    model.resize_token_embeddings(len(tokenizer))
    state_dict = torch.load(args.weight, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    model = model.merge_and_unload()
    state_dict = {}
    for k, v in model.state_dict().items():
        if "vision_tower" not in k:
            state_dict[k] = v
    model.save_pretrained(args.save_path, state_dict=state_dict)
    tokenizer.save_pretrained(args.save_path)


if __name__ == "__main__":
    main(sys.argv[1:])