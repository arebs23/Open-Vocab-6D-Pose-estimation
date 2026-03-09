# quick_infer_pose.py
import argparse
import os
import sys

import torch
import tqdm
from functools import partial

from transformers import AutoTokenizer, BitsAndBytesConfig
from model.llava import conversation as conversation_lib
# --- pose model & data ---
from model.reground3d_pose_model import ReGround3DPoseForCausalLM
from utils.visual_grounding_dataset import PoseValDataset
from utils.dataset import collate_fn

# metrics (same helpers you used during training)
from scripts.utils_pose import compute_pose_metrics

# utils you already import in your quick_infer
from utils.utils import (
    DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
    AverageMeter, ProgressMeter, Summary, dict_to_cuda
)

def parse_args(args):
    parser = argparse.ArgumentParser(description="ReGround3D Pose quick validation")
    parser.add_argument("--version", default="ReGround3D-Pose-7B", help="HF dir or hub id of the *merged* pose model")
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)

    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=336, type=int)
    parser.add_argument("--model_max_length", default=2048, type=int)

    parser.add_argument("--num_frames", default=20, type=int)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--info_file", default="./dataset", type=str)
    parser.add_argument("--annos_dir", default="./dataset", type=str)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)

    parser.add_argument("--vision-tower", default="openai/clip-vit-large-patch14-336", type=str)
    parser.add_argument("--video-tower", default="SpatialAwareModule", type=str)
    parser.add_argument("--video_info_file", default="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json", type=str)

    parser.add_argument("--local-rank", default=0, type=int)
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--use_mm_start_end", action="store_true", default=False)

    parser.add_argument("--conv_type", default="llava_v1", choices=["llava_v1", "llava_llama_2"])

    # pose eval thresholds: "t1,r1;t2,r2;..."  (meters, degrees)
    parser.add_argument("--pose_eval_thresholds", default="0.05,5;0.1,10;0.2,15", type=str)

    return parser.parse_args(args)


def validate(val_loader, model, args):
    model.eval()

    # parse thresholds
    thresholds = []
    for pair in args.pose_eval_thresholds.split(";"):
        t, r = pair.split(",")
        thresholds.append((float(t), float(r)))

    preds = []
    for batch in tqdm.tqdm(val_loader):
        torch.cuda.empty_cache()

        device = torch.device("cuda", args.local_rank)
        batch = dict_to_cuda(batch, device)

        # ---- precision casts (keep point tensors in fp32) ----
        if args.precision == "bf16":
            for k in ['images_clip', 'depths', 'poses', 'intrinsics', 'pixel_values']:
                if k in batch and torch.is_tensor(batch[k]):
                    batch[k] = batch[k].bfloat16()
            for k in ['points', 'stack_points', 'points_xyz', 'point_features']:
                if k in batch and torch.is_tensor(batch[k]):
                    batch[k] = batch[k].float()
        elif args.precision == "fp16":
            for k in ['images_clip', 'depths', 'poses', 'intrinsics', 'pixel_values']:
                if k in batch and torch.is_tensor(batch[k]):
                    batch[k] = batch[k].half()
            for k in ['points', 'stack_points', 'points_xyz', 'point_features']:
                if k in batch and torch.is_tensor(batch[k]):
                    batch[k] = batch[k].float()
        else:
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.float()

        with torch.no_grad():
            out = model(**batch)  # your model returns list-like predictions
            print(f'out:{out}')
        preds += out

    # compute dataset-level pose metrics
    metrics = compute_pose_metrics(preds, thresholds)

    # pretty print
    print("\n== Pose Validation Metrics ==")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    return metrics


def main():
    args = parse_args(sys.argv[1:])
    os.makedirs(args.vis_save_path, exist_ok=True)

    # --- tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # add pose token and stash its id
    tokenizer.add_tokens("[POSE]")
    args.pose_token_idx = tokenizer.convert_tokens_to_ids("[POSE]")

    # dtype controls
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    # optional quantization (kept same as your template)
    kwargs = {"torch_dtype": torch_dtype}
    if args.load_in_4bit:
        kwargs.update(
            {
                "torch_dtype": torch.half,
                "load_in_4bit": True,
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    llm_int8_skip_modules=["visual_model"],
                ),
            }
        )
    elif args.load_in_8bit:
        kwargs.update(
            {
                "torch_dtype": torch.half,
                "quantization_config": BitsAndBytesConfig(
                    llm_int8_skip_modules=["visual_model"],
                    load_in_8bit=True,
                ),
            }
        )

    # --- load merged HF pose model ---
    model = ReGround3DPoseForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        vision_tower=args.vision_tower,
        video_tower=args.video_tower,
        video_info_file=args.video_info_file,
        pose_token_idx=args.pose_token_idx,
        **kwargs
    )

    # pad/eos ids
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # init towers and move to dtype/device
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    video_tower = model.get_model().get_video_tower()

    vision_tower.to(dtype=torch_dtype)
    video_tower.to(dtype=torch_dtype)

    if args.precision == "bf16":
        model = model.bfloat16().cuda(args.local_rank)
    elif args.precision == "fp16" and (not args.load_in_4bit) and (not args.load_in_8bit):
        vision_tower = model.get_model().get_vision_tower()
        model.model.vision_tower = None
        import deepspeed

        model_engine = deepspeed.init_inference(
            model=model,
            dtype=torch.half,
            replace_with_kernel_inject=True,
            replace_method="auto",
        )
        model = model_engine.module
        model.model.vision_tower = vision_tower.half().cuda()
    elif args.precision == "fp32":
        model = model.float().cuda()
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]


    # --- dataset (pose val) ---
    val_dataset = PoseValDataset(
        data="realsense",  # or your split token
        video_folder=args.dataset_dir,
        video_info_file=args.info_file,
        json_folder=args.annos_dir,
        vision_tower=args.vision_tower,
        tokenizer=tokenizer,
        image_size=args.image_size,
        num_frames=args.num_frames,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=False,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
        ),
    )

    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(device=args.local_rank)
    video_tower = model.get_model().get_video_tower()
    video_tower.to(device=args.local_rank)

    # run validation
    validate(val_loader, model, args)


if __name__ == "__main__":
    main()
