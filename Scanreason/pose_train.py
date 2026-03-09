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
import random
# UPDATED: Import your pose model instead of original
from model.reground3d_pose_model import ReGround3DPoseForCausalLM  # Your pose model
from model.llava import conversation as conversation_lib
from utils.dataset import Hybrid3DDataset, collate_fn
from utils.visual_grounding_dataset import VGValDataset, PoseDataset, PoseValDataset
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         AverageMeter, ProgressMeter, Summary, dict_to_cuda,
                         intersectionAndUnionGPU)


# NEW: Import pose-specific utilities
from scripts.utils_pose import (
    compute_pose_metrics, 
    translation_rotation_errors,
    pose_recall
)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# Ensure that all operations are deterministic on GPU (if used) for reproducibility
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
def parse_args(args):
    parser = argparse.ArgumentParser(description="ReGround3D Pose Model Training")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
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
    parser.add_argument("--lora_r", default=16, type=int)
    parser.add_argument(
        "--vision-tower", default="openai/clip-vit-large-patch14-336", type=str
    )
    parser.add_argument(
        "--video-tower", default="SpatialAwareModule", type=str
    )
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
        # in parse_args(...)
    parser.add_argument("--resume_dir", type=str, default="", help="Checkpoint base dir, e.g. runs/exp/step_ckpts")
    parser.add_argument("--resume_tag", type=str, default="", help="Checkpoint tag, e.g. step-001600")
    parser.add_argument("--resume_step", type=int, default=0, help="If tag not given, build as step-{resume_step:06d}")

    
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
    
    # Training arguments
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="reground3d_pose", type=str)  # UPDATED: pose experiment
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--steps_per_epoch", default=3125, type=int)
    parser.add_argument("--batch_size", default=1, type=int, help="batch size per device per step")
    parser.add_argument("--grad_accumulation_steps", default=16, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=0.0003, type=float)
    
    # UPDATED: Pose-specific loss weights
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--pose_loss_weight", default=5.0, type=float)  # CHANGED: pose loss weight
    parser.add_argument("--translation_weight", default=1.0, type=float)  # NEW: translation component weight
    parser.add_argument("--rotation_weight", default=15.0, type=float)   # NEW: rotation component weight
    
    # LoRA arguments
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    
    # Other arguments
    parser.add_argument("--explanatory", default=0.1, type=float)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--num_classes_per_sample", default=3, type=int)
    parser.add_argument("--exclude_val", action="store_true", default=False)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    
    # UPDATED: Pose-specific model arguments
    parser.add_argument("--vision_pretrained", 
                       default="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/scanrefer_det_53.7_new.pth", type=str)
    parser.add_argument("--video_info_file", 
                       default=scene_info, type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--pose_dim", default=7, type=int)              # NEW: pose dimension
    parser.add_argument("--num_pose_classes", default=1, type=int)      # NEW: number of pose classes
    
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--print_freq", default=100, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_pose_decoder", action="store_true", default=True)  # CHANGED: pose decoder
    parser.add_argument("--use_mm_start_end", action="store_true", default=False)
    # in parse_args(...)
# remove any previous --auto_resume line and add BOTH lines below:

    parser.add_argument('--auto_resume', dest='auto_resume',
                        action='store_true', default=True,
                        help='Enable auto-resume from runs/<exp>/ckpt_model/latest')

    parser.add_argument('--no_auto_resume', dest='auto_resume',
                        action='store_false',
                        help='Disable auto-resume')

    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    
    # NEW: Pose evaluation thresholds
    parser.add_argument("--pose_eval_thresholds", 
                       default="0.05,5;0.1,10;0.2,15", type=str,
                       help="Translation,rotation thresholds in format: t1,r1;t2,r2;...")
    parser.add_argument("--save_every_steps", type=int, default=400,
                    help="Save a checkpoint every N global steps (0 = off)")

    parser.add_argument("--save_every", type=int, default=0,
                    help="Save a checkpoint every N epochs (0 = off)")
    parser.add_argument("--save_epochs", type=str, default="",
                    help="Comma-separated epoch numbers to save (1-indexed), e.g. '5,10,15'")

    
    return parser.parse_args(args)


def main(args):
   

    args = parse_args(args)
    args.start_epoch = 0
    args.start_step  = 0
    # parse explicit epoch list once
    explicit_save_epochs = set(int(x) for x in args.save_epochs.split(",") if x.strip())

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
    else:
        writer = None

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
        "pose_dim": args.pose_dim,                         # NEW: pose dimension
        "num_pose_classes": args.num_pose_classes,         # NEW: pose classes
        "ce_loss_weight": args.ce_loss_weight,
        "pose_loss_weight": args.pose_loss_weight,         # CHANGED: pose loss weight
        "translation_weight": args.translation_weight,     # NEW: translation weight
        "rotation_weight": args.rotation_weight,           # NEW: rotation weight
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

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    # Initialize vision modules
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=args.local_rank)
    video_tower = model.get_model().get_video_tower()
    video_tower.to(dtype=torch_dtype, device=args.local_rank)
    
    if not args.eval_only:
        # UPDATED: Initialize pose modules
        model.get_model().initialize_reground3d_pose_modules(model.get_model().config)

    # Freeze vision components
    for p in vision_tower.parameters():
        p.requires_grad = False
    for p in video_tower.parameters():
        p.requires_grad = False
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = False

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_type]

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

    # UPDATED: Make pose-specific components trainable
    for n, p in model.named_parameters():
        if any([
            x in n
            for x in ["lm_head", "embed_tokens", "decoder", "feat_map", 
                     "pose_head", "text_hidden_fcs"]  # CHANGED: pose_head instead of bbox_head
        ]):
            print("Trainable parameter:", n, "shape:", p.shape)
            p.requires_grad = True

    # Setup datasets
    world_size = torch.cuda.device_count()
    args.distributed = world_size > 1
    
    train_dataset = Hybrid3DDataset(
        args.dataset_dir,
        args.info_file,
        args.annos_dir,
        args.vision_tower,
        tokenizer=tokenizer,
        samples_per_epoch=args.batch_size
        * args.grad_accumulation_steps
        * args.steps_per_epoch
        * world_size,
        precision=args.precision,
        image_size=args.image_size,
        num_classes_per_sample=args.num_classes_per_sample,
        exclude_val=args.exclude_val,
        num_frames=args.num_frames,
        dataset=args.dataset,
        sample_rate=[float(x) for x in args.sample_rates],
        pose3d_data=args.pose_data,
        explanatory=args.explanatory,
        # NEW: Add pose-specific dataset flags
       # use_pose_labels=True,  # Enable pose ground truth loading
       # pose_dim=args.pose_dim,
    )

    if args.no_eval == False:
        val_dataset = PoseValDataset(
            data="realsense",  # Use the same token as in training
            video_folder=args.dataset_dir,
            video_info_file=args.info_file,
            json_folder=args.annos_dir,
            vision_tower=args.vision_tower,
            tokenizer=tokenizer,
            image_size=args.image_size,
            num_frames=args.num_frames,
            # NEW: Enable pose evaluation
            
            # pose_dim=args.pose_dim,
        )
        print(f"Training with {len(train_dataset)} examples and validating with {len(val_dataset)} examples.")
    else:
        val_dataset = None
        print(f"Training with {len(train_dataset)} examples.")

    # DeepSpeed configuration
    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
                "warmup_type": "linear",
            },
        },
        "fp16": {"enabled": args.precision == "fp16"},
        "bf16": {"enabled": args.precision == "bf16"},
        "gradient_clipping": 1.0,
            "zero_optimization": {
                    "stage": 3,
                    "offload_optimizer": { "device": "none" },
                    "offload_param":     { "device": "none" },
                    "overlap_comm": True,
                    "contiguous_gradients": True,
                    "reduce_bucket_size": "auto",
                    "stage3_prefetch_bucket_size": "auto",
                    "stage3_param_persistence_threshold": "auto",
                    "gather_16bit_weights_on_model_save": True
                    }}


    # Initialize DeepSpeed
    model_engine, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        training_data=train_dataset,
        collate_fn=partial(
            collate_fn,  # UPDATED: Use pose-specific collate function
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
        ),
        config=ds_config,
    )
    resumed = False
    # ---- unified resume logic ----
    resume_base = args.resume_dir or args.resume  # support either flag
    if resume_base:
        # honor explicit tag or numeric step
        tag = args.resume_tag or (f"step-{args.resume_step:06d}" if args.resume_step > 0 else None)

        load_path, client_state = model_engine.load_checkpoint(resume_base, tag=tag)
        if load_path is None:
            raise RuntimeError(f"Failed to load checkpoint from {resume_base} with tag {tag}")

        # derive global step
        if isinstance(client_state, dict) and "global_step" in client_state:
            start_global_step = int(client_state["global_step"])
        elif tag and tag.startswith("global_step"):
            start_global_step = int(tag.replace("global_step", ""))
        elif tag and tag.startswith("step-"):
            start_global_step = int(tag.split("-")[-1])
        else:
            # fallback if neither tag nor client_state contains it
            start_global_step = 0

        args.start_epoch = start_global_step // args.steps_per_epoch
        args.start_step  = start_global_step %  args.steps_per_epoch
        resumed = True

        if args.local_rank == 0:
            print(f"[resume] dir={resume_base}, tag={tag}")
            print(f"[resume] start_global_step={start_global_step} "
                f"-> epoch={args.start_epoch}, step_in_epoch={args.start_step}")

# ---- keep auto-resume only if we have NOT resumed above ----
    if (not resumed) and args.auto_resume:
        fallback_dir = os.path.join(args.log_dir, "ckpt_model")
        latest_path = os.path.join(fallback_dir, "latest")
        if os.path.isfile(latest_path):
            with open(latest_path, "r") as f:
                tag = f.read().strip()
            load_path, client_state = model_engine.load_checkpoint(fallback_dir, tag=tag)
            if load_path is None:
                raise RuntimeError(f"Failed to load checkpoint from {fallback_dir} with tag {tag}")

            if isinstance(client_state, dict) and "global_step" in client_state:
                start_global_step = int(client_state["global_step"])
            else:
                start_global_step = int(tag.replace("global_step", ""))

            args.start_epoch = start_global_step // args.steps_per_epoch
            args.start_step  = start_global_step %  args.steps_per_epoch

            if args.local_rank == 0:
                print(f"[auto-resume] dir={fallback_dir}, tag={tag}")
                print(f"[auto-resume] start_global_step={start_global_step} "
                    f"-> epoch={args.start_epoch}, step_in_epoch={args.start_step}")
        else:
            if args.local_rank == 0:
                print("[auto-resume] no latest file found; starting fresh.")

            # if args.resume:
            #     load_path, client_state = model_engine.load_checkpoint(args.resume)
            #     with open(os.path.join(args.resume, "latest"), "r") as f:
            #         ckpt_dir = f.readlines()[0].strip()
            #     args.start_epoch = int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
            #     print(f"Resume training from {args.resume}, start from epoch {args.start_epoch}")

        # Setup validation
    if val_dataset is not None:
        assert args.val_batch_size == 1
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset, shuffle=False, drop_last=False
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
            sampler=val_sampler,
            collate_fn=partial(
                collate_fn,  # UPDATED: Use pose-specific collate function
                tokenizer=tokenizer,
                conv_type=args.conv_type,
                use_mm_start_end=args.use_mm_start_end,
                local_rank=args.local_rank,
            ),
        )

    train_iter = iter(train_loader)
    best_score, cur_pose_recall = 0.0, 0.0

    if args.eval_only:
        validate_pose(val_loader, model_engine, 0, writer, args, tokenizer)
        exit()

    # Main training loop
    for epoch in range(args.start_epoch, args.epochs):
        step0 = args.start_step if epoch == args.start_epoch else 0
        train_iter = train_pose(
            train_loader, model_engine, epoch, scheduler, writer, train_iter, args)
        if args.no_eval:
            save_dir = os.path.join(args.log_dir, "ckpt_model")
            if args.local_rank == 0:
                if os.path.exists(save_dir):
                    shutil.rmtree(save_dir)
            torch.distributed.barrier()
            model_engine.save_checkpoint(save_dir)
        else:
            # Validate and save best model
            pose_metrics = validate_pose(val_loader, model_engine, epoch, writer, args, tokenizer)
            
            # Save best model based on pose recall
            current_recall = pose_metrics.get('pose_recall_0.1m_10deg', 0.0)
            if current_recall > best_score:
                best_score = current_recall
                save_dir = os.path.join(args.log_dir, "best_model")
                if args.local_rank == 0:
                    if os.path.exists(save_dir):
                        shutil.rmtree(save_dir)
                torch.distributed.barrier()
                model_engine.save_checkpoint(save_dir)
                print(f"New best model saved with pose recall: {best_score:.4f}")
        # Save periodic / explicit epoch checkpoints
        epoch_idx = epoch + 1  # make it 1-indexed
        should_save_periodic = args.save_every > 0 and (epoch_idx % args.save_every == 0)
        should_save_explicit = epoch_idx in explicit_save_epochs

        if should_save_periodic or should_save_explicit:
            base_dir = os.path.join(args.log_dir, "epoch_ckpts")
            if args.local_rank == 0:
                os.makedirs(base_dir, exist_ok=True)
            torch.distributed.barrier()

            tag = f"epoch-{epoch_idx:03d}"   # e.g., epoch-005
            model_engine.save_checkpoint(
                base_dir,
                tag=tag,
                client_state={"epoch": epoch_idx, "best_score": best_score}
            )
            if args.local_rank == 0:
                print(f"[Checkpoint] Saved {tag} to {base_dir}")

def train_pose(train_loader, model, epoch, scheduler, writer, train_iter, args):
    """UPDATED: Main training loop for pose estimation."""
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    ce_losses = AverageMeter("CeLoss", ":.4f")
    cls_losses = AverageMeter("ClsLoss", ":.4f")
    pose_losses = AverageMeter("PoseLoss", ":.4f")        # CHANGED: pose loss
    det_losses = AverageMeter("DetLoss", ":.4f")

    progress = ProgressMeter(
        args.steps_per_epoch,
        [batch_time, losses, ce_losses, det_losses, cls_losses, pose_losses],
        prefix="Epoch: [{}]".format(epoch)
    )

    model.train()
    model.module.train()
    end = time.time()
    
    for global_step in range(args.start_step, args.steps_per_epoch):
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            device = torch.device("cuda", args.local_rank)
            input_dict = dict_to_cuda(input_dict, device)

            # Set precision
            if args.precision == "fp16":
                for key, value in input_dict.items():
                    if key in ['images_clip', 'depths', 'poses', 'intrinsics']:
                        input_dict[key] = input_dict[key].half()
            elif args.precision == "bf16":
                for key, value in input_dict.items():
                    if key in ['images_clip', 'depths', 'poses', 'intrinsics']:  
                        input_dict[key] = input_dict[key].bfloat16()
            else:
                for key, value in input_dict.items():
                    if key in ['images_clip', 'depths', 'poses', 'intrinsics']:
                        input_dict[key] = input_dict[key].float()
            # print(f"input_dict is -:{input_dict}")
            # Forward pass
            print("input_dict keys:", input_dict.keys())
            output_dict = model(**input_dict)
            print(f"output_dict is:{output_dict}")
            # UPDATED: Extract pose-specific losses
            loss = output_dict["loss"]
            ce_loss = output_dict["ce_loss"]
            pose_loss = output_dict["pose_loss"]    # CHANGED: pose loss
            cls_loss = output_dict["cls_loss"]
            det_loss = output_dict["det_loss"]
            
            
            # Update meters
            losses.update(loss.item(), input_dict["images_clip"].size(0))
            ce_losses.update(ce_loss.item(), input_dict["images_clip"].size(0))
            cls_losses.update(cls_loss.item(), input_dict["images_clip"].size(0))
            pose_losses.update(pose_loss.item(), input_dict["images_clip"].size(0))  # CHANGED
            det_losses.update(det_loss.item(), input_dict["images_clip"].size(0))
            
            model.backward(loss)
            model.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()
                losses.all_reduce()
                ce_losses.all_reduce()
                cls_losses.all_reduce()
                pose_losses.all_reduce()    # CHANGED
                det_losses.all_reduce()

            if args.local_rank == 0:
                progress.display(global_step + 1)
                writer.add_scalar("train/loss", losses.avg, global_step)
                writer.add_scalar("train/ce_loss", ce_losses.avg, global_step)
                writer.add_scalar("train/cls_loss", cls_losses.avg, global_step)
                writer.add_scalar("train/pose_loss", pose_losses.avg, global_step)      # CHANGED
                writer.add_scalar("train/det_loss", det_losses.avg, global_step)
                writer.add_scalar("metrics/total_secs_per_batch", batch_time.avg, global_step)
                writer.add_scalar("metrics/data_secs_per_batch", data_time.avg, global_step)

            # Reset meters
            batch_time.reset()
            data_time.reset()
            losses.reset()
            ce_losses.reset()
            cls_losses.reset()
            pose_losses.reset()     # CHANGED
            det_losses.reset()
                # ---- periodic step checkpointing ----
        if args.save_every_steps and args.save_every_steps > 0:
            # global step across entire run (1-indexed)
            global_step_total = epoch * args.steps_per_epoch + (global_step + 1)

            if global_step_total % args.save_every_steps == 0:
                base_dir = os.path.join(args.log_dir, "step_ckpts")
                if args.local_rank == 0:
                    os.makedirs(base_dir, exist_ok=True)
                torch.distributed.barrier()

                tag = f"step-{global_step_total:06d}"   # e.g., step-000200
                model.save_checkpoint(
                    base_dir,
                    tag=tag,
                    client_state={"global_step": global_step_total}
                )
                if args.local_rank == 0:
                    print(f"[Checkpoint] Saved {tag} to {base_dir}")


        if global_step != 0:
            curr_lr = scheduler.get_last_lr()
            if args.local_rank == 0:
                writer.add_scalar("train/lr", curr_lr[0], global_step)

    return train_iter


def validate_pose(val_loader, model, epoch, writer, args, tokenizer):
    """UPDATED: Validation loop for pose estimation."""
    model.eval()

    iter_num = 0
    val_predictions = []
    
    # Parse evaluation thresholds
    thresholds = []
    for thresh_str in args.pose_eval_thresholds.split(";"):
        t_thresh, r_thresh = thresh_str.split(",")
        thresholds.append((float(t_thresh), float(r_thresh)))
    
    for input_dict in tqdm.tqdm(val_loader):
        torch.cuda.empty_cache()

        # Print ground truth for debugging
        if hasattr(input_dict['data_samples'][0].gt_instances_3d, 'poses_3d'):
            print('gt_poses_3d:', input_dict['data_samples'][0].gt_instances_3d.poses_3d)
        else:
            print('gt_bboxes_3d:', input_dict['data_samples'][0].gt_instances_3d.bboxes_3d)

        device = torch.device("cuda", args.local_rank)
        input_dict = dict_to_cuda(input_dict, device)

        # Set precision
        if args.precision == "fp16":
            for key, value in input_dict.items():
                if key in ['images_clip', 'depths', 'poses', 'intrinsics']:
                    input_dict[key] = input_dict[key].half()
        elif args.precision == "bf16":
            for key, value in input_dict.items():
                if key in ['images_clip', 'depths', 'poses', 'intrinsics']:
                    input_dict[key] = input_dict[key].bfloat16()
        else:
            for key, value in input_dict.items():
                if key in ['images_clip', 'depths', 'poses', 'intrinsics']:
                    input_dict[key] = input_dict[key].float()

        with torch.no_grad():
            predictions = model(**input_dict)

        iter_num += 1
        val_predictions += predictions

    # UPDATED: Compute pose-specific metrics
    pose_metrics = compute_pose_metrics(val_predictions, thresholds)
    
    # Log metrics
    if args.local_rank == 0 and writer is not None:
        for metric_name, metric_value in pose_metrics.items():
            writer.add_scalar(f"val/{metric_name}", metric_value, epoch)
        
        print(f"Validation Epoch {epoch}:")
        for metric_name, metric_value in pose_metrics.items():
            print(f"  {metric_name}: {metric_value:.4f}")
    
    return pose_metrics



if __name__ == "__main__":
    main(sys.argv[1:])