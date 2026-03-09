# # quick_infer_pose.py
# import argparse, os, torch
# from functools import partial
# import transformers
# from model.reground3d_pose_model import ReGround3DPoseForCausalLM
# from utils.visual_grounding_dataset import PoseValDataset
# from utils.dataset import collate_fn
# from utils.utils import dict_to_cuda

# def parse_args():
#     p = argparse.ArgumentParser("Quick inference/validation for ReGround3D-Pose")
#     p.add_argument("--version", required=True, help="Path to merged HF dir (e.g., ./export_pose_step2000)")
#     p.add_argument("--dataset_dir", required=True)
#     p.add_argument("--info_file", required=True)
#     p.add_argument("--annos_dir", required=True)
#     p.add_argument("--precision", default="fp32", choices=["fp32","bf16"])
#     p.add_argument("--image_size", type=int, default=336)
#     p.add_argument("--num_frames", type=int, default=16)
#     p.add_argument("--val_batch_size", type=int, default=1)
#     p.add_argument("--workers", type=int, default=2)
#     p.add_argument("--vision_tower", default="openai/clip-vit-large-patch14-336")
#     p.add_argument("--video_tower", default="SpatialAwareModule")
#     p.add_argument("--use_mm_start_end", action="store_true", default=False)
#     p.add_argument("--conv_type", default="llava_v1", choices=["llava_v1","llava_llama_2"])
#     p.add_argument("--eval", action="store_true", help="Compute simple recall metrics")
#     p.add_argument("--pose_eval_thresholds", default="0.05,5;0.1,10;0.2,15")
#     return p.parse_args()

# def main():
#     args = parse_args()

#     # --- tokenizer & pose token ---
#     tok = transformers.AutoTokenizer.from_pretrained(args.version, use_fast=False, model_max_length=2048, padding_side="right")
#     tok.pad_token = tok.unk_token
#     if "[POSE]" not in tok.get_vocab():
#         tok.add_tokens("[POSE]")
#     pose_token_idx = tok.convert_tokens_to_ids("[POSE]")

#     # --- construct model args exactly like training ---
#     model_args = dict(
#         train_pose_decoder=True,
#         out_dim=256,
#         pose_dim=7,
#         num_pose_classes=1,
#         ce_loss_weight=1.0,
#         pose_loss_weight=5.0,
#         translation_weight=1.0,
#         rotation_weight=10.0,
#         num_frames=args.num_frames,
#         num_sample_tokens=1152,
#         pose_token_idx=pose_token_idx,
#         vision_pretrained="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/scanrefer_det_53.7_new.pth",
#         vision_tower=args.vision_tower,
#         video_tower=args.video_tower,
#         video_info_file=args.info_file,
#         use_mm_start_end=args.use_mm_start_end,
#     )

#     # Keep fp32 for safety on the 3D path
#     torch_dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16

#     model = ReGround3DPoseForCausalLM.from_pretrained(
#         args.version, torch_dtype=torch_dtype, low_cpu_mem_usage=True, **model_args
#     )
#     model.config.pad_token_id = tok.pad_token_id
#     model.config.eos_token_id = tok.eos_token_id
#     model.config.bos_token_id = tok.bos_token_id

#     # init vision/video towers and push to device/dtype
#     model.get_model().initialize_vision_modules(model.get_model().config)
#     vision_tower = model.get_model().get_vision_tower()
#     video_tower  = model.get_model().get_video_tower()
#     vision_tower.to(dtype=torch_dtype, device=0)
#     video_tower.to(dtype=torch_dtype, device=0)

#     # force the 3D backbone/decoder to fp32 to avoid bf16 kernel issues
#     core = model.get_model()
#     if hasattr(core, "visual_model"):
#         grounder = core.visual_model
#         grounder.float()

#     model.eval().cuda()

#     # --- data ---
#     val = PoseValDataset(
#         data="realsense",
#         video_folder=args.dataset_dir,
#         video_info_file=args.info_file,
#         json_folder=args.annos_dir,
#         vision_tower=args.vision_tower,
#         tokenizer=tok,
#         image_size=args.image_size,
#         num_frames=args.num_frames,
#     )
#     dl = torch.utils.data.DataLoader(
#         val, batch_size=args.val_batch_size, shuffle=False, num_workers=args.workers, pin_memory=False,
#         collate_fn=partial(collate_fn, tokenizer=tok, conv_type=args.conv_type,
#                            use_mm_start_end=args.use_mm_start_end, local_rank=0),
#     )

#     # optional recall metrics
#     if args.eval:
#         from scripts.utils_pose import compute_pose_metrics
#         thresholds = []
#         for pair in args.pose_eval_thresholds.split(";"):
#             t, r = pair.split(",")
#             thresholds.append((float(t), float(r)))
#         all_preds = []

#     with torch.no_grad():
#         for i, batch in enumerate(dl):
#             batch = dict_to_cuda(batch, torch.device("cuda", 0))

#             # cast: keep points in fp32; images/etc can be bf16 if chosen
#             if args.precision == "bf16":
#                 for k in ['images_clip','depths','poses','intrinsics','pixel_values']:
#                     if k in batch and torch.is_tensor(batch[k]): batch[k] = batch[k].bfloat16()
#             for k in ['points','stack_points','points_xyz','point_features']:
#                 if k in batch and torch.is_tensor(batch[k]): batch[k] = batch[k].float()

#             out = model(**batch)

#             # quick peek
#             if isinstance(out, dict):
#                 if 'pred_poses' in out:
#                     print(f"[{i}] pred_poses:", tuple(out['pred_poses'].shape))
#                 if 'pred_scores' in out:
#                     print(f"[{i}] pred_scores:", tuple(out['pred_scores'].shape))
#                 if 'loss' in out:
#                     try: print(f"[{i}] loss:", float(out['loss']))
#                     except: pass

#                 if args.eval:
#                     # your model returns per-sample predictions compatible with utils_pose
#                     # if not, adapt here to the expected structure
#                     all_preds += [out]

#     if args.eval:
#         metrics = compute_pose_metrics(all_preds, thresholds)
#         print("\n== Pose metrics ==")
#         for k, v in metrics.items():
#             print(f"{k}: {v:.4f}")

# if __name__ == "__main__":
#     main()

# quick_pose_one_scene.py
import argparse, torch, transformers
from functools import partial
from model.reground3d_pose_model import ReGround3DPoseForCausalLM
from utils.visual_grounding_dataset import PoseValDataset
from utils.dataset import collate_fn
from utils.utils import dict_to_cuda
import numpy as np
import math
import open3d as o3d
from scipy.spatial.transform import Rotation as R
def parse():
    p = argparse.ArgumentParser("Quick 6-DoF pose inference (single sample)")
    p.add_argument("--version", required=True, help="HF merged dir, e.g. ./export_pose_step2000")
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--info_file", required=True)
    p.add_argument("--annos_dir", required=True)
    p.add_argument("--vision_tower", default="openai/clip-vit-large-patch14-336")
    p.add_argument("--video_tower", default="SpatialAwareModule")
    p.add_argument("--image_size", type=int, default=336)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--precision", choices=["fp32","bf16"], default="fp32")
    p.add_argument("--idx", type=int, default=2, help="dataset index to run")
    p.add_argument("--query", type=str, default="", help="optional: override text query (e.g., 'what is the pose of the banana')")
    return p.parse_args()

def pose_errors(gt_t, gt_q, pred_t, pred_q):
    gt_t, pred_t = np.array(gt_t), np.array(pred_t)
    gt_q, pred_q = np.array(gt_q), np.array(pred_q)
    gt_q, pred_q = gt_q/np.linalg.norm(gt_q), pred_q/np.linalg.norm(pred_q)
    t_err = float(np.linalg.norm(pred_t - gt_t))
    dot = abs(float(np.dot(gt_q, pred_q)))
    dot = min(1-1e-8, max(1e-8-1, dot))
    r_err = float(2*math.degrees(math.acos(dot)))
    return t_err, r_err
def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    # q is XYZW
    return R.from_quat(q).as_matrix()

def axis_angle_between(pred_xyzw: np.ndarray, gt_xyzw: np.ndarray):
    # normalize
    pred_xyzw = pred_xyzw / (np.linalg.norm(pred_xyzw) + 1e-8)
    gt_xyzw   = gt_xyzw   / (np.linalg.norm(gt_xyzw)   + 1e-8)

    Rp = quat_xyzw_to_matrix(pred_xyzw)
    Rg = quat_xyzw_to_matrix(gt_xyzw)
    Rrel = Rp @ Rg.T
    aa = R.from_matrix(Rrel).as_rotvec()    # axis * angle(rad)
    angle_deg = np.linalg.norm(aa) * 180.0 / math.pi
    axis = aa / (np.linalg.norm(aa) + 1e-12)
    return axis, angle_deg

def quat_geodesic_deg_torch(q_pred_t, q_gt_t):
    # Torch version (sign-invariant)
    q_pred = torch.nn.functional.normalize(q_pred_t, dim=0)
    q_gt   = torch.nn.functional.normalize(q_gt_t,   dim=0)
    dot = torch.clamp(torch.abs(torch.dot(q_pred, q_gt)), max=1-1e-8)
    rad = 2.0 * torch.arccos(dot)
    return float(rad * 180.0 / math.pi)
def cast_for_pose_infer(batch, precision="fp32"):
    # keep integer-typed tensors as integers
    for k in ("input_ids", "labels", "position_ids", "attention_mask", "token_type_ids"):
        if k in batch and torch.is_tensor(batch[k]):
            batch[k] = batch[k].long()   # enforce int64

    # tensors safe to run in bf16/fp16
    bf16_ok = ["images_clip", "pixel_values", "depths", "intrinsics", "poses"]

    # pointnet / custom ops often need fp32
    fp32_only = ["points", "stack_points", "points_xyz", "point_features"]

    if precision == "bf16":
        for k in bf16_ok:
            if k in batch and torch.is_tensor(batch[k]):
                batch[k] = batch[k].bfloat16()
        for k in fp32_only:
            if k in batch and torch.is_tensor(batch[k]):
                batch[k] = batch[k].float()
    else:  # fp32 path
        for k in bf16_ok + fp32_only:
            if k in batch and torch.is_tensor(batch[k]):
                batch[k] = batch[k].float()

    return batch

def main():
    a = parse()

    tok = transformers.AutoTokenizer.from_pretrained(
        a.version, use_fast=False, model_max_length=2048, padding_side="right"
    )
    tok.pad_token = tok.unk_token
    if "[POSE]" not in tok.get_vocab():
        tok.add_tokens("[POSE]")
    pose_token_idx = tok.convert_tokens_to_ids("[POSE]")

    torch_dtype = torch.float32 if a.precision=="fp32" else torch.bfloat16

    model = ReGround3DPoseForCausalLM.from_pretrained(
        a.version,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        # pose-specific args must match training
        train_pose_decoder=True,
        out_dim=256,
        pose_dim=7,
        num_pose_classes=1,
        ce_loss_weight=1.0,
        pose_loss_weight=5.0,
        translation_weight=1.0,
        rotation_weight=10.0,
        num_frames=a.num_frames,
        num_sample_tokens=1152,
        pose_token_idx=pose_token_idx,
        vision_tower=a.vision_tower,
        video_tower=a.video_tower,
        video_info_file=a.info_file,
        use_mm_start_end=False,
        vision_pretrained="/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/checkpoints/scanrefer_det_53.7_new.pth",
    )

    model.eval().cuda()
    core = model.get_model()
    core.initialize_vision_modules(core.config)
    core.get_vision_tower().to(dtype=torch_dtype, device="cuda")
    core.get_video_tower().to(dtype=torch_dtype, device="cuda")

    # Dataset (same settings as training/val)
    val_ds = PoseValDataset(
        data="realsense",
        video_folder=a.dataset_dir,
        video_info_file=a.info_file,
        json_folder=a.annos_dir,
        vision_tower=a.vision_tower,
        tokenizer=tok,
        image_size=a.image_size,
        num_frames=a.num_frames,
    )

    # Build one sample -> batch
    sample = val_ds[a.idx]
    video_path, video_dict, scene_dict, conv, datasample, question, pose_t = sample
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene_dict["points"][:, :3])

    # if you have colors (Nx3, normalized 0–1 range ideally)
    if scene_dict["points"].shape[1] >= 6:
        colors = scene_dict["points"][:, 3:6]
        # Open3D expects float colors in [0,1]
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(f"points_2.ply", pcd)

    # Optional: override the text query for this sample
    if a.query and isinstance(sample, dict):
        # try common fields used by collate_fn
        for key in ["question","text","query","prompt"]:
            if key in sample and isinstance(sample[key], str):
                sample = dict(sample)
                sample[key] = a.query
                break
        # if your dataset keeps conversations, you can adapt here as needed

    batch = collate_fn(
        [sample],
        tokenizer=tok,
        conv_type="llava_v1",
        use_mm_start_end=False,
        local_rank=0,
    )

    device = torch.device("cuda", 0)
    batch = dict_to_cuda(batch, torch.device("cuda", 0))
    batch = cast_for_pose_infer(batch, precision=a.precision)
    

    with torch.no_grad():
        preds = model(**batch)
        # print(f"predicton is:{preds}")
    # preds is a list of length B
    gt_dict, pred_dict = preds[0]

    poses = pred_dict['poses_3d']      # [Q,7]
    scores = pred_dict['scores_3d']    # [Q]
    labels = pred_dict['labels_3d']    # [Q]

    best_idx = scores.argmax()
    best_pose = poses[best_idx]        # [7]
    
    t = best_pose[:3]                  # translation (m)
    q = torch.nn.functional.normalize(best_pose[3:], dim=0)  # quaternion

    print("GT:", gt_dict['gt_poses_3d'])  # if provided
    print("Best translation:", t.tolist())
    print("Best quaternion:", q.tolist())
    print("Best score:", scores[best_idx].item())
    
    # --- Pose error diagnostics (axis/angle + geodesic) ---
    gt_pose = gt_dict['gt_poses_3d']
    if gt_pose.ndim == 2 and gt_pose.size(0) >= 1:
        gt_pose = gt_pose[0]  # first GT if only one target

    gt_t = gt_pose[:3]
    gt_q = gt_pose[3:]   # assumes XYZW

    # translation error
    t_err = float(torch.linalg.norm(t - gt_t).item())

    # rotation error (torch geodesic)
    r_err_deg = quat_geodesic_deg_torch(q, gt_q)

    # SciPy axis-angle diagnostic (convert to numpy)
    pred_q_np = q.detach().cpu().numpy()
    gt_q_np   = gt_q.detach().cpu().numpy()
    axis, angle_deg = axis_angle_between(pred_q_np, gt_q_np)

    print(f"Translation L2 error: {t_err:.4f} m")
    print(f"Rotation geodesic error: {r_err_deg:.2f}°")
    print(f"[axis-angle] angle={angle_deg:.2f}°, axis={axis}")
 

    # quick pass/fail thresholds
    for t_thr, r_thr in [(0.05, 5), (0.10, 10), (0.20, 15)]:
        ok = (t_err <= t_thr) and (r_err_deg <= r_thr)
        print(f"Recall @ {t_thr:.02f}m & {r_thr:02d}°: {ok}")
    # Your model's eval path usually returns a list[dict] of predictions
    def quat_geodesic_deg(q_pred: torch.Tensor, q_gt: torch.Tensor) -> float:
        """
        Geodesic angle between two quaternions in degrees.
        Assumes XYZW ordering for both q_pred and q_gt.
        """
        # to 1D cpu numpy
        qp = torch.nn.functional.normalize(q_pred, dim=0).detach().cpu().numpy()
        qg = torch.nn.functional.normalize(q_gt,   dim=0).detach().cpu().numpy()
        # sign-invariant dot (q == -q)
        dot = abs(float(np.dot(qp, qg)))
        # clamp for numerical safety
        dot = max(min(dot, 1.0 - 1e-8), -1.0 + 1e-8)
        # geodesic angle: 2 * acos(dot)
        rad = 2.0 * math.acos(dot)
        return rad * 180.0 / math.pi

    def trans_l2_m(t_pred: torch.Tensor, t_gt: torch.Tensor) -> float:
        return float(torch.linalg.norm(t_pred - t_gt).detach().cpu().item())

    # ---- after you pick best_idx and print the pose ----
    gt_pose = gt_dict['gt_poses_3d']  # expected shape [1, 7] or [K, 7]
    if gt_pose.ndim == 2 and gt_pose.size(0) >= 1:
        gt_pose = gt_pose[0]  # take the first GT if only one target per sample

    gt_t = gt_pose[:3]
    gt_q = gt_pose[3:]  # XYZW

    t_err_m   = trans_l2_m(t, gt_t)
    r_err_deg = quat_geodesic_deg(q, gt_q)

    print(f"Translation L2 error: {t_err_m:.4f} m")
    print(f"Rotation geodesic error: {r_err_deg:.2f}°")

    # (optional) quick pass/fail at common thresholds
    for t_thr, r_thr in [(0.05, 5), (0.10, 10), (0.20, 15)]:
        ok = (t_err_m <= t_thr) and (r_err_deg <= r_thr)
        print(f"Recall @ {t_thr:.02f}m & {r_thr:02d}°: {ok}")
   

    def quat_geodesic(q1, q2):
        q1 = q1 / (q1.norm() + 1e-8)
        q2 = q2 / (q2.norm() + 1e-8)
        cos = torch.sum(q1 * q2).abs().clamp(max=1-1e-6)
        return float(2 * torch.acos(cos))  # radians

    def best_quat_error(gt_xyzw, pred_xyzw):
        # 1) assume GT is [x,y,z,w] (what you think it is)
        e_xyzw = quat_geodesic(gt_xyzw, pred_xyzw)

        # 2) assume GT was actually [w,x,y,z]
        gt_wxyz = torch.tensor([gt_xyzw[3], gt_xyzw[0], gt_xyzw[1], gt_xyzw[2]],
                            device=gt_xyzw.device, dtype=gt_xyzw.dtype)
        e_wxyz = quat_geodesic(gt_wxyz, pred_xyzw)

        # (optional) try a camera-convention flip (OpenGL vs OpenCV): flip Y,Z
        flip = torch.tensor([1.0, -1.0, -1.0, 1.0], device=gt_xyzw.device, dtype=gt_xyzw.dtype)
        e_flip = quat_geodesic(gt_xyzw * flip, pred_xyzw)

        e_min = min(e_xyzw, e_wxyz, e_flip)
        which = ['xyzw','wxyz','flip'][[e_xyzw,e_wxyz,e_flip].index(e_min)]
        return e_min, which

    # usage
    gt_q = gt_dict['gt_poses_3d'][0,3:].float()
    pred_q = q.float()
    err_rad, picked = best_quat_error(gt_q, pred_q)
    print(f"[diag] best rot err = {math.degrees(err_rad):.2f}°, case={picked}")
    def quat_deg_err(q_pred_xyzw, q_gt_xyzw):
        # sign-invariant geodesic
        q_pred = q_pred_xyzw / (np.linalg.norm(q_pred_xyzw)+1e-8)
        q_gt   = q_gt_xyzw / (np.linalg.norm(q_gt_xyzw)+1e-8)
        dot = abs(float(np.dot(q_pred, q_gt)))
        dot = min(max(dot, -1.0+1e-8), 1.0-1e-8)
        return 2.0*math.degrees(math.acos(dot))

    pred_np = q.detach().cpu().numpy()
    gt_np   = gt_q.detach().cpu().numpy()

    cands = {
        "none": R.from_euler("x",   0, degrees=True),
        "Rx+90": R.from_euler("x",  90, degrees=True),
        "Rx-90": R.from_euler("x", -90, degrees=True),
        "Rx180": R.from_euler("x", 180, degrees=True),
        "Ry180": R.from_euler("y", 180, degrees=True),
        "Rz180": R.from_euler("z", 180, degrees=True),
    }

    best_name, best_err = None, 999.0
    for name, Rc in cands.items():
        gt_adj = (Rc * R.from_quat(gt_np)).as_quat()  # XYZW
        err = quat_deg_err(pred_np, gt_adj)
        print(f"[try {name:>5}] rot err = {err:.2f}°")
        if err < best_err:
            best_err, best_name = err, name

    print(f"[offset probe] best={best_name}, err={best_err:.2f}°")
 


    def qnorm(q): return q / (np.linalg.norm(q) + 1e-8)
    def geodesic_deg(qp_xyzw, qg_xyzw):
        qp = qnorm(qp_xyzw); qg = qnorm(qg_xyzw)
        dot = abs(float(np.dot(qp, qg)))
        dot = min(max(dot, -1.0+1e-8), 1.0-1e-8)
        return 2.0*math.degrees(math.acos(dot))

    pred_xyzw = q.detach().cpu().numpy()
    gt_xyzw   = gt_q.detach().cpu().numpy()

    # candidate base GT interpretations
    bases = {
        "xyzw": gt_xyzw,
        "wxyz": np.array([gt_xyzw[1], gt_xyzw[2], gt_xyzw[3], gt_xyzw[0]]),  # WXYZ -> XYZW
    }

    # optional camera-convention flips (OpenCV/OpenGL: flip Y,Z)
    flips = {
        "none": np.array([ 1,  1,  1, 1.], dtype=np.float32),
        "flipYZ": np.array([ 1, -1, -1, 1.], dtype=np.float32),
    }

    # fixed rotations to try (apply to GT): SciPy expects XYZW
    rots = {
        "I":     R.from_euler("x",   0, degrees=True),
        "Rx+90": R.from_euler("x",  90, degrees=True),
        "Rx-90": R.from_euler("x", -90, degrees=True),
        "Rx180": R.from_euler("x", 180, degrees=True),
        "Ry+90": R.from_euler("y",  90, degrees=True),
        "Ry-90": R.from_euler("y", -90, degrees=True),
        "Ry180": R.from_euler("y", 180, degrees=True),
        "Rz+90": R.from_euler("z",  90, degrees=True),
        "Rz-90": R.from_euler("z", -90, degrees=True),
        "Rz180": R.from_euler("z", 180, degrees=True),
    }

    best = (999., None)
    for bname, bq in bases.items():
        for fname, f in flips.items():
            bqf = bq * f  # elementwise sign flip
            for rname, Rc in rots.items():
                gt_adj = (Rc * R.from_quat(bqf)).as_quat()  # XYZW
                err = geodesic_deg(pred_xyzw, gt_adj)
                tag = f"{bname}+{fname}+{rname}"
                print(f"[try {tag:>18}] rot err = {err:6.2f}°")
                if err < best[0]:
                    best = (err, tag)

    print(f"[BEST] {best[1]}  ->  {best[0]:.2f}°")
    

if __name__ == "__main__":
    main()

