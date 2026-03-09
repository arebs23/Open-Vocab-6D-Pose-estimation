#!/usr/bin/env python3
"""
graspnet2_scanreason_json.py  (robust version)

Usage:
  python graspnet2_scanreason_json.py /path/to/train_4 \
      --sensor realsense -o graspnet_infos.json \
      --outer-key-with-sensor   # optional flag
"""

import os, json, glob, argparse, numpy as np
from tqdm import tqdm


def pad_to_4x4(K):
    if K.shape == (4, 4):
        return K.astype(np.float32)
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = K
    return out


def build_scene_dict(scene_root, sensor="realsense",
                     outer_key_with_sensor=True,
                     rgb_exts=(".jpg", ".png")):
    """Return (scene_key:str, scene_dict:dict)."""

    # ---------- mandatory files ----------
    K_path     = os.path.join(scene_root, "camK.npy")
    poses_path = os.path.join(scene_root, "camera_poses.npy")
    if not (os.path.exists(K_path) and os.path.exists(poses_path)):
        raise FileNotFoundError(f"missing camK.npy or camera_poses.npy in {scene_root}")

    K     = pad_to_4x4(np.load(K_path))
    poses = np.load(poses_path).astype(np.float32)        # (F,4,4)
    AAM   = np.eye(4, dtype=np.float32)                   # default
    aam_path = os.path.join(scene_root, "cam0_wrt_table.npy")
    if os.path.exists(aam_path):
        AAM = np.load(aam_path).astype(np.float32)

    # ---------- rgb / depth file lists ----------
    rgb_dir, depth_dir = os.path.join(scene_root, "rgb"), os.path.join(scene_root, "depth")
    rgb_files = []
    for ext in rgb_exts:
        rgb_files.extend(glob.glob(os.path.join(rgb_dir, f"*{ext}")))
    rgb_files = sorted(rgb_files)
    if not rgb_files:
        raise FileNotFoundError("No RGB files found in " + rgb_dir)

    # ---------- outer key ----------
    rel_scene = os.path.relpath(scene_root).replace("\\", "/")
    scene_key = rel_scene if outer_key_with_sensor else "/".join(rel_scene.split("/")[:-1])

    scene_dict = {
        "axis_align_matrix": AAM.tolist(),
        "intrinsic":         K.tolist(),
        "depth_intrinsic":   K.tolist()
    }

    # ---------- per-frame entries ----------
    for i, rgb_abs in enumerate(rgb_files):
        fid      = os.path.splitext(os.path.basename(rgb_abs))[0]        # e.g. "0000"
        rgb_rel  = f"{rel_scene}/rgb/{fid}{os.path.splitext(rgb_abs)[1]}"
        depth_rel= f"{rel_scene}/depth/{fid}.png"

        if not os.path.exists(os.path.join(scene_root, "depth", f"{fid}.png")):
            # skip frames without matching depth
            continue
        if i >= len(poses):
            print(f"[warn] more RGB frames than poses in {scene_root}")
            break

        scene_dict[rgb_rel] = {
            "pose":  poses[i].tolist(),
            "depth": depth_rel
        }

    return scene_key.replace("\\", "/"), scene_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graspnet_root", help="directory that contains scene_XXXX folders")
    parser.add_argument("-o", "--out", default="graspnet_infos.json")
    parser.add_argument("--sensor", default="realsense", choices=["realsense", "kinect"])
    parser.add_argument("--outer-key-with-sensor", action="store_true",
                        help="include '/realsense' in the outer key (default: False)")
    args = parser.parse_args()

    scene_roots = sorted(glob.glob(os.path.join(args.graspnet_root, "scene_*", args.sensor)))
    out_dict = {}
    for sroot in tqdm(scene_roots, desc="building"):
        try:
            skey, sdict = build_scene_dict(
                sroot,
                sensor=args.sensor,
                outer_key_with_sensor=args.outer_key_with_sensor
            )
            out_dict[skey] = sdict
        except FileNotFoundError as e:
            print(e)

    with open(args.out, "w") as f:
        json.dump(out_dict, f, indent=2)
    print(f"Saved {args.out} ({len(out_dict)} scenes).")

    # head check – print first three keys
    if out_dict:
        first_scene = next(iter(out_dict))
        print("Outer key example:", first_scene)
        print("First 3 frame keys:",
              [k for k in out_dict[first_scene].keys()
               if k.endswith(".jpg") or k.endswith(".png")][:3])


if __name__ == "__main__":
    main()

