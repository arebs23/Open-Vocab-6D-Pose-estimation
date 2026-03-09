# # # # split_by_scene.py
# # # import json, re, random, argparse, os
# # # from collections import defaultdict

# # # SCENE_RE = re.compile(r'scene[_-]?(\d{1,5})', re.IGNORECASE)

# # # def norm_scene(s: str) -> str | None:
# # #     m = SCENE_RE.search(s)
# # #     return f"scene_{int(m.group(1)):04d}" if m else None

# # # def main():
# # #     ap = argparse.ArgumentParser()
# # #     ap.add_argument("--train_json", required=True, help="annotations list (your train json)")
# # #     ap.add_argument("--info_json",  required=True, help="big info dict (embodiedscan_infos_graspnet_pose.json)")
# # #     ap.add_argument("--out_train",  required=True)
# # #     ap.add_argument("--out_val",    required=True)
# # #     ap.add_argument("--out_info_val", required=True, help="filtered info for val scenes")
# # #     ap.add_argument("--val_ratio", type=float, default=0.1)
# # #     ap.add_argument("--seed", type=int, default=0)
# # #     args = ap.parse_args()

# # #     # --- load ---
# # #     with open(args.train_json, "r") as f:
# # #         annos = json.load(f)
# # #     with open(args.info_json, "r") as f:
# # #         info = json.load(f)  # dict with keys like "graspnet/scene_0000/realsense"

# # #     # --- group entries by scene from the 'video' field ---
# # #     by_scene = defaultdict(list)
# # #     unknown = 0
# # #     for e in annos:
# # #         scene = norm_scene(e.get("video",""))
# # #         if scene is None:
# # #             unknown += 1
# # #             continue
# # #         by_scene[scene].append(e)

# # #     scenes = sorted(by_scene.keys())
# # #     if not scenes:
# # #         raise RuntimeError("No scenes could be parsed from 'video' fields.")

# # #     # --- choose val scenes ---
# # #     random.seed(args.seed)
# # #     random.shuffle(scenes)
# # #     k = max(1, int(round(args.val_ratio * len(scenes))))
# # #     val_scenes = set(scenes[:k])

# # #     # --- split annos ---
# # #     train_split, val_split = [], []
# # #     for s, items in by_scene.items():
# # #         (val_split if s in val_scenes else train_split).extend(items)

# # #     # --- filter info to val scenes ---
# # #     # info keys look like "graspnet/scene_0000/realsense" and nested rgb entries.
# # #     def key_to_scene(k: str) -> str | None:
# # #         return norm_scene(k)  # works for whole path strings too

# # #     info_val = {}
# # #     for k, v in info.items():
# # #         s = key_to_scene(k)
# # #         if s in val_scenes:
# # #             info_val[k] = v

# # #     # --- save ---
# # #     os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
# # #     os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)
# # #     os.makedirs(os.path.dirname(args.out_info_val) or ".", exist_ok=True)

# # #     with open(args.out_train, "w") as f:
# # #         json.dump(train_split, f)
# # #     with open(args.out_val, "w") as f:
# # #         json.dump(val_split, f)
# # #     with open(args.out_info_val, "w") as f:
# # #         json.dump(info_val, f)

# # #     # --- report ---
# # #     print(f"Total annotations: {len(annos)} | scenes parsed: {len(by_scene)} | unknown: {unknown}")
# # #     print(f"Val scenes: {len(val_scenes)} → {sorted(val_scenes)[:10]}{'...' if len(val_scenes)>10 else ''}")
# # #     print(f"Train entries: {len(train_split)} | Val entries: {len(val_split)}")
# # #     print(f"Val info entries: {len(info_val)} (scene-level keys kept)")
# # # if __name__ == "__main__":
# # #     main()
# # # split_by_scene.py
# # import json, re, random, argparse, os
# # from collections import defaultdict

# # SCENE_RE = re.compile(r'scene[_-]?(\d{1,5})', re.IGNORECASE)

# # def norm_scene(s: str) -> str | None:
# #     m = SCENE_RE.search(s)
# #     return f"scene_{int(m.group(1)):04d}" if m else None

# # def main():
# #     ap = argparse.ArgumentParser("Split by scene into (train subset, small val) per recommendation")
# #     ap.add_argument("--train_json", required=True, help="Full training annotations JSON (list of items)")
# #     ap.add_argument("--info_json",  required=True, help="Embodied info dict (embodiedscan_infos_graspnet_pose.json)")
# #     ap.add_argument("--out_train",  required=True, help="Output train subset JSON")
# #     ap.add_argument("--out_val",    required=True, help="Output small val JSON")
# #     ap.add_argument("--out_info_val", required=True, help="Output info filtered to val scenes")
# #     ap.add_argument("--train_scene_count", type=int, default=50, help="How many distinct scenes to keep for TRAIN (0 = all remaining)")
# #     ap.add_argument("--val_scene_count",   type=int, default=3,  help="How many distinct scenes to use for VAL")
# #     ap.add_argument("--filter_substr", type=str, default="realsense",
# #                     help="Keep only items whose 'video' contains this substring ('' = keep all)")
# #     ap.add_argument("--seed", type=int, default=0)
# #     args = ap.parse_args()

# #     # --- load ---
# #     with open(args.train_json, "r") as f:
# #         annos = json.load(f)
# #         if not isinstance(annos, list):
# #             raise ValueError("train_json must decode to a list of annotation dicts.")
# #     with open(args.info_json, "r") as f:
# #         info = json.load(f)
# #         if not isinstance(info, dict):
# #             raise ValueError("info_json must decode to a dict.")

# #     # --- optional filter by substring in 'video' ---
# #     if args.filter_substr:
# #         annos = [a for a in annos if isinstance(a, dict) and args.filter_substr in a.get("video", "")]
# #         if not annos:
# #             raise RuntimeError(f"No annotations left after filtering by '{args.filter_substr}'")

# #     # --- group entries by scene ---
# #     by_scene = defaultdict(list)
# #     unknown = 0
# #     for e in annos:
# #         scene = norm_scene(e.get("video", ""))
# #         if scene is None:
# #             unknown += 1
# #             continue
# #         by_scene[scene].append(e)

# #     all_scenes = sorted(by_scene.keys())
# #     if not all_scenes:
# #         raise RuntimeError("No scenes could be parsed from 'video' fields.")

# #     # --- choose val scenes (small, fixed count) ---
# #     random.seed(args.seed)
# #     random.shuffle(all_scenes)
# #     if args.val_scene_count <= 0:
# #         raise ValueError("--val_scene_count must be >= 1")
# #     if args.val_scene_count > len(all_scenes):
# #         raise ValueError(f"Requested {args.val_scene_count} val scenes but only {len(all_scenes)} available.")

# #     val_scenes = set(all_scenes[:args.val_scene_count])

# #     # --- choose train scenes (fixed count or 'all remaining') ---
# #     remaining = [s for s in all_scenes if s not in val_scenes]
# #     if args.train_scene_count < 0:
# #         raise ValueError("--train_scene_count must be >= 0 (0 means all remaining)")
# #     if args.train_scene_count == 0:
# #         train_scenes = remaining
# #     else:
# #         if args.train_scene_count > len(remaining):
# #             print(f"[warn] Requested {args.train_scene_count} train scenes but only {len(remaining)} available. Using all remaining.")
# #             train_scenes = remaining
# #         else:
# #             train_scenes = remaining[:args.train_scene_count]
# #     train_scenes = set(train_scenes)

# #     # --- build splits ---
# #     train_split, val_split = [], []
# #     for s, items in by_scene.items():
# #         if s in val_scenes:
# #             val_split.extend(items)
# #         elif s in train_scenes:
# #             train_split.extend(items)
# #         # else: drop (not in requested train subset)

# #     # --- filter info to val scenes ---
# #     def key_to_scene(k: str) -> str | None:
# #         return norm_scene(k)

# #     info_val = {k: v for k, v in info.items() if key_to_scene(k) in val_scenes}

# #     # --- save ---
# #     os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
# #     os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)
# #     os.makedirs(os.path.dirname(args.out_info_val) or ".", exist_ok=True)

# #     with open(args.out_train, "w") as f:
# #         json.dump(train_split, f)
# #     with open(args.out_val, "w") as f:
# #         json.dump(val_split, f)
# #     with open(args.out_info_val, "w") as f:
# #         json.dump(info_val, f)

# #     # --- report ---
# #     def count_refs(scene_set):
# #         return sum(len(by_scene[s]) for s in scene_set)

# #     print(f"[FILTER] keep video substring: '{args.filter_substr}'")
# #     print(f"Total annos after filter: {len(annos)} | parsed scenes: {len(all_scenes)} | unknown video fields: {unknown}")
# #     print(f"Chosen VAL scenes: {len(val_scenes)} → {sorted(val_scenes)[:10]}{'...' if len(val_scenes)>10 else ''} "
# #           f"({count_refs(val_scenes)} refs)")
# #     print(f"Chosen TRAIN scenes: {len(train_scenes)} → {sorted(list(train_scenes))[:10]}{'...' if len(train_scenes)>10 else ''} "
# #           f"({count_refs(train_scenes)} refs)")
# #     print(f"Saved: train={len(train_split)} annos | val={len(val_split)} annos | val_info keys={len(info_val)}")

# # if __name__ == "__main__":
# #     main()







# # split_by_scene_refs.py
# import json, re, random, argparse, os
# from collections import defaultdict

# SCENE_RE = re.compile(r'scene[_-]?(\d{1,5})', re.IGNORECASE)

# def norm_scene(s: str) -> str | None:
#     m = SCENE_RE.search(s)
#     return f"scene_{int(m.group(1)):04d}" if m else None

# def main():
#     ap = argparse.ArgumentParser("Build ~N train refs and ~M val refs by picking whole scenes")
#     ap.add_argument("--train_json", required=True, help="Full training annotations (list of dicts)")
#     ap.add_argument("--info_json",  required=True, help="Embodied info dict (embodiedscan_infos_graspnet_pose.json)")
#     ap.add_argument("--out_train",  required=True)
#     ap.add_argument("--out_val",    required=True)
#     ap.add_argument("--out_info_val", required=True)

#     ap.add_argument("--train_target_refs", type=int, default=20000, help="approx train refs")
#     ap.add_argument("--val_target_refs",   type=int, default=1000,  help="approx val refs")

#     ap.add_argument("--filter_substr", type=str, default="realsense",
#                     help="Only keep items whose 'video' contains this substring ('' = keep all)")
#     ap.add_argument("--seed", type=int, default=0)
#     args = ap.parse_args()

#     # --- load ---
#     with open(args.train_json, "r") as f:
#         annos = json.load(f)
#         if not isinstance(annos, list):
#             raise ValueError("train_json must be a list of annotation dicts.")
#     with open(args.info_json, "r") as f:
#         info = json.load(f)
#         if not isinstance(info, dict):
#             raise ValueError("info_json must be a dict.")

#     # --- optional filter by 'video' substring ---
#     if args.filter_substr:
#         annos = [a for a in annos if isinstance(a, dict) and args.filter_substr in a.get("video", "")]
#         if not annos:
#             raise RuntimeError(f"No annotations left after filtering by '{args.filter_substr}'")

#     # --- group entries by scene ---
#     by_scene = defaultdict(list)
#     unknown = 0
#     for e in annos:
#         scene = norm_scene(e.get("video", ""))
#         if scene is None:
#             unknown += 1
#             continue
#         by_scene[scene].append(e)

#     scenes = list(by_scene.keys())
#     if not scenes:
#         raise RuntimeError("No scenes could be parsed from 'video' fields.")

#     # Build a (scene, count) list
#     scene_counts = [(s, len(by_scene[s])) for s in scenes]

#     # --- choose VAL scenes to reach ~val_target_refs ---
#     rng = random.Random(args.seed)
#     rng.shuffle(scene_counts)  # randomize order to avoid bias

#     val_scenes, val_refs = set(), 0
#     for s, c in scene_counts:
#         if val_refs >= args.val_target_refs:
#             break
#         val_scenes.add(s)
#         val_refs += c

#     # --- choose TRAIN scenes (from remaining) to reach ~train_target_refs ---
#     remaining = [(s, c) for s, c in scene_counts if s not in val_scenes]
#     rng.shuffle(remaining)

#     train_scenes, train_refs = set(), 0
#     for s, c in remaining:
#         if train_refs >= args.train_target_refs:
#             break
#         train_scenes.add(s)
#         train_refs += c

#     # --- build splits ---
#     train_split, val_split = [], []
#     for s, items in by_scene.items():
#         if s in val_scenes:
#             val_split.extend(items)
#         elif s in train_scenes:
#             train_split.extend(items)
#         # others are dropped (keeps the sizes close to targets)

#     # --- filter info to val scenes only (faster eval loading) ---
#     def key_to_scene(k: str) -> str | None:
#         return norm_scene(k)

#     info_val = {k: v for k, v in info.items() if key_to_scene(k) in val_scenes}

#     # --- save ---
#     os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
#     os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)
#     os.makedirs(os.path.dirname(args.out_info_val) or ".", exist_ok=True)

#     with open(args.out_train, "w") as f:
#         json.dump(train_split, f)
#     with open(args.out_val, "w") as f:
#         json.dump(val_split, f)
#     with open(args.out_info_val, "w") as f:
#         json.dump(info_val, f)

#     # --- report ---
#     print(f"[FILTER] keep video substring: '{args.filter_substr}'")
#     print(f"Total annos after filter: {len(annos)} | parsed scenes: {len(by_scene)} | unknown video fields: {unknown}")

#     def count_refs(scene_set):
#         return sum(len(by_scene[s]) for s in scene_set)

#     print(f"VAL scenes:   {len(val_scenes)} → ~{args.val_target_refs} target | actual {count_refs(val_scenes)} refs")
#     print(f"TRAIN scenes: {len(train_scenes)} → ~{args.train_target_refs} target | actual {count_refs(train_scenes)} refs")
#     print(f"Saved: train={len(train_split)} annos | val={len(val_split)} annos | val_info keys={len(info_val)}")

# if __name__ == "__main__":
#     main()

# python split_by_scene_refs.py \
#   --train_json /path/llava3d_scannet_pose_train.json \
#   --info_json  /path/embodiedscan_infos_graspnet_pose.json \
#   --out_train  /path/train_pose_20k.json \
#   --out_val    /path/val_pose_1k.json \
#   --out_info_val /path/embodiedscan_infos_val_pose.json \
#   --train_target_refs 20000 \
#   --val_target_refs 1000 \
#   --filter_substr realsense \
#   --seed 0

# # split_by_scene_refs_3to5val.py
# import json, re, random, argparse, os
# from collections import defaultdict

# SCENE_RE = re.compile(r'scene[_-]?(\d{1,5})', re.IGNORECASE)

# def norm_scene(s: str) -> str | None:
#     m = SCENE_RE.search(s)
#     return f"scene_{int(m.group(1)):04d}" if m else None

# def subsample_list(lst, k, rng):
#     if k >= len(lst): 
#         return lst
#     # stable random sample
#     idx = list(range(len(lst)))
#     rng.shuffle(idx)
#     idx = idx[:k]
#     idx.sort()
#     return [lst[i] for i in idx]

# def main():
#     ap = argparse.ArgumentParser("Build ~N train refs and ~M val refs with 3–5 val scenes")
#     ap.add_argument("--train_json", required=True, help="Full training annotations (list of dicts)")
#     ap.add_argument("--info_json",  required=True, help="Embodied info dict (embodiedscan_infos_graspnet_pose.json)")
#     ap.add_argument("--out_train",  required=True)
#     ap.add_argument("--out_val",    required=True)
#     ap.add_argument("--out_info_val", required=True)

#     ap.add_argument("--train_target_refs", type=int, default=20000, help="approx train refs")
#     ap.add_argument("--val_target_refs",   type=int, default=1000,  help="approx val refs")
#     ap.add_argument("--val_min_scenes",    type=int, default=3,     help="min # val scenes")
#     ap.add_argument("--val_max_scenes",    type=int, default=5,     help="max # val scenes")

#     ap.add_argument("--filter_substr", type=str, default="realsense",
#                     help="Only keep items whose 'video' contains this substring ('' = keep all)")
#     ap.add_argument("--seed", type=int, default=0)
#     args = ap.parse_args()

#     # --- load ---
#     with open(args.train_json, "r") as f:
#         annos = json.load(f)
#         if not isinstance(annos, list):
#             raise ValueError("train_json must be a list of annotation dicts.")
#     with open(args.info_json, "r") as f:
#         info = json.load(f)
#         if not isinstance(info, dict):
#             raise ValueError("info_json must be a dict.")

#     # --- optional filter by 'video' substring ---
#     if args.filter_substr:
#         annos = [a for a in annos if isinstance(a, dict) and args.filter_substr in a.get("video", "")]
#         if not annos:
#             raise RuntimeError(f"No annotations left after filtering by '{args.filter_substr}'")

#     # --- group entries by scene ---
#     by_scene = defaultdict(list)
#     unknown = 0
#     for e in annos:
#         scene = norm_scene(e.get("video", ""))
#         if scene is None:
#             unknown += 1
#             continue
#         by_scene[scene].append(e)

#     scenes = list(by_scene.keys())
#     if not scenes:
#         raise RuntimeError("No scenes could be parsed from 'video' fields.")

#     # scene counts (scene_id, count)
#     scene_counts = [(s, len(by_scene[s])) for s in scenes]

#     rng = random.Random(args.seed)

#     # --------- PICK VALIDATION SCENES (3–5 scenes) ----------
#     # Greedy by larger scenes so we hit the target with fewer scenes.
#     scene_counts_sorted = sorted(scene_counts, key=lambda x: x[1], reverse=True)

#     val_scenes = []
#     total_refs = 0
#     for s, c in scene_counts_sorted:
#         if len(val_scenes) >= args.val_max_scenes:
#             break
#         val_scenes.append(s)
#         total_refs += c
#         # stop if we have enough refs and min_scenes satisfied
#         if total_refs >= args.val_target_refs and len(val_scenes) >= args.val_min_scenes:
#             break

#     # If still below min scenes, pad with next smallest scenes not chosen yet
#     if len(val_scenes) < args.val_min_scenes:
#         remaining = [s for s, _ in scene_counts_sorted if s not in val_scenes]
#         for s in remaining:
#             if len(val_scenes) >= args.val_min_scenes:
#                 break
#             val_scenes.append(s)

#     # If we somehow exceeded max scenes (shouldn't with loop guard), trim
#     val_scenes = val_scenes[:args.val_max_scenes]
#     val_scenes_set = set(val_scenes)

#     # --------- BUILD VAL SPLIT (and subsample to ~val_target_refs if needed) ----------
#     val_split_full = []
#     for s in val_scenes:
#         val_split_full.extend(by_scene[s])

#     # subsample to target if too many
#     if len(val_split_full) > args.val_target_refs:
#         val_split = subsample_list(val_split_full, args.val_target_refs, rng)
#     else:
#         val_split = val_split_full

#     # --------- PICK TRAIN SCENES & BUILD TRAIN (subsample to target if needed) ----------
#     train_scenes = [s for s in scenes if s not in val_scenes_set]
#     train_split_full = []
#     for s in train_scenes:
#         train_split_full.extend(by_scene[s])

#     if len(train_split_full) > args.train_target_refs > 0:
#         train_split = subsample_list(train_split_full, args.train_target_refs, rng)
#     else:
#         train_split = train_split_full

#     # --------- filter info to val scenes only ----------
#     def key_to_scene(k: str) -> str | None:
#         return norm_scene(k)

#     info_val = {k: v for k, v in info.items() if key_to_scene(k) in val_scenes_set}

#     # --- save ---
#     os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
#     os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)
#     os.makedirs(os.path.dirname(args.out_info_val) or ".", exist_ok=True)

#     with open(args.out_train, "w") as f:
#         json.dump(train_split, f)
#     with open(args.out_val, "w") as f:
#         json.dump(val_split, f)
#     with open(args.out_info_val, "w") as f:
#         json.dump(info_val, f)

#     # --- report ---
#     print(f"[FILTER] keep video substring: '{args.filter_substr}'")
#     print(f"Total annos after filter: {len(annos)} | parsed scenes: {len(by_scene)} | unknown video fields: {unknown}")

#     def count_refs(scene_list):
#         return sum(len(by_scene[s]) for s in scene_list)

#     print(f"VAL scenes picked: {len(val_scenes)} (min={args.val_min_scenes}, max={args.val_max_scenes})")
#     print(f"  Scenes: {sorted(val_scenes)}")
#     print(f"  Refs before subsample: {count_refs(val_scenes)} | after: {len(val_split)} (target ~{args.val_target_refs})")
#     print(f"TRAIN scenes: {len(train_scenes)}")
#     print(f"  Refs before subsample: {len(train_split_full)} | after: {len(train_split)} (target ~{args.train_target_refs})")
#     print(f"Saved: train={len(train_split)} | val={len(val_split)} | val_info keys={len(info_val)}")

# if __name__ == "__main__":
#     main()



# split_by_scene_refs_balanced.py
import json, re, random, argparse, os
from collections import defaultdict

SCENE_RE = re.compile(r'scene[_-]?(\d{1,5})', re.IGNORECASE)

def norm_scene(s: str) -> str | None:
    m = SCENE_RE.search(s)
    return f"scene_{int(m.group(1)):04d}" if m else None

def subsample_k(lst, k, rng):
    if k >= len(lst): return lst
    idx = list(range(len(lst)))
    rng.shuffle(idx)
    idx = idx[:k]
    idx.sort()
    return [lst[i] for i in idx]

def balanced_sample_across_scenes(scene2items, scenes, target_refs, rng):
    """Evenly sample across `scenes` up to ~target_refs, round-robin with a per-scene cap."""
    if not scenes or target_refs <= 0:
        return []

    # First pass: per-scene cap ~ target / #scenes
    cap = max(1, (target_refs + len(scenes) - 1) // len(scenes))  # ceil
    picks = []
    leftovers = []

    for s in scenes:
        items = scene2items[s]
        if len(items) <= cap:
            picks.extend(items)
        else:
            picks.extend(subsample_k(items, cap, rng))
            leftovers.extend([x for x in items if x not in picks[-cap:]])  # rough leftover pool

    # If we still need more (some scenes had < cap), fill from leftovers (random)
    if len(picks) < target_refs:
        need = target_refs - len(picks)
        rng.shuffle(leftovers)
        picks.extend(leftovers[:need])

    # If we overshot (rare), trim deterministically
    if len(picks) > target_refs:
        picks = subsample_k(picks, target_refs, rng)

    return picks

def main():
    ap = argparse.ArgumentParser("40-scene ~50k train, 3–5-scene ~1–2k val (balanced)")
    ap.add_argument("--train_json", required=True)
    ap.add_argument("--info_json",  required=True)
    ap.add_argument("--out_train",  required=True)
    ap.add_argument("--out_val",    required=True)
    ap.add_argument("--out_info_val", required=True)

    # Targets & counts (defaults match your goal)
    ap.add_argument("--train_scene_count", type=int, default=40)
    ap.add_argument("--train_target_refs", type=int, default=50000)
    ap.add_argument("--val_min_scenes",    type=int, default=3)
    ap.add_argument("--val_max_scenes",    type=int, default=5)
    ap.add_argument("--val_target_refs",   type=int, default=1500)  # 1–2k → pick the middle

    ap.add_argument("--filter_substr", type=str, default="realsense")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # --- load ---
    with open(args.train_json, "r") as f:
        annos = json.load(f)
        if not isinstance(annos, list):
            raise ValueError("train_json must be a list of annotation dicts.")
    with open(args.info_json, "r") as f:
        info = json.load(f)
        if not isinstance(info, dict):
            raise ValueError("info_json must be a dict.")

    # --- filter by sensor string if requested ---
    if args.filter_substr:
        annos = [a for a in annos if isinstance(a, dict) and args.filter_substr in a.get("video", "")]
        if not annos:
            raise RuntimeError(f"No annotations remain after filtering by '{args.filter_substr}'.")

    # --- group by scene ---
    by_scene = defaultdict(list)
    unknown = 0
    for e in annos:
        s = norm_scene(e.get("video", ""))
        if s is None:
            unknown += 1
            continue
        by_scene[s].append(e)

    all_scenes = list(by_scene.keys())
    if not all_scenes:
        raise RuntimeError("No scenes could be parsed from 'video' fields.")

    # Shuffle scenes for randomness
    rng.shuffle(all_scenes)

    # --------- pick VAL scenes (3–5 scenes) ----------
    # Start with randomly chosen val_min_scenes; if refs < target and we have room up to val_max, add more.
    val_scenes = []
    val_refs = 0
    for s in all_scenes:
        if len(val_scenes) >= args.val_max_scenes:
            break
        val_scenes.append(s)
        val_refs += len(by_scene[s])
        if len(val_scenes) >= args.val_min_scenes and val_refs >= args.val_target_refs:
            break

    # Ensure min constraints are met
    if len(val_scenes) < args.val_min_scenes:
        extra_needed = args.val_min_scenes - len(val_scenes)
        remaining = [s for s in all_scenes if s not in val_scenes]
        val_scenes.extend(remaining[:extra_needed])
    val_scenes = val_scenes[:args.val_max_scenes]
    val_set = set(val_scenes)

    # --------- pick TRAIN scenes (exactly N, disjoint from val) ----------
    remaining = [s for s in all_scenes if s not in val_set]
    if not remaining:
        raise RuntimeError("No remaining scenes after choosing validation scenes.")

    if len(remaining) < args.train_scene_count:
        print(f"[warn] Requested {args.train_scene_count} train scenes but only {len(remaining)} remain. Using all remaining.")
        train_scenes = remaining
    else:
        train_scenes = remaining[:args.train_scene_count]
    train_set = set(train_scenes)

    # --------- build VAL (balanced to target) ----------
    val_split = balanced_sample_across_scenes(by_scene, val_scenes, args.val_target_refs, rng)

    # --------- build TRAIN (balanced to target) ----------
    train_split = balanced_sample_across_scenes(by_scene, train_scenes, args.train_target_refs, rng)

    # --------- filter info to val scenes ----------
    def key_to_scene(k: str) -> str | None:
        return norm_scene(k)
    info_val = {k: v for k, v in info.items() if key_to_scene(k) in val_set}

    # --- save ---
    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_val) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_info_val) or ".", exist_ok=True)
    with open(args.out_train, "w") as f: json.dump(train_split, f, indent=2)
    with open(args.out_val, "w") as f:   json.dump(val_split, f, indent=2)
    with open(args.out_info_val, "w") as f: json.dump(info_val, f, indent=2)

    # --- report ---
    def refs(sc): return sum(len(by_scene[s]) for s in sc)
    print(f"[FILTER] keep video substring: '{args.filter_substr}'")
    print(f"Total annos after filter: {len(annos)} | parsed scenes: {len(all_scenes)} | unknown video fields: {unknown}")
    print(f"VAL scenes: {len(val_scenes)} (min={args.val_min_scenes}, max={args.val_max_scenes})")
    print(f"  scenes = {sorted(val_scenes)}")
    print(f"  refs before balancing: {refs(val_scenes)} | after: {len(val_split)} (target ~{args.val_target_refs})")
    print(f"TRAIN scenes: {len(train_scenes)} (requested {args.train_scene_count})")
    print(f"  refs before balancing: {refs(train_scenes)} | after: {len(train_split)} (target ~{args.train_target_refs})")
    print(f"Saved: train={len(train_split)} | val={len(val_split)} | val_info keys={len(info_val)}")

if __name__ == "__main__":
    main()




# python train_val_split.py \
#   --train_json /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/llava3d_scannet_pose_train.json \
#   --info_json  /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json \
#   --out_train  /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/train_40scenes_50k.json \
#   --out_val    /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/val_3to5scenes_1p5k.json \
#   --out_info_val /mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/val_info_3to5scenes.json \
#   --train_scene_count 40 \
#   --train_target_refs 50000 \
#   --val_min_scenes 3 \
#   --val_max_scenes 5 \
#   --val_target_refs 1500 \
#   --filter_substr realsense \
#   --seed 0

