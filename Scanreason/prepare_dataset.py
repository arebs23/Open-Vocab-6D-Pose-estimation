#!/usr/bin/env python3
# ----------------------------------------------
#  build_graspnet_pose_annotations.py
# ----------------------------------------------
import os, json, xml.etree.ElementTree as ET
from tqdm import tqdm

GRASPNET_ROOT = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet"          # <-- adjust
OUTPUT_FILE   = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/llava3d_scannet_pose_train.json"  # or .jsonl
OUTPUT_FMT    = "json"     #  "json"  → array   |   "jsonl" → line-delimited
# # ----------------------------------------------------------------------

# def load_objects_from_xml(xml_path):
#     """
#     Returns a list of dicts:
#         { obj_name, position:[x,y,z], orientation:[qx,qy,qz,qw] }
#     """
#     root = ET.parse(xml_path).getroot()
#     out  = []
#     for node in root.findall('obj'):
#         name = node.findtext('obj_name').split('.')[0]
#         pos  = list(map(float, node.findtext('pos_in_world').split()))
#         quat = list(map(float, node.findtext('ori_in_world').split()))
#         out.append({"obj_name": name, "position": pos, "orientation": quat})
#     return out


# entries, uid = [], 0
# scene_ids = sorted(d for d in os.listdir(GRASPNET_ROOT) if d.startswith("scene_"))

# for scene_id in tqdm(scene_ids, desc="Scenes"):
#     ann_dir = os.path.join(GRASPNET_ROOT, scene_id, "realsense", "annotations")
#     if not os.path.isdir(ann_dir):
#         continue

#     for xml_file in sorted(f for f in os.listdir(ann_dir) if f.endswith(".xml")):
#         frame_id  = os.path.splitext(xml_file)[0]               # '0000', …
#         xml_path  = os.path.join(ann_dir, xml_file)
#         full_vid = f"{scene_id}/realsense"

#         for obj in load_objects_from_xml(xml_path):
#             clean_name = obj["obj_name"].replace("_", " ").replace("-", " ")
#             prompt     = f"<video>\nWhat is the pose of the { }?"
           
#             entries.append({
#                 "id": uid,
#                 "video": full_vid,
               
#                 "target": {
#                     "position":    obj["position"],
#                     "orientation": obj["orientation"],
#                     "poses": [obj["position"] + obj["orientation"]]    # list of poses, each pose is a list of 7 floats
#                 },
#                 "conversations": [
#                     {"from": "human", "value": prompt},
#                     {"from": "gpt",   "value": "Answer: <poses>.", "poses_seq": [[0]]}
#                 ]
#             })
#             uid += 1

# # ----------------------------------------------------------------------
# # write to disk
# # ----------------------------------------------------------------------
# os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# with open(OUTPUT_FILE, "w") as f:
#     if OUTPUT_FMT == "jsonl":
#         for item in entries:
#             f.write(json.dumps(item) + "\n")
#     else:                          # proper JSON array
#         json.dump(entries, f, indent=2)

# print(f"Saved {len(entries):,} annotations → {OUTPUT_FILE}  ({OUTPUT_FMT})")

   

# import json, re

# with open(OUTPUT_FILE) as f:
#     data = json.load(f)

# for item in data:
#     for msg in item.get("conversations", []):
#         if msg.get("from") == "human":
#             msg["value"] = re.sub(r'\s+', ' ', re.sub(r'\d+', '', msg["value"])).strip()

# with open(OUTPUT_FILE, "w") as f:
#     json.dump(data, f, indent=2)
import os, json, xml.etree.ElementTree as ET
from tqdm import tqdm


def load_objects_from_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    out = []
    for node in root.findall('obj'):
        name = node.findtext('obj_name').split('.')[0]
        pos  = list(map(float, node.findtext('pos_in_world').split()))
        quat = list(map(float, node.findtext('ori_in_world').split()))  # assumed [x,y,z,w]
        out.append({"obj_name": name, "position": pos, "orientation": quat})
    return out

entries, uid = [], 0
scene_ids = sorted(d for d in os.listdir(GRASPNET_ROOT) if d.startswith("scene_"))

for scene_id in tqdm(scene_ids, desc="Scenes"):
    ann_dir = os.path.join(GRASPNET_ROOT, scene_id, "realsense", "annotations")
    cam0_xml = os.path.join(ann_dir, "0000.xml")
    if not os.path.isfile(cam0_xml):
        continue

    for obj in load_objects_from_xml(cam0_xml):
        clean = obj["obj_name"].replace("_"," ").replace("-"," ")
        entries.append({
            "id": uid,
            "video": f"{scene_id}/realsense",
            "target": {
                "position":    obj["position"],      # cam-0 frame (because frame 0000)
                "orientation": obj["orientation"],   # cam-0 frame
                "poses": [obj["position"] + obj["orientation"]],
            },
            "conversations": [
                {"from": "human", "value": f"<video>\nWhat is the pose of the {clean}?"},
                {"from": "gpt",   "value": "Answer: <poses>.", "poses_seq": [[0]]}
            ]
        })
        uid += 1

with open(OUTPUT_FILE, "w") as f:
    json.dump(entries, f, indent=2)
print(f"Saved {len(entries)} → {OUTPUT_FILE}")
