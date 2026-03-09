from utils.visual_grounding_dataset import PoseDataset, PoseValDataset
from model.llava.model.multimodal_encoder.video_processor import RGBDVideoProcessor
from mmcv.transforms import Resize
import textwrap, torch
import mmengine, json
info = mmengine.load("/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json")
print(type(info), len(info))         # should say  <class 'dict'>, <num_scenes>
print(next(iter(info)))              # should print 'scene_0090/realsense'

video_root   = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/graspnet"                      # scenes*
json_root    = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations"
# pose_json    = f"{json_root}/llava3d_scannet_graspnet_train_pose.json"   # ← option A name
vision_tower = "openai/clip-vit-large-patch14-336"
scene_info = "/mimer/NOBACKUP/groups/naiss2025-22-889/aregbede/ScanReason/annotations/embodiedscan_infos_graspnet_pose.json"


vp   = RGBDVideoProcessor(vision_tower, scene_info, num_frames=16)
print(vp)
# ds   = PoseValDataset(
#         data="realsense",                # ← same token you used for the file name
#         video_folder=video_root,
#         video_info_file=scene_info,
#         json_folder=json_root,
#         vision_tower=vision_tower,
#         num_frames=8,
    
# )
ds   = PoseDataset(
            data="realsense",                # ← same token you used for the file name
            video_folder=video_root,
            json_folder=json_root,
            video_processor=vp,
            resize=Resize(scale=(480,480), keep_ratio=False),
            num_frames=16,
            num_classes_per_sample=1,
    )


print("Dataset length:", len(ds))
sample = ds[10]

video_path, video_dict, scene_dict, conv, datasample, question, pose_t = sample

print(textwrap.shorten(conv, width=200, placeholder=" …"))
# print("pose tensor :", pose_t, pose_t.shape)
print("video path :", video_path)
print(question)
print("scene_dict:shape", scene_dict)
print("video_dict:shape", video_dict)
print("conversation:", conv)
print("datasample:", datasample)
print("scene_dict keys:", scene_dict.keys())
print("video_dict keys:", video_dict.keys())
for k,v in video_dict.items():
    if torch.is_tensor(v):
        print(" ", k, v.shape)
print('scene_dict:', scene_dict["points"].shape)
import open3d as o3d

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(scene_dict["points"][:, :3])

# if you have colors (Nx3, normalized 0–1 range ideally)
if scene_dict["points"].shape[1] >= 6:
    colors = scene_dict["points"][:, 3:6]
    # Open3D expects float colors in [0,1]
    if colors.max() > 1.0:
        colors = colors / 255.0
    pcd.colors = o3d.utility.Vector3dVector(colors)

o3d.io.write_point_cloud("points_2.ply", pcd)