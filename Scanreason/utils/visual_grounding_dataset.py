import os
import random

import numpy as np
import torch

from model.llava import conversation as conversation_lib
from scipy.spatial.transform import Rotation as R

from .utils import ANSWER_LIST, VG_QUESTION_LIST, DEFAULT_IMAGE_TOKEN, DEFAULT_VIDEO_TOKEN, POSE_ANSWER_LIST
import mmengine
from .base_3d_dataset import Base3DDataset
from .base_3d_val_dataset import Base3DValDataset
import json
from scipy.spatial.transform import Rotation as R
from mmengine.structures import InstanceData
from embodiedscan.utils.typing_config import Det3DDataElement
from embodiedscan.structures import get_box_type

class VGDataset(Base3DDataset):

    def __init__(self, 
                 data = "scanrefer||sr3d||nr3d",
                 box_type_3d = 'Euler-Depth',
                 **kwargs):
        super().__init__(data=data, **kwargs)
        self.vg_question_list = VG_QUESTION_LIST
        self.answer_list = ANSWER_LIST
        self.pose_answer_list = POSE_ANSWER_LIST
        self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)

    def process_data(self):
        self.vg_ds_list = self.data.split("||")  # ['scanreason', 'sr3d', 'nr3d']
        self.vg_data = {}
        for ds in self.vg_ds_list:
            annos = mmengine.load(os.path.join(self.json_folder, 'llava3d_scannet_' + ds + '_train.json'))
            train_scenes = []
            vg_ds = {}

            scene2refs = {}  # ref 里需要包含 box 和 question
            for anno in annos:
                scene_id =  anno['video']  # scannet/scene0000_00
                if scene_id not in train_scenes:
                    train_scenes.append(scene_id)
                scene2refs[scene_id] = scene2refs.get(scene_id, []) + [
                        anno,]

            print(
                "dataset {} (train split) has {} scenes and {} annotations.".format(
                    ds,
                    len(train_scenes),
                    len(annos),
                )
            )
                        
            vg_ds["scenes"] = train_scenes
            vg_ds["scene2refs"] = scene2refs
            self.vg_data[ds] = vg_ds

    def __getitem__(self, idx):
        ds = random.randint(0, len(self.vg_ds_list) - 1)
        ds = self.vg_ds_list[ds]
        vg_ds = self.vg_data[ds]
        scenes = vg_ds["scenes"]
        # annotations = vg_ds["annotations"]
        scene2refs = vg_ds["scene2refs"]
        idx = random.randint(0, len(scenes) - 1)
        scene_id = scenes[idx]
        # scene_id = 'scannet/scene0000_00'
        # image_path = image_info["file_name"]
        # image_id = image_info["id"]
        refs = scene2refs[scene_id]
        if len(refs) == 0:
            return self.__getitem__(0)

        questions = []
        bboxes = []
        for ref in refs:
            questions.append(ref["conversations"][0]["value"])
            bboxes.append(np.array(ref["target"]["boxes"]))  # (num_boxes, 7)
        if len(questions) >= self.num_classes_per_sample:
            sampled_inds = np.random.choice(
                list(range(len(questions))), size=self.num_classes_per_sample, replace=False
            )
        else:
            sampled_inds = list(range(len(questions)))
        # sampled_sents = np.vectorize(sents.__getitem__)(sampled_inds).tolist()
        sampled_questions = [questions[ind] for ind in sampled_inds]
        # sampled_ann_ids = np.vectorize(ann_ids.__getitem__)(sampled_inds).tolist()
        sampled_bboxes = [bboxes[ind] for ind in sampled_inds][0]

        # preprocess video for video encoder
        video_path = os.path.join(self.video_folder, scene_id)
        video_dict = self.video_processor.preprocess(video_path, return_tensors="pt")
        # image = self.transform.apply_image(image)  # preprocess image for sam
        scene_dict = self.preprocess_embodiedscan(scene_id)   # preprocess points and images for embodiedscan

        refined_questions = []  # a scene could have multiple questions
        answers = []
        for question in sampled_questions:
            refined_question = question.replace('Please provide its coordinates.', 'Please respond with the 3D box.')
            refined_question = refined_question.replace(DEFAULT_VIDEO_TOKEN, DEFAULT_IMAGE_TOKEN)
            refined_questions.append(refined_question)
            answers.append(random.choice(self.answer_list))

        conversations = []
        conv = conversation_lib.default_conversation.copy()

        i = 0
        while i < len(refined_questions):
            conv.messages = []
            conv.append_message(conv.roles[0], refined_questions[i])
            conv.append_message(conv.roles[1], answers[i])
            conversations.append(conv.get_prompt())
            i += 1

        # 这是 numpy 转 tensor 再进行 normalize 以及 padding square 操作，
        # 前者对应 Pack3DInputs ，后者是 data_preprocesor
            
        # bboxes = np.concatenate(sampled_bboxes, axis=0)  # (num_bboxes, 7)
        # bboxes = torch.from_numpy(bboxes)

        data_sample = Det3DDataElement()
        gt_instances_3d = InstanceData()
                
        data_metas = {}
        for key, value in scene_dict.items():
            if key not in ['imgs', 'points']:
                data_metas[key] = value
    
        data_sample.set_metainfo(data_metas)
        # hack for 7dof to 9dof
        sampled_bboxes = np.concatenate([sampled_bboxes, np.zeros((sampled_bboxes.shape[0], 2))], axis=-1)
        gt_instances_3d['bboxes_3d'] = self.box_type_3d(
            sampled_bboxes,
            box_dim=9,
            with_yaw=True,
            origin=(0.5, 0.5, 0.5))
        gt_instances_3d['labels_3d'] = torch.ones((len(sampled_bboxes),), dtype=torch.int64)
        data_sample.gt_instances_3d = gt_instances_3d

        return (
            video_path,
            video_dict,  # for MLLM
            scene_dict,  # for embodiedscan
            conversations[0],  # list of str, 1<=len<=3
            data_sample,
            refined_questions[0]
        )


class VGValDataset(Base3DValDataset):

    def __init__(self, 
                 data = "scanrefer",
                 box_type_3d = 'Euler-Depth',
                 **kwargs):
        super().__init__(data=data, **kwargs)
        self.vg_question_list = VG_QUESTION_LIST
        self.answer_list = ANSWER_LIST
        self.pose_answer_list = POSE_ANSWER_LIST
        self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)

    def __len__(self):
        return len(self.val_refs)
        
    def process_data(self):
        self.vg_ds_list = self.data.split("||")  # ['scanreason', 'sr3d', 'nr3d']
        for ds in self.vg_ds_list:
            annos = mmengine.load(os.path.join(self.json_folder, 'llava3d_scannet_' + ds + '_val.json'))
            val_refs = []
            val_refs += annos
        self.val_refs = val_refs

    def __getitem__(self, idx):
        ref = self.val_refs[idx]
        scene_id = ref['video']
        question = ref["conversations"][0]["value"]
        bboxes = np.array(ref["target"]["boxes"])

        # preprocess video for video encoder
        video_path = os.path.join(self.video_folder, scene_id)
        video_dict = self.video_processor.preprocess(video_path, return_tensors="pt")
        scene_dict = self.preprocess_embodiedscan(scene_id)   # preprocess points and images for embodiedscan

        refined_question = question.replace('Please provide its coordinates.', 'Please respond with the 3D box.')
        refined_question = refined_question.replace(DEFAULT_VIDEO_TOKEN, DEFAULT_IMAGE_TOKEN)
        answer = random.choice(self.answer_list)

        conversations = []
        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], refined_question)
        conv.append_message(conv.roles[1], answer)
        conversations.append(conv.get_prompt())

        data_sample = Det3DDataElement()
        gt_instances_3d = InstanceData()
                
        data_metas = {}
        for key, value in scene_dict.items():
            if key not in ['imgs', 'points']:
                data_metas[key] = value
    
        data_sample.set_metainfo(data_metas)
        # hack for 7dof to 9dof
        bboxes = np.concatenate([bboxes, np.zeros((bboxes.shape[0], 2))], axis=-1)
        gt_instances_3d['bboxes_3d'] = self.box_type_3d(
            bboxes,
            box_dim=9,
            with_yaw=True,
            origin=(0.5, 0.5, 0.5))
        gt_instances_3d['labels_3d'] = torch.ones((len(bboxes),), dtype=torch.int64)
        data_sample.gt_instances_3d = gt_instances_3d
        inference = True

        return (
            video_path,
            video_dict,  # for MLLM
            scene_dict,  # for embodiedscan
            conversations[0],  # list of str, 1<=len<=3
            data_sample,
            refined_question,
            inference
        )
        




# class PoseDataset(Base3DDataset):
#     """
#     Pose-only version of ScanReason’s VGDataset.
#     Each sample returns:
#         • video_path (str)
#         • video_dict   – dict of RGB/D tensors for the video encoder
#         • scene_dict   – dict with point-cloud etc. for EmbodiedScan
#         • conversation – full prompt with `[POSE] {...}`
#         • data_sample  – kept as empty Det3DDataElement()
#         • question     – refined user sentence (for logging)
#         • pose_tensor  – torch.float32, shape (7,)  (tx ty tz qx qy qz qw)
#     """

#     def __init__(self, data="scanrefer||sr3d||nr3d", box_type_3d = 'Euler-Depth', **kwargs):
#         super().__init__(data=data, **kwargs)
#         self.vg_question_list = VG_QUESTION_LIST
#         self.pose_answer_list = POSE_ANSWER_LIST
#         self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)
#     # ------------------------------------------------------------
#     # Dataset initialisation: build {scene -> list(refs)} mapping
#     # ------------------------------------------------------------
#     def process_data(self):
#         self.vg_ds_list = self.data.split("||")          # ['scanrefer', …]
#         self.vg_data = {}

#         for ds in self.vg_ds_list:
#             anno_path = os.path.join(self.json_folder, 'llava3d_scannet_' + ds + '_train_pose.json')
#             annos = mmengine.load(anno_path)

#             scene2refs, scenes = {}, []
#             for a in annos:
#                 sid = a["video"]                         # e.g. scannet/scene0000_00
#                 scene2refs.setdefault(sid, []).append(a)
#                 if sid not in scenes:
#                     scenes.append(sid)

#             print(f"{ds}: {len(scenes)} scenes, {len(annos)} refs")
#             self.vg_data[ds] = {"scenes": scenes, "scene2refs": scene2refs}

#     # ------------------------------------------------------------
#     # __getitem__
#     # ------------------------------------------------------------
#     def __getitem__(self, idx):
#         # 1. randomly pick ds / scene / ref
#         ds        = random.choice(self.vg_ds_list)
#         # print(f"Dataset: {ds} (idx={idx})")
#         ds_dict   = self.vg_data[ds]
#         # print(f"{len(ds_dict['scenes'])} scenes")
#         # print(ds_dict)
#         scene_id  = random.choice(ds_dict["scenes"])
#         # print(f"Scene ID: {scene_id} (idx={idx})")
#         ref = random.choice(ds_dict["scene2refs"][scene_id])
#         # print(f"Ref ID: {ref}")
        

#         # 2. question & pose
#         question  = ref["conversations"][0]["value"]
#         pose_np   = np.array(ref["target"]["poses"])[0]         # (7,)

#         #             tx ty tz  qx qy qz qw
#         pose_tensor = torch.tensor(pose_np, dtype=torch.float32)

#         # 3. preprocess video & scene
#         video_path = os.path.join(self.video_folder, scene_id)
#         video_dict = self.video_processor.preprocess(video_path, return_tensors="pt")
#         # print(f"Video path: {video_path}")
#         # print(f"Video dict keys: {video_dict.keys()}")
#         scene_dict = self.preprocess_embodiedscan(scene_id)

#         # 4. refine question
#         question  = question.replace(
#             "Please provide its coordinates.", "Please respond with the 6-DoF pose."
#         )
#         question  = question.replace(DEFAULT_VIDEO_TOKEN, DEFAULT_IMAGE_TOKEN)

#         # 5. build assistant answer  →  [POSE] {t:[…],q:[…]}
#         pose_json = json.dumps({"t": pose_np[:3].tolist(), "q": pose_np[3:].tolist()})
#         template  = random.choice(self.pose_answer_list)        # e.g. "Sure, [POSE]"
#         answer    = template.replace("[POSE]", f"[POSE] {pose_json}")

#         # 6. wrap into conversation template
#         conv = conversation_lib.default_conversation.copy()
#         conv.messages = []
#         conv.append_message(conv.roles[0], question)
#         conv.append_message(conv.roles[1], answer)
#         conversation = conv.get_prompt()

#         # 7. empty Det3DDataElement (kept for API compatibility)
#         data_sample = Det3DDataElement()
#         gt_instances_3d  = InstanceData()

#         # A. pose (tx,ty,tz,qw,qx,qy,qz)
#         gt_instances_3d.poses_3d = pose_tensor.unsqueeze(0)          # (1,7)

#         # B. dummy box + label so any legacy box-loss code does not crash
#         dummy = np.zeros((1, 9), dtype=np.float32)                   # (cx,cy,cz,dx,dy,dz,yaw,0,0)
#         gt_instances_3d.bboxes_3d = self.box_type_3d(                # converts to BaseInstance3DBoxes
#                 dummy, box_dim=9, with_yaw=True, origin=(0.5,0.5,0.5)
#         )
#         gt_instances_3d.labels_3d = torch.ones((len(pose_tensor.unsqueeze(0)),), dtype=torch.int64)
        

#         data_sample.gt_instances_3d = gt_instances_3d
       

#         # C. copy metainfo (intrinsics, depth2img, etc.)
#         meta = {k: v for k, v in scene_dict.items() if k not in ['imgs', 'points']}
#         data_sample.set_metainfo(meta)

#         return (
#             video_path,
#             video_dict,
#             scene_dict,
#             conversation,
#             data_sample,
#             question,
                
#         )

class PoseDataset(Base3DDataset):
    def __init__(self, data="scanrefer||sr3d||nr3d", box_type_3d='Euler-Depth',gt_quat_format='wxyz', **kwargs):
        super().__init__(data=data, **kwargs)
        self.vg_question_list = VG_QUESTION_LIST
        self.pose_answer_list = POSE_ANSWER_LIST
        self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)
        self.gt_quat_format = gt_quat_format
        
    
     # OpenGL -> OpenCV basis

    def gl_wxyz_to_cv_xyzw(self, q_wxyz):
        C = R.from_euler('x', 180, degrees=True).as_matrix()
        # 1) reorder wxyz -> xyzw for SciPy
        q_xyzw_gl = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)
        # 2) rotate
        R_gl = R.from_quat(q_xyzw_gl).as_matrix()
        R_cv = C @ R_gl @ C.T
        # t_cv = (C @ np.asarray(t_gl, np.float32))
        q_xyzw_cv = R.from_matrix(R_cv).as_quat().astype(np.float32)
        # normalize (safety)
        q_xyzw_cv /= (np.linalg.norm(q_xyzw_cv) + 1e-8)
        return q_xyzw_cv
    
    def ensure_xyzw(self, q: np.ndarray, fmt: str = "xyzw") -> np.ndarray:
        """If your dataset stores as wxyz, reorder to xyzw."""
        if fmt.lower() == "xyzw":
            return q.astype(np.float32)
        elif fmt.lower() == "wxyz":
            w,x,y,z = q.astype(np.float32)
            return np.array([x,y,z,w], dtype=np.float32)
        else:
            raise ValueError(f"Unknown quat format: {fmt}")

    def process_data(self):
        self.vg_ds_list = self.data.split("||")
        self.vg_data = {}

        total_refs = 0
        for ds in self.vg_ds_list:
            anno_path = os.path.join(self.json_folder, f'llava3d_scannet_{ds}_train_pose.json')
            annos = mmengine.load(anno_path)

            scene2refs, scenes = {}, []
            for a in annos:
                sid = a["video"]                                # e.g. 'scene_0090/realsense'
                scene2refs.setdefault(sid, []).append(a)
                if sid not in scenes:
                    scenes.append(sid)
            n_refs = sum(len(v) for v in scene2refs.values())
            total_refs += n_refs
            print(f"{ds}: {len(scenes)} scenes, {n_refs} refs")
            print(f"scenes: {scenes[:5]} ...")  # print first 5 scenes for debugging
            self.vg_data[ds] = {"scenes": scenes, "scene2refs": scene2refs}

        # Build a flat deterministic index of (ds, scene_id, ref_dict)
        self.items = []
        for ds, d in self.vg_data.items():
            for scene_id, refs in d["scene2refs"].items():
                for ref in refs:
                    self.items.append((ds, scene_id, ref))

        print(f"[TRAIN] total: {sum(len(d['scenes']) for d in self.vg_data.values())} scenes, "
              f"{len(self.items)} refs")

    def __len__(self):
        # If Base3DDataset exposes samples_per_epoch, prefer that to control epoch size
        return getattr(self, "samples_per_epoch", len(self.items))

    def __getitem__(self, idx):
        # Deterministic sample; if you set samples_per_epoch > len(items),
        # map idx back into range.
        if len(self.items) == 0:
            raise IndexError("Dataset is empty.")
        ds, scene_id, ref = self.items[idx % len(self.items)]

        question  = ref["conversations"][0]["value"]

        # read pose from annotation
        pose_np = np.array(ref["target"]["poses"])[0].astype(np.float32)  # shape (7,)
        t_raw   = pose_np[:3]
        q_raw   = pose_np[3:7]                  # as stored
        

        
        if self.gt_quat_format.lower() == "wxyz":
            # OpenGL (wxyz) -> OpenCV (xyzw)
            t_cv, q_cv = t_raw, self.gl_wxyz_to_cv_xyzw(q_raw)
        else:
            # already xyzw + OpenCV
            t_cv, q_cv = t_raw, self.ensure_xyzw(q_raw, "xyzw")


        # rebuild pose (t stays same, q is fixed)
        pose_np_fixed = np.concatenate([t_cv, q_cv], axis=0).astype(np.float32)
        pose_tensor   = torch.tensor(pose_np_fixed, dtype=torch.float32)

        # --- video & scene preprocessing (unchanged) ---
        video_path = os.path.join(self.video_folder, scene_id)
        video_dict = self.video_processor.preprocess(video_path, return_tensors="pt")
        scene_dict = self.preprocess_embodiedscan(scene_id)

        # --- refine question / target text (optional) ---
        question = question.replace("Please provide its coordinates.",
                                    "Please respond with the 6-DoF pose.")
        question = question.replace(DEFAULT_VIDEO_TOKEN, DEFAULT_IMAGE_TOKEN)

        # pose_json = json.dumps({"t": t_np.tolist(), "q": q_xyzw.tolist()})
        template  = random.choice(self.pose_answer_list)
        answer    = template.replace("[POSE]", f"[POSE] {{\"t\": {t_cv.tolist()}, \"q\": {q_cv.tolist()}}}")

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        conversation = conv.get_prompt()

        # --- pack MMDet style sample with corrected GT ---
        data_sample = Det3DDataElement()
        gt_instances_3d = InstanceData()
        gt_instances_3d.poses_3d = pose_tensor.unsqueeze(0)

        dummy = np.zeros((1, 9), dtype=np.float32)
        gt_instances_3d.bboxes_3d = self.box_type_3d(
            dummy, box_dim=9, with_yaw=True, origin=(0.5, 0.5, 0.5)
        )
        gt_instances_3d.labels_3d = torch.ones((1,), dtype=torch.int64)
        data_sample.gt_instances_3d = gt_instances_3d

        meta = {k: v for k, v in scene_dict.items() if k not in ['imgs', 'points']}
        data_sample.set_metainfo(meta)

        inference = False
        return (video_path, video_dict, scene_dict, conversation, data_sample, question, inference)


class PoseValDataset(Base3DValDataset):
    """
    Pose-only version of ScanReason’s VGDataset.
    Each sample returns:
        • video_path (str)
        • video_dict   – dict of RGB/D tensors for the video encoder
        • scene_dict   – dict with point-cloud etc. for EmbodiedScan
        • conversation – full prompt with `[POSE] {...}`
        • data_sample  – kept as empty Det3DDataElement()
        • question     – refined user sentence (for logging)
        • pose_tensor  – torch.float32, shape (7,)  (tx ty tz qx qy qz qw)
    """

    def __init__(self, data="scanrefer||sr3d||nr3d", box_type_3d = 'Euler-Depth', gt_quat_format='wxyz', **kwargs):
        super().__init__(data=data, **kwargs)
        self.vg_question_list = VG_QUESTION_LIST
        self.pose_answer_list = POSE_ANSWER_LIST
        self.box_type_3d, self.box_mode_3d = get_box_type(box_type_3d)
        self.gt_quat_format = gt_quat_format
    # ------------------------------------------------------------
    # Dataset initialisation: build {scene -> list(refs)} mapping
    # ------------------------------------------------------------
    
    def gl_wxyz_to_cv_xyzw(self, q_wxyz):
        C = R.from_euler('x', 180, degrees=True).as_matrix()
        # 1) reorder wxyz -> xyzw for SciPy
        q_xyzw_gl = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float32)
        # 2) rotate
        R_gl = R.from_quat(q_xyzw_gl).as_matrix()
        R_cv = C @ R_gl @ C.T
        
        q_xyzw_cv = R.from_matrix(R_cv).as_quat().astype(np.float32)
        # normalize (safety)
        q_xyzw_cv /= (np.linalg.norm(q_xyzw_cv) + 1e-8)
        return q_xyzw_cv
    
 
    def ensure_xyzw(self, q: np.ndarray, fmt: str = "xyzw") -> np.ndarray:
        """If your dataset stores as wxyz, reorder to xyzw."""
        if fmt.lower() == "xyzw":
            return q.astype(np.float32)
        elif fmt.lower() == "wxyz":
            w,x,y,z = q.astype(np.float32)
            return np.array([x,y,z,w], dtype=np.float32)
        else:
            raise ValueError(f"Unknown quat format: {fmt}")
    def process_data(self):
        self.vg_ds_list = self.data.split("||")
        self.vg_data = {}

        for ds in self.vg_ds_list:
            anno_path = os.path.join(self.json_folder, f'llava3d_scannet_{ds}_val_pose.json')
            print(f"Loading annotations from {anno_path}")
            annos = mmengine.load(anno_path)

            scene2refs, scenes = {}, []
            for a in annos:
                sid = a["video"]                  # e.g. 'scene_0090/realsense'
                scene2refs.setdefault(sid, []).append(a)
                if sid not in scenes:
                    scenes.append(sid)

            n_refs = sum(len(v) for v in scene2refs.values())
            print(f"{ds}: {len(scenes)} scenes, {n_refs} refs")
            print(f"scenes: {scenes[:5]} ...")  # print first 5 scenes for debugging
            self.vg_data[ds] = {"scenes": scenes, "scene2refs": scene2refs}

        # Build flat index for deterministic access
        self._build_index()

    def _build_index(self):
        self.items = []   # list of (ds, scene_id, ref_dict)
        for ds, d in self.vg_data.items():
            for scene_id, refs in d["scene2refs"].items():
                for ref in refs:
                    self.items.append((ds, scene_id, ref))

        self.num_refs = len(self.items)
        self.num_scenes = sum(len(d["scenes"]) for d in self.vg_data.values())
        print(f"[VAL] total: {self.num_scenes} scenes, {self.num_refs} refs")

    def __len__(self):
        return getattr(self, "num_refs", 0)

    def __getitem__(self, idx):
        # use deterministic index instead of random choice
        ds, scene_id, ref = self.items[idx % len(self.items)]

        question  = ref["conversations"][0]["value"]

        # read pose from annotation
        pose_np = np.array(ref["target"]["poses"])[0].astype(np.float32)  # shape (7,)
        t_raw   = pose_np[:3]
        q_raw   = pose_np[3:7]                  # as stored
        

        
        if self.gt_quat_format.lower() == "wxyz":
            # OpenGL (wxyz) -> OpenCV (xyzw)
            t_cv, q_cv = t_raw, self.gl_wxyz_to_cv_xyzw(q_raw)
        else:
            # already xyzw + OpenCV
            t_cv, q_cv = t_raw, self.ensure_xyzw(q_raw, "xyzw")


        # rebuild pose (t stays same, q is fixed)
        pose_np_fixed = np.concatenate([t_cv, q_cv], axis=0).astype(np.float32)
        pose_tensor   = torch.tensor(pose_np_fixed, dtype=torch.float32)

        # --- video & scene preprocessing (unchanged) ---
        video_path = os.path.join(self.video_folder, scene_id)
        video_dict = self.video_processor.preprocess(video_path, return_tensors="pt")
        scene_dict = self.preprocess_embodiedscan(scene_id)

        # --- refine question / target text (optional) ---
        question = question.replace("Please provide its coordinates.",
                                    "Please respond with the 6-DoF pose.")
        question = question.replace(DEFAULT_VIDEO_TOKEN, DEFAULT_IMAGE_TOKEN)

        # pose_json = json.dumps({"t": t_np.tolist(), "q": q_xyzw.tolist()})
        template  = random.choice(self.pose_answer_list)
        answer    = template.replace("[POSE]", f"[POSE] {{\"t\": {t_cv.tolist()}, \"q\": {q_cv.tolist()}}}")

        conv = conversation_lib.default_conversation.copy()
        conv.messages = []
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], answer)
        conversation = conv.get_prompt()

        # --- pack MMDet style sample with corrected GT ---
        data_sample = Det3DDataElement()
        gt_instances_3d = InstanceData()
        gt_instances_3d.poses_3d = pose_tensor.unsqueeze(0)

        dummy = np.zeros((1, 9), dtype=np.float32)
        gt_instances_3d.bboxes_3d = self.box_type_3d(
            dummy, box_dim=9, with_yaw=True, origin=(0.5, 0.5, 0.5)
        )
        gt_instances_3d.labels_3d = torch.ones((1,), dtype=torch.int64)
        data_sample.gt_instances_3d = gt_instances_3d

        meta = {k: v for k, v in scene_dict.items() if k not in ['imgs', 'points']}
        data_sample.set_metainfo(meta)

        inference = True
        return (video_path, video_dict, scene_dict, conversation, data_sample, question, inference)