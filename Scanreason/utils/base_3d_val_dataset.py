import os

import numpy as np
import torch
from abc import abstractmethod
from typing import Union
from embodiedscan.structures.bbox_3d import points_img2cam, points_cam2img
from model.llava.model.multimodal_encoder.video_processor import RGBDVideoProcessor
from mmcv.transforms import Resize
from PIL import Image

class Base3DValDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        data,
        video_folder,
        video_info_file,
        json_folder,
        vision_tower,
        tokenizer=None,
        image_size: int = 336,
        num_frames=26,
        n_points=100000,
        use_color=True,
        normalize_color=True,
    ):
        self.video_folder = video_folder
        self.video_info_file = video_info_file
        self.json_folder = json_folder
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.resize = Resize(scale=(480, 480), keep_ratio=False)
        self.video_processor = RGBDVideoProcessor(vision_tower, video_info_file, num_frames=num_frames)

        self.num_frames = num_frames
        self.n_points = n_points
        self.use_color = use_color
        self.normalize_color = normalize_color
        self.mean_rgb = np.array([109.8, 97.2, 83.8])

        self.data = data
        self.process_data()

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def process_data(self):
        pass
        
    def preprocess_embodiedscan(self, video) -> dict:
        # Resolve scene key
        scene_key = video if video in self.video_processor.scene else f"graspnet/{video}"
        video_info = self.video_processor.scene[scene_key]

        dataset = f"graspnet/{scene_key.split('/')[-2]}"
        video_frames = [str(k) for k in video_info.keys() if k.startswith(dataset)]

        # pick frame indices
        ids = np.arange(len(video_frames))
        replace = self.num_frames > len(ids)
        step = (len(ids) - 1) // max(self.num_frames - 1, 1)
        if step > 0:
            ids = ids[::step][:self.num_frames]
        else:
            ids = np.random.choice(ids, self.num_frames, replace=replace)

        depth_shift = 4000.0 if dataset == 'matterport3d' else 1000.0

        depth_intrinsic = np.array(video_info['depth_intrinsic'], dtype=np.float32) \
            if 'depth_intrinsic' in video_info else None
        intrinsic_default = np.array(video_info['intrinsic'], dtype=np.float32) \
            if 'intrinsic' in video_info else None

        imgs = []
        fused_pts_list = []
        cam_intrinsic_ = []
        T_ci_c0_list = []

        for i in ids.tolist():
            frame = video_frames[i]

            # --- paths ---
            parts = frame.split('/')
            if parts[0] == os.path.basename(self.video_folder.rstrip(os.sep)):
                parts = parts[1:]
            img_path = os.path.join(self.video_folder, *parts)
            img = np.array(Image.open(img_path).convert('RGB'))

            depth_rel = video_info[frame]['depth']
            dparts = depth_rel.split('/')
            if dparts[0] == os.path.basename(self.video_folder.rstrip(os.sep)):
                dparts = dparts[1:]
            depth_img_path = os.path.join(self.video_folder, *dparts)
            depth_img = np.array(Image.open(depth_img_path)) / float(depth_shift)

            # --- intrinsics/extrinsics ---
            cam_intrinsic = np.asarray(video_info[frame].get('intrinsic', intrinsic_default), dtype=np.float32)
            depth_intrinsic = np.asarray(depth_intrinsic if depth_intrinsic is not None else cam_intrinsic, dtype=np.float32)

            # pose is cam-0 <- cam-i
            T_c0_ci = np.asarray(video_info[frame]['pose'], dtype=np.float32)
            # store cam-i <- cam-0 for projection later (optional)
            T_ci_c0 = np.linalg.inv(T_c0_ci).astype(np.float32)

            # --- RGB-D -> cam-i points (+color) ---
            Points = self.convert_rgbd_to_points(depth_img, depth_intrinsic, img, cam_intrinsic)  # [Ni,3] or [Ni,6]
            # light per-view downsample so total ≈ n_points before final sample
            per_view = max(self.n_points // max(len(ids), 1), 1)
            Points = self.points_random_sampling(Points, per_view)

            # --- cam-i -> cam-0 ---
            Points = Points.astype(np.float32)
            Points_before_transform = Points[:, :3]
            Points_before_transform = np.concatenate([Points_before_transform, np.ones((Points.shape[0], 1), dtype=np.float32)], axis=1)  # [Ni,4]
            Points_after_tranform = (T_c0_ci @ Points_before_transform.T).T
            Points[:, :3] = Points_after_tranform[:, :3]  # now in cam-0

            fused_pts_list.append(Points)

            # store per-view metadata
            cam_intrinsic_.append(cam_intrinsic)
            T_ci_c0_list.append(T_ci_c0)

            # resize/save image
            im_rec = {'img': img}
            im_rec = self.resize(im_rec)
            imgs.append(im_rec['img'])

        # --- fuse + final sample ---
        fused_pts = np.concatenate(fused_pts_list, axis=0)
        fused_pts = self.points_random_sampling(fused_pts, self.n_points)
        fused_pts = torch.from_numpy(fused_pts).to(torch.float32)

        imgs = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).contiguous()

        results = {
            'imgs': imgs,                 # (V, 3, H, W)
            'points': fused_pts,          # (N, 3 or 6) in cam-0
            'depth2img': {
                'intrinsic': cam_intrinsic,          # list[np.ndarray]
                'extrinsic': T_ci_c0_list # list[np.ndarray], cam-i <- cam-0
            }
        }
        return results





    def points_random_sampling(
        self,
        points: np.array,
        num_samples: Union[int, float],
        replace: bool = False,
        return_choices: bool = False
    ):
        """Points random sampling.

        Sample points to a certain number.

        Args:
            points (:obj:`np.array`): 3D Points.
            num_samples (int, float): Number of samples to be sampled. If
                float, we sample random fraction of points from num_points
                to 100%.
            replace (bool): Sampling with or without replacement.
                Defaults to False.
            return_choices (bool): Whether return choice. Defaults to False.

        Returns:
            tuple[:obj:`BasePoints`, np.ndarray] | :obj:`BasePoints`:

                - points (:obj:`BasePoints`): 3D Points.
                - choices (np.ndarray, optional): The generated random samples.
        """
        if isinstance(num_samples, float):
            assert num_samples < 1
            num_samples = int(
                np.random.uniform(self.num_points, 1.) *
                points.shape[0])  # TODO: confusion

        if not replace:
            replace = (points.shape[0] < num_samples)
        point_range = range(len(points))
        choices = np.random.choice(point_range, num_samples, replace=replace)
        if return_choices:
            return points[choices], choices
        else:
            return points[choices]
        
    def convert_rgbd_to_points(self, depth_img, depth_cam2img, img, cam2img):
        # obtain the camera coordinates points 
        ws = np.arange(depth_img.shape[1])
        hs = np.arange(depth_img.shape[0])
        us, vs = np.meshgrid(ws, hs)
        grid = np.stack(
            [us.astype(np.float32),
             vs.astype(np.float32), depth_img], axis=-1).reshape(-1, 3)
        nonzero_indices = depth_img.reshape(-1).nonzero()[0]
        grid3d = points_img2cam(grid, depth_cam2img)
        points = grid3d[nonzero_indices]

        if self.use_color:
            h, w = img.shape[0], img.shape[1]
            points2d = np.round(points_cam2img(points,
                                               cam2img)).astype(np.int32)
            us = np.clip(points2d[:, 0], a_min=0, a_max=w - 1)
            vs = np.clip(points2d[:, 1], a_min=0, a_max=h - 1)
            rgb_points = img[vs, us]
            if self.normalize_color:
                rgb_points = rgb_points - self.mean_rgb
                rgb_points = rgb_points / 255.0
            points = np.concatenate([points, rgb_points], axis=-1)

        return points
