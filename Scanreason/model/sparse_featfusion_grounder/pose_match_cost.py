from typing import List, Union

import torch
import torch.nn as nn
from mmdet.models.task_modules import AssignResult, BaseAssigner
from mmengine import ConfigDict
from mmengine.structures import InstanceData
from torch import Tensor
from mmdet.models.task_modules.assigners.match_cost import BaseMatchCost

from embodiedscan.registry import TASK_UTILS
# pose_loss.py
import math
from typing import Literal, Tuple
import torch.nn.functional as F

from embodiedscan.registry import MODELS  
from torch.nn import functional as F
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


# class BaseMatchCost:
#     """Base match cost class.

#     Args:
#         weight (Union[float, int]): Cost weight. Defaults to 1.
#     """

#     def __init__(self, weight: Union[float, int] = 1.) -> None:
#         self.weight = weight

#     @abstractmethod
#     def __call__(self,
#                  pred_instances: InstanceData,
#                  gt_instances: InstanceData,
#                  img_meta: Optional[dict] = None,
#                  **kwargs) -> Tensor:
#         """Compute match cost.

#         Args:
#             pred_instances (:obj:`InstanceData`): Instances of model
#                 predictions. It includes ``priors``, and the priors can
#                 be anchors or points, or the bboxes predicted by the
#                 previous stage, has shape (n, 4). The bboxes predicted by
#                 the current model or stage will be named ``bboxes``,
#                 ``labels``, and ``scores``, the same as the ``InstanceData``
#                 in other places.
#             gt_instances (:obj:`InstanceData`): Ground truth of instance
#                 annotations. It usually includes ``bboxes``, with shape (k, 4),
#                 and ``labels``, with shape (k, ).
#             img_meta (dict, optional): Image information.

#         Returns:
#             Tensor: Match Cost matrix of shape (num_preds, num_gts).
#         """
#         pass



def quaternion_geodesic(q1: Tensor, q2: Tensor) -> Tensor:
    """
    Geodesic distance between two unit quaternions, returned in **radians**.

    q1, q2 : (..., 4)  [x,y,z,w]  (any ordering is OK as long as it's consistent)
    """
    q1 = F.normalize(q1, p=2, dim=-1)
    q2 = F.normalize(q2, p=2, dim=-1)
    cos = torch.abs(torch.sum(q1 * q2, dim=-1)).clamp(max=1.0 - 1e-6)
    return 2.0 * torch.acos(cos)   

@TASK_UTILS.register_module()
class PoseHungarianAssigner(BaseAssigner):
    """Hungarian assigner for 6-DOF pose estimation."""
    
    def __init__(self, match_costs: Union[List[dict], dict]):
        if isinstance(match_costs, dict):
            match_costs = [match_costs]
        elif isinstance(match_costs, list):
            assert len(match_costs) > 0, \
                'match_costs must not be a empty list.'
        
        self.match_costs = [
            TASK_UTILS.build(match_cost) for match_cost in match_costs
        ]
    
    def assign(self,
               pred_instances: InstanceData,
               gt_instances: InstanceData,
               eps: float = 1e-7) -> AssignResult:
        """Assign predictions to ground truth using Hungarian algorithm."""
        
        assert hasattr(gt_instances, 'labels_3d'), "GT must have labels_3d"
        num_gts = len(gt_instances)
        num_preds = len(pred_instances)
        device = gt_instances.labels_3d.device
        
        # 1. Initialize with -1 (don't care)
        assigned_gt_inds = torch.full((num_preds,), -1, dtype=torch.long, device=device)
        assigned_labels = torch.full((num_preds,), -1, dtype=torch.long, device=device)
        
        if num_gts == 0 or num_preds == 0:
            if num_gts == 0:
                assigned_gt_inds[:] = 0
            return AssignResult(
                num_gts=num_gts,
                gt_inds=assigned_gt_inds,
                max_overlaps=None,
                labels=assigned_labels
            )
        
        # 2. Compute weighted costs
        cost_list = []
        for match_cost in self.match_costs:
            cost = match_cost(pred_instances=pred_instances,
                              gt_instances=gt_instances)
            cost_list.append(cost)
        cost = torch.stack(cost_list).sum(dim=0)
        
        # 3. Hungarian matching on CPU
        cost = cost.detach().cpu()
        if linear_sum_assignment is None:
            raise ImportError('Please run "pip install scipy" '
                              'to install scipy first.')
        cost = torch.nan_to_num(cost, nan=100.0, posinf=100.0, neginf=-100.0)
        matched_row_inds, matched_col_inds = linear_sum_assignment(cost)
        matched_row_inds = torch.from_numpy(matched_row_inds).to(device)
        matched_col_inds = torch.from_numpy(matched_col_inds).to(device)
        
        # 4. Assign backgrounds and foregrounds
        assigned_gt_inds[:] = 0
        assigned_gt_inds[matched_row_inds] = matched_col_inds + 1
        assigned_labels[matched_row_inds] = gt_instances.labels_3d[matched_col_inds]
        
        return AssignResult(
            num_gts=num_gts,
            gt_inds=assigned_gt_inds,
            max_overlaps=None,
            labels=assigned_labels
        )

@TASK_UTILS.register_module()
class PoseTranslationCost(BaseMatchCost):
    def __init__(self, weight=1.0):
        self.weight = weight
    
    def __call__(self, pred_instances, gt_instances):
        pred_trans = pred_instances.poses_3d[:, :3]  # (N, 3)
        gt_trans = gt_instances.poses_3d[:, :3]      # (M, 3)
        
        # Compute L2 distance matrix
        cost = torch.cdist(pred_trans, gt_trans, p=2)  # (N, M)
        return cost * self.weight


@TASK_UTILS.register_module()
class PoseRotationCost(BaseMatchCost):
    """Compute rotation cost using quaternion geodesic distance."""
    
    def __init__(self, weight=1.0):
        self.weight = weight
    
    def __call__(self, pred_instances, gt_instances):
        # Extract quaternions (assuming [x, y, z, qw, qx, qy, qz] format)
        pred_quats = pred_instances.poses_3d[:, 3:]  # (N, 4)
        gt_quats = gt_instances.poses_3d[:, 3:]      # (M, 4)
        
        # Normalize
        pred_quats = F.normalize(pred_quats, p=2, dim=-1)
        gt_quats = F.normalize(gt_quats, p=2, dim=-1)
        
        # Compute all pairwise dot products
        dots = torch.abs(torch.mm(pred_quats, gt_quats.T))  # (N, M)
        dots = torch.clamp(dots, max=1.0)  # Numerical stability
        
        # Geodesic distance: arccos(|<q1, q2>|)
        distances = torch.acos(dots)
        
        return distances * self.weight

@MODELS.register_module()                 # lets build it from the config
class PoseLoss(nn.Module):
    """
    Combined translation + rotation loss for 6-DoF pose regression.

    Args
    ----
    w_pos (float): weight applied to the translation term
    w_ori (float): weight applied to the rotation term
    reduction ('mean'|'sum'|'none')
    loss_weight (float): global multiplier applied **after** combination
    """

    def __init__(self,
                 w_pos: float = 1.0,
                 w_ori: float = 3.0,
                 reduction: Literal['mean', 'sum', 'none'] = 'mean',
                 loss_weight: float = 1.0):
        super().__init__()
        self.w_pos = w_pos
        self.w_ori = w_ori
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred: Tensor,           # (..., 7)  [tx,ty,tz,qx,qy,qz,qw]
                target: Tensor          # (..., 7)
                ) -> Tensor:
        pos_pred, pos_gt = pred[..., :3], target[..., :3]
        rot_pred, rot_gt = pred[..., 3:], target[..., 3:]

        # (A) translation -– L1 over xyz then L2-norm (cm level)
        trans_err = F.l1_loss(pos_pred, pos_gt, reduction='none').norm(dim=-1)   # (...)

        # (B) rotation -– quaternion geodesic (rad)
        rot_err = quaternion_geodesic(rot_pred, rot_gt)                         # (...)

        loss = self.w_pos * trans_err + self.w_ori * rot_err        # (...)

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        # else 'none' → keep per-sample

        return loss * self.loss_weight

    # ------ convenience getters for logging (optional) ----------------
    def split_errors(self, pred: Tensor, target: Tensor) -> Tuple[Tensor, Tensor]:
        """Return translation-only and rotation-only error (batchwise mean)."""
        pos_pred, pos_gt = pred[..., :3], target[..., :3]
        rot_pred, rot_gt = pred[..., 3:], target[..., 3:]

        trans_err = F.l1_loss(pos_pred, pos_gt, reduction='none').norm(dim=-1).mean()
        rot_err = quaternion_geodesic(rot_pred, rot_gt).mean()
        return trans_err, rot_err
