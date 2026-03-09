# utils/pose_utils.py - Missing utility functions for pose evaluation

import torch
import math
from typing import List, Dict, Tuple, Any


def translation_rotation_errors(pose_pred: torch.Tensor,
                                pose_gt: torch.Tensor,
                                deg: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute translation and rotation errors for evaluation.
    
    Args:
        pose_pred: Predicted poses (B, 7) = (tx,ty,tz,qx,qy,qz,qw)
        pose_gt: Ground truth poses (B, 7) = (tx,ty,tz,qx,qy,qz,qw)
        deg: Whether to return rotation errors in degrees
        
    Returns:
        tuple: (translation_error, rotation_error)
            - translation_error: (B,) L2 distance in meters
            - rotation_error: (B,) geodesic distance in degrees/radians
    """
    assert pose_pred.shape == pose_gt.shape and pose_pred.shape[-1] == 7
    
    t_pred, q_pred = pose_pred[..., :3], pose_pred[..., 3:]
    t_gt, q_gt = pose_gt[..., :3], pose_gt[..., 3:]

    # Translation error (L2 norm)
    e_t = (t_pred - t_gt).norm(dim=-1)
    
    # Rotation error (geodesic distance)
    q_pred_norm = q_pred / (q_pred.norm(dim=-1, keepdim=True) + 1e-6)
    q_gt_norm = q_gt / (q_gt.norm(dim=-1, keepdim=True) + 1e-6)
    
    cos = (q_pred_norm * q_gt_norm).sum(dim=-1).abs().clamp(0.0, 1.0 - 1e-6)
    e_r = 2.0 * torch.acos(cos)

    
    if deg:
        e_r = e_r * 180.0 / math.pi
        
    return e_t, e_r


def pose_recall(e_t: torch.Tensor, e_r: torch.Tensor,
                t_thresh: float, r_thresh: float) -> torch.Tensor:
    """Compute pose recall at given thresholds.
    
    Args:
        e_t: Translation errors (B,)
        e_r: Rotation errors (B,)
        t_thresh: Translation threshold in meters
        r_thresh: Rotation threshold in degrees
        
    Returns:
        Fraction of poses with both errors below thresholds
    """
    return ((e_t < t_thresh) & (e_r < r_thresh)).float().mean()


def compute_pose_metrics(val_predictions: List[Tuple[Dict, Dict]], 
                        thresholds: List[Tuple[float, float]]) -> Dict[str, float]:
    """Compute pose evaluation metrics for validation.
    
    This is the STANDALONE function that the training script expects.
    
    Args:
        val_predictions: List of (gt_anno, det_anno) tuples from validation
        thresholds: List of (translation_thresh, rotation_thresh) tuples
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    
    # Collect all predictions and ground truths
    all_pred_poses = []
    all_gt_poses = []
    all_valid_pairs = []
    
    for gt_anno, det_anno in val_predictions:
        # Extract poses based on available keys
        if 'poses_3d' in det_anno and 'gt_poses_3d' in gt_anno:
            pred_poses = det_anno['poses_3d']
            gt_poses = gt_anno['gt_poses_3d']
            
            if len(pred_poses) > 0 and len(gt_poses) > 0:
                # For simplicity, we'll match closest poses
                # In practice, you might want Hungarian matching
                matched_pairs = match_poses_simple(pred_poses, gt_poses)
                all_valid_pairs.extend(matched_pairs)
        
        elif 'bboxes_3d' in det_anno and 'gt_bboxes_3d' in gt_anno:
            # Fallback: convert bboxes to poses if needed
            # This would require implementing bbox_to_pose conversion
            print("Warning: Only bbox data available, pose metrics may be inaccurate")
            continue
    
    if not all_valid_pairs:
        # No valid pose pairs found
        for t_thresh, r_thresh in thresholds:
            metrics[f'pose_recall_{t_thresh}m_{r_thresh}deg'] = 0.0
        metrics['avg_translation_error'] = float('inf')
        metrics['avg_rotation_error'] = float('inf')
        return metrics
    
    # Convert to tensors
    pred_poses_tensor = torch.stack([pair[0] for pair in all_valid_pairs])
    gt_poses_tensor = torch.stack([pair[1] for pair in all_valid_pairs])
    
    # Compute errors
    trans_errors, rot_errors = translation_rotation_errors(
        pred_poses_tensor, gt_poses_tensor, deg=True
    )
    
    # Compute recall at different thresholds
    for t_thresh, r_thresh in thresholds:
        recall = pose_recall(trans_errors, rot_errors, t_thresh, r_thresh)
        metrics[f'pose_recall_{t_thresh}m_{r_thresh}deg'] = recall.item()
    
    # Compute average errors
    metrics['avg_translation_error'] = trans_errors.mean().item()
    metrics['avg_rotation_error'] = rot_errors.mean().item()
    
    # Additional useful metrics
    metrics['num_valid_predictions'] = len(all_valid_pairs)
    metrics['median_translation_error'] = trans_errors.median().item()
    metrics['median_rotation_error'] = rot_errors.median().item()
    
    return metrics


def match_poses_simple(pred_poses: torch.Tensor, 
                      gt_poses: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Simple pose matching using nearest neighbor.
    
    For more sophisticated matching, you'd use Hungarian algorithm.
    
    Args:
        pred_poses: Predicted poses (N, 7)
        gt_poses: Ground truth poses (M, 7)
        
    Returns:
        List of (pred_pose, gt_pose) pairs
    """
    matches = []
    
    if len(pred_poses) == 0 or len(gt_poses) == 0:
        return matches
    
    # For each prediction, find closest ground truth
    for pred_pose in pred_poses:
        best_distance = float('inf')
        best_gt_pose = None
        
        for gt_pose in gt_poses:
            # Compute combined distance (translation + rotation)
            t_dist = (pred_pose[:3] - gt_pose[:3]).norm().item()
            
            # Simplified rotation distance (not geodesic, for speed)
            q_pred_norm = pred_pose[3:] / (pred_pose[3:].norm() + 1e-6)
            q_gt_norm = gt_pose[3:] / (gt_pose[3:].norm() + 1e-6)
            r_dist = 1.0 - torch.abs((q_pred_norm * q_gt_norm).sum()).item()
            
            total_dist = t_dist + r_dist * 0.1  # Weight rotation less for matching
            
            if total_dist < best_distance:
                best_distance = total_dist
                best_gt_pose = gt_pose
        
        if best_gt_pose is not None:
            matches.append((pred_pose, best_gt_pose))
    
    return matches


def compute_add_metrics(pred_poses: torch.Tensor,
                       gt_poses: torch.Tensor,
                       object_points: torch.Tensor,
                       symmetric: bool = False) -> Dict[str, float]:
    """Compute ADD/ADD-S metrics for pose evaluation.
    
    Args:
        pred_poses: Predicted poses (N, 7)
        gt_poses: Ground truth poses (N, 7)  
        object_points: 3D object model points (M, 3)
        symmetric: Whether to use ADD-S (symmetric) metric
        
    Returns:
        Dictionary with ADD metrics
    """
    if len(pred_poses) == 0:
        return {'add_error': float('inf'), 'add_auc': 0.0}
    
    # Convert quaternions to rotation matrices
    pred_rots = quaternion_to_rotation_matrix(pred_poses[:, 3:])
    gt_rots = quaternion_to_rotation_matrix(gt_poses[:, 3:])
    
    pred_trans = pred_poses[:, :3]
    gt_trans = gt_poses[:, :3]
    
    # Transform object points
    pred_points = torch.bmm(pred_rots, object_points.T.unsqueeze(0).expand(len(pred_poses), -1, -1))
    pred_points = pred_points.transpose(1, 2) + pred_trans.unsqueeze(1)
    
    gt_points = torch.bmm(gt_rots, object_points.T.unsqueeze(0).expand(len(gt_poses), -1, -1))
    gt_points = gt_points.transpose(1, 2) + gt_trans.unsqueeze(1)
    
    if symmetric:
        # ADD-S: Use closest point distances
        try:
            from pytorch3d.ops import chamfer_distance
            distances = []
            for i in range(len(pred_poses)):
                dist, _ = chamfer_distance(pred_points[i:i+1], gt_points[i:i+1])
                distances.append(dist)
            add_errors = torch.stack(distances)
        except ImportError:
            print("Warning: pytorch3d not available, using ADD instead of ADD-S")
            add_errors = (pred_points - gt_points).norm(dim=-1).mean(dim=-1)
    else:
        # ADD: Average point-to-point distance
        add_errors = (pred_points - gt_points).norm(dim=-1).mean(dim=-1)
    
    # Compute metrics
    metrics = {
        'add_error': add_errors.mean().item(),
        'add_std': add_errors.std().item(),
        'add_median': add_errors.median().item(),
    }
    
    # ADD AUC (area under curve for different thresholds)
    thresholds = torch.linspace(0, 0.1, 100)  # 0 to 10cm
    accuracies = [(add_errors < thresh).float().mean().item() for thresh in thresholds]
    metrics['add_auc'] = torch.trapz(torch.tensor(accuracies), thresholds).item()
    
    return metrics


def quaternion_to_rotation_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert quaternions to rotation matrices.
    
    Args:
        quaternions: (N, 4) quaternions as [qx, qy, qz, qw]
        
    Returns:
        (N, 3, 3) rotation matrices
    """
    q = quaternions / (quaternions.norm(dim=-1, keepdim=True) + 1e-6)
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    
    # Convert to rotation matrix
    rot_matrices = torch.stack([
        torch.stack([1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)], dim=1),
        torch.stack([2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)], dim=1),
        torch.stack([2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)], dim=1)
    ], dim=1)
    
    return rot_matrices


# Example usage in training script:
"""
# In your training script validation function:
def validate_pose(val_loader, model, epoch, writer, args, tokenizer):
    # ... validation loop ...
    
    # Parse evaluation thresholds
    thresholds = []
    for thresh_str in args.pose_eval_thresholds.split(";"):
        t_thresh, r_thresh = thresh_str.split(",")
        thresholds.append((float(t_thresh), float(r_thresh)))
    
    # Compute pose metrics using the standalone function
    pose_metrics = compute_pose_metrics(val_predictions, thresholds)
    
    # Log metrics
    if args.local_rank == 0 and writer is not None:
        for metric_name, metric_value in pose_metrics.items():
            writer.add_scalar(f"val/{metric_name}", metric_value, epoch)
    
    return pose_metrics
"""