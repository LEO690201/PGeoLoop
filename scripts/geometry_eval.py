"""Aligned point-map, boundary, and pose evaluation used in the paper."""
from __future__ import annotations
import torch
from dvlt.callbacks.util import align_predictions_to_gt, index_batch_and_predictions, scale_batch_fields
from dvlt.common.constants import DataField, PredictionField
from dvlt.common.pose import to4x4
from dvlt.metric.depth import compute_depth_metrics
from dvlt.metric.pose import compute_pose_metrics
from train_utils import add_rays, move, predict

def metric_preprocess(wrapper, batch, raw, keep_direct_grad):
    post = wrapper._postprocess_predictions(batch, raw)
    seq_idxs = batch.get("eval_indices", None)
    b, p = index_batch_and_predictions(batch, post, 0, seq_idxs=seq_idxs, inplace=False)
    if keep_direct_grad:
        direct = post[PredictionField.WORLD_POINTS_DIRECT][0]
        if seq_idxs is not None:
            direct = direct[seq_idxs]
        p[PredictionField.WORLD_POINTS_DIRECT] = direct
    b = scale_batch_fields(b, inplace=False)
    p = align_predictions_to_gt(
        b, p, inplace=False, outlier_rejection_iters=1, outlier_rejection_percentile=95.0
    )
    return b, p


def aligned_world_absrel(wrapper, batch, raw):
    with torch.autocast(device_type="cuda", enabled=False):
        b, p = metric_preprocess(wrapper, batch, raw, keep_direct_grad=True)
        gt = b[DataField.WORLD_POINTS].float()
        pred = p[PredictionField.WORLD_POINTS_DIRECT].float()
        mask = b[DataField.POINT_MASKS].bool()
        gt_norm = torch.linalg.vector_norm(gt, dim=-1)
        valid = mask & (gt_norm > 0)
        if not bool(valid.any()):
            raise RuntimeError("aligned World AbsRel has no valid pixels")
        values = torch.linalg.vector_norm(pred - gt, dim=-1) / gt_norm.clamp_min(1e-8)
        loss = values[valid].mean()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite aligned World AbsRel")
        return loss


@torch.no_grad()
def gt_geometry_boundary_band(gt_depth, valid, relative_jump=0.10, radius=2):
    """Valid GT depth-discontinuity band, excluding discontinuities caused by holes."""
    if gt_depth.ndim == valid.ndim + 1 and gt_depth.shape[-1] == 1:
        gt_depth = gt_depth.squeeze(-1)
    if gt_depth.shape != valid.shape or gt_depth.ndim < 2:
        raise RuntimeError(f"GT depth/mask shape mismatch: {gt_depth.shape} vs {valid.shape}")
    height, width = gt_depth.shape[-2:]
    depth = gt_depth.reshape(-1, height, width).float()
    valid = valid.reshape(-1, height, width).bool()
    valid = valid & torch.isfinite(depth) & (depth > 0)
    edges = torch.zeros_like(valid)

    left, right = depth[..., :, :-1], depth[..., :, 1:]
    horizontal_valid = valid[..., :, :-1] & valid[..., :, 1:]
    horizontal_jump = horizontal_valid & (
        (left - right).abs() / ((left + right) * 0.5).clamp_min(1e-6) > relative_jump
    )
    edges[..., :, :-1] |= horizontal_jump
    edges[..., :, 1:] |= horizontal_jump

    top, bottom = depth[..., :-1, :], depth[..., 1:, :]
    vertical_valid = valid[..., :-1, :] & valid[..., 1:, :]
    vertical_jump = vertical_valid & (
        (top - bottom).abs() / ((top + bottom) * 0.5).clamp_min(1e-6) > relative_jump
    )
    edges[..., :-1, :] |= vertical_jump
    edges[..., 1:, :] |= vertical_jump

    kernel = 2 * radius + 1
    band = torch.nn.functional.max_pool2d(
        edges.float().unsqueeze(1), kernel_size=kernel, stride=1, padding=radius
    ).squeeze(1) > 0
    return (band & valid).reshape_as(gt_depth)


@torch.no_grad()
def evaluate_geometry(wrapper, core, rows, device, steps=(12, 16, 24), before_predict=None, after_predict=None, after_predict_with_raw=None, after_aligned=None):
    core.eval()
    wrapper.model = core
    all_results = {}
    keys = (
        "world_absrel", "pointmap_depth_absrel", "depth_head_absrel", "pose_auc3",
        "boundary_pointmap_absrel", "boundary_pointmap_inlier_5cm", "boundary_pixel_fraction",
    )
    for k in steps:
        records = []
        for row in rows:
            batch = add_rays(move(row["batch"], device))
            if before_predict is not None:before_predict(batch,k)
            raw = predict(core, batch, k)
            if after_predict is not None:after_predict(row, k)
            if after_predict_with_raw is not None:after_predict_with_raw(row, k, batch, raw)
            b, p = metric_preprocess(wrapper, batch, raw, keep_direct_grad=False)
            gt = b[DataField.WORLD_POINTS].float()
            mask = b[DataField.POINT_MASKS].bool()
            gt_norm = torch.linalg.vector_norm(gt, dim=-1)
            valid = mask & (gt_norm > 0)
            world = p[PredictionField.WORLD_POINTS_DIRECT].float()
            point_depth = p[PredictionField.WORLD_POINTS].float()
            world_error = torch.linalg.vector_norm(world - gt, dim=-1)
            point_depth_error = torch.linalg.vector_norm(point_depth - gt, dim=-1)
            if after_aligned is not None:after_aligned(row, k, b, p, valid, point_depth_error)
            world_absrel = (world_error / gt_norm.clamp_min(1e-8))[valid].mean()
            point_depth_absrel = (point_depth_error / gt_norm.clamp_min(1e-8))[valid].mean()
            valid_count = valid.sum().clamp_min(1)
            world_inlier_5cm = ((world_error < 0.05) & valid).sum() / valid_count
            pointmap_depth_inlier_5cm = ((point_depth_error < 0.05) & valid).sum() / valid_count

            gt_depth = b[DataField.DEPTHS].float()
            pred_depth = p[PredictionField.DEPTHS].float()
            depth_valid = b[DataField.POINT_MASKS].bool() & (gt_depth > 0)
            depth_head = compute_depth_metrics(pred_depth, gt_depth, depth_valid, align="median")["AbsRel"]
            boundary_valid = gt_geometry_boundary_band(gt_depth, depth_valid) & valid
            boundary_count = boundary_valid.sum()
            boundary_count_value = int(boundary_count.cpu())
            if boundary_count_value == 0:
                boundary_absrel = None
                boundary_inlier_5cm = None
            else:
                boundary_absrel = (point_depth_error / gt_norm.clamp_min(1e-8))[boundary_valid].mean()
                boundary_inlier_5cm = ((point_depth_error < 0.05) & boundary_valid).sum() / boundary_count
            boundary_pixel_fraction = boundary_count / valid_count

            pred_pose = to4x4(p[PredictionField.CAMERAS].camera_to_worlds).to(torch.float64)
            gt_pose = to4x4(b[DataField.EXTRINSICS_C2W]).to(torch.float64)
            pose = compute_pose_metrics(pred_pose, gt_pose, thresholds=(1, 3, 5, 20, 30))
            records.append({
                "scene": row["scene"], "sequence": row["sequence"],
                "world_absrel": float(world_absrel.cpu()),
                "pointmap_depth_absrel": float(point_depth_absrel.cpu()),
                "world_inlier_5cm": float(world_inlier_5cm.cpu()),
                "pointmap_depth_inlier_5cm": float(pointmap_depth_inlier_5cm.cpu()),
                "depth_head_absrel": float(depth_head.cpu()),
                "pose_auc3": float(pose["Auc_3"].cpu()),
                "boundary_pointmap_absrel": None if boundary_absrel is None else float(boundary_absrel.cpu()),
                "boundary_pointmap_inlier_5cm": None if boundary_inlier_5cm is None else float(boundary_inlier_5cm.cpu()),
                "boundary_pixel_count": boundary_count_value,
                "boundary_pixel_fraction": float(boundary_pixel_fraction.cpu()),
            })
            del raw, p, b, batch
        sequence_macro = {}
        for name in keys:
            values = [r[name] for r in records if r[name] is not None]
            sequence_macro[name] = sum(values) / len(values) if values else None
        sequence_macro["boundary_metric_sequences"] = sum(r["boundary_pixel_count"] > 0 for r in records)
        all_results[str(k)] = {"sequence_macro": sequence_macro, "records": records}
    return all_results
