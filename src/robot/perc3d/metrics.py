"""Depth metrics (KITTI / monodepth2 protocol) and least-squares scale/shift alignment.

Same definitions as the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/depth.py and labs/leg_g1/depth_metrics.py).
"""
import numpy as np

MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0


def valid_mask(gt, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    gt = np.asarray(gt, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)



def depth_metrics(pred, gt, median_scaling=True, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Compare a predicted depth map with ground truth on valid GT pixels."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)

    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    mask = valid_mask(gt, min_depth, max_depth)

    if not np.any(mask):
        raise ValueError("no valid ground-truth pixels")

    p = pred[mask].copy()
    g = gt[mask]

    if not np.all(np.isfinite(p)):
        raise ValueError("prediction contains non-finite values on valid GT pixels")

    p = np.maximum(p, min_depth)

    scale = 1.0
    if median_scaling:
        scale = np.median(g) / np.median(p)
        p *= scale

    p = np.clip(p, min_depth, max_depth)

    diff = p - g
    ratio = np.maximum(p / g, g / p)

    return {
        "abs_rel": float(np.mean(np.abs(diff) / g)),
        "sq_rel": float(np.mean(diff ** 2 / g)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25 ** 2)),
        "delta3": float(np.mean(ratio < 1.25 ** 3)),
        "scale": float(scale),
        "pixels": int(len(g)),
    }


def fit_scale_shift(pred, gt, space="depth", min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Fit least-squares scale and shift, then return aligned depth."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)

    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    if space not in ("depth", "disparity"):
        raise ValueError("space must be 'depth' or 'disparity'")

    mask = valid_mask(gt, min_depth, max_depth) & np.isfinite(pred)

    if not np.any(mask):
        raise ValueError("no valid pixels for alignment")

    p = pred[mask]
    target = gt[mask] if space == "depth" else 1.0 / gt[mask]

    if np.ptp(p) < 1e-12:
        s = 1.0
        t = float(np.mean(target - p))
    else:
        A = np.column_stack((p, np.ones_like(p)))
        s, t = np.linalg.lstsq(A, target, rcond=None)[0]
        s, t = float(s), float(t)

    aligned_raw = s * pred + t

    if space == "depth":
        aligned = np.clip(aligned_raw, min_depth, max_depth)
    else:
        min_disp = 1.0 / max_depth
        max_disp = 1.0 / min_depth
        aligned_disp = np.clip(aligned_raw, min_disp, max_disp)
        aligned = 1.0 / aligned_disp

    return aligned, s, t


def evaluate_all(pred, gt, kind):
    """Score one prediction with every alignment rule (provided).
    kind='depth' (metric or depth-like output) or 'disparity' (relative inverse depth).
    A disparity output is first inverted (1 / pred) for the 'none' and 'median' rows.
    """
    if kind not in ("depth", "disparity"):
        raise ValueError("kind must be 'depth' or 'disparity'")

    pred = np.asarray(pred, float)
    inverted = 1 / np.clip(pred, 1e-6, None)

    as_depth = inverted if kind == "disparity" else pred
    as_disparity = pred if kind == "disparity" else inverted

    rows = {
        "none": depth_metrics(as_depth, gt, median_scaling=False),
        "median": depth_metrics(as_depth, gt, median_scaling=True),
    }

    for space, source in (("depth", as_depth), ("disparity", as_disparity)):
        aligned, scale, shift = fit_scale_shift(source, gt, space)
        row = depth_metrics(aligned, gt, median_scaling=False)
        row.update(scale=scale, shift=shift)
        rows[f"lsq_{space}"] = row

    return rows

def xyz_error(pred, gt, K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """3D Euclidean error in metres between back-projected depth maps."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    K = np.asarray(K, dtype=float)

    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    if pred.ndim != 2 or K.shape != (3, 3):
        raise ValueError("depth maps must be 2D and K must be 3x3")

    mask = valid_mask(gt, min_depth, max_depth) & np.isfinite(pred)

    if not np.any(mask):
        raise ValueError("no valid pixels for XYZ evaluation")

    v, u = np.indices(gt.shape)

    ray_x = (u - K[0, 2]) / K[0, 0]
    ray_y = (v - K[1, 2]) / K[1, 1]

    ray_length = np.sqrt(ray_x ** 2 + ray_y ** 2 + 1.0)

    errors = np.abs(pred[mask] - gt[mask]) * ray_length[mask]

    return {
        "xyz_median_m": float(np.median(errors)),
        "xyz_p95_m": float(np.percentile(errors, 95)),
        "pixels": int(np.count_nonzero(mask)),
    }
