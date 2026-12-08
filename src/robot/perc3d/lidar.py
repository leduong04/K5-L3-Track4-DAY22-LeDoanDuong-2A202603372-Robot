"""LiDAR ground removal (seeded RANSAC + SVD refit), DBSCAN clusters, boxes and BEV evaluation.

Boxes are [x, y, z, length, width, height, yaw] in metres, z up, centre of the box.
Algorithms and metric definitions follow the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/lidar_ground.py and geometry.py); DBSCAN is vectorised here so the sweep stays fast.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree



def ground_plane(points, seed=0, threshold=0.15, iterations=100, max_tilt=0.35):
    """Fit the ground plane n . p + d = 0 using seeded RANSAC and SVD refinement."""
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have shape (N, >=3)")
    if threshold <= 0 or iterations < 1 or not (0 <= max_tilt < np.pi / 2):
        raise ValueError("invalid RANSAC settings")

    xyz = points[:, :3]
    finite = np.all(np.isfinite(xyz), axis=1)
    valid_points = xyz[finite]

    if len(valid_points) < 3:
        raise ValueError("at least 3 finite XYZ points are required")

    rng = np.random.default_rng(seed)
    min_nz = np.cos(max_tilt)

    best_plane = None
    best_mask = None
    best_count = 0

    for _ in range(iterations):
        sample = valid_points[rng.choice(len(valid_points), 3, replace=False)]

        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)

        if norm < 1e-10:
            continue

        normal /= norm

        if normal[2] < 0:
            normal = -normal

        if normal[2] < min_nz:
            continue

        d = -np.dot(normal, sample[0])
        distances = np.abs(valid_points @ normal + d)
        inliers = distances <= threshold
        count = int(np.count_nonzero(inliers))

        if count > best_count:
            best_count = count
            best_plane = np.r_[normal, d]
            best_mask = inliers

    if best_plane is None:
        raise ValueError("no valid ground plane found")

    # Refine the best plane using SVD on its inliers.
    inlier_points = valid_points[best_mask]
    center = inlier_points.mean(axis=0)
    centered = inlier_points - center

    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal)

    if normal[2] < 0:
        normal = -normal

    # Accept the refinement only if its tilt is valid.
    if normal[2] >= min_nz:
        d = -np.dot(normal, center)
        plane = np.r_[normal, d]
    else:
        plane = best_plane

    # Recompute inliers using the final plane.
    final_valid_mask = (
        np.abs(valid_points @ plane[:3] + plane[3]) <= threshold
    )

    ground_mask = np.zeros(len(points), dtype=bool)
    ground_mask[np.flatnonzero(finite)] = final_valid_mask

    return plane, ground_mask


def dbscan(points, eps=0.6, min_points=5):
    """DBSCAN labels (-1 = noise). Provided.

    Core point: at least min_points neighbours within eps (itself included). Clusters are the
    connected components of core points; a border point joins the cluster of one core neighbour.
    Cluster ids are numbered by their first point, so the result is deterministic.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    if eps <= 0 or min_points < 1:
        raise ValueError("invalid clustering settings")
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=int)
    tree = cKDTree(points)
    pairs = tree.query_pairs(eps, output_type="ndarray")
    counts = np.bincount(pairs.ravel(), minlength=n) + 1
    core = counts >= min_points
    labels = np.full(n, -1)
    both = core[pairs[:, 0]] & core[pairs[:, 1]]
    cp = pairs[both]
    graph = coo_matrix((np.ones(len(cp)), (cp[:, 0], cp[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    core_idx = np.nonzero(core)[0]
    # renumber components in order of first core point
    _, first = np.unique(comp[core_idx], return_index=True)
    order = np.argsort(first)
    remap = np.full(comp.max() + 1, -1)
    remap[np.unique(comp[core_idx])[order]] = np.arange(len(order))
    labels[core_idx] = remap[comp[core_idx]]
    # border points: take the label of the first core neighbour
    for i, j in ((0, 1), (1, 0)):
        sel = core[pairs[:, i]] & ~core[pairs[:, j]]
        border, src = pairs[sel, j], pairs[sel, i]
        if len(border):
            ordering = np.lexsort((src, border))
            border, src = border[ordering], src[ordering]
            unset = labels[border] == -1
            first_of = np.r_[True, border[1:] != border[:-1]] & unset
            labels[border[first_of]] = labels[src[first_of]]
    return labels



def cluster_boxes(points, labels):
    """Create one axis-aligned 3D box per DBSCAN cluster, ignoring noise."""
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have shape (N, >=3)")
    if labels.ndim != 1 or len(labels) != len(points):
        raise ValueError("labels must have one value per point")

    xyz = points[:, :3]
    boxes = []

    for label in sorted(np.unique(labels)):
        if label == -1:
            continue

        cluster = xyz[labels == label]

        if len(cluster) == 0:
            continue

        lo = cluster.min(axis=0)
        hi = cluster.max(axis=0)

        center = (lo + hi) / 2
        size = hi - lo

        boxes.append([
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(size[0]),
            float(size[1]),
            float(size[2]),
            0.0,
        ])

    return boxes


def match(scores, threshold):
    """One-to-one matching: maximum number of pairs with score >= threshold, then maximum score.
    Provided (Hungarian algorithm). scores is (n_truth, n_pred); returns [(truth_i, pred_j)]."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return []
    valid = scores >= threshold
    bonus = min(scores.shape) + 1
    rows, cols = linear_sum_assignment(-(valid * bonus + np.where(valid, scores, 0)))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]


def _corners(box):
    x, y, _, length, width, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, width / 2]
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _clip(subject, clip):
    """Convex CCW polygon intersection (Sutherland-Hodgman)."""
    output = list(np.asarray(subject, float))
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        incoming, output = output, []
        if not incoming:
            break
        prev = incoming[-1]
        prev_side = _cross(b - a, prev - a)
        for point in incoming:
            side = _cross(b - a, point - a)
            if (side >= 0) != (prev_side >= 0):
                output.append(prev + (point - prev) * prev_side / (prev_side - side))
            if side >= 0:
                output.append(point)
            prev, prev_side = point, side
    return np.asarray(output).reshape(-1, 2)


def _area(poly):
    if len(poly) < 3:
        return 0.0
    return float(abs(sum(_cross(a, b) for a, b in zip(poly, np.roll(poly, -1, axis=0)))) / 2)


def bev_iou(a, b):
    """Bird's-eye-view IoU of two (possibly rotated) boxes. Provided."""
    if min(*a[3:5], *b[3:5]) <= 0:
        return 0.0
    # quick reject: circumscribed circles do not touch
    if np.hypot(a[0] - b[0], a[1] - b[1]) > (np.hypot(a[3], a[4]) + np.hypot(b[3], b[4])) / 2:
        return 0.0
    inter = _area(_clip(_corners(a), _corners(b)))
    return float(np.clip(inter / (a[3] * a[4] + b[3] * b[4] - inter), 0, 1))



def evaluate_boxes(pred, truth, iou_threshold=0.3):
    """Evaluate predicted boxes against ground truth using one-to-one BEV IoU matching."""
    pred = np.asarray(pred, dtype=float).reshape(-1, 7)
    truth = np.asarray(truth, dtype=float).reshape(-1, 7)

    n_pred = len(pred)
    n_truth = len(truth)

    scores = np.zeros((n_truth, n_pred), dtype=float)

    for i in range(n_truth):
        for j in range(n_pred):
            scores[i, j] = bev_iou(truth[i], pred[j])

    pairs = match(scores, iou_threshold)

    tp = len(pairs)
    fp = n_pred - tp
    fn = n_truth - tp

    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_truth if n_truth else 0.0

    mean_iou = (
        float(np.mean([scores[i, j] for i, j in pairs]))
        if tp else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "mean_iou": mean_iou,
    }



def detect(points, seed=0, threshold=0.15, eps=0.6, min_points=5, max_range=40.0, ground="ransac"):
    """Full pipeline (provided): crop to max_range in BEV, remove ground, cluster, box.

    ground='ransac' uses ground_plane (TODO 5); ground='patchwork' uses the optional
    pypatchworkpp package (Patchwork++) and raises RuntimeError if it is not installed.
    Returns dict with plane (or None), ground mask over the cropped points, kept index, boxes.
    """
    points = np.asarray(points, float)
    keep = np.nonzero(np.hypot(points[:, 0], points[:, 1]) <= max_range)[0]
    cropped = points[keep]
    if ground == "patchwork":
        try:
            import pypatchworkpp
        except ImportError as exc:
            raise RuntimeError("--ground patchwork needs the optional package: pip install pypatchworkpp") from exc
        xyzi = np.c_[cropped[:, :3], cropped[:, 3] if cropped.shape[1] > 3 else np.zeros(len(cropped))]
        pp = pypatchworkpp.patchworkpp(pypatchworkpp.Parameters())
        pp.estimateGround(xyzi.astype(np.float32))
        mask = np.zeros(len(cropped), bool)
        mask[np.asarray(pp.getGroundIndices(), int)] = True
        plane = None
    elif ground == "ransac":
        plane, mask = ground_plane(cropped[:, :3], seed, threshold)
        plane = [float(v) for v in plane]
    else:
        raise ValueError("ground must be ransac or patchwork")
    objects = cropped[~mask, :3]
    boxes = cluster_boxes(objects, dbscan(objects, eps, min_points)) if len(objects) else []
    return {"plane": plane, "ground": mask, "keep": keep, "boxes": boxes}
