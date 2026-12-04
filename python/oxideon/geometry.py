"""
3D Point Cloud Processing and Geometric Deep Learning for Oxideon.
Includes PointNet feature encoder, Farthest Point Sampling (FPS), Chamfer Distance, and 3D geometric transformations.
Also includes registration and analysis tools: Umeyama alignment, point-to-point ICP,
voxel downsampling, PCA normal estimation, Earth Mover's distance, Hausdorff distance.
"""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from .oxideon import Tensor, from_numpy as _from_numpy
from .nn import Module, Linear


class PointNetEncoder(Module):
    """
    PointNet backbone for 3D point cloud feature extraction (Qi et al., CVPR 2017).
    Extracts permutation-invariant global feature representations via symmetric max-pooling.
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, global_dim: int = 128):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.global_dim = global_dim

        self.conv1 = Linear(in_channels, hidden_dim)
        self.conv2 = Linear(hidden_dim, hidden_dim)
        self.conv3 = Linear(hidden_dim, global_dim)

    def forward(self, points: Tensor) -> Tensor:
        """
        Args:
            points: Tensor of shape (B, N, C) or (N, C)
        Returns:
            global_feat: Tensor of shape (B, global_dim) or (global_dim,)
        """
        orig_shape = list(points.shape)
        single = False
        if len(orig_shape) == 2:
            pts_3d = points.unsqueeze(0)
            single = True
        elif len(orig_shape) == 3:
            pts_3d = points
        else:
            raise ValueError(f"PointNetEncoder expects 2D or 3D points, got shape {orig_shape}")

        B, N, C = pts_3d.shape
        if N == 0:
            res = np.zeros((B, self.global_dim), dtype=np.float32)
            if single:
                return _from_numpy(res.squeeze(0))
            return _from_numpy(res)

        h1 = self.conv1(pts_3d).relu()
        h2 = self.conv2(h1).relu()
        h3 = self.conv3(h2).relu()  # (B, N, global_dim)

        # Differentiable symmetric max pooling over point dimension (axis=1)
        h3_np = h3.to_numpy()
        max_idx = np.argmax(h3_np, axis=1, keepdims=True)
        mask = (np.arange(N)[None, :, None] == max_idx).astype(np.float32)
        mask /= np.maximum(np.sum(mask, axis=1, keepdims=True), 1.0)
        global_features = (h3 * _from_numpy(mask)).sum(dim=1)  # (B, global_dim)

        if single:
            return global_features.squeeze(0)
        return global_features


def farthest_point_sampling(points: Tensor, num_samples: int) -> Tensor:
    """
    Farthest Point Sampling (FPS) algorithm for uniform point cloud subsampling.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    pts = points.to_numpy()
    if pts.ndim != 2:
        raise ValueError(f"points must be 2D [N, D], got shape {pts.shape}")
    N, D = pts.shape
    if N == 0:
        raise ValueError("points cannot be empty")
    if num_samples >= N:
        return _from_numpy(np.arange(N, dtype=np.int64))

    selected = np.zeros(num_samples, dtype=np.int64)
    distances = np.full(N, np.inf, dtype=np.float32)

    selected[0] = 0
    curr_pt = pts[0]

    for i in range(1, num_samples):
        dist_to_curr = np.sum((pts - curr_pt) ** 2, axis=1)
        distances = np.minimum(distances, dist_to_curr)

        next_idx = np.argmax(distances)
        selected[i] = next_idx
        curr_pt = pts[next_idx]

    return _from_numpy(selected)


def chamfer_distance(p1: Tensor, p2: Tensor) -> Tensor:
    """
    Computes differentiable symmetric squared Chamfer Distance between two point clouds P1 (N, D) and P2 (M, D).
    CD(P1, P2) = (1/N) * sum_x min_y ||x - y||^2 + (1/M) * sum_y min_x ||y - x||^2
    """
    p1_np = p1.to_numpy()
    p2_np = p2.to_numpy()
    if p1_np.ndim != 2 or p2_np.ndim != 2:
        raise ValueError(f"Point clouds must be 2D, got {p1_np.shape} and {p2_np.shape}")
    if p1_np.shape[1] != p2_np.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {p1_np.shape[1]} vs {p2_np.shape[1]}")
    if len(p1_np) == 0 or len(p2_np) == 0:
        raise ValueError("Point clouds must contain at least 1 point")

    # nearest neighbours in row blocks (no dense [N, M] matrix), then gathers so autograd flows to both clouds
    idx_1to2 = _nn_indices(p1_np.astype(np.float64), p2_np.astype(np.float64))
    idx_2to1 = _nn_indices(p2_np.astype(np.float64), p1_np.astype(np.float64))

    p2_matched = p2.index_select(0, _from_numpy(idx_1to2.astype(np.int64)))  # (N, D)
    diff1 = p1 - p2_matched
    term1 = (diff1 * diff1).sum(dim=1).mean()

    p1_matched = p1.index_select(0, _from_numpy(idx_2to1.astype(np.int64)))  # (M, D)
    diff2 = p2 - p1_matched
    term2 = (diff2 * diff2).sum(dim=1).mean()

    return term1 + term2


def random_rotation_3d(points: Tensor, seed: Optional[int] = None) -> Tensor:
    """Applies a random 3D SO(3) rotation to a point cloud (N, 3)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=3)
    q = np.array([
        np.sqrt(1.0 - u[0]) * np.sin(2.0 * np.pi * u[1]),
        np.sqrt(1.0 - u[0]) * np.cos(2.0 * np.pi * u[1]),
        np.sqrt(u[0]) * np.sin(2.0 * np.pi * u[2]),
        np.sqrt(u[0]) * np.cos(2.0 * np.pi * u[2])
    ])
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    R = np.array([
        [1.0 - 2.0*(qy**2 + qz**2), 2.0*(qx*qy - qz*qw), 2.0*(qx*qz + qy*qw)],
        [2.0*(qx*qy + qz*qw), 1.0 - 2.0*(qx**2 + qz**2), 2.0*(qy*qz - qx*qw)],
        [2.0*(qx*qz - qy*qw), 2.0*(qy*qz + qx*qw), 1.0 - 2.0*(qx**2 + qy**2)]
    ], dtype=np.float64)
    if not isinstance(points, Tensor):
        points = _from_numpy(np.ascontiguousarray(np.asarray(points, dtype=np.float32)))
    # the rotation follows the points' dtype (a float32 R broke float64 clouds in matmul)
    R = R.astype(np.float64 if str(points.dtype) == "f64" else np.float32)
    return points.matmul(_from_numpy(np.ascontiguousarray(R.T)))


def _to_np(t: Any) -> np.ndarray:
    if isinstance(t, Tensor):
        return t.to_numpy()
    return np.asarray(t, dtype=np.float32)


def _check_cloud(p: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"{name} must be [N, 3], got shape {p.shape}")
    if len(p) == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be finite")
    return p


def umeyama(source: Any, target: Any, with_scale: bool = True) -> Tensor:
    """Least-squares rigid/similarity alignment of corresponded clouds (Umeyama)."""
    s = _check_cloud(_to_np(source), "source")
    t = _check_cloud(_to_np(target), "target")
    if s.shape != t.shape:
        raise ValueError(f"source/target shapes disagree: {s.shape} vs {t.shape}")
    if len(s) < 3:
        raise ValueError("need at least 3 correspondences")
    mu_s, mu_t = s.mean(axis=0), t.mean(axis=0)
    x, y = s - mu_s, t - mu_t
    var = float(np.mean(np.sum(x**2, axis=1)))
    if var < 1e-12:
        raise ValueError("source points are coincident")
    u, d, vt = np.linalg.svd((x.T @ y) / len(s))
    sm = np.eye(3)
    sm[2, 2] = float(np.linalg.det(vt.T @ u.T))
    r = vt.T @ sm @ u.T
    c = float(np.sum(d * np.diag(sm)) / var) if with_scale else 1.0
    mat = np.eye(4)
    mat[:3, :3] = c * r
    mat[:3, 3] = mu_t - c * (r @ mu_s)
    return _from_numpy(np.ascontiguousarray(mat.astype(np.float32)))


def _apply_transform(pts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return pts @ mat[:3, :3].T + mat[:3, 3][None, :]


def _sq_dists(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.maximum(
        0.0,
        np.sum(src**2, axis=1, keepdims=True) + np.sum(dst**2, axis=1, keepdims=True).T - 2.0 * src @ dst.T,
    )


def _row_blocks(n_rows: int, n_cols: int):
    step = max(1, (1 << 22) // max(n_cols, 1))  # ~32 MB of float64 per block
    for start in range(0, n_rows, step):
        yield slice(start, start + step)


def _nn_indices(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    out = np.empty(len(src), dtype=np.int64)
    for rows in _row_blocks(len(src), len(dst)):
        out[rows] = np.argmin(_sq_dists(src[rows], dst), axis=1)
    return out


def icp(
    source: Any,
    target: Any,
    max_iters: int = 50,
    tol: float = 1e-6,
    init: Optional[Any] = None,
    with_scale: bool = False,
) -> Dict[str, Any]:
    """Point-to-point ICP registration (brute-force NN, Umeyama step)."""
    s = _check_cloud(_to_np(source), "source")
    t = _check_cloud(_to_np(target), "target")
    if int(max_iters) < 1:
        raise ValueError("max_iters must be >= 1")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and >= 0")
    if init is None:
        mat = np.eye(4)
    else:
        mat = _to_np(init).astype(np.float64)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            raise ValueError("init must be finite [4, 4]")
        mat = mat.copy()
    prev, converged, it_done = np.inf, False, 0
    for it in range(int(max_iters)):
        s_tr = _apply_transform(s, mat)
        idx = _nn_indices(s_tr, t)
        delta = umeyama(s_tr, t[idx], with_scale).to_numpy().astype(np.float64)
        mat = delta @ mat
        resid = _apply_transform(s, mat) - t[_nn_indices(_apply_transform(s, mat), t)]
        rmse = float(np.sqrt(np.mean(np.sum(resid**2, axis=1))))
        it_done = it + 1
        if abs(prev - rmse) < float(tol):
            converged = True
            break
        prev = rmse
    s_fin = _apply_transform(s, mat)
    fin_idx = _nn_indices(s_fin, t)
    fin_rmse = float(np.sqrt(np.mean(np.sum((s_fin - t[fin_idx]) ** 2, axis=1))))
    return {
        "transform": _from_numpy(np.ascontiguousarray(mat.astype(np.float32))),
        "rmse": fin_rmse,
        "iterations": it_done,
        "converged": converged,
    }


def voxel_downsample(points: Any, voxel_size: float) -> Tensor:
    """Centroid per occupied voxel; rows ordered by sorted voxel index."""
    p = _check_cloud(_to_np(points), "points")
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    idx = np.floor(p / float(voxel_size)).astype(np.int64)
    _, inv = np.unique(idx, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    # one pass with bincount (a mask per voxel was O(voxels * N))
    counts = np.bincount(inv)
    centroids = np.stack([np.bincount(inv, weights=p[:, j]) for j in range(p.shape[1])], axis=1) / counts[:, None]
    return _from_numpy(np.ascontiguousarray(centroids.astype(np.float32)))


def estimate_normals(
    points: Any, k: int = 10, viewpoint: Optional[Any] = None
) -> Tensor:
    """PCA normals from k nearest neighbors (brute force, small clouds)."""
    p = _check_cloud(_to_np(points), "points")
    if int(k) < 3 or int(k) >= len(p):
        raise ValueError(f"need 3 <= k < N ({len(p)}), got {k}")
    if viewpoint is None:
        vp = None
    else:
        vp = _to_np(viewpoint).astype(np.float64).reshape(-1)
        if vp.shape != (3,) or not np.all(np.isfinite(vp)):
            raise ValueError("viewpoint must be 3 finite elements")
    k = int(k)
    d2 = np.sum(p**2, axis=1, keepdims=True) + np.sum(p**2, axis=1, keepdims=True).T - 2.0 * p @ p.T
    nbr = np.argpartition(np.maximum(d2, 0.0), kth=k, axis=1)[:, 1 : k + 1]
    normals = np.empty_like(p)
    for i in range(len(p)):
        q = p[nbr[i]] - p[nbr[i]].mean(axis=0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        n = vt[-1] / max(np.linalg.norm(vt[-1]), 1e-12)
        ref = np.array([0.0, 0.0, 1.0]) if vp is None else vp - p[i]
        if float(n @ ref) < 0:
            n = -n
        normals[i] = n
    return _from_numpy(np.ascontiguousarray(normals.astype(np.float32)))


def earth_mover_distance(p1: Any, p2: Any) -> float:
    """EMD between equal-size clouds = min-mean pairing distance (Hungarian)."""
    a = _check_cloud(_to_np(p1), "p1")
    b = _check_cloud(_to_np(p2), "p2")
    if a.shape != b.shape:
        raise ValueError(f"clouds must share shape for EMD: {a.shape} vs {b.shape}")
    from .vision.ops.tracking import linear_sum_assignment as _lsa

    d = np.sqrt(np.maximum(
        0.0,
        np.sum(a**2, axis=1, keepdims=True)
        + np.sum(b**2, axis=1, keepdims=True).T
        - 2.0 * a @ b.T,
    ))
    rows, cols = (v.to_numpy() for v in _lsa(d))
    return float(d[rows, cols].mean())


def hausdorff_distance(p1: Any, p2: Any) -> float:
    """Symmetric Hausdorff distance (max of directed max-min distances)."""
    a = _check_cloud(_to_np(p1), "p1")
    b = _check_cloud(_to_np(p2), "p2")
    ab = max(float(_sq_dists(a[r], b).min(axis=1).max()) for r in _row_blocks(len(a), len(b)))
    ba = max(float(_sq_dists(b[r], a).min(axis=1).max()) for r in _row_blocks(len(b), len(a)))
    return float(np.sqrt(max(ab, ba)))



class _KDNode:
    __slots__ = ("axis", "split", "left", "right", "indices")

    def __init__(self, axis: int, split: float, left: Any, right: Any, indices: Optional[np.ndarray] = None):
        self.axis = axis
        self.split = split
        self.left = left
        self.right = right
        self.indices = indices


class KDTree:
    """Euclidean KD-Tree for fast k-nearest-neighbor and radius spatial queries."""

    def __init__(self, points: Any, leaf_size: int = 16):
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] == 0:
            raise ValueError(f"KDTree expects non-empty 2D array, got {pts.shape}")
        self.data = np.ascontiguousarray(pts)
        self.n, self.d = self.data.shape
        self.leaf_size = max(1, int(leaf_size))
        self.root = self._build(np.arange(self.n, dtype=np.int64), 0)

    def _build(self, idx: np.ndarray, depth: int) -> _KDNode:
        if idx.size <= self.leaf_size:
            return _KDNode(-1, 0.0, None, None, idx)
        axis = depth % self.d
        vals = self.data[idx, axis]
        mid = idx.size // 2
        part = np.argpartition(vals, mid)
        ordered = idx[part]
        split = float(self.data[ordered[mid], axis])
        return _KDNode(
            axis,
            split,
            self._build(ordered[:mid], depth + 1),
            self._build(ordered[mid:], depth + 1),
        )

    def _query_one(self, pt: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        best_d2: List[float] = []
        best_i: List[int] = []

        def _visit(node: _KDNode) -> None:
            if node.indices is not None:
                diffs = self.data[node.indices] - pt
                d2s = np.sum(diffs * diffs, axis=1)
                for dist2, idx in zip(d2s.tolist(), node.indices.tolist()):
                    if len(best_d2) < k:
                        best_d2.append(dist2)
                        best_i.append(idx)
                    else:
                        worst = int(np.argmax(best_d2))
                        if dist2 < best_d2[worst]:
                            best_d2[worst] = dist2
                            best_i[worst] = idx
                return
            diff = float(pt[node.axis]) - node.split
            first, second = (node.left, node.right) if diff < 0.0 else (node.right, node.left)
            _visit(first)
            worst_d2 = max(best_d2) if len(best_d2) == k else float("inf")
            if diff * diff <= worst_d2:
                _visit(second)

        _visit(self.root)
        order = np.argsort(best_d2)
        return np.sqrt(np.array(best_d2)[order]), np.array(best_i, dtype=np.int64)[order]

    def query(self, x: Any, k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Finds `k` nearest neighbors returning `(distances, indices)`."""
        if k < 1 or k > self.n:
            raise ValueError(f"k must be in 1..={self.n}, got {k}")
        q = np.asarray(x, dtype=np.float64)
        single = q.ndim == 1
        pts = q[None, :] if single else q
        dists = np.empty((pts.shape[0], k), dtype=np.float64)
        idxs = np.empty((pts.shape[0], k), dtype=np.int64)
        for i, pt in enumerate(pts):
            d, ind = self._query_one(pt, k)
            dists[i], idxs[i] = d, ind
        if single:
            return (dists[0, 0], idxs[0, 0]) if k == 1 else (dists[0], idxs[0])
        return (dists[:, 0], idxs[:, 0]) if k == 1 else (dists, idxs)

    def query_ball_point(self, x: Any, r: float) -> List[int]:
        """Returns sorted indices of all points within Euclidean radius `r` of `x`."""
        pt = np.asarray(x, dtype=np.float64).reshape(-1)
        r2 = float(r) * float(r)
        found: List[int] = []

        def _visit(node: _KDNode) -> None:
            if node.indices is not None:
                diffs = self.data[node.indices] - pt
                d2s = np.sum(diffs * diffs, axis=1)
                for dist2, idx in zip(d2s.tolist(), node.indices.tolist()):
                    if dist2 <= r2:
                        found.append(idx)
                return
            diff = float(pt[node.axis]) - node.split
            first, second = (node.left, node.right) if diff < 0.0 else (node.right, node.left)
            _visit(first)
            if diff * diff <= r2:
                _visit(second)

        _visit(self.root)
        found.sort()
        return found
