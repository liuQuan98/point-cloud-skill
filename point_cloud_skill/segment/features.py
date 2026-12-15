"""Voxel grid, voxel adjacency, PCA normals and CIELAB colour for the proposal pipeline.

All positions are ``world`` frame metres (float64). Nothing here is stochastic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

#: The 13 lexicographically positive offsets of the 26-neighbourhood (each undirected edge found once).
_HALF_OFFSETS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                          if (dx, dy, dz) > (0, 0, 0)], dtype=np.int64)


@dataclass(frozen=True)
class VoxelGrid:
    """Points grouped on a world-origin-aligned grid of edge ``voxel_m``.

    - ``point_voxel``: int64[M], voxel index of each processed point (same order as the input points).
    - ``keys``: int64[V,3] integer voxel coordinates ``floor(xyz / voxel_m)``, sorted lexicographically.
    - ``centroid``: float64[V,3] mean position of each voxel's points (metres).
    - ``count``: int64[V] points per voxel.
    - ``rgb``: float64[V,3] mean sensor colour (0-255) or None.
    - ``lab_spread``: float64[V] RMS CIELAB distance of the voxel's point colours to their mean (0 for one point),
      or None without colour.
    """

    voxel_m: float
    point_voxel: np.ndarray
    keys: np.ndarray
    centroid: np.ndarray
    count: np.ndarray
    rgb: np.ndarray | None
    lab_spread: np.ndarray | None = None

    @property
    def n(self) -> int:
        """Number of voxels."""
        return int(self.keys.shape[0])


def voxelize(xyz: np.ndarray, rgb: np.ndarray | None, voxel_m: float) -> VoxelGrid:
    """Group ``xyz`` (float64[M,3], metres) into voxels of edge ``voxel_m``. Deterministic; the grid origin is the
    world origin, so the grid does not move when unrelated points are deleted."""
    if xyz.shape[0] == 0:
        z = np.zeros((0, 3))
        return VoxelGrid(voxel_m, np.zeros(0, np.int64), np.zeros((0, 3), np.int64), z, np.zeros(0, np.int64),
                         None if rgb is None else z)
    k = np.floor(xyz / voxel_m).astype(np.int64)
    keys, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.reshape(-1).astype(np.int64)
    count = np.bincount(inv, minlength=len(keys)).astype(np.int64)
    cen = np.column_stack([np.bincount(inv, weights=xyz[:, d], minlength=len(keys)) for d in range(3)])
    cen /= count[:, None]
    col = spread = None
    if rgb is not None:
        rf = rgb.astype(np.float64)
        col = np.column_stack([np.bincount(inv, weights=rf[:, d], minlength=len(keys)) for d in range(3)])
        col /= count[:, None]
        lab = rgb_to_lab(rf)
        lab_mean = np.column_stack([np.bincount(inv, weights=lab[:, d], minlength=len(keys))
                                    for d in range(3)]) / count[:, None]
        sq = np.bincount(inv, weights=np.sum((lab - lab_mean[inv]) ** 2, axis=1), minlength=len(keys))
        spread = np.sqrt(sq / count)
    return VoxelGrid(voxel_m, inv, keys, cen, count, col, spread)


def voxel_edges(keys: np.ndarray) -> np.ndarray:
    """Undirected 26-neighbourhood edges between occupied voxels: int64[E,2] with ``i < j``, sorted. ``keys`` are
    the sorted integer voxel coordinates from :func:`voxelize`."""
    if len(keys) < 2:
        return np.zeros((0, 2), np.int64)
    lo = keys.min(axis=0) - 1
    k = keys - lo
    dims = k.max(axis=0) + 2
    code = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]   # monotone in lexicographic key order
    out = []
    for off in _HALF_OFFSETS:
        nc = code + (off[0] * dims[1] + off[1]) * dims[2] + off[2]
        pos = np.searchsorted(code, nc)
        pos[pos >= len(code)] = len(code) - 1
        hit = code[pos] == nc
        i = np.nonzero(hit)[0]
        j = pos[hit]
        out.append(np.column_stack([np.minimum(i, j), np.maximum(i, j)]))
    e = np.concatenate(out)
    order = np.lexsort((e[:, 1], e[:, 0]))
    return e[order]


def knn_edges(points: np.ndarray, k: int, max_m: float) -> np.ndarray:
    """Symmetric k-nearest-neighbour edges (int64[E,2], ``i < j``, sorted, unique) between ``points``
    (float64[V,3], metres) no longer than ``max_m``. Makes the voxel graph density-adaptive: where the sampling is
    sparser than the voxel grid, 26-adjacency fragments surfaces, while kNN links bridge the gaps (up to
    ``max_m``)."""
    n = len(points)
    if n < 2 or k <= 0:
        return np.zeros((0, 2), np.int64)
    kk = min(k + 1, n)
    d, idx = cKDTree(points).query(points, k=kk, distance_upper_bound=max_m, workers=-1)
    i = np.repeat(np.arange(n), kk - 1)
    j = idx[:, 1:].reshape(-1)
    ok = np.isfinite(d[:, 1:].reshape(-1)) & (j < n) & (j != i)
    i, j = i[ok], j[ok]
    return _unique_edges(np.minimum(i, j), np.maximum(i, j), n)


def graph_edges(keys: np.ndarray, points: np.ndarray, k: int, max_m: float) -> np.ndarray:
    """The proposal voxel graph: 26-neighbourhood voxel adjacency united with :func:`knn_edges` (``k``, ``max_m``).
    int64[E,2], ``i < j``, sorted, unique."""
    a = voxel_edges(keys)
    b = knn_edges(points, k, max_m)
    if len(b) == 0:
        return a
    e = np.concatenate([a, b])
    return _unique_edges(e[:, 0], e[:, 1], len(points))


def _unique_edges(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Unique ``(i, j)`` rows (``i < j < n``) sorted lexicographically, via a 1-D int64 code."""
    if len(i) == 0:
        return np.zeros((0, 2), np.int64)
    code = np.unique(i.astype(np.int64) * n + j.astype(np.int64))
    return np.column_stack([code // n, code % n])


def pca_normals(points: np.ndarray, k: int, chunk: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and surface variation of ``points`` (float64[V,3], metres) by PCA over the ``k`` nearest
    neighbours (the point included). Returns ``(normals float64[V,3], curvature float64[V])`` where curvature is
    ``lambda_min / (lambda_0 + lambda_1 + lambda_2)`` in ``[0, 1/3]``. Normal signs are canonical
    (see :func:`canonical_sign`); comparisons downstream are unsigned."""
    n = len(points)
    normals = np.zeros((n, 3))
    curv = np.zeros(n)
    if n == 0:
        return normals, curv
    if n < 3:
        normals[:, 2] = 1.0
        return normals, curv
    kk = min(k, n)
    tree = cKDTree(points)
    for s in range(0, n, chunk):
        q = points[s:s + chunk]
        _, idx = tree.query(q, k=kk, workers=-1)
        nb = points[idx]                                   # [c,k,3]
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", nb, nb) / kk
        w, v = np.linalg.eigh(cov)                         # ascending eigenvalues
        normals[s:s + chunk] = v[:, :, 0]
        tot = w.sum(axis=1)
        curv[s:s + chunk] = np.where(tot > 0, w[:, 0] / np.where(tot > 0, tot, 1.0), 0.0)
    return canonical_sign(normals), np.clip(curv, 0.0, None)


def canonical_sign(n: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Flip unit vectors (float[...,3]) so the first component with ``|c| > eps`` in the order z, y, x is positive.
    Deterministic; used for every reported normal."""
    n = np.array(n, dtype=np.float64, copy=True)
    flat = n.reshape(-1, 3)
    sign = np.ones(len(flat))
    decided = np.zeros(len(flat), bool)
    for d in (2, 1, 0):
        c = flat[:, d]
        m = ~decided & (np.abs(c) > eps)
        sign[m] = np.where(c[m] < 0, -1.0, 1.0)
        decided |= m
    flat *= sign[:, None]
    return n


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255, float or uint8, [...,3]) to CIELAB (D65 white), float64 [...,3]."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    d = 6.0 / 29.0
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def connected_components(n: int, edges: np.ndarray) -> np.ndarray:
    """Connected-component labels (int64[n]) of an undirected graph on ``n`` nodes with int64[E,2] ``edges``.
    Labels are canonical: components are numbered in order of their smallest node index."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as _cc

    if n == 0:
        return np.zeros(0, np.int64)
    if len(edges) == 0:
        return np.arange(n, dtype=np.int64)
    g = coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    _, lab = _cc(g, directed=False)
    return canonical_labels(lab)


def canonical_labels(lab: np.ndarray) -> np.ndarray:
    """Renumber non-negative labels 0..L-1 in order of first occurrence; negative labels stay -1."""
    lab = np.asarray(lab, dtype=np.int64)
    out = np.full(lab.shape, -1, np.int64)
    m = lab >= 0
    if not m.any():
        return out
    u, first, inv = np.unique(lab[m], return_index=True, return_inverse=True)
    rank = np.empty(len(u), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(u))
    out[m] = rank[inv.reshape(-1)]
    return out
