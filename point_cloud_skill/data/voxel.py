"""Deterministic voxel downsampling that keeps original row indices."""

from __future__ import annotations

import numpy as np


def voxel_representatives(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    """Return the sorted original row indices of one representative point per occupied voxel.

    The grid is anchored at the world origin: point ``p`` falls in voxel ``floor(p / voxel_m)`` (float64), whose
    centre is ``(floor(p / voxel_m) + 0.5) * voxel_m``. The representative is the point nearest that centre
    (squared Euclidean distance in float64); exact ties go to the smallest original index. Deterministic and
    independent of point order. ``xyz`` is (N, 3) metres; ``voxel_m`` > 0 metres.
    """
    if not voxel_m > 0:
        raise ValueError(f"voxel_m must be > 0, got {voxel_m!r}")
    p = np.asarray(xyz, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cell = np.floor(p / voxel_m)
    centre = (cell + 0.5) * voxel_m
    d2 = np.einsum("ij,ij->i", p - centre, p - centre)
    q = cell.astype(np.int64)
    q -= q.min(axis=0)
    dims = q.max(axis=0) + 1
    if float(dims[0]) * float(dims[1]) * float(dims[2]) >= 2.0 ** 62:
        raise ValueError("voxel grid too large for int64 keys")
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    order = np.lexsort((np.arange(n), d2, key))
    ks = key[order]
    first = np.ones(n, dtype=bool)
    first[1:] = ks[1:] != ks[:-1]
    return np.sort(order[first]).astype(np.int64)
