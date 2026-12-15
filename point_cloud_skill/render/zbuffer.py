"""CPU z-buffer splatting: the reference ID and depth pass.

Pure, vectorised numpy; needs no GPU and no display, and is bit-identical across runs.

Splat rule: point ``i`` with continuous pixel position ``(u, v)`` (see :mod:`point_cloud_skill.render.cameras`) and splat
size ``s`` pixels covers pixel ``[x, y]`` iff its centre lies in the half-open square
``(u - s/2, u + s/2] x (v - s/2, v + s/2]``. For ``s = 1`` that is exactly the pixel ``floor(u), floor(v)`` that
contains the projection; for integer ``s`` it is an ``s x s`` block. Among the points covering a pixel the smallest
depth wins, ties go to the smaller point ID.
"""

from __future__ import annotations

import math

import numpy as np

from point_cloud_skill.contracts import Camera
from point_cloud_skill.render import cameras


def splat_range(c: np.ndarray, size_px: float) -> tuple[np.ndarray, np.ndarray]:
    """First and last (inclusive) pixel index covered along one axis by splats centred at ``c`` (continuous
    coordinates). Empty when ``last < first`` (only possible for ``size_px < 1``)."""
    half = size_px / 2.0
    first = np.floor(c - half - 0.5).astype(np.int64) + 1
    last = np.floor(c + half - 0.5).astype(np.int64)
    return first, last


def covers(uv: np.ndarray, size_px: float, px: np.ndarray) -> np.ndarray:
    """Whether splats centred at ``uv`` float[N,2] cover integer pixels ``px`` int[N,2] (elementwise)."""
    fx, lx = splat_range(uv[:, 0], size_px)
    fy, ly = splat_range(uv[:, 1], size_px)
    return (px[:, 0] >= fx) & (px[:, 0] <= lx) & (px[:, 1] >= fy) & (px[:, 1] <= ly)


def zbuffer(cam: Camera, xyz: np.ndarray, point_ids: np.ndarray, size_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Render square splats of the given points into an ID buffer and a depth buffer.

    - ``xyz``: float[M,3] world positions (metres) of the candidate points (already filtered by active/crop).
    - ``point_ids``: int64[M] their point IDs, **sorted ascending** (used for the tie-break).
    - ``size_px``: splat edge length in pixels (> 0).

    Returns ``(ids int64[H,W], depth float32[H,W])`` with -1 / +inf where nothing was hit. Points outside
    ``[near, far]`` are clipped. Ownership: the returned arrays are new and owned by the caller.
    """
    W, H = cam.width, cam.height
    ids_img = np.full(H * W, -1, dtype=np.int64)
    depth_img = np.full(H * W, np.inf, dtype=np.float32)
    if not size_px > 0 or not math.isfinite(size_px):
        raise ValueError(f"point size must be a positive finite number of pixels, got {size_px!r}")
    if len(point_ids) == 0:
        return ids_img.reshape(H, W), depth_img.reshape(H, W)
    uv, depth, _ = cameras.project(cam, xyz)
    keep = (depth >= cam.near) & (depth <= cam.far) & np.isfinite(uv).all(axis=1)
    half = size_px / 2.0
    keep &= (uv[:, 0] + half > 0) & (uv[:, 0] - half < W) & (uv[:, 1] + half > 0) & (uv[:, 1] - half < H)
    if not keep.any():
        return ids_img.reshape(H, W), depth_img.reshape(H, W)
    uv, depth, pid = uv[keep], depth[keep], np.asarray(point_ids, dtype=np.int64)[keep]
    # rank by (depth, id): ids are ascending, so a stable sort on depth breaks ties by the smaller ID
    order = np.argsort(depth, kind="stable")
    uv, depth, pid = uv[order], depth[order], pid[order]
    fx, lx = splat_range(uv[:, 0], size_px)
    fy, ly = splat_range(uv[:, 1], size_px)
    n_off = int(math.ceil(size_px)) + 1
    best = np.full(H * W, len(pid), dtype=np.int64)  # lowest rank per pixel; len(pid) = none
    rank = np.arange(len(pid), dtype=np.int64)
    for dy in range(n_off):
        y = fy + dy
        oky = (y <= ly) & (y >= 0) & (y < H)
        if not oky.any():
            continue
        for dx in range(n_off):
            x = fx + dx
            ok = oky & (x <= lx) & (x >= 0) & (x < W)
            if ok.any():
                np.minimum.at(best, y[ok] * W + x[ok], rank[ok])
    hit = best < len(pid)
    ids_img[hit] = pid[best[hit]]
    depth_img[hit] = depth[best[hit]].astype(np.float32)
    return ids_img.reshape(H, W), depth_img.reshape(H, W)
