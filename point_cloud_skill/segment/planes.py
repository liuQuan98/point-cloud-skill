"""Seeded plane extraction.

A numpy RANSAC with our own seeded sampling: each round draws ``plane_hypotheses`` one-point-plus-normal
hypotheses from low-curvature pool voxels, scores them on a seeded random subsample, refines the best by PCA, and
splits its inliers into connected in-plane components. Components with at least ``plane_min_area_m2`` occupied area
become plane candidates and are masked (never discarded) from later clustering. Planes carry no semantic name; the
stats report orientation and area only.

Open3D's ``segment_plane`` is not used: it is multi-threaded and its output is not guaranteed identical across runs,
which the determinism acceptance forbids.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from point_cloud_skill.segment.features import connected_components
from point_cloud_skill.segment.params import ProposalParams


@dataclass(frozen=True)
class PlaneResult:
    """``labels``: int64[V] plane index per voxel (-1 = not a plane). ``models``: float64[P,4] ``(nx, ny, nz, d)``
    with ``n . x + d = 0`` (unit ``n``, canonical sign). ``areas``: float64[P] occupied in-plane area, m^2."""

    labels: np.ndarray
    models: np.ndarray
    areas: np.ndarray


def _basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _fit(p: np.ndarray) -> tuple[np.ndarray, float]:
    c = p.mean(axis=0)
    q = p - c
    w, v = np.linalg.eigh(q.T @ q)
    n = v[:, 0]
    for d in (2, 1, 0):
        if abs(n[d]) > 1e-9:
            n = n if n[d] > 0 else -n
            break
    return n, float(-n @ c)


def _components_2d(p2: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """In-plane 8-connected occupancy components. Returns (component label per point, occupied cell count per
    component)."""
    k = np.floor(p2 / cell).astype(np.int64)
    keys, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    lo = keys.min(axis=0) - 1
    kk = keys - lo
    dims = kk.max(axis=0) + 2
    code = kk[:, 0] * dims[1] + kk[:, 1]
    edges = []
    for dx, dy in ((0, 1), (1, -1), (1, 0), (1, 1)):
        nc = code + dx * dims[1] + dy
        pos = np.minimum(np.searchsorted(code, nc), len(code) - 1)
        hit = code[pos] == nc
        edges.append(np.column_stack([np.nonzero(hit)[0], pos[hit]]))
    cl = connected_components(len(keys), np.concatenate(edges))
    cells = np.bincount(cl)
    return cl[inv], cells


def extract_planes(cen: np.ndarray, normals: np.ndarray, curv: np.ndarray, edges: np.ndarray,
                   p: ProposalParams, seed: int) -> PlaneResult:
    """Extract planes from voxel centroids ``cen`` (float64[V,3], metres) with unsigned unit ``normals`` and
    surface variation ``curv``. ``edges`` is the voxel adjacency (int64[E,2]). Deterministic for a given ``seed``."""
    v = len(cen)
    labels = np.full(v, -1, np.int64)
    models: list[np.ndarray] = []
    areas: list[float] = []
    if v < 3:
        return PlaneResult(labels, np.zeros((0, 4)), np.zeros(0))
    rng = np.random.default_rng([int(seed), 0x504C414E])   # "PLAN"
    cos_t = np.cos(np.deg2rad(p.plane_angle_deg))
    pool = np.ones(v, bool)
    no_seed = np.zeros(v, bool)
    # CSR adjacency for border dilation
    und = np.concatenate([edges, edges[:, ::-1]]) if len(edges) else np.zeros((0, 2), np.int64)
    order = np.argsort(und[:, 0], kind="stable")
    nbr = und[order, 1]
    start = np.searchsorted(und[order, 0], np.arange(v + 1))
    failures = 0
    min_cells = p.plane_min_area_m2 / (p.plane_area_cell_m ** 2)
    while len(models) < p.plane_max and failures < p.plane_max_failures:
        cand = np.nonzero(pool & ~no_seed)[0]
        seeds = cand[curv[cand] <= p.plane_seed_curv_max]
        if len(seeds) < 3 or len(cand) < 3:
            break
        hyp = rng.choice(seeds, size=min(p.plane_hypotheses, len(seeds)), replace=False)
        ev = cand if len(cand) <= p.plane_eval_sample else rng.choice(cand, size=p.plane_eval_sample, replace=False)
        hn = normals[hyp]                                   # [H,3]
        hd = -np.einsum("hi,hi->h", hn, cen[hyp])
        dist = np.abs(cen[ev] @ hn.T + hd)                  # [S,H]
        agree = np.abs(normals[ev] @ hn.T) >= cos_t
        score = ((dist <= p.plane_dist_m) & agree).sum(axis=0)
        best = int(np.argmax(score))
        n, d = hn[best], hd[best]
        pidx = np.nonzero(pool)[0]
        inl = pidx
        for _ in range(2):                                  # refine: inliers -> PCA fit -> inliers
            m = (np.abs(cen[pidx] @ n + d) <= p.plane_dist_m) & (np.abs(normals[pidx] @ n) >= cos_t)
            inl = pidx[m]
            if len(inl) < 3:
                break
            n, d = _fit(cen[inl])
        accepted = False
        if len(inl) >= 3:
            u, w = _basis(n)
            p2 = np.column_stack([cen[inl] @ u, cen[inl] @ w])
            comp, cells = _components_2d(p2, p.plane_area_cell_m)
            for c in np.argsort(-cells, kind="stable"):
                if cells[c] < min_cells:
                    break
                members = inl[comp == c]
                members = _dilate(members, pool, labels, cen, n, d, nbr, start, p)
                labels[members] = len(models)
                pool[members] = False
                models.append(np.array([n[0], n[1], n[2], d]))
                areas.append(float(cells[c]) * p.plane_area_cell_m ** 2)
                accepted = True
                if len(models) >= p.plane_max:
                    break
        if accepted:
            failures = 0
        else:
            failures += 1
            no_seed[inl] = True
            no_seed[hyp[best]] = True
    return PlaneResult(labels, np.array(models).reshape(-1, 4), np.array(areas))


def _dilate(members: np.ndarray, pool: np.ndarray, labels: np.ndarray, cen: np.ndarray, n: np.ndarray, d: float,
            nbr: np.ndarray, start: np.ndarray, p: ProposalParams) -> np.ndarray:
    """Add up to ``plane_edge_rings`` adjacency rings of pool voxels within ``plane_dist_m`` of the plane (normal
    ignored: normals are unreliable at plane borders)."""
    inside = np.zeros(len(pool), bool)
    inside[members] = True
    front = members
    for _ in range(p.plane_edge_rings):
        if len(front) == 0:
            break
        lens = start[front + 1] - start[front]
        idx = np.repeat(start[front], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        cand = np.unique(nbr[idx])
        cand = cand[pool[cand] & ~inside[cand] & (labels[cand] < 0)]
        cand = cand[np.abs(cen[cand] @ n + d) <= p.plane_dist_m]
        inside[cand] = True
        front = cand
    return np.nonzero(inside)[0]
