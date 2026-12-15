"""Seeded growth with positive and negative seeds.

Reads a ``SceneState`` (never writes it). Positions are ``world`` frame metres. Deterministic: the only
stochastic step (the local plane extraction's RANSAC) is driven by ``seed``.

Algorithm (all on the active points only):

1. **Radius bound.** Keep the active points within ``max_radius_m`` (Euclidean) of the nearest active positive seed
   point. Everything below runs on that local region, so the result never leaves the ball union.
2. **Voxel graph.** Voxelize the region on the proposal grid (``voxel_m``) with the proposal voxel graph
   (26-neighbourhood plus kNN links, ``link_knn``), PCA normals (``normal_knn``) and CIELAB colour, as the proposal
   pipeline does (surfaces sampled more sparsely than ``link_max_m`` fragment, as in the proposals).
3. **Plane barriers.** Planes of at least ``plane_min_area_m2`` are extracted locally (the proposal pipeline's seeded
   RANSAC). A plane is a barrier unless at least ``grow_plane_seed_frac`` of the positive seed voxels lie on it, so
   growth from a chair stops at the floor and walls, while growth seeded on a floor stays on it.
4. **Edge criterion.** An edge ``i -> j`` can be crossed when
   ``(angle(n_i, n_j) / grow_angle_deg)^2 + (DeltaE(lab_i, lab_j) / grow_color_de)^2 <= 1`` (unsigned normals; the
   colour term only with colour). Voxels whose own points disagree in colour (RMS spread above ``fine_mix_de``) can be
   entered but do not propagate, as in the fine patches.
5. **Competing fronts.** Positive and negative seed voxels grow at once (multi-source Dijkstra over the accepted,
   directed edges). Edge cost is ``length * (1 + grow_w_score * score)``, so the boundary between the two fronts
   settles on normal and colour discontinuities rather than at the midpoint. A voxel belongs to the front that
   reaches it at the lowest cost; a voxel holding any negative seed point is negative.

The result is every active point of a positive voxel, plus the active positive seed points themselves, minus the
negative seed points: sorted unique int64 point IDs. It includes occluded points (growth is geometric, not
image-based); the caller reports ``PARTIAL_VISIBILITY``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from point_cloud_skill.segment.features import graph_edges, pca_normals, rgb_to_lab, voxelize
from point_cloud_skill.segment.params import ProposalParams
from point_cloud_skill.segment.planes import extract_planes


@dataclass(frozen=True)
class GrowParams:
    """Growth-only parameters (units in the names). Shared neighbourhood, colour-mixing and plane parameters come
    from :class:`ProposalParams` (``voxel_m``, ``normal_knn``, ``link_knn``, ``link_max_m``, ``fine_mix_de`` and
    ``plane_*``)."""

    grow_angle_deg: float = 60.0        # neighbour normal angle scale (unsigned)
    grow_color_de: float = 25.0         # neighbour colour distance scale (CIELAB Delta-E)
    grow_w_score: float = 4.0           # weight of the edge score in the front-competition cost
    grow_plane_seed_frac: float = 0.2   # a plane is passable when it holds this fraction of positive seed voxels
    grow_block_planes: bool = True      # planes not holding the seeds are barriers

    def to_dict(self) -> dict[str, Any]:
        """JSON form (all fields, resolved)."""
        return asdict(self)


def resolve_grow_params(params: dict[str, Any] | None) -> tuple[ProposalParams, GrowParams]:
    """Split ``params`` (names of :class:`ProposalParams` or :class:`GrowParams` fields) into both, defaults
    elsewhere. Unknown keys raise ``ValueError``."""
    params = dict(params or {})
    gnames = {f.name: f for f in fields(GrowParams)}
    g = {k: params.pop(k) for k in list(params) if k in gnames}
    p = ProposalParams.resolve(params)
    base = asdict(GrowParams())
    for k, v in g.items():
        t = type(base[k])
        base[k] = bool(v) if t is bool else t(v)
    return p, GrowParams(**base)


def _ids(a: np.ndarray | None, n: int, what: str) -> np.ndarray:
    if a is None:
        return np.zeros(0, np.int64)
    a = np.unique(np.asarray(a, dtype=np.int64).reshape(-1))
    if a.size and (a[0] < 0 or a[-1] >= n):
        raise ValueError(f"{what} point IDs out of range [0, {n})")
    return a


def grow_region(state: Any, seeds: np.ndarray, negative: np.ndarray | None, max_radius_m: float,
                params: dict[str, Any] | None = None, seed: int = 0) -> np.ndarray:
    """See the module docstring. ``seeds``/``negative``: point IDs (any order, duplicates allowed; inactive ones are
    ignored). Returns sorted unique int64 point IDs (empty when no positive seed is active). ``max_radius_m`` must be
    positive."""
    if not max_radius_m > 0:
        raise ValueError("max_radius_m must be positive")
    p, g = resolve_grow_params(params)
    xyz_all = np.asarray(state.xyz, dtype=np.float64)
    n = len(xyz_all)
    active = np.asarray(state.active, dtype=bool)
    pos = _ids(seeds, n, "seed")
    neg = _ids(negative, n, "negative")
    pos = pos[active[pos]]
    neg = neg[active[neg]]
    pos = np.setdiff1d(pos, neg, assume_unique=True)
    if pos.size == 0:
        return np.zeros(0, np.int64)

    # 1. radius bound around the positive seeds
    sp = xyz_all[pos]
    lo, hi = sp.min(axis=0) - max_radius_m, sp.max(axis=0) + max_radius_m
    cand = np.flatnonzero(active & np.all((xyz_all >= lo) & (xyz_all <= hi), axis=1))
    d, _ = cKDTree(sp).query(xyz_all[cand], k=1, distance_upper_bound=max_radius_m, workers=-1)
    region = cand[np.isfinite(d)]
    region = np.union1d(region, pos)            # seeds are always in (d = 0)
    xyz = xyz_all[region]
    rgb = None if state.rgb is None else np.asarray(state.rgb)[region]

    # 2. voxel graph
    vg = voxelize(xyz, rgb, p.voxel_m)
    nv = vg.n
    pv = vg.point_voxel
    is_pos_pt = np.isin(region, pos, assume_unique=True)
    is_neg_pt = np.isin(region, neg, assume_unique=True) if neg.size else np.zeros(len(region), bool)
    neg_v = np.zeros(nv, bool)
    neg_v[pv[is_neg_pt]] = True
    pos_v = np.zeros(nv, bool)
    pos_v[pv[is_pos_pt]] = True
    pos_v &= ~neg_v
    if nv == 1 or not pos_v.any():
        return _finish(region, pv, pos_v, pos, neg)
    edges = graph_edges(vg.keys, vg.centroid, p.link_knn, p.link_max_m)
    normals, curv = pca_normals(vg.centroid, p.normal_knn)
    lab = None if vg.rgb is None else rgb_to_lab(vg.rgb)

    # 3. plane barriers
    blocked = np.zeros(nv, bool)
    if g.grow_block_planes and len(edges):
        pr = extract_planes(vg.centroid, normals, curv, edges, p, seed)
        if len(pr.models):
            n_seed_v = int(pos_v.sum())
            on = np.bincount(pr.labels[pos_v & (pr.labels >= 0)], minlength=len(pr.models))
            passable = on >= max(1.0, g.grow_plane_seed_frac * n_seed_v)
            pl = pr.labels
            blocked = (pl >= 0) & ~passable[np.maximum(pl, 0)]
    blocked &= ~(pos_v | neg_v)

    # 4. edge criterion
    if len(edges) == 0:
        return _finish(region, pv, pos_v, pos, neg)
    a, b = edges[:, 0], edges[:, 1]
    cosang = np.clip(np.abs(np.einsum("ij,ij->i", normals[a], normals[b])), 0.0, 1.0)
    score = (np.rad2deg(np.arccos(cosang)) / g.grow_angle_deg) ** 2
    if lab is not None:
        score = score + (np.linalg.norm(lab[a] - lab[b], axis=1) / g.grow_color_de) ** 2
    ok = (score <= 1.0) & ~blocked[a] & ~blocked[b]
    length = np.maximum(np.linalg.norm(vg.centroid[a] - vg.centroid[b], axis=1), 1e-6)
    w = length * (1.0 + g.grow_w_score * score)
    mixed = (np.zeros(nv, bool) if vg.lab_spread is None else vg.lab_spread > p.fine_mix_de) & ~(pos_v | neg_v)
    src = np.concatenate([a[ok], b[ok]])
    dst = np.concatenate([b[ok], a[ok]])
    ww = np.concatenate([w[ok], w[ok]])
    keep = ~mixed[src]                        # mixed-colour voxels do not propagate
    graph = coo_matrix((ww[keep], (src[keep], dst[keep])), shape=(nv, nv)).tocsr()

    # 5. competing fronts
    sources = np.flatnonzero(pos_v | neg_v)
    _, _, owner = dijkstra(graph, directed=True, indices=sources, min_only=True, return_predecessors=True)
    reached = owner >= 0
    grown = np.zeros(nv, bool)
    grown[reached] = pos_v[owner[reached]]
    grown |= pos_v
    grown &= ~neg_v
    return _finish(region, pv, grown, pos, neg)


def _finish(region: np.ndarray, point_voxel: np.ndarray, voxel_in: np.ndarray, pos: np.ndarray,
            neg: np.ndarray) -> np.ndarray:
    out = np.union1d(region[voxel_in[point_voxel]], pos)
    if neg.size:
        out = np.setdiff1d(out, neg, assume_unique=True)
    return out.astype(np.int64)
