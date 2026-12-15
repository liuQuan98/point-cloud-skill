"""Proposal pipeline and public entry points.

Reads a ``SceneState`` (never writes it) and returns immutable, handle-free :class:`ProposalSet`
objects. Only active points are considered; inactive points are in no candidate. Points of plane candidates are
masked (not discarded) from the fine and coarse patches, so the ``planes`` primary set together with the ``fine``
patches (or the ``coarse`` ``merge_loose`` roots) partitions the active points. The exception:
object-sized plane parts (both in-plane sides <= ``part_object_max_side_m``, area <= ``part_object_max_area_m2``)
are also added to ``fine`` and to ``coarse`` (as primary roots), level ``"plane_part"``, so a flush board is
reachable at every scale; those points are then in a plane and in a part. Positions are ``world`` frame metres.

Pipeline (all deterministic; the only stochastic step, plane RANSAC, is driven by ``seed``):

1. voxelize active points on a world-aligned ``voxel_m`` grid; 26-neighbourhood voxel adjacency;
2. PCA normals and surface variation over the ``normal_knn`` nearest voxel centroids;
3. plane candidates (:mod:`point_cloud_skill.segment.planes`);
4. fine patches over non-plane voxels (:mod:`point_cloud_skill.segment.patches`) and their adjacency graph;
5. coarse levels ``merge_tight`` / ``merge_loose`` and ``components`` (:mod:`point_cloud_skill.segment.merge`);
6. plane parts: flush wall-mounted / coplanar objects (boards, panels,
   closed doors) inside vertical plane candidates; object-sized ones also join ``fine`` and ``coarse``.

Scales: ``planes`` (planes ``1..P`` by size, the primary set, then their ``plane_part`` children ``P+1..`` grouped by
parent; children are disjoint subsets of their plane), ``fine`` (flat: patches with the patch adjacency graph, plus
the object-sized plane parts, which have no adjacency rows), ``coarse`` (forest ``merge_loose -> merge_tight -> fine``
plus the object-sized plane parts as single roots; roots are the primary marks) and ``components`` (flat Euclidean
connected components of the non-plane points, plane parts not included; each contains whole ``merge_loose`` regions;
protocol v1.0-draft3).

Stage 2: ``region`` restriction (:func:`propose`, :func:`resolve_region`) runs the same pipeline on the active points
inside a box or point set; ``grow`` (:mod:`point_cloud_skill.segment.grow`) grows positive seeds against negative ones.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from point_cloud_skill.contracts import Box, canonical_json
from point_cloud_skill.segment.cache import ProposalCache
from point_cloud_skill.segment.features import (
    canonical_labels,
    connected_components,
    pca_normals,
    rgb_to_lab,
    graph_edges,
    voxelize,
)
from point_cloud_skill.segment.grow import grow_region
from point_cloud_skill.segment.merge import euclidean_components, merge_levels
from point_cloud_skill.segment.params import ALGORITHM, ALGORITHM_VERSION, ProposalParams
from point_cloud_skill.segment.parts import split_plane
from point_cloud_skill.segment.patches import grow_patches, patch_adjacency
from point_cloud_skill.segment.planes import extract_planes
from point_cloud_skill.segment.stats import group_stats, orientation_of
from point_cloud_skill.segment.types import (
    SCALES,
    Candidate,
    CandidateStats,
    ProposalSet,
    compute_membership_hash,
)


def cache_key(geometry_fingerprint: str, rgb_digest: str, algorithm: str, version: str, params: dict[str, Any],
              seed: int) -> str:
    """``sha256(canonical_json({geometry_fingerprint, rgb_digest, algorithm, version, params, seed}))`` hex
    (colour drives the fine patches, and the geometry
    fingerprint ignores it). ``params`` must be the fully resolved dict including ``scale`` and ``region``."""
    doc = {"geometry_fingerprint": geometry_fingerprint, "rgb_digest": rgb_digest, "algorithm": algorithm,
           "version": version, "params": params, "seed": int(seed)}
    return hashlib.sha256(canonical_json(doc).encode("ascii")).hexdigest()


def rgb_digest(state: Any) -> str:
    """sha256 hex of the scene's uint8 RGB array (C order), or ``"none"`` for a scene without colour."""
    rgb = getattr(state, "rgb", None)
    if rgb is None:
        return "none"
    return hashlib.sha256(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).hexdigest()


def _key_params(p: ProposalParams, scale: str, region: dict[str, Any] | None = None) -> dict[str, Any]:
    d = p.to_dict()
    d["scale"] = scale
    d["region"] = region
    return d


def resolve_region(state: Any, region: Box | dict | np.ndarray | None) -> tuple[dict[str, Any] | None,
                                                                                np.ndarray | None]:
    """Canonical key form and point mask of a ``region`` restriction.

    - ``None``: no restriction -> ``(None, None)``.
    - a ``Box`` (or its wire dict ``{"min", "max"}``), ``world`` metres, inclusive bounds: key
      ``{"box": {"min": [..], "max": [..]}}``; ``min > max`` on any axis raises ``ValueError``.
    - point IDs (int array-like): key ``{"ids_sha256": sha256 of the sorted unique little-endian int64 IDs,
      "n": count}``; IDs outside ``[0, N)`` raise ``ValueError``.

    The mask is bool[N] over all points (not yet intersected with ``active``)."""
    if region is None:
        return None, None
    xyz = np.asarray(state.xyz, dtype=np.float64)
    if isinstance(region, (Box, dict)):
        try:
            b = region if isinstance(region, Box) else Box.from_dict(dict(region))
        except (TypeError, ValueError) as e:
            raise ValueError(f"region box must be {{'min': [x, y, z], 'max': [x, y, z]}}: {e}") from None
        lo, hi = np.asarray(b.min, np.float64), np.asarray(b.max, np.float64)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(lo > hi):
            raise ValueError(f"region box needs finite min <= max, got {b.to_dict()}")
        mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
        return {"box": {"min": [float(v) for v in lo], "max": [float(v) for v in hi]}}, mask
    ids = np.unique(np.asarray(region, dtype=np.int64).reshape(-1))
    if ids.size and (ids[0] < 0 or ids[-1] >= len(xyz)):
        raise ValueError(f"region point IDs out of range [0, {len(xyz)})")
    mask = np.zeros(len(xyz), bool)
    mask[ids] = True
    digest = hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()
    return {"ids_sha256": digest, "n": int(ids.size)}, mask


class _RegionView:
    """Read-only view of a ``SceneState`` whose active mask is restricted to a region. ``geometry_fingerprint``
    stays the scene's: the region itself is part of the cache key params."""

    def __init__(self, state: Any, mask: np.ndarray) -> None:
        self.scene_id = getattr(state, "scene_id", None)
        self.xyz = state.xyz
        self.rgb = state.rgb
        self.active = np.asarray(state.active, dtype=bool) & mask
        self.geometry_fingerprint = state.geometry_fingerprint


@dataclass
class _Levels:
    """Intermediate labels of one pipeline run (voxel level unless noted)."""

    point_ids: np.ndarray        # int64[M] processed (active) point IDs, ascending
    xyz: np.ndarray              # float64[M,3]
    point_voxel: np.ndarray      # int64[M]
    plane_v: np.ndarray          # int64[V] plane label or -1
    plane_models: np.ndarray
    plane_areas: np.ndarray
    fine_v: np.ndarray           # int64[V] fine label or -1 (plane voxels)
    fine_adj: np.ndarray         # int64[K,3] (a, b, contact) fine labels
    tight_of_fine: np.ndarray
    loose_of_fine: np.ndarray
    comp_of_fine: np.ndarray
    n_voxels: int


def _run(state: Any, p: ProposalParams, seed: int) -> _Levels:
    ids = np.nonzero(np.asarray(state.active))[0].astype(np.int64)
    xyz = np.asarray(state.xyz, dtype=np.float64)[ids]
    rgb = None if state.rgb is None else np.asarray(state.rgb)[ids]
    vg = voxelize(xyz, rgb, p.voxel_m)
    edges = graph_edges(vg.keys, vg.centroid, p.link_knn, p.link_max_m)
    normals, curv = pca_normals(vg.centroid, p.normal_knn)
    lab = None if vg.rgb is None else rgb_to_lab(vg.rgb)
    pr = extract_planes(vg.centroid, normals, curv, edges, p, seed)
    plane_v = pr.labels.copy()
    nonplane, sub = _nonplane(plane_v, edges)
    mixed = None if vg.lab_spread is None else vg.lab_spread > p.fine_mix_de
    fine_s = grow_patches(vg.centroid[nonplane], normals[nonplane], curv[nonplane],
                          None if lab is None else lab[nonplane], sub, p,
                          None if mixed is None else mixed[nonplane])
    # patches still below fine_min_voxels have no non-plane neighbour: they are plane-border fragments, so each
    # joins the plane it touches most (ties: lowest plane label); untouched ones stay as patches
    fine_v = np.full(vg.n, -1, np.int64)
    fine_v[nonplane] = fine_s
    if len(fine_s) and len(edges):
        size = np.bincount(fine_s)
        a = np.concatenate([edges[:, 0], edges[:, 1]])
        b = np.concatenate([edges[:, 1], edges[:, 0]])
        m = (fine_v[a] >= 0) & (plane_v[b] >= 0)
        m[m] = size[fine_v[a[m]]] < p.fine_min_voxels
        if m.any():
            pairs, cnt = np.unique(np.column_stack([fine_v[a[m]], plane_v[b[m]]]), axis=0, return_counts=True)
            order = np.lexsort((pairs[:, 1], -cnt, pairs[:, 0]))
            pairs = pairs[order]
            first = np.ones(len(pairs), bool)
            first[1:] = pairs[1:, 0] != pairs[:-1, 0]
            target = np.full(len(size), -1, np.int64)
            target[pairs[first, 0]] = pairs[first, 1]
            moved = (fine_v >= 0) & (target[np.maximum(fine_v, 0)] >= 0)
            plane_v[moved] = target[fine_v[moved]]
            nonplane, sub = _nonplane(plane_v, edges)
            fine_s = canonical_labels(fine_v[nonplane])
    cen_s = vg.centroid[nonplane]
    lab_s = None if lab is None else lab[nonplane]
    adj = patch_adjacency(fine_s, sub)
    tight, loose = merge_levels(fine_s, cen_s, lab_s, adj, p)
    comp_s = euclidean_components(cen_s, sub, p.cc_radius_m)
    n_fine = int(fine_s.max()) + 1 if len(fine_s) else 0
    comp_of_fine = np.zeros(n_fine, np.int64)
    comp_of_fine[fine_s] = comp_s
    # guarantee nesting (loose regions inside one component): join components that share a loose region
    if n_fine:
        same = np.concatenate([_chain(comp_of_fine), _chain(loose)])
        comp_of_fine = connected_components(n_fine, same)
    fine_v = np.full(vg.n, -1, np.int64)
    fine_v[nonplane] = fine_s
    return _Levels(ids, xyz, vg.point_voxel, plane_v, pr.models, pr.areas, fine_v, adj, tight, loose,
                   comp_of_fine, vg.n)


def _nonplane(plane_v: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of non-plane voxels and the voxel edges among them in local indices."""
    nonplane = np.nonzero(plane_v < 0)[0]
    loc = np.full(len(plane_v), -1, np.int64)
    loc[nonplane] = np.arange(len(nonplane))
    sub = loc[edges] if len(edges) else np.zeros((0, 2), np.int64)
    sub = sub[(sub >= 0).all(axis=1)] if len(sub) else sub
    return nonplane, sub


def _chain(group: np.ndarray) -> np.ndarray:
    """Edges linking consecutive members of each group (so a CC over them joins each group)."""
    order = np.argsort(group, kind="stable")
    g = group[order]
    m = g[1:] == g[:-1]
    return np.column_stack([order[:-1][m], order[1:][m]])


def _groups(point_label: np.ndarray, point_ids: np.ndarray, n: int) -> list[np.ndarray]:
    """Sorted point IDs of each label 0..n-1."""
    order = np.argsort(point_label, kind="stable")
    sl = point_label[order]
    lo = np.searchsorted(sl, np.arange(n))
    hi = np.searchsorted(sl, np.arange(n), side="right")
    sid = point_ids[order]
    return [sid[lo[k]:hi[k]] for k in range(n)]


def _rank(groups: list[np.ndarray]) -> np.ndarray:
    """Order labels by size descending, then smallest point ID."""
    keys = [(-len(g), int(g[0]) if len(g) else 0) for g in groups]
    return np.array(sorted(range(len(groups)), key=lambda k: keys[k]), dtype=np.int64)


def _make_set(scale: str, fp: str, rgbd: str, p: ProposalParams, seed: int, cands: list[Candidate], primary: list[int],
              adjacency: np.ndarray, n_points: int, info: dict[str, Any],
              region: dict[str, Any] | None = None) -> ProposalSet:
    key = cache_key(fp, rgbd, ALGORITHM, ALGORITHM_VERSION, _key_params(p, scale, region), seed)
    header = {"algorithm": ALGORITHM, "version": ALGORITHM_VERSION, "scale": scale, "seed": int(seed),
              "geometry_fingerprint": fp, "cache_key": key}
    adjacency = np.asarray(adjacency, np.int64).reshape(-1, 3)
    mh = compute_membership_hash(header, tuple(cands), adjacency)
    return ProposalSet(cache_key=key, geometry_fingerprint=fp, algorithm=ALGORITHM, version=ALGORITHM_VERSION,
                       scale=scale, params=_key_params(p, scale, region), seed=int(seed), candidates=tuple(cands),
                       primary=tuple(primary), adjacency=adjacency, membership_hash=mh, n_points=n_points,
                       info=dict(info))


def _remap_adj(adj: np.ndarray, index_of_fine: np.ndarray) -> np.ndarray:
    if len(adj) == 0:
        return np.zeros((0, 3), np.int64)
    a, b = index_of_fine[adj[:, 0]], index_of_fine[adj[:, 1]]
    rows = np.column_stack([np.minimum(a, b), np.maximum(a, b), adj[:, 2]])
    return rows[np.lexsort((rows[:, 1], rows[:, 0]))]


def _build_sets(state: Any, p: ProposalParams, seed: int,
                region: dict[str, Any] | None = None) -> dict[str, ProposalSet]:
    lv = _run(state, p, seed)
    fp = state.geometry_fingerprint
    rgbd = rgb_digest(state)
    pid, xyz = lv.point_ids, lv.xyz
    m = len(pid)
    info = {"n_points": m, "n_voxels": lv.n_voxels, "n_planes": len(lv.plane_models),
            "n_fine": len(lv.tight_of_fine),
            "n_merge_tight": int(lv.tight_of_fine.max()) + 1 if len(lv.tight_of_fine) else 0,
            "n_merge_loose": int(lv.loose_of_fine.max()) + 1 if len(lv.loose_of_fine) else 0,
            "n_components": int(lv.comp_of_fine.max()) + 1 if len(lv.comp_of_fine) else 0}
    out: dict[str, ProposalSet] = {}

    # ---- planes
    plane_pt = lv.plane_v[lv.point_voxel]
    n_pl = len(lv.plane_models)
    groups = _groups(plane_pt, pid, n_pl)
    st = group_stats(xyz, plane_pt, n_pl)
    pl_stats = []
    for k in _rank(groups):
        mdl = lv.plane_models[k]
        pl_stats.append((k, CandidateStats(**{**st[k].__dict__, "area_m2": float(lv.plane_areas[k]),
                                               "orientation": orientation_of(mdl[:3]),
                                               "plane": tuple(map(float, mdl))})))
    # plane parts: flush wall-mounted / coplanar objects become children of vertical planes; the planes
    # keep indices 1..P (size order) and stay the primary set, the parts follow as P+1.. grouped by parent
    pos_of = np.full(len(state.xyz), -1, np.int64)
    pos_of[pid] = np.arange(m)
    rgb_all = None if state.rgb is None else np.asarray(state.rgb)
    parts: list[list[tuple[np.ndarray, float, bool]]] = []
    for k, s in pl_stats:
        found: list[tuple[np.ndarray, float, bool]] = []
        if s.orientation == "vertical" and p.part_max_frac > 0:
            ids_k = groups[k]
            lab_k = None if rgb_all is None else rgb_to_lab(rgb_all[ids_k])
            pp = split_plane(xyz[pos_of[ids_k]], lab_k, lv.plane_models[k], p)
            obj = (pp.sides.max(axis=1, initial=0.0) <= p.part_object_max_side_m) & \
                  (pp.areas <= p.part_object_max_area_m2)
            found = [(ids_k[pp.labels == j], float(pp.areas[j]), bool(obj[j])) for j in range(len(pp.areas))]
        parts.append(found)
    n_planes = len(pl_stats)
    next_idx = n_planes + 1
    cands = []
    part_cands = []
    obj_parts: list[tuple[np.ndarray, CandidateStats]] = []   # object-sized parts, also in fine and coarse
    for i, ((k, s), found) in enumerate(zip(pl_stats, parts)):
        kids = tuple(range(next_idx, next_idx + len(found)))
        cands.append(Candidate(i + 1, groups[k], None, kids, "plane", s))
        for ids_j, area, is_obj in found:
            sj = group_stats(xyz[pos_of[ids_j]], np.zeros(len(ids_j), np.int64), 1)[0]
            sj = CandidateStats(**{**sj.__dict__, "area_m2": area, "orientation": s.orientation, "plane": s.plane})
            part_cands.append(Candidate(next_idx, ids_j, i + 1, (), "plane_part", sj))
            if is_obj:
                obj_parts.append((ids_j, sj))
            next_idx += 1
    info["n_plane_parts"] = len(part_cands)
    info["n_object_parts"] = len(obj_parts)
    out["planes"] = _make_set("planes", fp, rgbd, p, seed, cands + part_cands, [c.index for c in cands],
                              np.zeros((0, 3)), m, info, region)

    # ---- fine
    fine_pt = lv.fine_v[lv.point_voxel]
    n_f = len(lv.tight_of_fine)
    fgroups = _groups(fine_pt, pid, n_f)
    fstats = group_stats(xyz, fine_pt, n_f)
    # object-sized plane parts join as extra fine candidates (level "plane_part", labels n_f..), ranked
    # with the patches; they hold plane points, so they overlap the planes set but no patch
    all_groups = fgroups + [ids for ids, _ in obj_parts]
    all_stats = fstats + [st_j for _, st_j in obj_parts]
    rank = _rank(all_groups)
    index_of_fine = np.zeros(n_f, np.int64)
    cands = []
    for i, k in enumerate(rank):
        if k < n_f:
            index_of_fine[k] = i + 1
        cands.append(Candidate(i + 1, all_groups[k], None, (), "fine" if k < n_f else "plane_part", all_stats[k]))
    out["fine"] = _make_set("fine", fp, rgbd, p, seed, cands, [c.index for c in cands],
                            _remap_adj(lv.fine_adj, index_of_fine), m, info, region)

    # ---- components (flat): Euclidean connected components of non-plane points
    comp_pt = np.where(fine_pt >= 0, lv.comp_of_fine[np.maximum(fine_pt, 0)], -1) if n_f else fine_pt
    n_c = int(lv.comp_of_fine.max()) + 1 if n_f else 0
    cgroups = _groups(comp_pt, pid, n_c)
    cstats = group_stats(xyz, comp_pt, n_c)
    cands = [Candidate(i + 1, cgroups[k], None, (), "components", cstats[k]) for i, k in enumerate(_rank(cgroups))]
    out["components"] = _make_set("components", fp, rgbd, p, seed, cands, [c.index for c in cands], np.zeros((0, 3)), m,
                                  info, region)

    # ---- coarse forest: merge_loose -> merge_tight -> fine (single-child chains collapsed into the coarser node)
    of_fine = {"merge_loose": lv.loose_of_fine, "merge_tight": lv.tight_of_fine,
               "fine": np.arange(n_f, dtype=np.int64)}
    names = ("merge_loose", "merge_tight", "fine")
    lvl_groups: dict[str, list[np.ndarray]] = {}
    lvl_stats: dict[str, list[CandidateStats]] = {}
    kids: dict[str, list[list[int]]] = {}
    for li, name in enumerate(names):
        lab_f = of_fine[name]
        n_l = int(lab_f.max()) + 1 if n_f else 0
        pt = np.where(fine_pt >= 0, lab_f[np.maximum(fine_pt, 0)], -1) if n_f else fine_pt  # n_f = 0: all planes
        lvl_groups[name] = fgroups if name == "fine" else _groups(pt, pid, n_l)
        lvl_stats[name] = fstats if name == "fine" else group_stats(xyz, pt, n_l)
        if name != "fine":
            nxt = of_fine[names[li + 1]]
            pairs = np.unique(np.column_stack([lab_f, nxt]), axis=0) if n_f else np.zeros((0, 2), np.int64)
            ch: list[list[int]] = [[] for _ in range(n_l)]
            for a, b in pairs.tolist():
                ch[a].append(b)
            kids[name] = ch
    for name in names[:-1]:
        nxt_name = names[names.index(name) + 1]
        g = lvl_groups[nxt_name]
        kids[name] = [sorted(c, key=lambda k: (-len(g[k]), int(g[k][0]))) for c in kids[name]]

    cands = []
    primary: list[int] = []
    rep_fine = np.zeros(n_f, np.int64)

    def add(level_i: int, label: int, parent: int | None) -> None:
        name = names[level_i]
        idx = len(cands) + 1
        cands.append(None)  # placeholder, filled below
        li, lab = level_i, label
        represented = [(li, lab)]
        while names[li] != "fine" and len(kids[names[li]][lab]) == 1:
            lab = kids[names[li]][lab][0]
            li += 1
            represented.append((li, lab))
        for rli, rlab in represented:
            if names[rli] == "merge_loose":
                primary.append(idx)
            if names[rli] == "fine":
                rep_fine[rlab] = idx
        child_idx: list[int] = []
        if names[li] != "fine":
            for c in kids[names[li]][lab]:
                child_idx.append(len(cands) + 1)
                add(li + 1, c, idx)
        cands[idx - 1] = Candidate(idx, lvl_groups[name][label], parent, tuple(child_idx), name,
                                   lvl_stats[name][label])

    # roots: merge_loose regions and the object-sized plane parts (single primary nodes, level "plane_part"),
    # by size descending, ties by the smallest point ID
    loose = lvl_groups["merge_loose"]
    root_keys = [(-len(g), int(g[0]), 0, r) for r, g in enumerate(loose)] + \
                [(-len(ids), int(ids[0]), 1, j) for j, (ids, _) in enumerate(obj_parts)]
    for _, _, is_part, r in sorted(root_keys):
        if is_part:
            idx = len(cands) + 1
            cands.append(Candidate(idx, obj_parts[r][0], None, (), "plane_part", obj_parts[r][1]))
            primary.append(idx)
        else:
            add(0, int(r), None)
    out["coarse"] = _make_set("coarse", fp, rgbd, p, seed, cands, sorted(primary), _remap_adj(lv.fine_adj, rep_fine), m,
                              info, region)
    return out


# in-process memo of the last pipeline runs: (scene_id, fingerprint, rgb digest, params, seed, region) -> sets
_MEMO: "OrderedDict[tuple, dict[str, ProposalSet]]" = OrderedDict()
_MEMO_SIZE = 2


def propose_all(state: Any, seed: int = 0, params: dict[str, Any] | ProposalParams | None = None,
                cache: ProposalCache | None = None,
                region: Box | dict | np.ndarray | None = None) -> dict[str, ProposalSet]:
    """Every scale from one pipeline run: ``{"planes", "fine", "coarse", "components"} -> ProposalSet``. With ``cache``,
    each set is looked up / stored under its own cache key (a corrupt entry raises ``ProposalCacheError``); sets
    loaded from the cache are also memoised in-process, so later calls without ``cache`` reuse them. ``region``
    restricts the run to the active points inside it (see :func:`propose`)."""
    p = ProposalParams.resolve(params)
    fp = state.geometry_fingerprint
    rgbd = rgb_digest(state)
    rkey, rmask = resolve_region(state, region)
    memo_key = (getattr(state, "scene_id", None), fp, rgbd, canonical_json(p.to_dict()), int(seed),
                canonical_json(rkey))
    if cache is not None:
        keys = {s: cache_key(fp, rgbd, ALGORITHM, ALGORITHM_VERSION, _key_params(p, s, rkey), seed) for s in SCALES}
        hits = {s: cache.get(k) for s, k in keys.items()}
        if all(v is not None for v in hits.values()):
            _MEMO[memo_key] = dict(hits)  # later uncached calls in this process reuse the loaded sets
            _MEMO.move_to_end(memo_key)
            while len(_MEMO) > _MEMO_SIZE:
                _MEMO.popitem(last=False)
            return hits  # type: ignore[return-value]
    sets = _MEMO.get(memo_key)
    if sets is None:
        view = state if rmask is None else _RegionView(state, rmask)
        sets = _build_sets(view, p, int(seed), rkey)
        _MEMO[memo_key] = sets
        while len(_MEMO) > _MEMO_SIZE:
            _MEMO.popitem(last=False)
    else:
        _MEMO.move_to_end(memo_key)
    if cache is not None:
        return {s: cache.get_or_compute(sets[s].cache_key, lambda s=s: sets[s]) for s in SCALES}
    return dict(sets)


def propose(state: Any, scale: str, region: Box | dict | np.ndarray | None = None, seed: int = 0,
            params: dict[str, Any] | ProposalParams | None = None,
            cache: ProposalCache | None = None) -> ProposalSet:
    """Label-free candidate point sets at ``scale`` (``"planes"``, ``"fine"``, ``"coarse"`` or ``"components"``) for
    the active points of ``state`` (a ``SceneState``; read only). Deterministic for the same geometry, colour, parameters, region and
    ``seed``.

    ``region`` restricts the whole pipeline to the active points inside it, for local zoom-ins: a ``Box`` (or its
    wire dict) in ``world`` metres with inclusive bounds, or point IDs (e.g. a selection's membership). Points
    outside the region are in no candidate, and planes, patches and merges are computed on the region alone (so a
    plane cut by the box may fall below ``plane_min_area_m2`` and become patches). The resolved region (see
    :func:`resolve_region`) is ``params["region"]`` and is part of the cache key; ``n_points`` counts the active
    points inside it. An empty region gives a set with no candidates.

    The returned set is handle-free; the caller registers it as ``ps:n`` and binds it to the current ``scene_rev``.
    With ``cache``, a stored set with the same cache key is reused (memberships verified on load) and new sets are
    stored."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}")
    return propose_all(state, seed=seed, params=params, cache=cache, region=region)[scale]


def children(ps: ProposalSet, cand_index: int) -> list[Candidate]:
    """Direct children of candidate ``cand_index`` (1-based ``k`` of ``ps:n/c:k``) from the set's hierarchy; an empty
    list if it has none. Raises ``KeyError`` for an index outside the set."""
    return ps.children_of(cand_index)


def grow(state: Any, seeds: np.ndarray, negative: np.ndarray | None, max_radius_m: float,
         params: dict[str, Any] | None = None, seed: int = 0) -> np.ndarray:
    """Seeded growth over the voxel graph from positive point IDs ``seeds``, competing with ``negative`` point IDs
    (or None), bounded by ``max_radius_m`` (metres, Euclidean from the nearest positive seed) and by normal, colour
    and plane-barrier criteria (:mod:`point_cloud_skill.segment.grow`). ``state`` is read only; ``params`` may override
    :class:`ProposalParams` and :class:`~point_cloud_skill.segment.grow.GrowParams` fields; ``seed`` drives the local
    plane RANSAC.

    Returns sorted unique int64 point IDs of active points, **including occluded ones** (the caller reports
    ``PARTIAL_VISIBILITY``). Active positive seeds are always included and negative seeds never. Empty when no
    positive seed is active."""
    return grow_region(state, seeds, negative, max_radius_m, params=params, seed=seed)
