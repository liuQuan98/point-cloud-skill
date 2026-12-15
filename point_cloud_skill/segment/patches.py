"""Fine patches: voxel-adjacency region growing over non-plane voxels.

Deterministic (no sampling). Growth criterion between adjacent voxels ``i, j``:
``score = (angle(n_i, n_j) / fine_angle_deg)^2 + (DeltaE(lab_i, lab_j) / fine_color_de)^2 <= 1`` with unsigned
normals, so colour is a soft cue that trades off against normal continuity (without colour only the angle term
applies). As in smoothness-constrained region growing, voxels with surface variation above ``fine_curv_max``
join an adjacent patch (best score up to ``fine_attach_max``) but never propagate it, which stops leaks across rounded
edges. The patch-level growth is the connected components of accepted edges among low-curvature voxels, which is
seed-order independent. Leftover voxels form their own components; tiny patches are absorbed by their most-connected
neighbour; non-planar patches whose AABB diagonal exceeds ``fine_max_extent_m`` are split by recursive median
bisection along their longest axis. Voxels whose own points disagree in colour (RMS CIELAB spread above
``fine_mix_de``, e.g. two touching objects sharing a voxel) never propagate a patch either; they join their best
neighbour last, so a shared voxel cannot bridge two differently coloured objects.
"""

from __future__ import annotations

import numpy as np

from point_cloud_skill.segment.features import canonical_labels, connected_components
from point_cloud_skill.segment.params import ProposalParams


def _score(normals: np.ndarray, lab: np.ndarray | None, e: np.ndarray, p: ProposalParams) -> np.ndarray:
    cosang = np.clip(np.abs(np.einsum("ij,ij->i", normals[e[:, 0]], normals[e[:, 1]])), 0.0, 1.0)
    s = (np.rad2deg(np.arccos(cosang)) / p.fine_angle_deg) ** 2
    if lab is not None:
        s = s + (np.linalg.norm(lab[e[:, 0]] - lab[e[:, 1]], axis=1) / p.fine_color_de) ** 2
    return s


def grow_patches(cen: np.ndarray, normals: np.ndarray, curv: np.ndarray, lab: np.ndarray | None,
                 edges: np.ndarray, p: ProposalParams, mixed: np.ndarray | None = None) -> np.ndarray:
    """Fine patch label per voxel (int64[V], canonical 0..L-1) for the voxels given (all non-plane). ``edges`` is the
    voxel graph among them (int64[E,2], local indices). ``mixed`` (bool[V] or None) flags voxels whose own points
    disagree in colour (likely two touching objects in one voxel): they never propagate a patch, and join their
    best-scoring labelled neighbour last."""
    v = len(cen)
    if v == 0:
        return np.zeros(0, np.int64)
    mixed = np.zeros(v, bool) if mixed is None else np.asarray(mixed, bool)
    score = _score(normals, lab, edges, p) if len(edges) else np.zeros(0)
    low = (curv <= p.fine_curv_max) & ~mixed
    ok = (score <= 1.0) & low[edges[:, 0]] & low[edges[:, 1]] if len(edges) else np.zeros(0, bool)
    cc = connected_components(v, edges[ok])
    lab_v = np.where(low, cc, -1)
    # a low-curvature voxel with no accepted edge is a singleton component: keep it (absorbed later if tiny)
    # attach high-curvature voxels to their best low-curvature neighbour (one pass, no propagation)
    _attach(lab_v, ~low & ~mixed, low, edges, score, p.fine_attach_max)
    # leftovers (not mixed): components among themselves over edges with score <= fine_attach_max
    rest = np.nonzero((lab_v < 0) & ~mixed)[0]
    _components_of(lab_v, rest, edges, score, p.fine_attach_max)
    # mixed voxels: join the best labelled neighbour; the rest form their own components
    if mixed.any():
        _attach(lab_v, mixed, lab_v >= 0, edges, score, np.inf)
        _components_of(lab_v, np.nonzero(lab_v < 0)[0], edges, score, np.inf)
    lab_v = canonical_labels(lab_v)
    lab_v = _absorb_small(lab_v, edges, p.fine_min_voxels)
    lab_v = _split_large(lab_v, cen, edges, p)
    return canonical_labels(lab_v)


def _attach(lab_v: np.ndarray, src: np.ndarray, dst: np.ndarray, edges: np.ndarray, score: np.ndarray,
            limit: float) -> None:
    """In place: each unlabelled ``src`` voxel takes the label of its lowest-score ``dst`` neighbour (ties: lowest
    neighbour index) if that score is at most ``limit``. One pass, no propagation."""
    if len(edges) == 0:
        return
    a, b = edges[:, 0], edges[:, 1]
    cand_v = np.concatenate([a, b])
    cand_n = np.concatenate([b, a])
    cand_s = np.concatenate([score, score])
    m = src[cand_v] & (lab_v[cand_v] < 0) & dst[cand_n] & (cand_s <= limit)
    cv, cn, cs = cand_v[m], cand_n[m], cand_s[m]
    if len(cv):
        order = np.lexsort((cn, cs, cv))
        cv, cn = cv[order], cn[order]
        first = np.ones(len(cv), bool)
        first[1:] = cv[1:] != cv[:-1]
        lab_v[cv[first]] = lab_v[cn[first]]


def _components_of(lab_v: np.ndarray, rest: np.ndarray, edges: np.ndarray, score: np.ndarray, limit: float) -> None:
    """In place: label voxels ``rest`` by connected components over edges among them with score <= ``limit``."""
    if len(rest) == 0:
        return
    loc = np.full(len(lab_v), -1, np.int64)
    loc[rest] = np.arange(len(rest))
    if len(edges):
        m = (loc[edges[:, 0]] >= 0) & (loc[edges[:, 1]] >= 0) & (score <= limit)
        re = loc[edges[m]]
    else:
        re = np.zeros((0, 2), np.int64)
    lab_v[rest] = connected_components(len(rest), re) + lab_v.max() + 1


def patch_adjacency(lab_v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Patch adjacency from voxel edges: int64[K,3] rows ``(a, b, contact)`` with ``a < b`` (labels), sorted, where
    ``contact`` counts adjacent voxel pairs across the two patches."""
    if len(edges) == 0:
        return np.zeros((0, 3), np.int64)
    la, lb = lab_v[edges[:, 0]], lab_v[edges[:, 1]]
    m = (la != lb) & (la >= 0) & (lb >= 0)
    pa, pb = np.minimum(la[m], lb[m]), np.maximum(la[m], lb[m])
    if len(pa) == 0:
        return np.zeros((0, 3), np.int64)
    pairs, cnt = np.unique(np.column_stack([pa, pb]), axis=0, return_counts=True)
    return np.column_stack([pairs, cnt]).astype(np.int64)


def _absorb_small(lab_v: np.ndarray, edges: np.ndarray, min_voxels: int) -> np.ndarray:
    for _ in range(3):
        size = np.bincount(lab_v)
        small = size < min_voxels
        if not small.any():
            break
        adj = patch_adjacency(lab_v, edges)
        if len(adj) == 0:
            break
        a = np.concatenate([adj[:, 0], adj[:, 1]])
        b = np.concatenate([adj[:, 1], adj[:, 0]])
        c = np.concatenate([adj[:, 2], adj[:, 2]])
        m = small[a]
        a, b, c = a[m], b[m], c[m]
        if len(a) == 0:
            break
        # most contact, then larger target, then lowest label
        order = np.lexsort((b, -size[b], -c, a))
        a, b = a[order], b[order]
        first = np.ones(len(a), bool)
        first[1:] = a[1:] != a[:-1]
        target = np.arange(len(size))
        src, dst = a[first], b[first]
        # avoid mutual small-small swaps: only merge into a larger patch or into a lower label of equal size
        keep = (size[dst] > size[src]) | ((size[dst] == size[src]) & (dst < src))
        target[src[keep]] = dst[keep]
        # resolve chains
        for _ in range(8):
            nt = target[target]
            if np.array_equal(nt, target):
                break
            target = nt
        lab_v = canonical_labels(target[lab_v])
    return lab_v


def _aabb_diag(p: np.ndarray) -> float:
    return float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))) if len(p) else 0.0


def _thickness(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    q = p - p.mean(axis=0)
    w = np.linalg.eigvalsh(q.T @ q / len(p))
    return float(np.sqrt(max(w[0], 0.0)))


def _split_large(lab_v: np.ndarray, cen: np.ndarray, edges: np.ndarray, p: ProposalParams) -> np.ndarray:
    lab_v = lab_v.copy()
    nxt = int(lab_v.max()) + 1 if len(lab_v) else 0
    order = np.argsort(lab_v, kind="stable")
    bounds = np.searchsorted(lab_v[order], np.arange(nxt + 1))
    groups = [order[bounds[k]:bounds[k + 1]] for k in range(nxt)]
    # local edge lookup: keep edges inside one patch
    same = lab_v[edges[:, 0]] == lab_v[edges[:, 1]] if len(edges) else np.zeros(0, bool)
    ein = edges[same]
    elab = lab_v[ein[:, 0]] if len(ein) else np.zeros(0, np.int64)
    eorder = np.argsort(elab, kind="stable")
    ein, elab = ein[eorder], elab[eorder]
    ebounds = np.searchsorted(elab, np.arange(nxt + 1))
    for k in range(nxt):
        g = groups[k]
        if _aabb_diag(cen[g]) <= p.fine_max_extent_m or _thickness(cen[g]) <= p.planar_thickness_m:
            continue
        pieces = _bisect(g, cen, ein[ebounds[k]:ebounds[k + 1]], p.fine_max_extent_m)
        for piece in pieces[1:]:
            lab_v[piece] = nxt
            nxt += 1
    return lab_v


def _bisect(g: np.ndarray, cen: np.ndarray, e: np.ndarray, max_extent: float) -> list[np.ndarray]:
    """Recursively split voxel set ``g`` (sorted indices) at the median of its longest AABB axis, then into
    adjacency-connected pieces, until each piece's AABB diagonal is at most ``max_extent``."""
    out: list[np.ndarray] = []
    stack = [(g, e)]
    while stack:
        gg, ee = stack.pop()
        pts = cen[gg]
        if _aabb_diag(pts) <= max_extent or len(gg) < 2:
            out.append(gg)
            continue
        ax = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        side = pts[:, ax] > np.median(pts[:, ax])
        if side.all() or not side.any():
            side = np.arange(len(gg)) >= len(gg) // 2
        loc = np.full(int(gg.max()) + 1, -1, np.int64)
        loc[gg] = np.arange(len(gg))
        le = loc[ee] if len(ee) else np.zeros((0, 2), np.int64)
        le = le[side[le[:, 0]] == side[le[:, 1]]] if len(le) else le
        cl = connected_components(len(gg), le)
        for c in range(int(cl.max()) + 1):
            sel = cl == c
            sub = gg[sel]
            keep = sel[le[:, 0]] if len(le) else np.zeros(0, bool)
            stack.append((sub, gg[le[keep]] if len(le) else np.zeros((0, 2), np.int64)))
    out.sort(key=lambda a: int(a[0]))
    return out
