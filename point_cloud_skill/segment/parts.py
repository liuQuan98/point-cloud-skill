"""Flush parts of plane candidates: wall-mounted and coplanar objects.

A board, picture, panel or closed door can sit in its wall's plane within the plane inlier distance
(the S3DIS ``office_19`` whiteboard is about 1.6 cm proud of the wall, with nearly the wall's colour), so it ends up
inside the wall's plane candidate at every scale. This module splits a vertical plane candidate into regions bounded
by relief or colour edges and keeps the compact ones as the plane's children (level ``"plane_part"``). It never
reads GT and is deterministic (no random step).

Per vertical plane candidate (``world`` metres, plane model ``n . x + d = 0``):

1. In-plane raster. Points are projected onto the plane axes (``u`` horizontal, ``w`` up the plane) and binned
   into ``part_cell_m`` cells. Each cell holds the mean signed offset ``h = n . x + d`` and the mean CIELAB colour.
   Features are normalised: ``h / part_h_scale_m`` and ``Lab / part_color_de``.
2. Local smoothing. A normalised Gaussian (``part_smooth_cells``) fills one-cell holes and suppresses noise. Only
   local differences are used from here on, so a bent or bowed wall (a global plane fit is off by +-1 cm across a
   room) does not hide a part whose edge steps by a few millimetres.
3. Edge strength ``g``: per cell, the largest central-difference magnitude (both raster axes) of the feature
   vector, in normalised units per cell.
4. Over-segmentation. Connected low-edge areas (``g < part_seed_grad``, at least ``part_seed_min_cells``) seed a
   watershed (``scipy.ndimage.watershed_ift``) on ``g``, so region borders follow the relief and colour edges.
5. Region merging. Adjacent regions merge greedily, cheapest first, while both their mean features are close
   (distance <= ``part_merge``) and the edge strength along their shared border is weak (mean at most
   ``part_boundary_grad``). Comparing region means (not neighbouring cells) stops leaks through a gradual stretch of a part's edge.
6. Selection. Each region's core is the largest component of its morphological opening (``part_open_cells``), so
   thin bridges along the plane border are cut. A core becomes a child if its raster area (unsampled one-cell
   holes included) is at least
   ``part_min_area_m2``, both sides of its in-plane bounding box are at least ``part_min_side_m``, it fills at least
   ``part_min_fill`` of that box (rectangle-ish), and it holds at most ``part_max_frac`` of the plane's points.

Children are disjoint subsets of their plane (not a partition: the background wall is usually above
``part_max_frac`` or not compact, and points outside cores stay in the parent only). ``part_max_frac = 0``
disables the step.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from point_cloud_skill.segment.params import ProposalParams

_PAD = 2   # empty raster cells around the plane, so shifts never wrap onto data


@dataclass(frozen=True)
class PlaneParts:
    """Children of one plane: ``labels`` int64[M] part index per input point (-1 = in no part), ``areas`` float64[K]
    in-plane core raster area per part (m^2, one-cell holes included), ``sides`` float64[K,2] the core's in-plane
    bounding-box sides ``(along u, along w)`` in metres. Parts are numbered by point count descending, ties by the
    smallest input index."""

    labels: np.ndarray
    areas: np.ndarray
    sides: np.ndarray


def plane_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In-plane unit axes ``(u, w)`` for a plane with unit ``normal``: ``u`` is horizontal (``z x n``) and ``w = n x u``
    points up the plane. For a near-horizontal plane ``u`` falls back to ``x x n``."""
    n = np.asarray(normal, np.float64)
    u = np.cross([0.0, 0.0, 1.0], n)
    if np.linalg.norm(u) < 0.3:
        u = np.cross([1.0, 0.0, 0.0], n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _smooth(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    a = ndi.gaussian_filter(values, sigma, mode="constant")
    b = ndi.gaussian_filter(weight, sigma, mode="constant")
    return a / np.maximum(b, 1e-12)


class _Merger:
    """Greedy merging of adjacent watershed regions (deterministic: heap ties break on the label pair)."""

    def __init__(self, n: int, cnt: np.ndarray, fsum: np.ndarray, pairs: np.ndarray, merge: float,
                 boundary: float) -> None:
        self.parent = np.arange(n)
        self.cnt = cnt
        self.fsum = fsum                       # [n, F]
        self.merge_t = merge
        self.bound_t = boundary
        self.nbr: list[dict[int, tuple[int, float]]] = [dict() for _ in range(n)]
        if len(pairs):
            keys, inv, c = np.unique(pairs[:, :2].astype(np.int64), axis=0, return_inverse=True,
                                     return_counts=True)
            gsum = np.bincount(inv.reshape(-1), weights=pairs[:, 2], minlength=len(keys))
            for (a, b), cc, gg in zip(keys.tolist(), c.tolist(), gsum.tolist()):
                if cnt[a] <= 0 or cnt[b] <= 0:  # a region of empty cells only takes no part in the merge
                    continue
                self.nbr[a][b] = (cc, gg)
                self.nbr[b][a] = (cc, gg)
        self.alive = cnt > 0
        self.ver = np.zeros(n, np.int64)

    def cost(self, a: int, b: int) -> float:
        diff = self.fsum[a] / self.cnt[a] - self.fsum[b] / self.cnt[b]
        cc, gg = self.nbr[a][b]
        return max(float(np.sqrt(diff @ diff)) / self.merge_t, gg / cc / self.bound_t)

    def run(self) -> np.ndarray:
        heap = [(self.cost(a, b), a, b, 0, 0) for a in range(len(self.nbr)) for b in sorted(self.nbr[a])
                if a < b and self.alive[a] and self.alive[b]]
        heapq.heapify(heap)
        while heap:
            c, a, b, va, vb = heapq.heappop(heap)
            if c > 1.0:
                break
            if not (self.alive[a] and self.alive[b]) or va != self.ver[a] or vb != self.ver[b]:
                continue
            keep, gone = a, b                  # a < b
            self.parent[gone] = keep
            self.alive[gone] = False
            self.cnt[keep] += self.cnt[gone]
            self.fsum[keep] += self.fsum[gone]
            nk, ng = self.nbr[keep], self.nbr[gone]
            del nk[gone]
            del ng[keep]
            for x, (cc, gg) in ng.items():
                oc, og = nk.get(x, (0, 0.0))
                nk[x] = (oc + cc, og + gg)
                nx = self.nbr[x]
                del nx[gone]
                nx[keep] = nk[x]
            self.nbr[gone] = {}
            self.ver[keep] += 1
            self.ver[gone] += 1
            for x in sorted(nk):
                lo, hi = (keep, x) if keep < x else (x, keep)
                heapq.heappush(heap, (self.cost(lo, hi), lo, hi, int(self.ver[lo]), int(self.ver[hi])))
        root = self.parent.copy()
        while True:
            nr = root[root]
            if np.array_equal(nr, root):
                return root
            root = nr


def split_plane(xyz: np.ndarray, lab: np.ndarray | None, model: np.ndarray, p: ProposalParams) -> PlaneParts:
    """Flush parts of one plane candidate (see the module docstring). ``xyz``: float64[M,3] member positions,
    ``world`` metres; ``lab``: float64[M,3] CIELAB colours or None (relief only); ``model``: ``(nx, ny, nz, d)``.
    Deterministic."""
    m = len(xyz)
    none = PlaneParts(np.full(m, -1, np.int64), np.zeros(0), np.zeros((0, 2)))
    if m == 0 or p.part_max_frac <= 0:
        return none
    s = p.part_cell_m
    n, d = np.asarray(model[:3], np.float64), float(model[3])
    u, w = plane_axes(n)
    h = xyz @ n + d
    cu, cw = xyz @ u, xyz @ w
    iu = np.floor((cu - cu.min()) / s).astype(np.int64) + _PAD
    iw = np.floor((cw - cw.min()) / s).astype(np.int64) + _PAD
    shape = (int(iu.max()) + 1 + _PAD, int(iw.max()) + 1 + _PAD)
    if min(shape) - 2 * _PAD < 2:
        return none
    flat = iu * shape[1] + iw
    size = shape[0] * shape[1]
    cnt = np.bincount(flat, minlength=size).astype(np.float64).reshape(shape)
    occ = cnt > 0
    feats = [h / p.part_h_scale_m]
    if lab is not None:
        feats += [lab[:, k] / p.part_color_de for k in range(3)]
    F = np.stack([_smooth(np.bincount(flat, weights=f, minlength=size).reshape(shape), cnt, p.part_smooth_cells)
                  for f in feats])                                         # [C, A, B] normalised units
    sup = ndi.binary_dilation(occ)
    g = np.zeros(shape)
    for ax in (0, 1):
        fwd = np.roll(F, -1, axis=ax + 1)
        bwd = np.roll(F, 1, axis=ax + 1)
        ok = np.roll(sup, -1, axis=ax) & np.roll(sup, 1, axis=ax) & sup
        mag = np.sqrt(((fwd - bwd) ** 2).sum(axis=0)) / 2.0
        g = np.maximum(g, np.where(ok, mag, 0.0))
    # 2) seeds and watershed
    seeds, _ = ndi.label((g < p.part_seed_grad) & occ)
    big = np.bincount(seeds.reshape(-1)) >= p.part_seed_min_cells
    big[0] = False
    seeds, n_seeds = ndi.label(big[seeds])
    if n_seeds == 0:
        return none
    # cells off the support are flooded last (highest level), so seeds reach every occupied cell through the plane
    gq = np.clip(np.round(g * 1000.0), 0, 65534).astype(np.uint16)
    gq[~sup] = 65535
    reg = ndi.watershed_ift(gq, seeds.astype(np.int32)).astype(np.int64)
    reg[~sup | (reg < 0)] = 0          # labels also cover empty cells inside the support (holes), for the shapes
    # 3) region merge
    nr = n_seeds + 1
    lab_flat = reg.reshape(-1)
    w_flat = cnt.reshape(-1)
    rcnt = np.bincount(lab_flat, weights=w_flat, minlength=nr)
    fsum = np.stack([np.bincount(lab_flat, weights=(Fk.reshape(-1) * w_flat), minlength=nr) for Fk in F], axis=1)
    pairs = []
    for ax in (0, 1):
        nb = np.roll(reg, -1, axis=ax)
        gb = 0.5 * (g + np.roll(g, -1, axis=ax))
        mk = (reg > 0) & (nb > 0) & (reg != nb)
        pairs.append(np.column_stack([np.minimum(reg[mk], nb[mk]), np.maximum(reg[mk], nb[mk]), gb[mk]]))
    root = _Merger(nr, rcnt, fsum, np.concatenate(pairs), p.part_merge, p.part_boundary_grad).run()
    final = root[reg]
    final[reg == 0] = 0
    # 4) compact cores become parts
    pt_region = final.reshape(-1)[flat]
    k_open = int(p.part_open_cells)
    cell_area = s * s
    found: list[tuple[np.ndarray, float, tuple[float, float]]] = []
    objs = ndi.find_objects(final)
    for r, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        # region window, padded so the opening sees the region's border
        sl = tuple(slice(max(a.start - k_open - 1, 0), min(a.stop + k_open + 1, dim)) for a, dim in zip(sl, shape))
        cells = final[sl] == r
        if cells.sum() * cell_area < p.part_min_area_m2:
            continue
        core = cells
        if k_open > 0:
            opened = ndi.binary_opening(cells, iterations=k_open)
            cl, ncl = ndi.label(opened)
            if ncl == 0:
                continue
            counts = np.bincount(cl.reshape(-1))
            counts[0] = 0
            core = ndi.binary_dilation(cl == int(np.argmax(counts)), iterations=k_open) & cells
        area = float(core.sum()) * cell_area      # raster area; unsampled one-cell holes count (sparse sampling)
        if area < p.part_min_area_m2:
            continue
        ii, jj = np.nonzero(core)
        side_u = (ii.max() - ii.min() + 1) * s
        side_w = (jj.max() - jj.min() + 1) * s
        if min(side_u, side_w) < p.part_min_side_m or area / (side_u * side_w) < p.part_min_fill:
            continue
        full = np.zeros(shape, bool)
        full[sl] = core
        sel = full.reshape(-1)[flat] & (pt_region == r)
        n_sel = int(sel.sum())
        if n_sel == 0 or n_sel > p.part_max_frac * m:
            continue
        found.append((np.nonzero(sel)[0], area, (float(side_u), float(side_w))))
    if not found:
        return none
    order = sorted(range(len(found)), key=lambda k: (-len(found[k][0]), int(found[k][0][0])))
    labels = np.full(m, -1, np.int64)
    for i, k in enumerate(order):
        labels[found[k][0]] = i
    return PlaneParts(labels, np.array([found[k][1] for k in order]),
                      np.array([found[k][2] for k in order]).reshape(-1, 2))
