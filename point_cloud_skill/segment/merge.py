"""Coarse levels: greedy merges of adjacent fine patches at two thresholds, plus Euclidean components.

Deterministic. Merge cost between adjacent regions ``a, b`` (recomputed after every merge):

``cost = coarse_w_color * DeltaE(mean_lab_a, mean_lab_b) / coarse_color_de
       + (1 - min(1, contact_ab / (coarse_contact_full * min(B_a, B_b))))``

where ``contact_ab`` counts adjacent voxel pairs between the regions and ``B_x`` is the total contact of region ``x``
with all other non-plane regions. Strongly attached parts of one object (a chair leg under its seat) have a high
contact ratio; objects that merely touch have a low one. The cheapest pair merges first (ties: lowest label pair)
while ``cost <= coarse_tight`` and the merged AABB diagonal stays within ``coarse_tight_max_extent_m`` (level
``merge_tight``), then the same continues up to ``coarse_loose`` / ``coarse_loose_max_extent_m`` (level
``merge_loose``). Levels nest by construction. ``components`` are Euclidean connected components of non-plane
voxels (radius ``cc_radius_m``, union voxel adjacency), which contain every merged region.
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.spatial import cKDTree

from point_cloud_skill.segment.features import canonical_labels, connected_components
from point_cloud_skill.segment.params import ProposalParams


class _Regions:
    def __init__(self, fine: np.ndarray, cen: np.ndarray, lab: np.ndarray | None, adj: np.ndarray,
                 p: ProposalParams) -> None:
        n = int(fine.max()) + 1 if len(fine) else 0
        self.p = p
        self.parent = np.arange(n)
        self.size = np.bincount(fine, minlength=n).astype(np.float64)
        self.lab_sum = (np.column_stack([np.bincount(fine, weights=lab[:, d], minlength=n) for d in range(3)])
                        if lab is not None else None)
        self.lo = np.full((n, 3), np.inf)
        self.hi = np.full((n, 3), -np.inf)
        np.minimum.at(self.lo, fine, cen)
        np.maximum.at(self.hi, fine, cen)
        self.nbr: list[dict[int, int]] = [dict() for _ in range(n)]
        for a, b, c in adj.tolist():
            self.nbr[a][b] = c
            self.nbr[b][a] = c
        self.bnd = np.array([sum(d.values()) for d in self.nbr], dtype=np.float64)
        self.ver = np.zeros(n, np.int64)
        self.alive = np.ones(n, bool)

    def cost(self, a: int, b: int) -> float:
        p = self.p
        c = self.nbr[a][b]
        denom = p.coarse_contact_full * max(min(self.bnd[a], self.bnd[b]), 1.0)
        cost = 1.0 - min(1.0, c / denom)
        if self.lab_sum is not None:
            de = float(np.linalg.norm(self.lab_sum[a] / self.size[a] - self.lab_sum[b] / self.size[b]))
            cost += p.coarse_w_color * de / p.coarse_color_de
        return cost

    def diag(self, a: int, b: int) -> float:
        return float(np.linalg.norm(np.maximum(self.hi[a], self.hi[b]) - np.minimum(self.lo[a], self.lo[b])))

    def merge(self, a: int, b: int) -> int:
        keep, gone = (a, b) if a < b else (b, a)
        self.parent[gone] = keep
        self.size[keep] += self.size[gone]
        if self.lab_sum is not None:
            self.lab_sum[keep] += self.lab_sum[gone]
        self.lo[keep] = np.minimum(self.lo[keep], self.lo[gone])
        self.hi[keep] = np.maximum(self.hi[keep], self.hi[gone])
        nk, ng = self.nbr[keep], self.nbr[gone]
        del nk[gone]
        del ng[keep]
        for x, c in ng.items():
            nk[x] = nk.get(x, 0) + c
            nx = self.nbr[x]
            del nx[gone]
            nx[keep] = nk[x]
        self.nbr[gone] = {}
        self.bnd[keep] = float(sum(nk.values()))
        self.alive[gone] = False
        self.ver[keep] += 1
        self.ver[gone] += 1
        return keep

    def run(self, threshold: float, max_extent: float) -> None:
        heap: list[tuple[float, int, int, int, int]] = []
        for a in range(len(self.nbr)):
            if self.alive[a]:
                for b in sorted(self.nbr[a]):
                    if a < b:
                        heap.append((self.cost(a, b), a, b, int(self.ver[a]), int(self.ver[b])))
        heapq.heapify(heap)
        while heap:
            cost, a, b, va, vb = heapq.heappop(heap)
            if cost > threshold:
                break
            if not (self.alive[a] and self.alive[b]) or va != self.ver[a] or vb != self.ver[b]:
                continue
            if self.diag(a, b) > max_extent:
                continue
            k = self.merge(a, b)
            for x in sorted(self.nbr[k]):
                lo, hi = (k, x) if k < x else (x, k)
                heapq.heappush(heap, (self.cost(lo, hi), lo, hi, int(self.ver[lo]), int(self.ver[hi])))

    def labels(self) -> np.ndarray:
        r = self.parent.copy()
        while True:
            nr = r[r]
            if np.array_equal(nr, r):
                return r
            r = nr


def merge_levels(fine: np.ndarray, cen: np.ndarray, lab: np.ndarray | None, adj: np.ndarray,
                 p: ProposalParams) -> tuple[np.ndarray, np.ndarray]:
    """Map each fine patch label to its ``merge_tight`` and ``merge_loose`` region. Returns
    ``(tight_of_fine int64[F], loose_of_fine int64[F])`` with canonical labels. ``fine`` is the patch label per voxel,
    ``cen``/``lab`` per-voxel centroid and CIELAB colour (or None), ``adj`` the patch adjacency ``(a, b, contact)``."""
    if len(fine) == 0:
        e = np.zeros(0, np.int64)
        return e, e
    reg = _Regions(fine, cen, lab, adj, p)
    reg.run(p.coarse_tight, p.coarse_tight_max_extent_m)
    tight = reg.labels()
    reg.run(p.coarse_loose, p.coarse_loose_max_extent_m)
    loose = reg.labels()
    return canonical_labels(tight), canonical_labels(loose)


def euclidean_components(cen: np.ndarray, edges: np.ndarray, radius: float) -> np.ndarray:
    """Connected components (canonical labels, int64[V]) of voxel centroids ``cen`` linked when within ``radius``
    metres or voxel-adjacent (``edges``)."""
    if len(cen) == 0:
        return np.zeros(0, np.int64)
    pairs = cKDTree(cen).query_pairs(radius, output_type="ndarray").astype(np.int64)
    allp = np.concatenate([pairs.reshape(-1, 2), edges.reshape(-1, 2)])
    return connected_components(len(cen), allp)
