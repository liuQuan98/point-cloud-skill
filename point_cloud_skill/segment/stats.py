"""Vectorised per-candidate statistics. Positions are ``world`` frame metres."""

from __future__ import annotations

import numpy as np

from point_cloud_skill.segment.features import canonical_sign
from point_cloud_skill.segment.types import CandidateStats

_COS15 = float(np.cos(np.deg2rad(15.0)))
_SIN15 = float(np.sin(np.deg2rad(15.0)))


def orientation_of(normal: np.ndarray) -> str:
    """``"horizontal"`` if the normal is within 15 degrees of +-Z, ``"vertical"`` if within 15 degrees of the XY
    plane, else ``"oblique"``."""
    nz = abs(float(normal[2]))
    return "horizontal" if nz >= _COS15 else ("vertical" if nz <= _SIN15 else "oblique")


def group_stats(xyz: np.ndarray, labels: np.ndarray, n_labels: int) -> list[CandidateStats]:
    """Stats of each label ``0..n_labels-1`` over points ``xyz`` (float64[M,3]) with ``labels`` (int64[M]; -1 is
    ignored). Every label must be non-empty."""
    m = labels >= 0
    x, lab = xyz[m], labels[m]
    if n_labels == 0:
        return []
    order = np.argsort(lab, kind="stable")
    xs, ls = x[order], lab[order]
    starts = np.searchsorted(ls, np.arange(n_labels))
    cnt = np.bincount(ls, minlength=n_labels).astype(np.float64)
    if np.any(cnt == 0):
        raise ValueError("empty label in group_stats")
    lo = np.minimum.reduceat(xs, starts, axis=0)
    hi = np.maximum.reduceat(xs, starts, axis=0)
    ref = xs.mean(axis=0) if len(xs) else np.zeros(3)
    q = xs - ref
    s1 = np.add.reduceat(q, starts, axis=0)
    s2 = np.add.reduceat(np.einsum("ni,nj->nij", q, q), starts, axis=0)
    mu = s1 / cnt[:, None]
    cov = s2 / cnt[:, None, None] - np.einsum("ni,nj->nij", mu, mu)
    cov = 0.5 * (cov + cov.transpose(0, 2, 1))
    w, v = np.linalg.eigh(cov)                    # ascending: l3, l2, l1
    w = np.clip(w, 0.0, None)
    normals = canonical_sign(v[:, :, 0])
    l1 = w[:, 2]
    planarity = np.where(l1 > 0, (w[:, 1] - w[:, 0]) / np.where(l1 > 0, l1, 1.0), 0.0)
    thick = np.sqrt(w[:, 0])
    cen = mu + ref
    out = []
    for k in range(n_labels):
        size = hi[k] - lo[k]
        out.append(CandidateStats(
            n=int(cnt[k]), bbox=(tuple(map(float, lo[k])), tuple(map(float, hi[k]))),
            centroid=tuple(map(float, cen[k])), size=tuple(map(float, size)),
            extent=float(np.linalg.norm(size)), z_range=(float(lo[k, 2]), float(hi[k, 2])),
            mean_normal=tuple(map(float, normals[k])), planarity=float(planarity[k]), thickness=float(thick[k])))
    return out
