"""Immutable proposal sets and candidates.

A :class:`ProposalSet` is handle-free: the runtime registers it as ``ps:n`` and binds it to the ``scene_rev`` current at
registration (agent-facing staleness). Candidate ``index`` is the ``k`` of ``ps:n/c:k`` and starts at 1. Candidate
``ids`` are sorted unique ``int64`` point IDs of the scene (read-only arrays); positions in stats are ``world`` frame
metres.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

#: Candidate levels. In the coarse set, a node whose single child had the identical membership absorbs it and keeps
#: the coarser level name. ``plane_part`` is a flush part of a vertical plane (child of a ``plane``).
LEVELS: tuple[str, ...] = ("plane", "plane_part", "components", "merge_loose", "merge_tight", "fine")
SCALES: tuple[str, ...] = ("planes", "fine", "coarse", "components")


class ProposalError(Exception):
    """Base error of point_cloud_skill.segment."""


class ProposalCacheError(ProposalError):
    """A cached proposal set failed verification (corrupt file or membership hash mismatch). Never silently
    recomputed: the caller decides."""


def _ro(a: np.ndarray, dtype: Any) -> np.ndarray:
    if isinstance(a, np.ndarray) and not a.flags.writeable and a.dtype == dtype and a.flags.c_contiguous:
        return a
    a = np.array(a, dtype=dtype, copy=True, order="C")
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class CandidateStats:
    """Label-free geometry statistics of a candidate (``world`` frame, metres).

    - ``n``: number of member points (active at proposal time).
    - ``bbox``: AABB ``((xmin, ymin, zmin), (xmax, ymax, zmax))``; ``size``: its side lengths; ``extent``: its
      diagonal length; ``centroid``: mean member position; ``z_range``: ``(zmin, zmax)``.
    - ``mean_normal``: unit least-variance PCA direction of the members (canonical sign: first non-zero of z, y, x
      positive). For a planar candidate this is the plane normal; for elongated shapes it is ill-conditioned.
    - ``planarity``: ``(l2 - l3) / l1`` of the PCA eigenvalues ``l1 >= l2 >= l3`` (0 if degenerate);
      ``thickness``: ``sqrt(l3)``, metres.
    - Plane and plane-part candidates only (else None): ``area_m2`` (occupied in-plane area of the extracted
      component, before border fragments join; for a part, its in-plane core raster area), ``orientation``
      (``"horizontal"``/``"vertical"``/``"oblique"``, 15 degree tolerance) and ``plane`` ``(nx, ny, nz, d)`` with
      ``n . x + d = 0`` (a part reports its parent's orientation and plane). These are geometry only, never
      semantic names.
    """

    n: int
    bbox: tuple[tuple[float, float, float], tuple[float, float, float]]
    centroid: tuple[float, float, float]
    size: tuple[float, float, float]
    extent: float
    z_range: tuple[float, float]
    mean_normal: tuple[float, float, float]
    planarity: float
    thickness: float
    area_m2: float | None = None
    orientation: str | None = None
    plane: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON form (bbox in the ``{"min", "max"}`` box wire form)."""
        return {"n": self.n, "bbox": {"min": list(self.bbox[0]), "max": list(self.bbox[1])},
                "centroid": list(self.centroid), "size": list(self.size), "extent": self.extent,
                "z_range": list(self.z_range), "mean_normal": list(self.mean_normal), "planarity": self.planarity,
                "thickness": self.thickness, "area_m2": self.area_m2, "orientation": self.orientation,
                "plane": None if self.plane is None else list(self.plane)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CandidateStats":
        """Inverse of :meth:`to_dict`."""
        t3 = lambda v: tuple(float(x) for x in v)  # noqa: E731
        return cls(n=int(d["n"]), bbox=(t3(d["bbox"]["min"]), t3(d["bbox"]["max"])), centroid=t3(d["centroid"]),
                   size=t3(d["size"]), extent=float(d["extent"]), z_range=t3(d["z_range"]),
                   mean_normal=t3(d["mean_normal"]), planarity=float(d["planarity"]),
                   thickness=float(d["thickness"]),
                   area_m2=None if d.get("area_m2") is None else float(d["area_m2"]),
                   orientation=d.get("orientation"),
                   plane=None if d.get("plane") is None else t3(d["plane"]))


@dataclass(frozen=True, eq=False)
class Candidate:
    """One immutable candidate point set. ``index`` (>= 1) is its ``k`` in ``ps:n/c:k``; ``parent`` and ``children``
    are indices in the same ProposalSet (None / empty if none); ``level`` is one of :data:`LEVELS`."""

    index: int
    ids: np.ndarray
    parent: int | None
    children: tuple[int, ...]
    level: str
    stats: CandidateStats

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", _ro(self.ids, np.int64))
        object.__setattr__(self, "children", tuple(int(c) for c in self.children))
        if self.index < 1:
            raise ValueError("candidate indices start at 1")
        if self.level not in LEVELS:
            raise ValueError(f"unknown level {self.level!r}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Candidate):
            return NotImplemented
        return ((self.index, self.parent, self.children, self.level, self.stats)
                == (other.index, other.parent, other.children, other.level, other.stats)
                and np.array_equal(self.ids, other.ids))

    __hash__ = None  # type: ignore[assignment]


def compute_membership_hash(header: dict[str, Any], candidates: tuple[Candidate, ...],
                            adjacency: np.ndarray) -> str:
    """sha256 hex over the canonical JSON ``header`` (algorithm, version, scale, seed, fingerprint), then per
    candidate in index order its ``index, parent, level`` and little-endian int64 ``ids``, then the adjacency rows.
    Stats are derived data and are not hashed."""
    h = hashlib.sha256()
    h.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for c in candidates:
        h.update(f"|{c.index}:{-1 if c.parent is None else c.parent}:{c.level}:{len(c.ids)}|".encode())
        h.update(np.ascontiguousarray(c.ids, dtype="<i8").tobytes())
    h.update(b"|adj|")
    h.update(np.ascontiguousarray(adjacency, dtype="<i8").tobytes())
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class ProposalSet:
    """An immutable, handle-free set of candidates at one ``scale`` (``"planes"``, ``"fine"``, ``"coarse"`` or the
    extension ``"components"``).

    - ``cache_key``: ``sha256(geometry_fingerprint, algorithm, version, params, seed)``;
      ``params`` is the fully resolved parameter dict including ``scale`` and ``region``.
    - ``candidates``: tuple ordered by index (``candidates[k-1].index == k``). Fine and components sets are flat.
      The planes set lists the planes ``1..P`` (size order) and then their ``plane_part`` children, grouped
      by parent and largest first; the children of a plane are disjoint subsets of it, not a partition. The coarse
      set is a forest ``merge_loose -> merge_tight -> fine`` in pre-order (children by size descending) with
      identical single-child chains collapsed into the coarser node. Object-sized plane parts (version 1.3.0) also
      appear in the fine set (ranked with the patches) and as childless coarse roots, with level ``plane_part``.
    - ``primary``: indices a renderer should mark by default; they are disjoint and cover the set's points (flat
      sets: every candidate; planes: the planes, not their parts; coarse: the roots, i.e. the ``merge_loose``
      regions plus the object-sized plane parts).
    - ``adjacency``: int64[K,3] rows ``(i, j, contact)``, ``i < j``, candidate indices of the ``fine``-level nodes that
      touch, with ``contact`` adjacent voxel pairs (the fine patch adjacency graph; empty for planes).
    - ``membership_hash``: see :func:`compute_membership_hash`.
    - ``n_points``: active points the set was computed over; ``info``: level sizes (read-only mappings, as is
      ``params``).
    """

    cache_key: str
    geometry_fingerprint: str
    algorithm: str
    version: str
    scale: str
    params: Mapping[str, Any]
    seed: int
    candidates: tuple[Candidate, ...]
    primary: tuple[int, ...]
    adjacency: np.ndarray
    membership_hash: str
    n_points: int = 0
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "info", MappingProxyType(dict(self.info)))
        object.__setattr__(self, "primary", tuple(int(k) for k in self.primary))
        object.__setattr__(self, "adjacency", _ro(np.asarray(self.adjacency).reshape(-1, 3), np.int64))
        for i, c in enumerate(self.candidates):
            if c.index != i + 1:
                raise ValueError("candidates must be ordered by index starting at 1")
        if self.scale not in SCALES:
            raise ValueError(f"unknown scale {self.scale!r}")

    def header(self) -> dict[str, Any]:
        """The hashed header fields."""
        return {"algorithm": self.algorithm, "version": self.version, "scale": self.scale, "seed": self.seed,
                "geometry_fingerprint": self.geometry_fingerprint, "cache_key": self.cache_key}

    def verify(self) -> bool:
        """True if ``membership_hash`` matches the memberships."""
        return compute_membership_hash(self.header(), self.candidates, self.adjacency) == self.membership_hash

    def __len__(self) -> int:
        return len(self.candidates)

    def candidate(self, k: int) -> Candidate:
        """Candidate ``k`` (1-based, as in ``ps:n/c:k``). Raises ``KeyError`` if out of range."""
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(self.candidates):
            raise KeyError(f"no candidate {k!r} (1..{len(self.candidates)})")
        return self.candidates[int(k) - 1]

    def children_of(self, k: int) -> list[Candidate]:
        """Direct children of candidate ``k`` (empty list if it has none)."""
        return [self.candidates[c - 1] for c in self.candidate(k).children]

    def roots(self) -> list[Candidate]:
        """Candidates without a parent."""
        return [c for c in self.candidates if c.parent is None]

    def level(self, name: str) -> list[Candidate]:
        """Candidates whose ``level`` is ``name``."""
        return [c for c in self.candidates if c.level == name]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProposalSet):
            return NotImplemented
        return self.membership_hash == other.membership_hash and self.cache_key == other.cache_key
