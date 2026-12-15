"""Scene-state contract: selections, object hypotheses and the read-only SceneState view.

``SceneStore`` (:mod:`point_cloud_skill.scene.store`) produces SceneState views and is the only writer; tools only read.
Point IDs are ``int64`` indices into the canonical arrays and never renumber (deletion clears ``active``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from point_cloud_skill.contracts._util import check_keys, finite, is_int
from point_cloud_skill.contracts.geometry import CoordinateContract
from point_cloud_skill.contracts.ids import Handle


@dataclass(frozen=True)
class Provenance:
    """Where a membership came from: producing ``tool``, its ``args`` (JSON), the ``action_id`` (None for human or
    script commits) and the ``render_ids`` it was derived from."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    action_id: str | None = None
    render_ids: tuple[Handle, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "render_ids", tuple(self.render_ids))
        if not all(isinstance(h, Handle) and h.kind == "r" for h in self.render_ids):
            raise ValueError("Provenance.render_ids must be r:n Handles")

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"tool": self.tool, "args": self.args, "action_id": self.action_id,
                "render_ids": [str(h) for h in self.render_ids]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Provenance":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("tool",), ("args", "action_id", "render_ids"), "Provenance")
        return cls(tool=d["tool"], args=dict(d.get("args", {})), action_id=d.get("action_id"),
                   render_ids=tuple(Handle.parse(h) for h in d.get("render_ids", [])))


def _ids(a: Any) -> np.ndarray:
    arr = np.asarray(a)
    if arr.size == 0:
        arr = np.zeros(0, dtype=np.int64)
    if arr.ndim != 1 or not (np.issubdtype(arr.dtype, np.integer)):
        raise ValueError("ids must be a 1-D integer array of point IDs")
    arr = arr.astype(np.int64, copy=True)
    if arr.size and (arr[0] < 0 or np.any(np.diff(arr) <= 0)):
        raise ValueError("ids must be sorted, unique and non-negative")
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True, eq=False)
class Selection:
    """A persistent membership: sorted unique ``int64`` point IDs (read-only array), a ``name``, its
    ``provenance`` and the scene revision it was created at. Queries operate on ``ids ∩ active``."""

    ids: np.ndarray
    name: str
    provenance: Provenance
    rev_created: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", _ids(self.ids))
        if not is_int(self.rev_created) or self.rev_created < 0:
            raise ValueError("rev_created must be an int >= 0")
        object.__setattr__(self, "rev_created", int(self.rev_created))

    def _key(self) -> tuple:
        return (self.name, self.provenance, self.rev_created)

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._key() == other._key() and np.array_equal(self.ids, other.ids)  # type: ignore[attr-defined]

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """JSON form for persistence (not for the agent wire: point IDs are never sent inline in bulk)."""
        return {"ids": self.ids.tolist(), "name": self.name, "provenance": self.provenance.to_dict(),
                "rev_created": self.rev_created}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Selection":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("ids", "name", "provenance", "rev_created"), (), "Selection")
        return cls(ids=np.asarray(d["ids"], dtype=np.int64), name=d["name"],
                   provenance=Provenance.from_dict(d["provenance"]), rev_created=d["rev_created"])


@dataclass(frozen=True, eq=False)
class ObjectHypothesis(Selection):
    """A selection plus an attributed hypothesis: ``label``, ``confidence`` in [0, 1] and ``evidence`` (render
    handles). It is a hypothesis, not a fact."""

    label: str
    confidence: float
    evidence: tuple[Handle, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        c = finite(self.confidence, "confidence")
        if not 0.0 <= c <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", c)
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if not all(isinstance(h, Handle) and h.kind == "r" for h in self.evidence):
            raise ValueError("evidence must be r:n Handles")

    def _key(self) -> tuple:
        return super()._key() + (self.label, self.confidence, self.evidence)

    def to_dict(self) -> dict[str, Any]:
        """JSON form for persistence."""
        d = super().to_dict()
        d.update(label=self.label, confidence=self.confidence, evidence=[str(h) for h in self.evidence])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ObjectHypothesis":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("ids", "name", "provenance", "rev_created", "label", "confidence", "evidence"), (),
                   "ObjectHypothesis")
        return cls(ids=np.asarray(d["ids"], dtype=np.int64), name=d["name"],
                   provenance=Provenance.from_dict(d["provenance"]), rev_created=d["rev_created"],
                   label=d["label"], confidence=d["confidence"],
                   evidence=tuple(Handle.parse(h) for h in d["evidence"]))


@runtime_checkable
class SceneState(Protocol):
    """Read-only view of the scene handed to tools and renderers. Implemented by
    :class:`point_cloud_skill.scene.store.SceneView`.

    - ``xyz``: float64[N,3], ``world`` frame, metres, indexed by point ID.
    - ``rgb``: uint8[N,3] sensor colour or None (never label colours). ``normals``: float[N,3] or None.
    - ``active``: bool[N]. ``rev``: geometry revision (increments on ``points.transform``, ``points.delete`` and
      their undos). ``membership_rev``: selection/object revision (increments on ``selection.create/delete/rename``,
      ``object.label``). ``geometry_fingerprint``: sha256 hex over positions of active points plus the active mask;
      selection changes do not alter it.
    - ``intensity``: float32[N] or None (lidar-style scenes without RGB).
    - ``selections`` / ``objects``: read-only mappings (ruling 15.2); mutate only through ``SceneStore.commit``.
    - Arrays must not be writable by callers.
    """

    scene_id: str
    rev: int
    membership_rev: int
    geometry_fingerprint: str
    xyz: np.ndarray
    rgb: np.ndarray | None
    normals: np.ndarray | None
    active: np.ndarray
    intensity: np.ndarray | None
    selections: Mapping[Handle, Selection]
    objects: Mapping[Handle, ObjectHypothesis]
    coord: CoordinateContract
