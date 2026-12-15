"""Generic task inputs an engine run may carry besides the task text.

Both are core features (a chatbot can use them too); nothing here knows about a benchmark.

- :class:`EgoPose`: an observer pose (position, yaw). The engine option ``ego_pose`` enables the ``view.ego`` tool
  and makes the bare frame ``"ego"`` (``relation.query``, ``edit.transform``) mean this pose. Yaw follows the
  protocol's ego convention: degrees from +X toward +Y, counter-clockwise seen from above. Only ``x``/``y`` of the
  position are used: the eye is put at :data:`EGO_EYE_HEIGHT_M` above the floor below the pose, because some pose
  sources carry no height information.
- :class:`GivenSelection`: point IDs the task names as "the object" (e.g. a caption task's object). The engine
  preloads them as a read-only ``obj:n`` before ``o:0`` and records it as given by the task, never as ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

#: Eye height of the ``view.ego`` camera above the floor below the pose (metres): a standing adult's eye level.
EGO_EYE_HEIGHT_M = 1.6
#: ``o:0`` ``observer`` note when the first view did not draw the pose.
OBSERVER_NOT_DRAWN_NOTE = "The observer pose given with the task; this first view does not show it."
#: Default name prefix and label of a given selection.
GIVEN_LABEL = "the object to describe"


def _yaw_norm(deg: float) -> float:
    """Yaw in (-180, 180]."""
    y = math.fmod(float(deg), 360.0)
    if y <= -180.0:
        y += 360.0
    elif y > 180.0:
        y -= 360.0
    return y + 0.0


def quat_rotate(q_xyzw: Iterable[float], v: Iterable[float]) -> np.ndarray:
    """Rotate vector ``v`` by the unit quaternion ``q`` given as ``[x, y, z, w]`` (scipy order; normalised here)."""
    q = np.asarray(list(q_xyzw), dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError(f"quaternion must be 4 finite numbers [x, y, z, w], got {q_xyzw!r}")
    x, y, z, w = q / np.linalg.norm(q)
    u = np.array([x, y, z])
    v = np.asarray(list(v), dtype=np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


@dataclass(frozen=True)
class EgoPose:
    """An observer pose in the scene's ``world`` frame: ``position`` (metres; only x and y are used) and ``yaw_deg``
    (facing direction, degrees from +X toward +Y, normalised to (-180, 180])."""

    position: tuple[float, float, float]
    yaw_deg: float

    def __post_init__(self) -> None:
        p = tuple(float(v) for v in self.position)
        if len(p) != 3 or not all(math.isfinite(v) for v in p):
            raise ValueError(f"ego pose position must be 3 finite numbers, got {self.position!r}")
        if not math.isfinite(float(self.yaw_deg)):
            raise ValueError(f"ego pose yaw must be finite, got {self.yaw_deg!r}")
        object.__setattr__(self, "position", p)
        object.__setattr__(self, "yaw_deg", _yaw_norm(self.yaw_deg))

    @classmethod
    def from_quaternion(cls, position: Iterable[float], q_xyzw: Iterable[float],
                        facing: Iterable[float] = (1.0, 0.0, 0.0)) -> "EgoPose":
        """A pose whose observer faces the quaternion's body ``facing`` axis (default +x: some
        benchmark builders append a half-turn to their poses so they face +x). The yaw is
        the heading of that axis projected onto the horizontal plane. ValueError when it is (nearly) vertical."""
        f = quat_rotate(q_xyzw, facing)
        if math.hypot(f[0], f[1]) < 1e-6:
            raise ValueError("the facing axis is vertical; the pose has no heading")
        return cls(tuple(position), math.degrees(math.atan2(f[1], f[0])))

    @classmethod
    def coerce(cls, value: Any) -> "EgoPose | None":
        """``None``, an :class:`EgoPose`, ``{"position": [x, y, z], "yaw_deg": θ}`` or the wire form
        ``{"ego": {...}}``."""
        if value is None or isinstance(value, EgoPose):
            return value
        if isinstance(value, Mapping):
            d = value.get("ego", value)
            if isinstance(d, Mapping) and "position" in d and "yaw_deg" in d:
                return cls(tuple(d["position"]), float(d["yaw_deg"]))
        raise ValueError(f"ego_pose must be an EgoPose or {{'position': [x, y, z], 'yaw_deg': θ}}, got {value!r}")

    @property
    def forward(self) -> np.ndarray:
        """Unit facing direction ``(cos θ, sin θ, 0)``."""
        t = math.radians(self.yaw_deg)
        return np.array([math.cos(t), math.sin(t), 0.0])

    def to_dict(self) -> dict[str, Any]:
        """``{"position": [...], "yaw_deg": θ}`` (rounded to micrometres / micro-degrees)."""
        return {"position": [round(v, 6) + 0.0 for v in self.position], "yaw_deg": round(self.yaw_deg, 6) + 0.0}

    def to_frame(self) -> dict[str, Any]:
        """The wire frame ``{"ego": {"position": [...], "yaw_deg": θ}}`` ."""
        return {"ego": self.to_dict()}


@dataclass(frozen=True, eq=False)
class GivenSelection:
    """Point IDs the task gives as "the object" (canonical IDs of the loaded scene), preloaded read-only as ``obj:n``.

    - ``label``: the object label hypothesis the agent sees (default :data:`GIVEN_LABEL`); never a class name taken
      from labels or annotations;
    - ``name``: the ledger name (default ``"given: <label>"``; the ledger shows names, so it says "given");
    - ``source``: free provenance text for ``run.json`` and the store's provenance (e.g. which proposal file and
      row); never shown in observations.
    """

    ids: np.ndarray
    label: str = GIVEN_LABEL
    name: str | None = None
    source: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        a = np.unique(np.asarray(self.ids, dtype=np.int64).reshape(-1))
        if a.size == 0:
            raise ValueError("a given selection needs at least one point ID")
        if a[0] < 0:
            raise ValueError("given point IDs must be >= 0")
        a.flags.writeable = False
        object.__setattr__(self, "ids", a)
        if not str(self.label).strip():
            raise ValueError("a given selection needs a non-blank label")
        if self.name is None:
            object.__setattr__(self, "name", f"given: {self.label}"[:80])

    @classmethod
    def coerce(cls, value: Any) -> "GivenSelection | None":
        """``None``, a :class:`GivenSelection` or ``{"ids": [...], "label"?, "name"?, "source"?}``."""
        if value is None or isinstance(value, GivenSelection):
            return value
        if isinstance(value, Mapping) and "ids" in value:
            return cls(value["ids"], **{k: value[k] for k in ("label", "name", "source") if k in value})
        raise ValueError(f"given must be a GivenSelection or {{'ids': [...], 'label': str}}, got {value!r}")

    def describe(self) -> dict[str, Any]:
        """``run.json`` entry (no point IDs): label, name, point count, source, and ``ground_truth: false``."""
        return {"label": self.label, "name": self.name, "n_points": int(self.ids.size), "source": self.source,
                "ground_truth": False}


__all__ = ["EGO_EYE_HEIGHT_M", "EgoPose", "GIVEN_LABEL", "GivenSelection", "quat_rotate"]
