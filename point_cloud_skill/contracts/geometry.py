"""Geometry contract types: Camera, Box, CutawaySpec, PickResult, CoordinateContract.

Behaviour (projection, picking, presets) belongs to :mod:`point_cloud_skill.render`; coordinate contracts are filled by the
dataset adapters.

Conventions: world frame ``world`` is metres, right-handed, +Z up. Pixels are zero-based
``[x, y]`` with origin top-left, x rightward, y downward; pixel ``[x, y]`` has its centre at ``(x+0.5, y+0.5)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from point_cloud_skill.contracts._util import check_keys, finite, is_int, literal, vec
from point_cloud_skill.contracts.ids import Handle

Projection = Literal["perspective", "ortho"]
PROJECTIONS: tuple[str, ...] = ("perspective", "ortho")


def _set(obj: object, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


@dataclass(frozen=True)
class Camera:
    """A pinhole (perspective) or true orthographic camera in the ``world`` frame (metres).

    Exactly one of ``fov_v_deg`` (perspective: vertical field of view, degrees) or ``ortho_height_m`` (ortho: world
    height of the viewport, metres) is set, matching ``projection``. ``width``/``height`` are the render size in
    pixels; images are never resized after rendering. ``near``/``far`` are clip distances in metres.
    """

    projection: Projection
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_v_deg: float | None
    ortho_height_m: float | None
    width: int = 640
    height: int = 478
    near: float = 0.05
    far: float = 200.0

    def __post_init__(self) -> None:
        literal(self.projection, PROJECTIONS, "Camera.projection")
        for name in ("eye", "target", "up"):
            _set(self, name, vec(getattr(self, name), 3, f"Camera.{name}"))
        if self.projection == "perspective":
            if self.fov_v_deg is None or self.ortho_height_m is not None:
                raise ValueError("perspective camera needs fov_v_deg and no ortho_height_m")
            _set(self, "fov_v_deg", finite(self.fov_v_deg, "Camera.fov_v_deg"))
        else:
            if self.ortho_height_m is None or self.fov_v_deg is not None:
                raise ValueError("ortho camera needs ortho_height_m and no fov_v_deg")
            _set(self, "ortho_height_m", finite(self.ortho_height_m, "Camera.ortho_height_m"))
        for name in ("width", "height"):
            v = getattr(self, name)
            if not is_int(v) or v <= 0:
                raise ValueError(f"Camera.{name} must be a positive int, got {v!r}")
            _set(self, name, int(v))
        _set(self, "near", finite(self.near, "Camera.near"))
        _set(self, "far", finite(self.far, "Camera.far"))
        if not 0 < self.near < self.far:
            raise ValueError(f"need 0 < near < far, got {self.near}, {self.far}")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable wire form (the ``camera`` object in observations and events)."""
        return {
            "projection": self.projection,
            "eye": list(self.eye),
            "target": list(self.target),
            "up": list(self.up),
            "fov_v_deg": self.fov_v_deg,
            "ortho_height_m": self.ortho_height_m,
            "width": self.width,
            "height": self.height,
            "near": self.near,
            "far": self.far,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        """Inverse of :meth:`to_dict`. Unknown keys raise TypeError."""
        return cls(**d)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in the ``world`` frame, metres. Wire form ``{"min":[x,y,z],"max":[x,y,z]}``."""

    min: tuple[float, float, float]
    max: tuple[float, float, float]

    def __post_init__(self) -> None:
        _set(self, "min", vec(self.min, 3, "Box.min"))
        _set(self, "max", vec(self.max, 3, "Box.max"))

    def to_dict(self) -> dict[str, list[float]]:
        """Wire form."""
        return {"min": list(self.min), "max": list(self.max)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Box":
        """Inverse of :meth:`to_dict`. Unknown keys raise TypeError."""
        return cls(**d)


@dataclass(frozen=True)
class CutawaySpec:
    """Render-only cutaway attached to a crop (protocol ``view.crop`` arg ``cutaway``).

    ``mode``: ``"auto"`` (renderer decides geometry to hide) or ``"none"``. ``hidden_handles``: handles of
    selections/candidates explicitly hidden. ``note``: free text describing what was hidden.
    ``None`` in place of a CutawaySpec means no cutaway. Geometry details belong to the overlays
    (:mod:`point_cloud_skill.render.overlays`).
    """

    mode: Literal["auto", "none"] = "auto"
    hidden_handles: list[Handle] = field(default_factory=list)
    note: str = ""

    def __post_init__(self) -> None:
        literal(self.mode, ("auto", "none"), "CutawaySpec.mode")
        if not isinstance(self.note, str):
            raise ValueError("CutawaySpec.note must be a str")
        hh = list(self.hidden_handles)
        if not all(isinstance(h, Handle) for h in hh):
            raise ValueError("CutawaySpec.hidden_handles must be Handle instances")
        object.__setattr__(self, "hidden_handles", hh)

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        return {"mode": self.mode, "hidden_handles": [str(h) for h in self.hidden_handles], "note": self.note}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CutawaySpec":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("mode",), ("hidden_handles", "note"), "CutawaySpec")
        return cls(mode=d["mode"], hidden_handles=[Handle.parse(h) for h in d.get("hidden_handles", [])],
                   note=d.get("note", ""))


PickStatus = Literal["exact", "approximate", "miss"]


@dataclass(frozen=True)
class PickResult:
    """Result of picking one pixel of one render.

    ``point_id`` is a point ID of the scene the render was made from; ``xyz`` is that point in ``world`` (metres);
    ``depth`` is view-space distance along the camera forward axis (metres). ``candidates`` are other point IDs
    considered; ``ambiguity`` is 0.0 for an exact pick. A ``miss`` has ``point_id``, ``xyz`` and ``depth`` None.
    Only visible hits are returned.
    """

    status: PickStatus
    point_id: int | None
    xyz: tuple[float, float, float] | None
    depth: float | None
    candidates: list[int] = field(default_factory=list)
    ambiguity: float = 0.0

    def __post_init__(self) -> None:
        literal(self.status, ("exact", "approximate", "miss"), "PickResult.status")
        if self.status == "miss":
            if self.point_id is not None or self.xyz is not None or self.depth is not None:
                raise ValueError("a miss has no point_id, xyz or depth")
        else:
            if not is_int(self.point_id) or self.point_id < 0:
                raise ValueError(f"a hit needs a point_id >= 0, got {self.point_id!r}")
            _set(self, "point_id", int(self.point_id))
            if self.xyz is None or self.depth is None:
                raise ValueError("a hit needs xyz and depth")
            _set(self, "xyz", vec(self.xyz, 3, "PickResult.xyz"))
            _set(self, "depth", finite(self.depth, "PickResult.depth"))
        if not all(is_int(c) for c in self.candidates):
            raise ValueError("PickResult.candidates must be point IDs (ints)")
        _set(self, "candidates", [int(c) for c in self.candidates])
        _set(self, "ambiguity", finite(self.ambiguity, "PickResult.ambiguity"))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "status": self.status,
            "point_id": self.point_id,
            "xyz": None if self.xyz is None else list(self.xyz),
            "depth": self.depth,
            "candidates": list(self.candidates),
            "ambiguity": self.ambiguity,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PickResult":
        """Inverse of :meth:`to_dict`."""
        return cls(**d)


_IDENTITY4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


@dataclass(frozen=True, eq=False)
class CoordinateContract:
    """How a loaded scene relates to its source data.

    - ``units``: units of the ``world`` frame; always ``"m"`` (adapters convert).
    - ``up``: world up axis; always +Z.
    - ``source_to_world``: 4x4 row-major homogeneous transform from the dataset frame to ``world``.
    - ``display_subsample``: sorted unique ``int64`` point IDs of the displayed representatives, or None when every
      point is displayed. Selecting a representative selects only that point.
    """

    units: Literal["m"] = "m"
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    source_to_world: tuple[tuple[float, float, float, float], ...] = _IDENTITY4
    display_subsample: np.ndarray | None = None

    def __post_init__(self) -> None:
        literal(self.units, ("m",), "CoordinateContract.units")
        up = vec(self.up, 3, "CoordinateContract.up")
        if up != (0.0, 0.0, 1.0):
            raise ValueError(f"world up is +Z, got {up}")
        _set(self, "up", up)
        rows = tuple(self.source_to_world)
        if len(rows) != 4:
            raise ValueError("source_to_world must be 4x4")
        m = tuple(vec(r, 4, "source_to_world row") for r in rows)
        if not all(math.isfinite(v) for r in m for v in r):
            raise ValueError("source_to_world must be finite")
        _set(self, "source_to_world", m)
        if self.display_subsample is not None:
            a = np.array(self.display_subsample, dtype=np.int64).reshape(-1)
            if a.size and (a[0] < 0 or np.any(np.diff(a) <= 0)):
                raise ValueError("display_subsample must be sorted unique non-negative point IDs")
            a.flags.writeable = False
            _set(self, "display_subsample", a)

    def source_to_world_matrix(self) -> np.ndarray:
        """``source_to_world`` as a fresh float64[4,4] array."""
        return np.array(self.source_to_world, dtype=np.float64)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoordinateContract):
            return NotImplemented
        a, b = self.display_subsample, other.display_subsample
        same_sub = (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))
        return (self.units, self.up, self.source_to_world) == (other.units, other.up, other.source_to_world) and same_sub

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (persistence, scene card). ``display_subsample`` becomes a list of ints."""
        return {
            "units": self.units,
            "up": list(self.up),
            "source_to_world": [list(r) for r in self.source_to_world],
            "display_subsample": None if self.display_subsample is None else self.display_subsample.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CoordinateContract":
        """Inverse of :meth:`to_dict`."""
        return cls(**d)
