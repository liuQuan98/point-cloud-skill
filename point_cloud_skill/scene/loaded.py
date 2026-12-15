"""``LoadedScene``: the immutable output of a dataset adapter or synthetic fixture, input to ``SceneStore``.

Produced by ``point_cloud_skill.data`` adapters and ``point_cloud_skill.scene.fixtures``; consumed by ``SceneStore``.
All arrays are private read-only copies, indexed by canonical point ID ``0..N-1``. Positions are in the ``world``
frame (metres, right-handed, +Z up), which equals the dataset frame after unit conversion and
axis alignment, so GT shares it. Adapters never centre or normalise coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from point_cloud_skill.contracts import CoordinateContract


def readonly(a: np.ndarray) -> np.ndarray:
    """Return a non-writable *view* of ``a`` after marking ``a`` itself non-writable.

    A view whose base is read-only cannot have ``flags.writeable`` set back to True, so callers cannot unlock it.
    ``a`` must be owned by the caller (never pass an array somebody else still writes to).
    """
    a.flags.writeable = False
    v = a.view()
    v.flags.writeable = False
    return v


def _own(a: Any, dtype: Any, shape_tail: tuple[int, ...], n: int | None, what: str) -> np.ndarray:
    arr = np.array(a, dtype=dtype, copy=True, order="C")
    if arr.shape[1:] != shape_tail or (n is not None and arr.shape[0] != n) or arr.ndim != 1 + len(shape_tail):
        raise ValueError(f"{what} must have shape (N{''.join(f', {d}' for d in shape_tail)}), got {arr.shape}")
    return readonly(arr)


@dataclass(frozen=True, eq=False)
class LoadedScene:
    """One scene as loaded, before any edit.

    - ``xyz``: float64[N,3], ``world`` frame, metres. Kept float64 to avoid drift under repeated transforms.
    - ``rgb``: uint8[N,3] sensor colour, or None (never label colours).
    - ``normals``: float32[N,3] unit normals in ``world``, or None.
    - ``coord``: the :class:`~point_cloud_skill.contracts.CoordinateContract` (``source_to_world`` etc.).
    - ``source_index``: int64[N]; canonical point ID ``i`` came from row ``source_index[i]`` of the source files.
      Strictly increasing, so canonical IDs follow source order.
    - ``scene_id``: ``"<adapter>:<dataset scene id>"``, e.g. ``"s3dis:Area_5/office_19"``.
    - ``adapter``, ``adapter_version``: who produced it.
    - ``gt_sidecar_path``: path of the GT sidecar file, or None. **A path only**: only an external evaluator
      opens it, and the runtime must not put it in the agent's config or observations.
    - ``intensity``: float32[N] in [0, 1], or None (lidar). Needed for ``color_mode="intensity"``.
    - ``meta``: small JSON-serialisable dict of load options and provenance (e.g. ``voxel_m``, ``profile``,
      ``n_source``, ``seed``). Never contains GT.

    Construction copies every array and makes the copies read-only.
    """

    xyz: np.ndarray
    rgb: np.ndarray | None
    normals: np.ndarray | None
    coord: CoordinateContract
    source_index: np.ndarray
    scene_id: str
    adapter: str
    adapter_version: str
    gt_sidecar_path: str | None = None
    intensity: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        xyz = _own(self.xyz, np.float64, (3,), None, "xyz")
        n = xyz.shape[0]
        if not np.all(np.isfinite(xyz)):
            raise ValueError("xyz must be finite")
        object.__setattr__(self, "xyz", xyz)
        if self.rgb is not None:
            rgb = np.asarray(self.rgb)
            if rgb.dtype != np.uint8:
                raise ValueError(f"rgb must be uint8, got {rgb.dtype}")
            object.__setattr__(self, "rgb", _own(rgb, np.uint8, (3,), n, "rgb"))
        if self.normals is not None:
            object.__setattr__(self, "normals", _own(self.normals, np.float32, (3,), n, "normals"))
        if self.intensity is not None:
            object.__setattr__(self, "intensity", _own(self.intensity, np.float32, (), n, "intensity"))
        si = np.asarray(self.source_index)
        if not np.issubdtype(si.dtype, np.integer):
            raise ValueError("source_index must be integer")
        si = _own(si, np.int64, (), n, "source_index")
        if si.size and (si[0] < 0 or np.any(np.diff(si) <= 0)):
            raise ValueError("source_index must be strictly increasing and non-negative")
        object.__setattr__(self, "source_index", si)
        if not isinstance(self.coord, CoordinateContract):
            raise ValueError("coord must be a CoordinateContract")
        for name in ("scene_id", "adapter", "adapter_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty str")
        if self.gt_sidecar_path is not None:
            object.__setattr__(self, "gt_sidecar_path", str(self.gt_sidecar_path))
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def n_points(self) -> int:
        """Number of canonical points N."""
        return int(self.xyz.shape[0])
