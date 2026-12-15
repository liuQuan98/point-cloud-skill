"""Observer poses of the situated benchmarks, converted to the frame of the loaded ScanNet scene.

The loaded ScanNet scene (``scannet`` adapter, default ``aligned=True``) is in the axis-aligned frame
(``world = axisAlignment @ raw``). Poses become ``{"position": [x, y, z], "rotation": [qx, qy, qz, qw]}`` in that
frame with the observer facing the rotated +x axis, then the observer form ``{"position": [x, y, z],
"yaw_deg": θ}`` (forward = (cos θ, sin θ, 0)), :func:`observer_from_pose`.

- SQA3D and Real-3DQA store poses in the raw mesh frame re-centred on the mesh's bounding-box centre, facing the
  body -x axis: ``position = A·(p + c) + t`` with ``c`` the centre of the raw ``_vh_clean_2.ply`` vertices' bounding
  box and ``(A, t)`` the scan's ``axisAlignment``; ``rotation = R(A)·q·Rz(180°)`` (:func:`centred_pose_to_aligned`).
- MSQA positions are already axis-aligned; its quaternions face body -x, so ``rotation = q·Rz(180°)``
  (:func:`msqa_pose`).

The z of a position carries no information (``view.ego`` sets the eye height itself).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np


def scan_frame(scans_root: str | os.PathLike, scan: str) -> tuple[np.ndarray, np.ndarray]:
    """``(axisAlignment 4x4, bounding-box centre of the raw vertices)`` of a ScanNet scan under ``scans_root``
    (reads ``<scan>/<scan>_vh_clean_2.ply`` and ``<scan>/<scan>.txt``). ValueError without an axisAlignment."""
    from point_cloud_skill.data.scannet import read_axis_alignment, scene_files
    from point_cloud_skill.data.ply import read_ply_vertices

    ply, meta = scene_files(Path(scans_root), scan)
    v = read_ply_vertices(ply)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    m = read_axis_alignment(meta) if meta.is_file() else None
    if m is None:
        raise ValueError(f"{scan}: no axisAlignment in {meta}")
    return m, ((xyz.max(0) + xyz.min(0)) / np.float32(2.0)).astype(np.float64)  # in the vertices' float32


def _half_turn() -> Any:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("z", 180, degrees=True)


def centred_pose_to_aligned(position: dict[str, float], rotation: dict[str, float], axis_alignment: np.ndarray,
                            centre: np.ndarray) -> dict[str, list[float]]:
    """SQA3D / Real-3DQA pose (``{"x","y","z"}``, ``{"_x","_y","_z","_w"}``; raw frame re-centred on the bounding-box
    centre, facing body -x) -> axis-aligned pose facing +x (module docstring)."""
    from scipy.spatial.transform import Rotation

    m = np.asarray(axis_alignment, dtype=np.float64).reshape(4, 4)
    p = m[:3, :3] @ (np.array([position["x"], position["y"], position["z"]], dtype=np.float64) + centre) + m[:3, 3]
    q = (Rotation.from_matrix(m[:3, :3]) * Rotation.from_quat([rotation["_x"], rotation["_y"], rotation["_z"],
                                                                 rotation["_w"]]) * _half_turn())
    return {"position": [float(v) for v in p], "rotation": [float(v) for v in q.as_quat()]}


def msqa_pose(position: list[float], rotation: list[float]) -> dict[str, list[float]]:
    """MSQA pose (axis-aligned position, quaternion facing body -x) -> pose facing +x."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_quat(rotation) * _half_turn()
    return {"position": [float(v) for v in position], "rotation": [float(v) for v in q.as_quat()]}


def observer_from_pose(pose: dict[str, Any]) -> dict[str, Any]:
    """Pose ``{"position": [x,y,z], "rotation": [qx,qy,qz,qw]}`` (faces the rotated +x) -> observer
    ``{"position": [x,y,z], "yaw_deg": θ}``, ``θ = atan2(f_y, f_x)`` of the rotated +x axis (rounded to 1e-4)."""
    x, y, z, w = (float(v) for v in pose["rotation"])
    nq = math.sqrt(x * x + y * y + z * z + w * w)
    if nq < 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / nq, y / nq, z / nq, w / nq
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)  # first column of R(q)
    if math.hypot(fx, fy) < 1e-9:
        raise ValueError("pose forward axis is vertical")
    yaw = round(math.degrees(math.atan2(fy, fx)), 4)
    return {"position": [round(float(v), 4) for v in pose["position"]], "yaw_deg": 0.0 if yaw == 0 else yaw}


__all__ = ["centred_pose_to_aligned", "msqa_pose", "observer_from_pose", "scan_frame"]
