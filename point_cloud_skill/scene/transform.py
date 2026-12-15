"""The initial rigid transformation of a run's scene (``run.json`` ``scene.initial_transform``).

A run's initial scene state is "dataset scene + one 4x4 rigid matrix ``T``" (row-major, mapping
dataset-frame points to run-world points). This module applies ``T`` in **one canonical way**, shared by the eval
runner (which records ``scene.initial_transform_fingerprint``), the trace packer's backfill and the GUI replay
(which reconstructs the scene and compares fingerprints):

    xyz' = xyz @ T[:3, :3].T + T[:3, 3]      (float64)
    normals' = (normals @ T[:3, :3].T)       (float32)
    source_to_world' = T @ source_to_world

No GT is involved; the GUI may import this module.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from point_cloud_skill.scene.loaded import LoadedScene

IDENTITY: list[list[float]] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
                               [0.0, 0.0, 0.0, 1.0]]


def as_matrix(t: Any) -> np.ndarray:
    """``t`` (4x4 nested list or array) as float64[4,4]; ValueError when it is not a finite rigid transform with a
    ``[0, 0, 0, 1]`` last row (the rotation must be orthonormal with determinant +1 within 1e-6)."""
    m = np.asarray(t, dtype=np.float64)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise ValueError(f"initial_transform must be a finite 4x4 matrix, got shape {m.shape}")
    if not np.allclose(m[3], [0.0, 0.0, 0.0, 1.0], atol=0.0):
        raise ValueError("initial_transform: last row must be [0, 0, 0, 1]")
    r = m[:3, :3]
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(r) - 1.0) > 1e-6:
        raise ValueError("initial_transform: the 3x3 block is not a rotation")
    return m


def is_identity(t: Any) -> bool:
    """True for the exact identity matrix."""
    return bool(np.array_equal(np.asarray(t, dtype=np.float64), np.eye(4)))


def to_list(t: Any) -> list[list[float]]:
    """``t`` as a JSON-able row-major nested list of floats."""
    return [[float(v) for v in row] for row in np.asarray(t, dtype=np.float64)]


def apply_points(xyz: np.ndarray, t: Any) -> np.ndarray:
    """The canonical application to positions (module docstring)."""
    m = np.asarray(t, dtype=np.float64)
    return np.asarray(xyz, dtype=np.float64) @ m[:3, :3].T + m[:3, 3]


def apply_transform(scene: LoadedScene, t: Any) -> LoadedScene:
    """``scene`` with ``t`` applied canonically (positions, normals rotated, ``source_to_world`` updated). The
    identity returns ``scene`` itself."""
    m = as_matrix(t)
    if is_identity(m):
        return scene
    xyz = apply_points(scene.xyz, m)
    normals = None if scene.normals is None else (np.asarray(scene.normals, np.float64) @ m[:3, :3].T
                                                  ).astype(np.float32)
    s2w = m @ np.asarray(scene.coord.source_to_world, dtype=np.float64)
    coord = replace(scene.coord, source_to_world=tuple(tuple(float(v) for v in r) for r in s2w))
    return replace(scene, xyz=xyz, normals=normals, coord=coord)


def fingerprint_of(scene: LoadedScene) -> str:
    """``geometry_fingerprint`` of ``scene`` as loaded (every point active)."""
    from point_cloud_skill.scene.store import compute_fingerprint

    return compute_fingerprint(np.asarray(scene.xyz), np.ones(scene.n_points, dtype=bool))


MISMATCH = "scene geometry differs from the recorded run; 3D view may not line up"


def reconstruct_initial(scene: LoadedScene, manifest: dict[str, Any], recorded_fingerprint: str | None = None
                        ) -> tuple[LoadedScene, str | None]:
    """Rebuild a run's initial scene from the dataset ``scene`` and its ``run.json`` ``manifest``.
    Returns ``(scene, warning)``; ``warning`` is None when the fingerprint check passes.

    - ``scene.initial_transform`` a non-identity matrix: applied canonically, and the result's fingerprint must equal
      ``scene.initial_transform_fingerprint`` (recorded by the runner or the trace packer's backfill).
    - identity or absent (older runs): the dataset scene itself, whose fingerprint must equal
      ``recorded_fingerprint`` (the ``run_started`` event's; it is the rev-0 value even when the run edited the
      scene) or else ``scene.geometry_fingerprint``.
    - ``initial_transform: null`` (a scene intervention that is not one rigid transform): the dataset scene, with a
      warning that includes ``initial_state_note``.
    """
    blk = manifest.get("scene") or {}
    want = recorded_fingerprint or blk.get("geometry_fingerprint")
    if "initial_transform" in blk and blk["initial_transform"] is None:
        note = blk.get("initial_state_note") or "the initial state is not a rigid transform of the dataset scene"
        return scene, f"{MISMATCH} ({note})"
    t = blk.get("initial_transform")
    out = scene
    if t is not None:
        try:
            m = as_matrix(t)
        except ValueError as e:
            return scene, f"{MISMATCH} (bad initial_transform: {e})"
        if not is_identity(m):
            out = apply_transform(scene, m)
            want = blk.get("initial_transform_fingerprint") or want
    if want and fingerprint_of(out) != want:
        hint = "" if "initial_transform" in blk else " (recorded without initial_transform; scene intervention?)"
        return out, MISMATCH + hint
    return out, None


__all__ = ["IDENTITY", "MISMATCH", "apply_points", "apply_transform", "as_matrix", "fingerprint_of", "is_identity",
           "reconstruct_initial", "to_list"]
