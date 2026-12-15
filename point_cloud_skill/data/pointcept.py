"""Shared reader of Pointcept-preprocessed rooms (``coord.npy``, ``color.npy``, optional ``normal.npy``), used by the
S3DIS and Structured3D adapters. Other files in a room folder (``segment.npy``, ``instance.npy``, ...) are not read.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from point_cloud_skill.data.voxel import voxel_representatives

#: Files read from a room folder, in this order (``normal.npy`` only when present).
ROOM_FILES = ("coord.npy", "color.npy", "normal.npy")


def room_files(room: Path) -> list[str]:
    """Names of the files :func:`load_room` reads from ``room`` (``coord.npy`` and ``color.npy`` must exist)."""
    for name in ROOM_FILES[:2]:
        if not (room / name).is_file():
            raise FileNotFoundError(f"room file not found: {room / name}")
    return [n for n in ROOM_FILES if (room / n).is_file()]


def load_room(room: Path, voxel_m: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int]:
    """``(xyz float64, rgb uint8, normals float32 or None, source_index int64, n_source)`` of one room.

    ``voxel_m``: deterministic voxel downsampling (:func:`~point_cloud_skill.data.voxel.voxel_representatives`);
    None or 0 keeps every point. Colours that are not uint8 are rounded and clipped to 0-255."""
    room_files(room)
    coord = np.load(room / "coord.npy", allow_pickle=False).astype(np.float64)
    n_source = len(coord)
    idx = voxel_representatives(coord, float(voxel_m)) if voxel_m else np.arange(n_source, dtype=np.int64)
    rgb = np.load(room / "color.npy", allow_pickle=False)[idx]
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    normals = None
    if (room / "normal.npy").is_file():
        normals = np.asarray(np.load(room / "normal.npy", mmap_mode="r")[idx], dtype=np.float32)
    return coord[idx], rgb, normals, idx, n_source
