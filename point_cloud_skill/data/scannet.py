"""ScanNet v2 adapter (raw ``scans/<scene>/`` tree), ``root`` = the folder holding the ``sceneXXXX_XX`` folders.

Points are the vertices of ``<scene>_vh_clean_2.ply`` (positions + RGB), **all of them** by default, in file order:
canonical ID ``i`` is PLY vertex ``source_index[i]``. This is the same vertex order as
``_vh_clean_2.labels.ply`` and ``_vh_clean_2.0.010000.segs.json`` ``segIndices`` (checked on scene0011_00:
237,360 vertices in all three, identical positions in ``labels.ply``; open3d's ``read_triangle_mesh`` gives the
same order too), and the order that per-scene Mask3D proposal files index. Units are metres and ScanNet is already
+Z up.

Frame (``aligned=True``, the default): ``world = axisAlignment @ source``, where ``axisAlignment`` is the 4x4 matrix
in ``<scene>.txt`` (a rotation about +Z plus a translation that puts the floor near z=0 and the room's walls along
the axes). ``source_to_world`` records that matrix; ``aligned=False`` keeps the raw scan frame (identity). A scene
without an ``axisAlignment`` line (none of the 1513 ``scans/`` scenes of ScanNet v2; the ``scans_test`` scenes)
falls back to identity and records ``meta["axis_alignment"] = "absent"``.

The aligned frame is the frame of ScanRefer / ReferIt3D boxes and of the situated benchmark poses: on scene0011_00
the axis-aligned box of each object's vertices after ``axisAlignment`` reproduces LL3DA's
``scene0011_00_aligned_bbox.npy`` to 2.3e-7 m.

Files read: ``<scene>/<scene>_vh_clean_2.ply`` and, when it exists, ``<scene>/<scene>.txt``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.data.adapters import DatasetAdapter, register_adapter
from point_cloud_skill.data.ply import read_ply_vertices
from point_cloud_skill.data.voxel import voxel_representatives
from point_cloud_skill.scene.loaded import LoadedScene

SCENE_RE = re.compile(r"^scene[0-9]{4}_[0-9]{2}$")
_SPLIT_DIR = Path(__file__).resolve().parent / "meta"
SPLITS = ("train", "val", "test")


def read_axis_alignment(meta_file: str | os.PathLike) -> np.ndarray | None:
    """The 4x4 ``axisAlignment`` matrix (row-major, float64) from a ScanNet ``<scene>.txt``, or None if absent."""
    with open(meta_file, encoding="utf-8") as f:
        for line in f:
            key, _, value = line.partition("=")
            if key.strip() == "axisAlignment":
                vals = [float(t) for t in value.split()]
                if len(vals) != 16:
                    raise ValueError(f"{meta_file}: axisAlignment needs 16 numbers, got {len(vals)}")
                m = np.array(vals, dtype=np.float64).reshape(4, 4)
                if not np.all(np.isfinite(m)):
                    raise ValueError(f"{meta_file}: non-finite axisAlignment")
                return m
    return None


def split_ids(split: str) -> list[str]:
    """Official ScanNet v2 scene IDs of ``split`` (``train`` 1201, ``val`` 312, ``test`` 100), sorted.

    Vendored from the ScanNet benchmark lists (``scannetv2_<split>.txt``) in ``point_cloud_skill/data/meta``.
    """
    if split not in SPLITS:
        raise ValueError(f"ScanNet split must be one of {SPLITS}, got {split!r}")
    text = (_SPLIT_DIR / f"scannetv2_{split}.txt").read_text(encoding="utf-8")
    return sorted({t for t in text.split() if SCENE_RE.match(t)})


def check_scene_id(scene_id: str) -> str:
    """``scene_id`` if it looks like ``scene0011_00``, else ValueError."""
    if not isinstance(scene_id, str) or not SCENE_RE.match(scene_id):
        raise ValueError(f"ScanNet scene id must look like 'scene0011_00', got {scene_id!r}")
    return scene_id


def scene_files(root: str | os.PathLike, scene_id: str) -> tuple[Path, Path]:
    """``(<root>/<scene>/<scene>_vh_clean_2.ply, <root>/<scene>/<scene>.txt)``; the PLY must exist
    (FileNotFoundError), the meta file may be absent."""
    d = Path(root) / check_scene_id(scene_id)
    ply = d / f"{scene_id}_vh_clean_2.ply"
    if not ply.is_file():
        raise FileNotFoundError(f"ScanNet scene not found: {ply}")
    return ply, d / f"{scene_id}.txt"


@register_adapter
class ScanNetAdapter(DatasetAdapter):
    """``load("scene0011_00", root=..., aligned=True, voxel_m=None)``.

    - Points: every ``_vh_clean_2.ply`` vertex; positions float64 (from float32) in metres, colours uint8, no
      normals (the mesh has none; segmentation computes its own).
    - ``aligned``: apply ``axisAlignment`` (default True). ``coord.source_to_world`` holds the applied matrix.
    - ``voxel_m``: optional deterministic voxel downsampling (metres; default None keeps every vertex), applied in
      ``world``. ``source_index`` maps canonical IDs to PLY vertex rows.
    """

    name = "scannet"
    version = "1"
    root_hint = "the folder holding the sceneXXXX_XX scan folders (ScanNet v2 'scans')"

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        """Sorted scene IDs that have a ``_vh_clean_2.ply`` under ``root``; ``split`` (``train``/``val``/``test``)
        keeps only the official split's scenes."""
        r = self.root_path(root)
        keep = set(split_ids(split)) if split is not None else None
        found = sorted(p.parent.name for p in r.glob("scene*_*/scene*_*_vh_clean_2.ply")
                       if SCENE_RE.match(p.parent.name) and p.name == f"{p.parent.name}_vh_clean_2.ply")
        return found if keep is None else [s for s in found if s in keep]

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        ply, meta = scene_files(self.root_path(root), scene_id)
        return [f"{scene_id}/{ply.name}"] + ([f"{scene_id}/{meta.name}"] if meta.is_file() else [])

    def load(self, scene_id: str, *, root: str | os.PathLike | None = None, aligned: bool = True,
             voxel_m: float | None = None, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown ScanNet load options {sorted(opts)}")
        ply, meta_file = scene_files(self.root_path(root), scene_id)
        v = read_ply_vertices(ply)
        src = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
        rgb_all = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)
        n_source = len(src)
        axis = read_axis_alignment(meta_file) if meta_file.is_file() else None
        s2w = axis if (aligned and axis is not None) else np.eye(4)
        world = src @ s2w[:3, :3].T + s2w[:3, 3] if aligned and axis is not None else src
        if voxel_m:
            idx = voxel_representatives(world, float(voxel_m))
        else:
            idx = np.arange(n_source, dtype=np.int64)
        coord = CoordinateContract(source_to_world=tuple(tuple(float(x) for x in row) for row in s2w))
        axis_state = "absent" if axis is None else ("applied" if aligned else "not_applied")
        return LoadedScene(
            xyz=world[idx], rgb=rgb_all[idx], normals=None, coord=coord, source_index=idx,
            scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
            meta={"aligned": bool(aligned), "axis_alignment": axis_state,
                  "voxel_m": float(voxel_m) if voxel_m else None, "n_source": int(n_source)},
        )


__all__ = ["SCENE_RE", "SPLITS", "ScanNetAdapter", "check_scene_id", "read_axis_alignment", "read_ply_vertices",
           "scene_files", "split_ids"]
