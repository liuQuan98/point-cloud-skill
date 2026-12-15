"""S3DIS adapter (Pointcept ``.npy`` rooms), ``root`` = the preprocessed S3DIS folder.

Layout under the root: ``Area_k/<room>/{coord,color,normal}.npy`` (other files in the room folder are not read).
Units are metres and the frame is already +Z up, so ``source_to_world`` is the identity (no centring or
normalisation).
"""

from __future__ import annotations

import os
import re
from typing import Any

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.data.adapters import DatasetAdapter, register_adapter
from point_cloud_skill.data.pointcept import load_room, room_files
from point_cloud_skill.scene.loaded import LoadedScene

SCENE_RE = re.compile(r"^Area_[1-6]/[A-Za-z]+_[0-9]+$")


def check_scene_id(scene_id: str) -> str:
    if not isinstance(scene_id, str) or not SCENE_RE.match(scene_id):
        raise ValueError(f"S3DIS scene id must look like 'Area_5/office_19', got {scene_id!r}")
    return scene_id


@register_adapter
class S3DISAdapter(DatasetAdapter):
    """``load("Area_5/office_19", root=..., voxel_m=0.02)``.

    - ``voxel_m``: deterministic voxel downsampling (metres; default 0.02; None or 0 keeps every point). The
      representative of a voxel is the point nearest its centre, ties to the smallest original index
      (:func:`point_cloud_skill.data.voxel.voxel_representatives`); ``source_index`` maps canonical IDs to those rows.
    - Positions are float64 (from float32 files), colours uint8, normals float32.
    """

    name = "s3dis"
    version = "1"
    root_hint = "the preprocessed S3DIS folder (Pointcept .npy form) holding Area_1 ... Area_6"

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        """``Area_k/<room>`` IDs that have a ``coord.npy`` under ``root``; ``split`` (``Area_1`` ... ``Area_6``, the
        dataset's own area directories) keeps one area."""
        if split is not None and not re.fullmatch(r"Area_[1-6]", str(split)):
            raise ValueError(f"S3DIS split must be an area 'Area_1' ... 'Area_6', got {split!r}")
        r = self.root_path(root)
        return sorted(f"{p.parent.parent.name}/{p.parent.name}" for p in r.glob(f"{split or 'Area_*'}/*/coord.npy")
                      if SCENE_RE.match(f"{p.parent.parent.name}/{p.parent.name}"))

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        room = self.root_path(root) / check_scene_id(scene_id)
        return [f"{scene_id}/{n}" for n in room_files(room)]

    def load(self, scene_id: str, *, root: str | os.PathLike | None = None, voxel_m: float | None = 0.02,
             **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown S3DIS load options {sorted(opts)}")
        room = self.root_path(root) / check_scene_id(scene_id)
        xyz, rgb, normals, idx, n_source = load_room(room, voxel_m)
        return LoadedScene(
            xyz=xyz, rgb=rgb, normals=normals, coord=CoordinateContract(), source_index=idx,
            scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
            meta={"voxel_m": float(voxel_m) if voxel_m else None, "n_source": int(n_source)},
        )
