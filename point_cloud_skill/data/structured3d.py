"""Structured3D adapter (Pointcept ``.npy`` rooms), ``root`` = the preprocessed Structured3D folder.

Layout under the root: ``{train,val,test}/scene_xxxxx/room_yyy/{coord,color,normal}.npy`` (other files in the room
folder are not read). Scene IDs are ``"<split>/scene_xxxxx/room_yyy"``, e.g. ``"val/scene_03000/room_171"``.

Frame: the Pointcept files are already **metres and +Z up**, so ``source_to_world`` is the identity. Evidence:

- Pointcept's ``preprocess_structured3d.py`` divides the original millimetre depths and camera positions by 1000
  and ends with a y<->z swap that makes Z vertical.
- On 13 val rooms (room_171 plus 12 random ones): the 1st z-percentile is 0.000-0.006 m (floor at z=0), the 99th is
  2.4-2.8 m (ceiling height), horizontal extents are 1.7-9.4 m, and points in the lowest and highest 2 % of z have
  ``|normal_z|`` near 1 (floor and ceiling planes). In millimetres or with Y up none of this would hold.

Caveat for annotations in the *original* Structured3D frame (``annotation_3d.json``, mm, Z up): reading Pointcept's
code, its camera translations map original ``(x, y, z)`` to ``(y, x, z) / 1000``, an x<->y swap (a reflection,
det -1); whether the fused cloud is mirrored relative to the original layout was not verified.
"""

from __future__ import annotations

import os
import re
from typing import Any

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.data.adapters import DatasetAdapter, register_adapter
from point_cloud_skill.data.pointcept import load_room, room_files
from point_cloud_skill.scene.loaded import LoadedScene

SPLITS = ("train", "val", "test")
SCENE_RE = re.compile(r"^(train|val|test)/scene_[0-9]{5}/room_[0-9]+$")


def check_scene_id(scene_id: str) -> str:
    if not isinstance(scene_id, str) or not SCENE_RE.match(scene_id):
        raise ValueError(f"Structured3D scene id must look like 'val/scene_03000/room_171', got {scene_id!r}")
    return scene_id


@register_adapter
class Structured3DAdapter(DatasetAdapter):
    """``load("val/scene_03000/room_171", root=..., voxel_m=None)``.

    - Positions float64 (from float32 files) in metres, ``world`` = file frame (identity ``source_to_world``);
      colours uint8; normals float32.
    - ``voxel_m``: optional deterministic voxel downsampling (metres; default None keeps every point), as in the
      S3DIS adapter. ``source_index`` maps canonical IDs to file rows.
    """

    name = "structured3d"
    version = "1"
    root_hint = "the preprocessed Structured3D folder (Pointcept .npy form) holding train/val/test"

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        """Sorted ``<split>/scene_xxxxx/room_yyy`` IDs that have a ``coord.npy``; ``split`` restricts to one of
        ``train``/``val``/``test`` (the dataset's own directories)."""
        if split is not None and split not in SPLITS:
            raise ValueError(f"Structured3D split must be one of {SPLITS}, got {split!r}")
        r = self.root_path(root)
        ids = ("/".join(p.parts[-4:-1]) for p in r.glob(f"{split or '*'}/scene_*/room_*/coord.npy"))
        return sorted(i for i in ids if SCENE_RE.match(i))

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        room = self.root_path(root) / check_scene_id(scene_id)
        return [f"{scene_id}/{n}" for n in room_files(room)]

    def load(self, scene_id: str, *, root: str | os.PathLike | None = None, voxel_m: float | None = None,
             **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown Structured3D load options {sorted(opts)}")
        room = self.root_path(root) / check_scene_id(scene_id)
        xyz, rgb, normals, idx, n_source = load_room(room, voxel_m)
        return LoadedScene(
            xyz=xyz, rgb=rgb, normals=normals, coord=CoordinateContract(), source_index=idx,
            scene_id=f"{self.name}:{scene_id}", adapter=self.name, adapter_version=self.version,
            meta={"voxel_m": float(voxel_m) if voxel_m else None, "n_source": int(n_source)},
        )
