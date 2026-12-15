"""``file`` adapter: the user's own point cloud as a PLY file.

``load("/abs/cloud.ply")``, or ``load("cloud.ply", root="/abs")``. The file holds ``x``, ``y``, ``z`` (``float`` or
``double``) in metres with +Z up and optionally ``uchar`` ``red``, ``green``, ``blue`` (see
:func:`point_cloud_skill.data.ply.read_point_ply` for the exact rule and errors). Every vertex becomes a point, in
file order (canonical ID ``i`` = vertex row ``i``); the frame is taken as is (identity ``source_to_world``).

The scene id recorded in the ``LoadedScene`` is ``file:<file name>``, independent of the folder, so a copy of the
file in another folder loads as the same scene.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.data.adapters import DatasetAdapter, register_adapter
from point_cloud_skill.data.ply import FORMAT_HINT, read_point_ply
from point_cloud_skill.scene.loaded import LoadedScene


@register_adapter
class FileAdapter(DatasetAdapter):
    """``load(path, root=None)``: a PLY point cloud (module docstring). ``list_scenes(root)`` lists the ``.ply``
    files directly in ``root``."""

    name = "file"
    version = "1"
    needs_root = False
    root_hint = "the folder holding the PLY file"

    def path(self, scene_id: str, root: str | os.PathLike | None = None) -> Path:
        """The PLY path of ``scene_id`` (relative to ``root`` when given). FileNotFoundError when it is not a file;
        ValueError for a file that does not end in ``.ply``."""
        if not isinstance(scene_id, str) or not scene_id:
            raise ValueError(f"a file scene needs a path to a .ply file, got {scene_id!r}")
        p = Path(scene_id).expanduser()
        if root is not None and not p.is_absolute():
            p = Path(root).expanduser() / p
        if not p.is_file():
            raise FileNotFoundError(f"point cloud file not found: {p}")
        if p.suffix.lower() != ".ply":
            raise ValueError(f"{p}: not a .ply file. {FORMAT_HINT}")
        return p

    def split_source(self, scene_id: str, root: str | os.PathLike | None) -> tuple[Path | None, str]:
        p = self.path(scene_id, root).resolve()
        return p.parent, p.name

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        """The PLY file, relative to ``root`` (without a root: its name, relative to its own folder)."""
        p = self.path(scene_id, root).resolve()
        if root is None:
            return [p.name]
        return [p.relative_to(Path(root).expanduser().resolve()).as_posix()]

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        if split is not None:
            raise ValueError(f"file scenes have no splits, got split={split!r}")
        r = self.root_path(root)
        return sorted(p.name for p in r.iterdir() if p.is_file() and p.suffix.lower() == ".ply")

    def load(self, scene_id: str, *, root: str | os.PathLike | None = None, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown file load options {sorted(opts)}")
        p = self.path(scene_id, root)
        xyz, rgb = read_point_ply(p)
        n = len(xyz)
        return LoadedScene(xyz=xyz, rgb=rgb, normals=None, coord=CoordinateContract(),
                           source_index=np.arange(n, dtype=np.int64), scene_id=f"{self.name}:{p.name}",
                           adapter=self.name, adapter_version=self.version,
                           meta={"n_source": int(n), "has_rgb": rgb is not None})
