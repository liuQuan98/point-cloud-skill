"""``synthetic`` adapter: the built-in fixtures (:mod:`point_cloud_skill.scene.fixtures`); no root, no files."""

from __future__ import annotations

import os
from typing import Any

from point_cloud_skill.data.adapters import DatasetAdapter, register_adapter
from point_cloud_skill.scene import fixtures
from point_cloud_skill.scene.loaded import LoadedScene


@register_adapter
class SyntheticAdapter(DatasetAdapter):
    """``load("boxes3", root=None, gt_dir=None)`` returns :func:`point_cloud_skill.scene.fixtures.make`. A ``root``
    is accepted and ignored (there are no dataset files)."""

    name = fixtures.ADAPTER
    version = fixtures.ADAPTER_VERSION
    needs_root = False

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        """The fixture names (``root`` is ignored). The fixtures have no splits: ``split`` must be None."""
        if split is not None:
            raise ValueError(f"the synthetic fixtures have no splits, got split={split!r}")
        return sorted(fixtures.NAMES)

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        if scene_id not in fixtures.NAMES:
            raise KeyError(f"unknown synthetic scene {scene_id!r}; expected one of {sorted(fixtures.NAMES)}")
        return []

    def load(self, scene_id: str, *, root: str | os.PathLike | None = None,
             gt_dir: str | os.PathLike | None = None, **opts: Any) -> LoadedScene:
        if opts:
            raise TypeError(f"unknown synthetic load options {sorted(opts)}")
        return fixtures.make(scene_id, gt_dir=gt_dir)
