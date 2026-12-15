"""Dataset adapter base class, registry, and the scene-level API (load, list, source files).

An adapter converts one scene into a :class:`~point_cloud_skill.scene.LoadedScene` in the ``world`` frame (metres,
right-handed, +Z up), records ``source_to_world`` in its ``CoordinateContract`` and keeps ``source_index``
(canonical ID -> source row). Dataset locations are always passed in explicitly as ``root``; nothing is read from
a configuration file.

Source files: :func:`scene_source` names the exact files a load reads, relative to the root. Copying them
byte-identically to another folder (:func:`copy_source`) and loading with that folder as the root gives the same
scene (same positions, colours and geometry fingerprint), so a caller can freeze its input::

    src = scene_source("scannet", "scene0011_00", root="/data/ScanNet/scans")
    copy = copy_source(src, "session/scan")        # same relative layout under the new root
    scene = load_scene("scannet", "scene0011_00", root=copy.root)

Writing an adapter::

    @register_adapter
    class MyAdapter(DatasetAdapter):
        name = "mydata"; version = "1"; needs_root = True
        def load(self, scene_id, *, root=None, **opts) -> LoadedScene: ...
        def source_files(self, scene_id, root=None) -> list[str]: ...
        def list_scenes(self, root=None, split=None) -> list[str]: ...
"""

from __future__ import annotations

import hashlib
import os
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from point_cloud_skill.scene.loaded import LoadedScene

_REGISTRY: dict[str, type["DatasetAdapter"]] = {}


class DatasetAdapter(ABC):
    """Base class. Subclasses set ``name`` (registry key, also the ``LoadedScene.adapter`` value), ``version``
    (bump when output changes), ``needs_root`` (False for adapters without dataset files) and ``root_hint`` (what
    the root folder is, for error messages)."""

    name: ClassVar[str]
    version: ClassVar[str]
    needs_root: ClassVar[bool] = True
    root_hint: ClassVar[str] = "the dataset folder"

    def root_path(self, root: str | os.PathLike | None) -> Path:
        """``root`` as a Path. ValueError when this adapter needs a root and none is given; FileNotFoundError when
        the folder does not exist."""
        if root is None:
            raise ValueError(f"dataset {self.name!r} needs a root: {self.root_hint}")
        p = Path(root).expanduser()
        if not p.is_dir():
            raise FileNotFoundError(f"{self.name} root is not a folder: {p} (expected {self.root_hint})")
        return p

    def split_source(self, scene_id: str, root: str | os.PathLike | None) -> tuple[Path | None, str]:
        """``(root, scene_id)`` as :func:`scene_source` records them. The base checks the root (when needed) and
        keeps the id; the ``file`` adapter splits a path into folder and file name."""
        return (self.root_path(root) if self.needs_root else None), scene_id

    @abstractmethod
    def load(self, scene_id: str, *, root: str | os.PathLike | None = None, **opts: Any) -> LoadedScene:
        """Load ``scene_id`` (dataset-specific form) from ``root``. Must be deterministic for fixed files and
        options, and must not depend on where ``root`` is."""

    def source_files(self, scene_id: str, root: str | os.PathLike | None = None) -> list[str]:
        """The files :meth:`load` reads for ``scene_id``, as POSIX paths relative to ``root``, in a fixed order.
        Raises like :meth:`load` for a bad id or a missing scene. The base returns [] (no files)."""
        return []

    def list_scenes(self, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
        """Scene IDs available under ``root`` (sorted), optionally restricted to the dataset's own ``split``
        (adapter-specific values; ValueError for an unknown one). The base raises NotImplementedError."""
        raise NotImplementedError(f"adapter {getattr(self, 'name', type(self).__name__)!r} does not list scenes")


def register_adapter(cls: type[DatasetAdapter]) -> type[DatasetAdapter]:
    """Class decorator: register ``cls`` under ``cls.name``. Re-registering the same name with another class
    raises ValueError."""
    if not getattr(cls, "name", None) or not getattr(cls, "version", None):
        raise ValueError("adapter classes need non-empty 'name' and 'version'")
    prev = _REGISTRY.get(cls.name)
    if prev is not None and prev is not cls and prev.__qualname__ != cls.__qualname__:
        raise ValueError(f"adapter {cls.name!r} already registered by {prev.__qualname__}")
    _REGISTRY[cls.name] = cls
    return cls


def get_adapter(name: str) -> DatasetAdapter:
    """A fresh instance of the adapter registered as ``name``. KeyError if unknown."""
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"unknown dataset {name!r}; expected one of {sorted(_REGISTRY)}") from None


def list_adapters() -> list[str]:
    """Registered adapter names (sorted)."""
    return sorted(_REGISTRY)


def load_scene(adapter: str, scene_id: str, *, root: str | os.PathLike | None = None, **opts: Any) -> LoadedScene:
    """Load ``scene_id`` from ``root`` with the adapter registered as ``adapter``, e.g.
    ``load_scene("scannet", "scene0011_00", root="/data/ScanNet/scans")``, ``load_scene("file", "/abs/cloud.ply")``,
    ``load_scene("synthetic", "boxes3")``."""
    return get_adapter(adapter).load(scene_id, root=root, **opts)


def list_scenes(adapter: str, root: str | os.PathLike | None = None, split: str | None = None) -> list[str]:
    """Sorted scene IDs of ``adapter`` under ``root`` (``split``: the dataset's own split, see each adapter)."""
    return get_adapter(adapter).list_scenes(root, split)


def sha256_file(path: str | os.PathLike) -> str:
    """sha256 hex digest of a file's bytes (read in 1 MiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SceneSource:
    """Where one scene's input lives: load it with ``load_scene(adapter, scene_id, root=root)``.

    - ``root``: absolute folder the files are relative to (None for synthetic scenes, which read no files).
    - ``files``: the files the load reads, POSIX paths relative to ``root``, in a fixed order.
    - :attr:`paths`: the same files as absolute paths.
    """

    adapter: str
    scene_id: str
    root: Path | None
    files: tuple[str, ...]

    @property
    def paths(self) -> list[Path]:
        """Absolute paths of :attr:`files`."""
        if self.root is None:
            return []
        return [self.root / f for f in self.files]

    def load(self, **opts: Any) -> LoadedScene:
        """``load_scene(adapter, scene_id, root=root, **opts)``."""
        return load_scene(self.adapter, self.scene_id, root=self.root, **opts)


def scene_source(adapter: str, scene_id: str, *, root: str | os.PathLike | None = None) -> SceneSource:
    """The :class:`SceneSource` of ``scene_id``: root, the id to load it with, and the exact files a load reads.

    For ``file`` scenes, ``scene_id`` may be any path to the PLY file (``root`` None) or a path relative to ``root``;
    the returned source has the file's folder as ``root`` and its name as ``scene_id``, so a copy of the one file
    loads the same way. Raises like :func:`load_scene` for a bad id or a missing scene."""
    a = get_adapter(adapter)
    r, sid = a.split_source(scene_id, root)
    files = tuple(a.source_files(sid, r))
    return SceneSource(adapter=a.name, scene_id=sid, root=None if r is None else Path(r).resolve(), files=files)


def copy_source(source: SceneSource, dest_root: str | os.PathLike) -> SceneSource:
    """Copy every file of ``source`` byte-identically to the same relative path under ``dest_root`` (folders
    created as needed; existing files are overwritten) and return the source rooted there. A source without files
    is returned unchanged."""
    if not source.files:
        return source
    dest = Path(dest_root)
    for rel, src in zip(source.files, source.paths):
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
    return SceneSource(adapter=source.adapter, scene_id=source.scene_id, root=dest.resolve(), files=source.files)


__all__ = ["DatasetAdapter", "SceneSource", "copy_source", "get_adapter", "list_adapters", "list_scenes",
           "load_scene", "register_adapter", "scene_source", "sha256_file"]
