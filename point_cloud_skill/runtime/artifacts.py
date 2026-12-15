"""Run-directory layout and atomic writes.

::

    <run_dir>/run.json                     manifest (config, track, scene, versions, seeds, contracts version)
    <run_dir>/events.jsonl                 every event (TranscriptWriter)
    <run_dir>/renders/r0005_clean.png      agent-visible variants; r0005_ids.npz, r0005_depth.npz
    <run_dir>/artifacts/...                memberships, answer.json, grounding_*.npy, hints
    <run_dir>/snapshots/rev_0003.npz       before each destructive commit

All writes go to a temporary file in the same directory, then ``os.replace``. Paths stored in records and events
are relative to the run directory, with forward slashes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.contracts import ArtifactRef


def atomic_write_bytes(path: Path, data: bytes, fsync: bool = True) -> None:
    """Write ``data`` to ``path`` atomically (temp file in the same directory, optional fsync, rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    """Pretty, key-sorted JSON written atomically."""
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def png_bytes(rgb: np.ndarray) -> bytes:
    """Encode ``uint8[H, W, 3]`` (or ``[H, W]``) as PNG. Never resized."""
    from PIL import Image

    a = np.ascontiguousarray(rgb)
    if a.dtype != np.uint8:
        raise ValueError(f"PNG images must be uint8, got {a.dtype}")
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", optimize=False, compress_level=1)
    return buf.getvalue()


def npz_bytes(**arrays: np.ndarray) -> bytes:
    """Compressed ``.npz`` bytes."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def npy_bytes(a: np.ndarray) -> bytes:
    """``.npy`` bytes."""
    buf = io.BytesIO()
    np.save(buf, np.asarray(a), allow_pickle=False)
    return buf.getvalue()


def sha256_bytes(data: bytes) -> str:
    """Hex sha256."""
    return hashlib.sha256(data).hexdigest()


class RunDir:
    """Helper over one run directory. Owns path conventions; every write is atomic and returns an
    :class:`ArtifactRef` (path relative to the run directory, kind tag, sha256 of the bytes). ``fsync=True``
    also fsyncs artifact files (the manifest is always fsynced)."""

    def __init__(self, root: Path, fsync: bool = False) -> None:
        self.root = Path(root)
        self.fsync = fsync
        for sub in ("renders", "artifacts", "snapshots"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def manifest_path(self) -> Path:
        """``run.json``."""
        return self.root / "run.json"

    @property
    def events_path(self) -> Path:
        """``events.jsonl``."""
        return self.root / "events.jsonl"

    def rel(self, path: Path) -> str:
        """``path`` relative to the run directory, forward slashes."""
        return Path(path).resolve().relative_to(self.root.resolve()).as_posix()

    def abs(self, rel: str) -> Path:
        """Absolute path of a run-relative path. Refuses paths escaping the run directory."""
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise ValueError(f"path escapes the run directory: {rel!r}")
        return p

    def write(self, rel: str, data: bytes, kind: str) -> ArtifactRef:
        """Write ``data`` at run-relative ``rel``."""
        p = self.abs(rel)
        atomic_write_bytes(p, data, fsync=self.fsync)
        return ArtifactRef(path=self.rel(p), kind=kind, sha256=sha256_bytes(data))

    @staticmethod
    def render_stem(n: int) -> str:
        """``r0005`` for render ``r:5``."""
        return f"r{n:04d}"

    def write_render_png(self, n: int, variant: str, rgb: np.ndarray) -> ArtifactRef:
        """``renders/r{n:04d}_{variant}.png``."""
        return self.write(f"renders/{self.render_stem(n)}_{variant}.png", png_bytes(rgb), f"render_{variant}")

    def write_render_buffer(self, n: int, name: str, a: np.ndarray, **extra: np.ndarray) -> ArtifactRef:
        """``renders/r{n:04d}_{name}.npz`` with the array named ``name`` (``ids`` or ``depth``) plus any ``extra``
        arrays (``ids`` of a cutaway render also holds ``cutaway_hidden``)."""
        return self.write(f"renders/{self.render_stem(n)}_{name}.npz", npz_bytes(**{name: a}, **extra),
                          f"render_{name}")

    def write_json(self, rel: str, obj: Any, kind: str) -> ArtifactRef:
        """Pretty JSON artifact."""
        data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        return self.write(rel, data, kind)

    def write_npy(self, rel: str, a: np.ndarray, kind: str) -> ArtifactRef:
        """``.npy`` artifact."""
        return self.write(rel, npy_bytes(a), kind)

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """(Re)write ``run.json``."""
        atomic_write_json(self.manifest_path, manifest)
