"""Render artifacts: render-ID assignment and atomic PNG / ``.npz`` persistence.

The runtime decides when to call these helpers and owns the run directory. All writes are atomic (temporary file in
the same directory, then ``os.replace``) and byte-deterministic: the same arrays always give the same file bytes and
the same ``sha256``.

Layout (relative to the run directory): ``renders/r0005_clean.png``, ``renders/r0005_ids.npz`` (array ``ids``),
``renders/r0005_depth.npz`` (array ``depth``).
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from point_cloud_skill.contracts import ArtifactRef, Handle, RenderRecord

_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def assign_render_id(rec: RenderRecord, render_id: Handle) -> RenderRecord:
    """Return a copy of ``rec`` with ``render_id`` set."""
    if not isinstance(render_id, Handle) or render_id.kind != "r" or render_id.is_candidate:
        raise ValueError(f"render_id must be an r:n Handle, got {render_id!r}")
    return replace(rec, render_id=render_id)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def png_bytes(rgb: np.ndarray) -> bytes:
    """Encode uint8[H,W,3] as PNG bytes (lossless, deterministic, no metadata)."""
    from PIL import Image

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must be uint8[H,W,3], got {rgb.dtype}{rgb.shape}")
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb), "RGB").save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def npz_bytes(**arrays: np.ndarray) -> bytes:
    """A compressed ``.npz`` readable by ``np.load``, with fixed zip timestamps so the bytes are deterministic."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            arr = io.BytesIO()
            np.lib.format.write_array(arr, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, arr.getvalue())
    return buf.getvalue()


def save_render(rec: RenderRecord, images: dict[str, np.ndarray], run_dir: str | os.PathLike,
                render_id: Handle | None = None) -> tuple[RenderRecord, list[ArtifactRef]]:
    """Write the clean PNG and the ID and depth buffers of one render under ``run_dir/renders/``.

    ``render_id`` (or ``rec.render_id`` when omitted) names the files (``r0005_*``) and is set on the returned
    record, whose ``variants`` gain ``clean``, ``ids`` and ``depth`` paths relative to ``run_dir``. Returns the new
    record and one :class:`ArtifactRef` per file (kinds ``render_png``, ``render_ids``, ``render_depth``).
    Raises ValueError without a render ID or when image shapes do not match ``rec.camera``.
    """
    rid = render_id if render_id is not None else rec.render_id
    if rid is None:
        raise ValueError("save_render needs a render_id (assign one first)")
    rec = assign_render_id(rec, rid)
    shape = (rec.camera.height, rec.camera.width)
    if images["rgb"].shape[:2] != shape or images["ids"].shape != shape or images["depth"].shape != shape:
        raise ValueError("image shapes do not match the record's camera")
    stem = f"renders/r{rid.n:04d}"
    files = {
        "clean": (f"{stem}_clean.png", "render_png", png_bytes(images["rgb"])),
        "ids": (f"{stem}_ids.npz", "render_ids", npz_bytes(ids=images["ids"].astype(np.int64, copy=False))),
        "depth": (f"{stem}_depth.npz", "render_depth", npz_bytes(depth=images["depth"].astype(np.float32, copy=False))),
    }
    refs: list[ArtifactRef] = []
    variants = dict(rec.variants)
    for variant, (rel, kind, data) in files.items():
        _atomic_write(Path(run_dir) / rel, data)
        refs.append(ArtifactRef(rel, kind, hashlib.sha256(data).hexdigest()))
        variants[variant] = rel
    return replace(rec, variants=variants), refs


def load_render(rec: RenderRecord, run_dir: str | os.PathLike) -> dict[str, np.ndarray]:
    """Read back the arrays named in ``rec.variants`` (``rgb`` from ``clean``, ``ids``, ``depth``) from ``run_dir``.
    Missing variants are skipped."""
    from PIL import Image

    out: dict[str, np.ndarray] = {}
    root = Path(run_dir)
    if "clean" in rec.variants:
        with Image.open(root / rec.variants["clean"]) as im:
            out["rgb"] = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    for key in ("ids", "depth"):
        if key in rec.variants:
            with np.load(root / rec.variants[key], allow_pickle=False) as z:
                out[key] = z[key].copy()
    return out
