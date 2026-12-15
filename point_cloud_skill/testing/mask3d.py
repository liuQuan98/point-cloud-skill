"""Fake ``pch-mask3d/1`` files for tests. No torch, no Mask3D: the arrays are written exactly as the ``pch-mask3d/1``
format describes, so the harness-side reader (:mod:`point_cloud_skill.segment.mask3d`) can be tested without the Mask3D worker.
Read them back with :func:`point_cloud_skill.segment.mask3d.from_arrays` / ``load_masks``."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from point_cloud_skill.segment.mask3d import FORMAT, cache_path


def fake_mask_arrays(rows: Sequence[Sequence[int]], scores: Sequence[float], labels: Sequence[int], *,
                     label_names: Sequence[str], fingerprint: str, n_points: int, checkpoint_id: str = "fake_ckpt",
                     scene_id: str = "synthetic:boxes3", score_min: float = 0.5, sort: bool = True,
                     **meta_extra: Any) -> dict[str, np.ndarray]:
    """The five arrays of a mask file. ``rows`` are dataset point IDs per mask; with ``sort`` rows are written by
    score descending, as the worker does."""
    order = list(range(len(rows)))
    if sort:
        order.sort(key=lambda i: (-float(scores[i]), i))
    rws = [np.unique(np.asarray(rows[i], np.int64)) for i in order]
    indptr = np.concatenate([[0], np.cumsum([r.size for r in rws])]).astype(np.int64)
    indices = np.concatenate(rws).astype(np.int64) if rws else np.zeros(0, np.int64)
    meta = {"format": FORMAT, "checkpoint_id": checkpoint_id, "mask3d_commit": "fake", "config": "fake",
            "scene_id": scene_id, "n_points": int(n_points), "geometry_fingerprint": fingerprint,
            "label_names": list(label_names), "score_min": float(score_min), "created": "2026-11-13T00:00:00",
            "runtime_s": 0.0, **meta_extra}
    return {"indptr": indptr, "indices": indices, "scores": np.asarray([scores[i] for i in order], np.float32),
            "labels": np.asarray([labels[i] for i in order], np.int32), "__meta__": np.array(json.dumps(meta))}


def write_fake_masks(cache_root: str | Path, rows: Sequence[Sequence[int]], scores: Sequence[float],
                     labels: Sequence[int], *, fingerprint: str, checkpoint_id: str = "fake_ckpt",
                     **kw: Any) -> Path:
    """Write a fake mask file at ``<cache_root>/<checkpoint_id>/<fingerprint>.npz``; returns its path."""
    arrays = fake_mask_arrays(rows, scores, labels, fingerprint=fingerprint, checkpoint_id=checkpoint_id, **kw)
    p = cache_path(checkpoint_id, fingerprint, cache_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    p.write_bytes(buf.getvalue())
    return p


__all__ = ["fake_mask_arrays", "write_fake_masks"]
