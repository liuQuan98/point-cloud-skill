"""Precomputed per-scene proposal lists as a Mask3D source.

Some benchmark bundles ship class-agnostic Mask3D proposals per scene as a list of dicts ``{"label": str, "segments":
[point index, ...]}`` saved with ``torch.save`` (e.g. a bundle's ``inputs/mask3d_proposals/<scene>.pt`` with 100
proposals per scene). The list index is the proposal id that tasks refer to (a caption task's ``proposal_id``);
``segments`` are row indices of the scene file, i.e. the canonical point IDs of a scene loaded without voxelization.

This module reads such a file **without torch** (the zip's ``data.pkl`` is unpickled with every global refused, so
only plain lists, dicts, strings and numbers load) and turns it into a validated
:class:`~point_cloud_skill.segment.mask3d.MaskSet` (checkpoint id :data:`BUNDLE_CHECKPOINT`), so ``candidate.propose
scale:"mask3d"`` and its reader, validation, cache key and conditions work unchanged:

- rows keep the proposal order (row ``r`` = proposal id ``r``); the files carry no scores, so every score is 1.0 and
  ``meta.scores_known`` is false (the tool then lists no scores and says the masks are numbered in file order);
- the ``label`` field becomes ``label_names``; it reaches the agent only in the ``labels`` condition, like any
  Mask3D class name (masks-only ignores it);
- :func:`load_bundle_source` falls back to the run's own cached Mask3D masks when the bundle has no file for
  the scene.

Nothing here reads labels or annotations of the dataset: the proposals are a model's output on xyz/rgb.
"""

from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from point_cloud_skill.segment.mask3d import FORMAT, Mask3DError, MaskSet, from_arrays, plain_fingerprint

#: Checkpoint id recorded for bundle proposals (``run.json`` ``config.mask3d.checkpoint_id``).
BUNDLE_CHECKPOINT = "proposal_file"


class _NoGlobals(pickle.Unpickler):
    """Unpickler that refuses every global and persistent id (tensors), so loading cannot run code."""

    def find_class(self, module: str, name: str) -> Any:  # noqa: D401
        raise pickle.UnpicklingError(f"refusing global {module}.{name} in a proposal file")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("refusing tensor storage in a proposal file (plain lists expected)")


def read_bundle_proposals(path: str | Path) -> list[dict[str, Any]]:
    """The proposal list of one ``torch.save`` file (zip format, plain Python objects only). Raises
    :class:`~point_cloud_skill.segment.mask3d.Mask3DError` (``INVALID_OUTPUT``) for a missing, unreadable or malformed file."""
    p = Path(path)
    if not p.is_file():
        raise Mask3DError("INVALID_OUTPUT", f"no proposal file {p}")
    try:
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if len(names) != 1:
                raise Mask3DError("INVALID_OUTPUT", f"{p}: expected one data.pkl, found {len(names)}")
            obj = _NoGlobals(io.BytesIO(zf.read(names[0]))).load()
    except (zipfile.BadZipFile, pickle.UnpicklingError, EOFError, ValueError) as e:
        raise Mask3DError("INVALID_OUTPUT", f"cannot read proposal file {p}: {e}") from None
    if not isinstance(obj, list) or not all(isinstance(d, dict) and "segments" in d for d in obj):
        raise Mask3DError("INVALID_OUTPUT", f"{p}: expected a list of {{label, segments}} dicts")
    return obj


def proposal_ids(proposals: Sequence[dict[str, Any]], proposal_id: int) -> np.ndarray:
    """Sorted unique point IDs of proposal ``proposal_id`` (its list index). IndexError when out of range."""
    if not 0 <= int(proposal_id) < len(proposals):
        raise IndexError(f"proposal {proposal_id} out of range 0..{len(proposals) - 1}")
    return np.unique(np.asarray(proposals[int(proposal_id)]["segments"], dtype=np.int64))


def bundle_maskset(proposals: Sequence[dict[str, Any]], *, n_points: int, geometry_fingerprint: str,
                   scene_id: str = "", checkpoint_id: str = BUNDLE_CHECKPOINT, source: str | None = None) -> MaskSet:
    """A validated :class:`MaskSet` from a proposal list (rows in list order, scores 1.0, ``scores_known: false``).
    Raises :class:`Mask3DError` (``INVALID_OUTPUT``) when a point index is outside ``[0, n_points)``."""
    rows = [np.unique(np.asarray(d.get("segments", []), dtype=np.int64)) for d in proposals]
    names = sorted({str(d.get("label", "")) for d in proposals})
    lut = {n: i for i, n in enumerate(names)}
    indptr = np.concatenate([[0], np.cumsum([r.size for r in rows])]).astype(np.int64)
    indices = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    meta = {"format": FORMAT, "checkpoint_id": checkpoint_id, "mask3d_commit": "bundle", "config": "bundle",
            "scene_id": scene_id, "n_points": int(n_points), "geometry_fingerprint": geometry_fingerprint,
            "label_names": names, "score_min": 0.0, "created": "", "runtime_s": 0.0, "scores_known": False,
            "row_order": "proposal_id", "source": source}
    arrays = {"indptr": indptr, "indices": indices, "scores": np.ones(len(rows), np.float32),
              "labels": np.asarray([lut[str(d.get("label", ""))] for d in proposals], np.int32),
              "__meta__": np.array(json.dumps(meta))}
    return from_arrays(arrays, n_points=n_points, geometry_fingerprint=geometry_fingerprint)


def load_bundle_source(scene: Any, mode: str, proposals_path: str | Path | None, *,
                       fallback: bool = True, **fallback_kw: Any) -> Any:
    """A :class:`~point_cloud_skill.segment.mask3d_proposals.Mask3DSource` for the plain loaded ``scene`` from a bundle file
    (``mode``: ``off`` | ``masks`` | ``labels``). When the file is absent and ``fallback`` is set, the run's own cached
    masks are used (:func:`~point_cloud_skill.segment.mask3d_proposals.load_source` with ``fallback_kw``); otherwise, or when
    the file is unusable, the source has no masks and a ``reason`` (the tool answers ``PRECONDITION_FAILED``)."""
    from point_cloud_skill.segment.mask3d_proposals import MODES, Mask3DSource, load_source

    if mode not in MODES:
        raise ValueError(f"proposal_mask3d must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return Mask3DSource("off")
    sid = str(getattr(scene, "scene_id", "?"))
    p = None if proposals_path is None else Path(proposals_path)
    if p is None or not p.is_file():
        if fallback:
            src = load_source(scene, mode, **fallback_kw)
            src.extra["bundle"] = f"no bundle proposals for {sid}; fell back to the cached Mask3D masks"
            return src
        return Mask3DSource(mode, None, f"no bundle proposals for {sid}", policy=BUNDLE_CHECKPOINT,
                            checkpoint_id=BUNDLE_CHECKPOINT)
    fp = plain_fingerprint(scene)
    try:
        masks = bundle_maskset(read_bundle_proposals(p), n_points=int(len(scene.xyz)), geometry_fingerprint=fp,
                               scene_id=sid, source=p.name)
    except Mask3DError as e:
        return Mask3DSource(mode, None, f"bundle proposals for {sid} unusable: {e}", scene_fingerprint=fp,
                            policy=BUNDLE_CHECKPOINT, checkpoint_id=BUNDLE_CHECKPOINT)
    return Mask3DSource(mode, masks, "", scene_fingerprint=fp, policy=BUNDLE_CHECKPOINT)


__all__ = ["BUNDLE_CHECKPOINT", "bundle_maskset", "load_bundle_source", "proposal_ids", "read_bundle_proposals"]
