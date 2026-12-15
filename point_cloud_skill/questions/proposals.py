"""Scan2Cap's per-scene Mask3D proposal files, read without torch.

The Scan2Cap download (3D-LLaVA evaluation data, ``densecap_scanrefer/``) ships ``mask3d_inst_seg/<scan>.pt``: a list
of dicts ``{"label": str, "segments": [point index, ...]}`` saved with ``torch.save``. The list index is the
proposal id a Scan2Cap item names (``pred_id``); ``segments`` are ``_vh_clean_2.ply`` vertex rows, i.e. the point ids
of the ScanNet scene loaded without voxelisation.

The zip's ``data.pkl`` is unpickled with every global and persistent id refused, so only plain lists, dicts,
strings and numbers load and reading cannot run code.
"""

from __future__ import annotations

import io
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np


class ProposalFileError(ValueError):
    """A proposal file is missing, unreadable or not a list of ``{label, segments}`` dicts."""


class _NoGlobals(pickle.Unpickler):
    """Unpickler that refuses every global and persistent id (tensors), so loading cannot run code."""

    def find_class(self, module: str, name: str) -> Any:  # noqa: D401
        raise pickle.UnpicklingError(f"refusing global {module}.{name} in a proposal file")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("refusing tensor storage in a proposal file (plain lists expected)")


def read_proposals(path: str | os.PathLike) -> list[dict[str, Any]]:
    """The proposal list of one ``torch.save`` file (zip format, plain Python objects only). Raises
    :class:`ProposalFileError` for a missing, unreadable or malformed file."""
    p = Path(path)
    if not p.is_file():
        raise ProposalFileError(f"no proposal file {p}")
    try:
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if len(names) != 1:
                raise ProposalFileError(f"{p}: expected one data.pkl, found {len(names)}")
            obj = _NoGlobals(io.BytesIO(zf.read(names[0]))).load()
    except (zipfile.BadZipFile, pickle.UnpicklingError, EOFError, ValueError) as e:
        if isinstance(e, ProposalFileError):
            raise
        raise ProposalFileError(f"cannot read proposal file {p}: {e}") from None
    if not isinstance(obj, list) or not all(isinstance(d, dict) and "segments" in d for d in obj):
        raise ProposalFileError(f"{p}: expected a list of {{label, segments}} dicts")
    return obj


def proposal_point_ids(proposals: Sequence[dict[str, Any]], proposal_id: int) -> np.ndarray:
    """Sorted unique point ids (int64) of proposal ``proposal_id`` (its list index). IndexError when out of range,
    ValueError when the proposal is empty or holds a negative index."""
    if not 0 <= int(proposal_id) < len(proposals):
        raise IndexError(f"proposal {proposal_id} out of range 0..{len(proposals) - 1}")
    ids = np.unique(np.asarray(proposals[int(proposal_id)]["segments"], dtype=np.int64).reshape(-1))
    if ids.size == 0:
        raise ValueError(f"proposal {proposal_id} is empty")
    if ids[0] < 0:
        raise ValueError(f"proposal {proposal_id} holds a negative point index")
    return ids


__all__ = ["ProposalFileError", "proposal_point_ids", "read_proposals"]
