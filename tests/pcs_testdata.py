"""Paths of real datasets and benchmark downloads for the tests that use them (they skip when a path is absent).

Set ``PCS_TEST_DATA_CONFIG`` to a YAML file mapping keys to folders, e.g.::

    scannet: /data/ScanNet/scans          # the folder holding the sceneXXXX_XX scan folders
    s3dis: /data/S3DIS                    # Pointcept .npy form
    structured3d: /data/Structured3D      # Pointcept .npy form
    scanqa: /data/ScanQA                  # one key per benchmark: its download folder (pope: the zip is fine)
    scan2cap: /data/3D-LLaVA/eval_info/densecap_scanrefer
    sqa3d: /data/SQA3D/sqa_task/balanced
    msqa: /data/MSQA
    real3dqa: /data/Real-3DQA
    relspatialqa: /data/ScanReQA          # relspatialqa and absspatialqa share the ScanReQA folder
    absspatialqa: /data/ScanReQA
    pope: /data/3D-POPE/scannet_scannet200.zip
    scanrefer: /data/ScanRefer
    multi3drefer: /data/Multi3DRefer

A point-cloud-harness ``data.local.yaml`` (profiles of its own key names) is accepted too: the selected profile is
used and its keys are translated (``scannet_scans`` -> ``scannet``, ``sqa3d_original`` -> ``sqa3d``, ``scanreqa``
-> ``relspatialqa``/``absspatialqa``, ``pope3d`` -> ``pope``, ``scan2cap_mask3d`` -> ``scan2cap``).

Nothing here hard-codes a location; without the variable every real-data test skips.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ENV = "PCS_TEST_DATA_CONFIG"
_ALIASES = {"scannet": ("scannet_scans",), "sqa3d": ("sqa3d_original",), "relspatialqa": ("scanreqa",),
            "absspatialqa": ("scanreqa",), "pope": ("pope3d",), "scan2cap": ("scan2cap_mask3d",)}


@lru_cache(maxsize=1)
def _paths() -> dict[str, str]:
    cfg = os.environ.get(ENV)
    if not cfg or not Path(cfg).is_file():
        return {}
    import yaml

    doc = yaml.safe_load(Path(cfg).read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        return {}
    prof = doc.get("profile")
    if isinstance(prof, str) and isinstance(doc.get(prof), dict):
        doc = doc[prof]
    return {str(k): str(v) for k, v in doc.items() if isinstance(v, (str, os.PathLike)) and str(v).strip()}


def data_path(key: str) -> Path | None:
    """The configured path of ``key`` when it exists on disk, else None."""
    paths = _paths()
    for k in (*_ALIASES.get(key, ()), key):  # a harness file's own key first (its "sqa3d" is another download)
        if k in paths:
            p = Path(paths[k]).expanduser()
            return p if p.exists() else None
    return None
