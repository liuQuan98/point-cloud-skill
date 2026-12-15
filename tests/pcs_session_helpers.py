"""Helpers of the session-layer and command-line tests: a workspace folder as the current directory (fixture ``ws``,
re-exported by ``tests/session/conftest.py`` and ``tests/cli/conftest.py``), starting sessions and sending actions
through :mod:`point_cloud_skill.session.api` (in-process), small PLY writers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from point_cloud_skill.session import api


@pytest.fixture
def ws(run_dir, monkeypatch) -> Path:
    """An empty workspace (inside ``outputs/pytest``) as the current directory, without pcs environment variables."""
    monkeypatch.chdir(run_dir)
    for var in ("PCS_RUNS_DIR", "PCS_MASK3D_HOME", "PCS_MASK3D_CACHE", "PCS_DEBUG"):
        monkeypatch.delenv(var, raising=False)
    return run_dir


def runs(ws: Path) -> Path:
    return ws / ".pcs_runs"


def start_synth(scene: str = "boxes3", **kw):
    """``(stdout object, session id, session folder)`` of a new synthetic session."""
    out, _rec = api.start(dataset="synthetic", scene=scene, **kw)
    sid = out["session"]
    return out, sid, Path(out["full"]).parents[1]


def lines(*actions: dict) -> str:
    return "\n".join(json.dumps(a) for a in actions) + "\n"


def act(sid: str, *actions: dict):
    """``(stdout object, exit code)`` of one ``pcs act`` call with ``actions``."""
    return api.act(sid, lines(*actions))


def obs_file(sdir: Path, n: int) -> dict:
    return json.loads((sdir / "obs" / f"o_{n:04d}.json").read_text(encoding="utf-8"))


def state(sdir: Path) -> dict:
    return json.loads((sdir / "state.json").read_text(encoding="utf-8"))


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> Path:
    """A binary PLY point cloud (float x y z, optional uchar red green blue)."""
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("red", "u1"), ("green", "u1"), ("blue", "u1")]
                                                          if rgb is not None else [])
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
    head += [f"property {'float' if t == '<f4' else 'uchar'} {k}" for k, t in fields]
    head.append("end_header")
    rec = np.zeros(len(xyz), dtype=fields)
    rec["x"], rec["y"], rec["z"] = np.asarray(xyz, dtype=np.float32).T
    if rgb is not None:
        rec["red"], rec["green"], rec["blue"] = np.asarray(rgb, dtype=np.uint8).T
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(head) + "\n").encode() + rec.tobytes())
    return path


def boxes_ply(path: Path) -> Path:
    """The synthetic ``boxes3`` scene written as a PLY file (7500 points)."""
    from point_cloud_skill.scene import fixtures

    s = fixtures.make("boxes3")
    rgb = None if s.rgb is None else np.clip(np.asarray(s.rgb) * (255 if np.asarray(s.rgb).max() <= 1 else 1), 0, 255)
    return write_ply(path, s.xyz, rgb)
