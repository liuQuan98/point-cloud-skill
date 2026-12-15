"""The ``pcs`` command line through ``python -m point_cloud_skill``: every command, one JSON object per stdout line
(nothing else on stdout, also when Open3D renders), problems on stderr as one line, exit codes 0-5, PCS_DEBUG."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from point_cloud_skill.cli.main import main

REPO = Path(__file__).resolve().parents[2]


def pcs(ws: Path, *args: str, stdin: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PCS_")}
    e.update({"PYTHONPATH": str(REPO), "EGL_PLATFORM": "surfaceless", **(env or {})})
    return subprocess.run([sys.executable, "-m", "point_cloud_skill", *args], input=stdin if stdin is not None else "",
                          capture_output=True, text=True, cwd=ws, env=e, timeout=300)


def one_json(r: subprocess.CompletedProcess) -> dict:
    out = r.stdout.splitlines()
    assert len(out) == 1, r.stdout
    return json.loads(out[0])


def test_help_and_usage_errors(ws):
    r = pcs(ws, "--help")
    assert r.returncode == 0 and all(c in r.stdout for c in ("start", "act", "show", "end", "gif", "sessions",
                                                              "check", "questions", "scenes"))
    assert pcs(ws).returncode == 0
    r = pcs(ws, "frobnicate")
    assert r.returncode == 1 and r.stdout == "" and r.stderr.startswith("pcs: ") and len(r.stderr.splitlines()) == 1
    r = pcs(ws, "start", "--dataset", "kitti", "--scene", "x")
    assert r.returncode == 1 and "kitti" in r.stderr
    r = pcs(ws, "act")
    assert r.returncode == 1


def test_session_flow(ws):
    r = pcs(ws, "start", "--dataset", "synthetic", "--scene", "boxes3")
    assert r.returncode == 0, r.stderr
    o0 = one_json(r)
    sid = o0["session"]
    assert Path(o0["images"][0]["path"]).is_file()
    r = pcs(ws, "act", sid, stdin='{"tool": "candidate.propose", "args": {"scale": "coarse"}, "memo": "m"}\n'
                                 '{"tool": "candidate.inspect", "args": {"render_id": "r:5", "marks": [1]}}\n')
    assert r.returncode == 0, r.stderr
    o1 = one_json(r)
    assert o1["obs"] == "o:1" and [e["index"] for e in o1["batch"]] == [1, 2]
    r = pcs(ws, "act", sid, stdin="{oops\n")
    assert r.returncode == 1 and r.stdout == "" and "not valid JSON" in r.stderr and len(r.stderr.splitlines()) == 1
    r = pcs(ws, "act", sid, stdin='{"tool": "measure.box", "args": {"handle": "sel:4"}}\n')
    assert r.returncode == 2 and one_json(r)["error"]["code"] == "UNKNOWN_HANDLE"
    r = pcs(ws, "act", sid, stdin='{"tool": "view.preset", "args": {}}\n')
    assert r.returncode == 1 and one_json(r)["error"]["code"] == "INVALID_ARGS"
    r = pcs(ws, "show", sid)
    assert r.returncode == 0 and one_json(r)["last_obs"] == "o:3"
    r = pcs(ws, "gif", sid)                                  # Open3D's native chatter must not reach stdout
    assert r.returncode == 0, r.stderr
    assert all(Path(p).is_file() for p in one_json(r)["gif"])
    r = pcs(ws, "sessions")
    assert r.returncode == 0 and json.loads(r.stdout.splitlines()[0])["session"] == sid
    r = pcs(ws, "end", sid)
    assert r.returncode == 0 and one_json(r)["status"] == "ended"
    for args in (("act", sid), ("end", sid)):
        r = pcs(ws, *args, stdin='{"tool": "view.orbit", "args": {}}\n')
        assert r.returncode == 3 and r.stdout == "" and "closed" in r.stderr
    r = pcs(ws, "show", "s-20000101-0000-abcd")
    assert r.returncode == 3 and "not found" in r.stderr


def test_foreign_runs_folder_exit_4(ws):
    (ws / "theirs").mkdir()
    r = pcs(ws, "start", "--dataset", "synthetic", "--scene", "boxes3", env={"PCS_RUNS_DIR": str(ws / "theirs")})
    assert r.returncode == 4 and "rename" in r.stderr and list((ws / "theirs").iterdir()) == []


def test_listings_and_check(ws):
    r = pcs(ws, "scenes", "--dataset", "synthetic")
    assert r.returncode == 0 and r.stdout.split() == ["boxes3", "overlap", "sparse_lidar", "table_chairs"]
    r = pcs(ws, "scenes", "--dataset", "scannet", "--root", str(ws / "missing"))
    assert r.returncode == 4
    r = pcs(ws, "questions", "--bench", "nope", "--questions", str(ws), "--scene", "scene0001_00")
    assert r.returncode == 1
    r = pcs(ws, "check")
    assert r.returncode == 0, r.stderr
    rep = one_json(r)
    assert rep["ok"] is True and "gif_overview" in rep["renderer"] and "mask3d" in rep


def test_crash_one_line_and_debug_traceback(ws, monkeypatch, capsys):
    from point_cloud_skill.session import rebuild

    for var in ("PCS_DEBUG", "PCS_RUNS_DIR"):
        monkeypatch.delenv(var, raising=False)
    assert main(["start", "--dataset", "synthetic", "--scene", "boxes3"]) == 0
    sid = json.loads(capsys.readouterr().out)["session"]
    monkeypatch.setattr(rebuild.Rebuild, "commit", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(sys, "stdin", _Stdin('{"tool": "view.orbit", "args": {}}\n'))
    assert main(["act", sid]) == 5
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "ZeroDivisionError" in err and "errors.log" in err
    monkeypatch.setenv("PCS_DEBUG", "1")
    monkeypatch.setattr(sys, "stdin", _Stdin('{"tool": "view.orbit", "args": {}}\n'))
    assert main(["act", sid]) == 5
    assert "Traceback" in capsys.readouterr().err


class _Stdin:
    def __init__(self, text: str) -> None:
        self.text = text

    def isatty(self) -> bool:
        return False

    def read(self) -> str:
        return self.text


@pytest.mark.parametrize("args", [("start", "--file", "x.txt"), ("start", "--dataset", "synthetic")])
def test_start_input_errors(ws, args):
    r = pcs(ws, *args)
    assert r.returncode == 1 and r.stdout == ""
