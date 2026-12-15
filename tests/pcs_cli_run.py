"""Running ``pcs`` the way an agent does: a subprocess ``python -m point_cloud_skill ...`` in a workspace folder, actions
on stdin, and checks of what it prints (used by ``tests/e2e`` and ``tests/agents``).

:func:`run_pcs` parses every stdout line as JSON (a line that is not JSON fails the test at once);
:func:`check_observation` checks one printed observation against the documented output format.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

OBS_RE = re.compile(r"^o:\d+$")
SESSION_RE = re.compile(r"^s-\d{8}-\d{4}-[0-9a-f]{4}$")
STATUSES = {"ok", "empty", "error"}
ENTRY_STATUSES = STATUSES | {"not_run"}
#: Keys that the protocol no longer has; they must never appear in what pcs prints.
GONE_KEYS = {"action_id", "observation_id", "ledger", "budget", "requests_left"}


@dataclass
class PcsResult:
    """One finished ``pcs`` call: exit code, raw streams, and the stdout lines parsed as JSON."""

    args: tuple[str, ...]
    code: int
    stdout: str
    stderr: str
    objs: list[Any] = field(default_factory=list)

    @property
    def obj(self) -> dict[str, Any]:
        """The only object printed (fails unless exactly one line was printed)."""
        assert len(self.objs) == 1, f"pcs {' '.join(self.args)}: expected one stdout line, got {self.stdout!r}"
        return self.objs[0]

    def describe(self) -> str:
        return f"pcs {' '.join(self.args)} -> exit {self.code}\nstdout: {self.stdout[-2000:]}\nstderr: " \
               f"{self.stderr[-2000:]}"


def pcs_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of a ``pcs`` call: the current one without any ``PCS_*`` variable, plus ``extra``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PCS_")}
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("EGL_PLATFORM", "surfaceless")
    env.update(extra or {})
    return env


def run_pcs(cwd: Path, *args: str, stdin: str = "", env: dict[str, str] | None = None, json_lines: bool = True,
            timeout: float = 900) -> PcsResult:
    """Run ``python -m point_cloud_skill *args`` in ``cwd`` with ``stdin``. With ``json_lines`` every stdout line must
    parse as one JSON value."""
    p = subprocess.run([sys.executable, "-m", "point_cloud_skill", *args], input=stdin, capture_output=True,
                       text=True, encoding="utf-8", cwd=cwd, env=pcs_env(env), timeout=timeout)
    res = PcsResult(tuple(args), p.returncode, p.stdout, p.stderr)
    if json_lines:
        for i, line in enumerate(p.stdout.splitlines(), 1):
            try:
                res.objs.append(json.loads(line))
            except json.JSONDecodeError as e:   # pragma: no cover  (a failure report)
                raise AssertionError(f"stdout line {i} is not JSON ({e}): {line[:300]!r}\n{res.describe()}") from None
    return res


def actions(*acts: dict[str, Any]) -> str:
    """Actions as stdin text, one JSON object per line."""
    return "".join(json.dumps(a) + "\n" for a in acts)


# ---------------------------------------------------------------------------------------------- output format
def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, (str, list, dict)) and len(v) == 0)


def _walk(obj: Any, key: str = "", path: str = "$"):
    yield key, obj, path
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, str(k), f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, key, f"{path}[{i}]")


def check_rounding(obj: Any) -> None:
    """Floats on stdout carry at most 3 decimals (1 under keys ending in ``_deg``)."""
    for key, v, path in _walk(obj):
        if isinstance(v, float):
            nd = 1 if key.endswith("_deg") else 3
            assert round(v, nd) == v, f"{path} = {v!r} is not rounded to {nd} decimals"


def check_no_gone_keys(obj: Any) -> None:
    for key, _v, path in _walk(obj):
        assert key not in GONE_KEYS, f"{path}: {key!r} must not be printed"


def _check_compact(d: dict[str, Any], where: str) -> None:
    for k, v in d.items():
        assert not _empty(v), f"{where}.{k} is empty ({v!r}); empty fields are left out"
    if "state_changed" in d:
        assert d["state_changed"] is True, f"{where}.state_changed printed as {d['state_changed']!r}"


def _check_image(img: dict[str, Any], where: str, files_exist: bool) -> None:
    _check_compact(img, where)
    assert isinstance(img.get("variant"), str), f"{where}: no variant"
    size = img.get("size")
    assert isinstance(size, list) and len(size) == 2 and all(isinstance(n, int) and n > 0 for n in size), where
    path = img.get("path")
    assert isinstance(path, str) and Path(path).is_absolute(), f"{where}: path {path!r} is not absolute"
    if files_exist:
        assert Path(path).is_file(), f"{where}: {path} does not exist"
    if img["variant"] == "overview_2x2":
        tiles = img.get("tiles")
        assert isinstance(tiles, list) and len(tiles) == 4, f"{where}: overview without 4 tiles"
        assert {t["position"] for t in tiles} == {"top-left", "top-right", "bottom-left", "bottom-right"}
        assert sorted(t["render_id"] for t in tiles) == ["r:1", "r:2", "r:3", "r:4"]
        assert all(isinstance(t.get("camera"), dict) for t in tiles), f"{where}: tile without camera"
    else:
        assert re.match(r"^r:\d+$", str(img.get("render_id"))), f"{where}: render_id {img.get('render_id')!r}"
        assert isinstance(img.get("camera"), dict) and "projection" in img["camera"], f"{where}: no camera"
        for mark, handle in (img.get("marks") or {}).items():
            assert mark.isdigit() and re.match(r"^ps:\d+/c:\d+$", handle), f"{where}: mark {mark} -> {handle}"


def check_observation(o: dict[str, Any], *, files_exist: bool = True) -> dict[str, Any]:
    """Check one stdout observation against the documented format; returns its observation file (``full``)."""
    assert isinstance(o, dict), o
    _check_compact(o, "$")
    check_no_gone_keys(o)
    check_rounding(o)
    assert OBS_RE.match(str(o.get("obs"))), f"obs {o.get('obs')!r}"
    assert o.get("status") in STATUSES, f"status {o.get('status')!r}"
    assert isinstance(o.get("scene_rev"), int), "scene_rev missing"
    if o.get("status") == "error":
        assert o.get("error", {}).get("code") and o["error"].get("message"), "error without code and message"
    if "run_status" in o:
        assert o["run_status"] != "RUNNING", "run_status printed while the session is running"
    if o["obs"] == "o:0":
        assert SESSION_RE.match(str(o.get("session"))), f"session id {o.get('session')!r}"
        assert o["scene_rev"] == 0 and isinstance(o.get("scene"), dict) and o["scene"].get("id")
    for i, img in enumerate(o.get("images") or []):
        _check_image(img, f"$.images[{i}]", files_exist)
    batch = o.get("batch")
    if batch is not None:
        assert "tool" not in o, "a batch observation names no single tool"
        assert [e.get("index") for e in batch] == list(range(1, len(batch) + 1)), "batch indices are not 1..n"
        for e in batch:
            where = f"$.batch[{e['index']}]"
            _check_compact(e, where)
            assert isinstance(e.get("tool"), str) and e.get("status") in ENTRY_STATUSES, where
            if e["status"] == "not_run":
                assert e.get("reason"), f"{where}: not_run without reason"
            for j, img in enumerate(e.get("images") or []):
                _check_image(img, f"{where}.images[{j}]", files_exist)
        states = [e["status"] for e in batch]
        want = "error" if "error" in states or "error" in o else ("ok" if "ok" in states else "empty")
        assert o["status"] == want, f"batch status {o['status']} but entries {states}"
    elif o["obs"] != "o:0":
        assert isinstance(o.get("tool"), str), "a single-action observation names its tool"
    full = Path(str(o.get("full")))
    assert full.is_absolute() and full.is_file(), f"full {o.get('full')!r}"
    rec = json.loads(full.read_text(encoding="utf-8"))
    assert rec.get("obs") == o["obs"] and "full" not in rec
    for key, v, path in _walk(rec):
        if key == "path" and isinstance(v, str):
            assert not Path(v).is_absolute(), f"observation file {full.name}: {path} = {v!r} is not relative"
    return rec


def png_width(path: str | Path) -> int:
    from PIL import Image

    with Image.open(path) as im:
        return im.size[0]


__all__ = ["PcsResult", "REPO", "SESSION_RE", "actions", "check_observation", "check_no_gone_keys", "check_rounding",
           "pcs_env", "png_width", "run_pcs"]
