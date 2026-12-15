"""One session folder: what was started, what was done, which files pcs wrote.

::

    <session>/session.json        how the session was started (scene, source files with sha256, task); never changes
    <session>/state.json          status (open / finished / ended), last observation, the files pcs wrote (+ sha256)
    <session>/calls.jsonl         one line per ``pcs act`` call that reached the engine: its actions (re-executed on
                                  every later call) and the outcome of its storage actions
    <session>/events.jsonl        the engine's event log (the GIF reads it); run.json: the engine's manifest
    <session>/obs/o_0003.json     each observation at full precision, image paths relative to the session folder
    <session>/renders/, artifacts/  render PNGs, the o:0 overview, the answer and its grounding
    <session>/scan/               the byte-identical copy of the scene's source files
    <session>/errors.log          tracebacks of internal errors
    <session>/.lock               the per-session lock (calls run one at a time)

pcs deletes only files listed in ``state.json`` ``files`` whose bytes still match the recorded sha256, and only when the
agent asks (``storage.delete``, ``answer.final`` with ``cleanup``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from point_cloud_skill.runtime.artifacts import atomic_write_bytes
from point_cloud_skill.session.errors import EnvironmentProblem, InputError

SESSION_FILE = "session.json"
STATE_FILE = "state.json"
CALLS_FILE = "calls.jsonl"
EVENTS_FILE = "events.jsonl"
MANIFEST_FILE = "run.json"
ERRORS_FILE = "errors.log"
LOCK_FILE = ".lock"
OBS_DIR = "obs"
SCAN_DIR = "scan"

#: Session status values: ``open`` (running), ``finished`` (``answer.final``), ``ended`` (``pcs end``).
OPEN, FINISHED, ENDED = "open", "finished", "ended"


def write_json(path: Path, obj: Any) -> None:
    """Pretty, key-sorted JSON, written atomically."""
    atomic_write_bytes(Path(path), (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
                       fsync=False)


def read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return d


def obs_name(n: int) -> str:
    """``obs/o_0003.json`` for ``o:3``."""
    return f"{OBS_DIR}/o_{int(n):04d}.json"


class SessionFolder:
    """Access to one session folder (no engine). ``meta``: ``session.json``; ``state``: ``state.json`` (call
    :meth:`save_state` after changing it)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.meta: dict[str, Any] = read_json(self.root / SESSION_FILE)
        self.state: dict[str, Any] = read_json(self.root / STATE_FILE)

    # ------------------------------------------------------------------ identity
    @property
    def id(self) -> str:
        return str(self.meta["session"])

    @property
    def scene_label(self) -> str:
        return str(self.meta.get("scene", {}).get("label") or "")

    @property
    def status(self) -> str:
        return str(self.state.get("status", OPEN))

    @property
    def closed(self) -> bool:
        return self.status != OPEN

    @property
    def last_obs(self) -> int:
        return int(self.state.get("last_obs", 0))

    def path(self, rel: str) -> Path:
        """Absolute path of a session-relative path (refuses paths outside the session folder)."""
        p = (self.root / rel).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"path outside the session folder: {rel!r}")
        return p

    # ------------------------------------------------------------------ state
    def save_state(self) -> None:
        self.state["updated"] = time.time()
        write_json(self.root / STATE_FILE, self.state)

    @property
    def files(self) -> dict[str, dict[str, Any]]:
        """``{relative path: {"sha256", "kind", "status", "render"?}}`` of every file pcs wrote here."""
        return self.state.setdefault("files", {})

    def record_file(self, rel: str, sha256: str, kind: str, render: str | None = None) -> None:
        entry: dict[str, Any] = {"sha256": sha256, "kind": kind, "status": "present"}
        if render is not None:
            entry["render"] = render
        self.files[rel] = entry

    def file_status(self, rel: str) -> str:
        """``present`` / ``deleted`` (pcs deleted it) / ``missing`` (gone, not deleted by pcs) / ``unknown``."""
        e = self.files.get(rel)
        if e is None:
            return "unknown"
        if e.get("status") == "deleted":
            return "deleted"
        return "present" if self.path(rel).is_file() else "missing"

    # ------------------------------------------------------------------ calls log
    def calls(self) -> list[dict[str, Any]]:
        """The logged calls, oldest first."""
        p = self.root / CALLS_FILE
        if not p.is_file():
            return []
        out = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def append_call(self, entry: dict[str, Any]) -> None:
        append_lines(self.root / CALLS_FILE, [json.dumps(entry, ensure_ascii=False)])

    # ------------------------------------------------------------------ scan
    def scan_files(self) -> list[dict[str, Any]]:
        """``session.json`` ``source.files``: ``[{"path", "original", "sha256", "bytes"}]`` (empty for synthetic)."""
        return list(self.meta.get("source", {}).get("files") or [])

    def scan_copy_present(self) -> bool:
        """True when every source file's copy is still in ``scan/`` (vacuously true without files)."""
        return all(self.file_status(f"{SCAN_DIR}/{f['path']}") == "present" for f in self.scan_files())

    def scene_source(self) -> Any:
        """Where to load the scene from: the copy in ``scan/`` while it is complete, else the original files after
        checking their sha256 (:class:`EnvironmentProblem` when one is missing or different)."""
        from point_cloud_skill.data import SceneSource, sha256_file

        sc = self.meta["scene"]
        files = self.scan_files()
        rels = tuple(f["path"] for f in files)
        if not files:
            return SceneSource(sc["adapter"], sc["scene_id"], None, ())
        if self.scan_copy_present():
            return SceneSource(sc["adapter"], sc["scene_id"], (self.root / SCAN_DIR).resolve(), rels)
        for f in files:
            orig = Path(f["original"])
            if not orig.is_file():
                raise EnvironmentProblem(f"the session's scan copy was deleted and the original {orig} is missing; "
                                         f"the scene cannot be loaded")
            if sha256_file(orig) != f["sha256"]:
                raise EnvironmentProblem(f"the session's scan copy was deleted and the original {orig} has changed "
                                         f"since the session started (sha256 differs); the scene cannot be loaded")
        root = self.meta["source"]["root"]
        return SceneSource(sc["adapter"], sc["scene_id"], Path(root), rels)

    def load_scene(self) -> Any:
        """The scene as a ``LoadedScene`` (:meth:`scene_source`)."""
        from point_cloud_skill.data import PlyFormatError

        src = self.scene_source()
        try:
            return src.load()
        except PlyFormatError as e:
            raise InputError(f"cannot read the PLY file: {e}") from None
        except (OSError, ValueError, KeyError) as e:
            raise EnvironmentProblem(f"cannot load the scene from {src.root}: {e}") from None

    # ------------------------------------------------------------------ errors
    def log_error(self, text: str) -> Path:
        p = self.root / ERRORS_FILE
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"--- {stamp}\n{text.rstrip()}\n")
        return p

    def lock(self, timeout: float = -1) -> Any:
        """The per-session lock (``filelock.FileLock``); a second holder waits."""
        from filelock import FileLock

        return FileLock(str(self.root / LOCK_FILE), timeout=timeout)


def append_lines(path: Path, lines: list[str]) -> None:
    """Append text lines (each gets a newline) with one write."""
    if not lines:
        return
    data = "".join(line.rstrip("\n") + "\n" for line in lines)
    with open(path, "a", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


__all__ = ["CALLS_FILE", "ENDED", "ERRORS_FILE", "EVENTS_FILE", "FINISHED", "LOCK_FILE", "MANIFEST_FILE", "OBS_DIR",
           "OPEN", "SCAN_DIR", "SESSION_FILE", "STATE_FILE", "SessionFolder", "append_lines", "obs_name", "read_json",
           "write_json"]
