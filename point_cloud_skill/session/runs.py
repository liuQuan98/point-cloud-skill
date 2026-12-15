"""The runs folder (``./.pcs_runs`` or ``$PCS_RUNS_DIR``) and the session folders inside it.

The first ``pcs start`` creates the runs folder with a ``.gitignore`` holding ``*``: it keeps scan copies and renders
out of git, and it is the marker that says the folder is pcs's. A folder of the same name without that marker belongs
to someone else: pcs stops before writing anything (:class:`EnvironmentProblem`, exit 4).

Layout::

    .pcs_runs/.gitignore                 "*" (the marker)
    .pcs_runs/cache/                     shared caches (Mask3D masks, candidate sets)
    .pcs_runs/s-20261123-1708-a1b2/      one session (:mod:`point_cloud_skill.session.record`)
"""

from __future__ import annotations

import os
import re
import secrets
import time
from pathlib import Path

from point_cloud_skill.session.errors import EnvironmentProblem, SessionError

#: Environment variable overriding the runs folder.
RUNS_ENV = "PCS_RUNS_DIR"
#: Default runs folder, relative to the current directory.
DEFAULT_RUNS_DIR = ".pcs_runs"
#: The marker file and its content.
MARKER = ".gitignore"
MARKER_TEXT = "*\n"
#: Shared cache folder inside the runs folder.
CACHE_DIR = "cache"
#: Session ids: ``s-YYYYMMDD-HHMM-xxxx`` (local time, 4 random hex digits).
SESSION_ID_RE = re.compile(r"^s-\d{8}-\d{4}-[0-9a-f]{4}$")


def runs_dir() -> Path:
    """The runs folder (absolute): ``$PCS_RUNS_DIR`` if set, else ``./.pcs_runs`` in the current directory."""
    p = os.environ.get(RUNS_ENV, "").strip()
    path = Path(p).expanduser() if p else Path(DEFAULT_RUNS_DIR)
    return path if path.is_absolute() else Path.cwd() / path


def has_marker(path: Path) -> bool:
    """True when ``path/.gitignore`` is a file with a line that is exactly ``*``."""
    m = Path(path) / MARKER
    try:
        return m.is_file() and any(line.strip() == "*" for line in m.read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError):
        return False


def foreign_message(path: Path) -> str:
    return (f"{path} exists but was not made by pcs (it has no .gitignore containing '*'); pcs writes nothing there. "
            f"Ask the user to rename that folder, or set {RUNS_ENV} to another location")


def check_runs_dir(path: Path | None = None) -> Path:
    """The runs folder when it exists and is pcs's; raises :class:`EnvironmentProblem` for a foreign folder (or a
    file of that name). A missing folder is returned as is (nothing is created)."""
    path = runs_dir() if path is None else Path(path)
    if path.exists() and (not path.is_dir() or not has_marker(path)):
        raise EnvironmentProblem(foreign_message(path))
    return path


def ensure_runs_dir(path: Path | None = None) -> Path:
    """The runs folder, created with its marker when missing. Raises :class:`EnvironmentProblem` when a folder of that
    name exists without the marker (before writing anything) or cannot be created."""
    path = check_runs_dir(path)
    if not path.exists():
        try:
            path.mkdir(parents=True, exist_ok=True)
            (path / MARKER).write_text(MARKER_TEXT, encoding="utf-8")
        except OSError as e:
            raise EnvironmentProblem(f"cannot create the runs folder {path}: {e}") from None
    return path


def cache_dir(runs: Path) -> Path:
    """``<runs>/cache`` (not created)."""
    return Path(runs) / CACHE_DIR


def new_session_dir(runs: Path) -> tuple[str, Path]:
    """Create a fresh, empty session folder and return ``(session_id, path)``."""
    for _ in range(100):
        sid = f"s-{time.strftime('%Y%m%d-%H%M')}-{secrets.token_hex(2)}"
        d = Path(runs) / sid
        try:
            d.mkdir()
        except FileExistsError:
            continue
        return sid, d
    raise EnvironmentProblem(f"could not create a new session folder in {runs}")


def session_dir(session_id: str, runs: Path | None = None) -> Path:
    """The folder of an existing session. Raises :class:`SessionError` for a malformed id or a session that does
    not exist, :class:`EnvironmentProblem` for a foreign runs folder."""
    runs = check_runs_dir(runs)
    if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
        raise SessionError(f"{session_id!r} is not a session id (they look like s-20261123-1708-a1b2)")
    d = runs / session_id
    if not (d / "session.json").is_file():
        raise SessionError(f"session {session_id} not found in {runs}; start a new session with pcs start")
    return d


def session_ids(runs: Path | None = None) -> list[str]:
    """Ids of the sessions in the runs folder, oldest first (empty when the folder does not exist)."""
    runs = check_runs_dir(runs)
    if not runs.is_dir():
        return []
    return sorted(p.name for p in runs.iterdir() if SESSION_ID_RE.match(p.name) and (p / "session.json").is_file())


def folder_size(path: Path) -> int:
    """Total bytes of the files under ``path``."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def idle_text(seconds: float) -> str:
    """``"45 s"``, ``"12 min"``, ``"2 h 13 min"``, ``"3 d 4 h"``."""
    s = max(0, int(seconds))
    if s < 60:
        return f"{s} s"
    m = s // 60
    if m < 60:
        return f"{m} min"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h} h {m} min"
    d, h = divmod(h, 24)
    return f"{d} d {h} h"


__all__ = ["CACHE_DIR", "DEFAULT_RUNS_DIR", "MARKER", "MARKER_TEXT", "RUNS_ENV", "SESSION_ID_RE", "cache_dir",
           "check_runs_dir", "ensure_runs_dir", "folder_size", "foreign_message", "has_marker", "idle_text",
           "new_session_dir", "runs_dir", "session_dir", "session_ids"]
