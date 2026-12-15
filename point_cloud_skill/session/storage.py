"""The storage hook of a pcs session (``storage.delete``, ``storage.regenerate``, ``answer.final`` ``cleanup``).

The engine validates the arguments and hands the render IDs to :class:`SessionStorage`, which works on the session
folder (:class:`point_cloud_skill.session.record.SessionFolder`):

- **replay mode** (re-executing logged calls during a rebuild): nothing is touched; a storage action that was refused
  when it first ran is refused again with the same message, every other one returns ``{}``. So observation numbers,
  temporary-selection expiry and batch stops come out exactly as they did.
- **live mode** (the new actions of this call):

  - ``delete`` removes only files pcs wrote and recorded in ``state.json``, and only while their bytes still match
    the recorded sha256 (a changed file is kept and reported). Render handles stay usable. The ``o:0`` overview goes
    with its four tile renders once all of them are deleted. The scan copy is deleted only after comparing it with
    the original file: if the original is missing or differs, the copy may be the only one left, so the action is
    refused (nothing changes) unless ``force``.
  - ``regenerate`` copies the render's PNGs, re-rendered by the rebuild into its temporary folder, back into the
    session and reports per file whether its sha256 equals the one first recorded (``identical``).

Nothing is ever deleted that the agent did not ask for; ``pcs end`` deletes nothing.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from point_cloud_skill.contracts import Handle
from point_cloud_skill.data import sha256_file
from point_cloud_skill.session.record import SCAN_DIR, SessionFolder
from point_cloud_skill.tools.storage import StorageRefused

REPLAY, LIVE = "replay", "live"


def png_paths(paths: dict[str, str]) -> dict[str, str]:
    """The image variants of a render's ``paths`` (``{variant: relative .png path}``)."""
    return {v: p for v, p in paths.items() if str(p).endswith(".png")}


class SessionStorage:
    """The ``ToolEnv.storage`` hook of one rebuild. ``engine`` and ``tmp_dir`` are set once the engine exists."""

    def __init__(self, session: SessionFolder, tmp_dir: Path) -> None:
        self.session = session
        self.tmp_dir = Path(tmp_dir)
        self.engine: Any = None
        self.mode = REPLAY
        #: replay: the recorded outcomes of the call being re-executed, in order.
        self.queue: list[dict[str, Any]] = []
        #: live: the outcome of each storage call of this call (logged in ``calls.jsonl``).
        self.outcomes: list[dict[str, Any]] = []
        #: live: files of renders made in this call that were deleted before being copied into the session.
        self.dropped: set[str] = set()
        #: live: files restored by ``regenerate`` (copied already).
        self.restored: set[str] = set()

    # ------------------------------------------------------------------ hook protocol
    def delete(self, renders: list[str], scene_copy: bool, force: bool) -> dict[str, Any]:
        if self.mode == REPLAY:
            return self._replayed()
        try:
            out = self._delete(renders, scene_copy, force)
        except StorageRefused as e:
            self.outcomes.append({"outcome": "refused", "code": e.code.value, "message": e.message,
                                  "suggested_tools": e.suggested_tools})
            raise
        self.outcomes.append({"outcome": "ok"})
        return out

    def regenerate(self, renders: list[str]) -> dict[str, Any]:
        if self.mode == REPLAY:
            return self._replayed()
        try:
            out = self._regenerate(renders)
        except StorageRefused as e:
            self.outcomes.append({"outcome": "refused", "code": e.code.value, "message": e.message,
                                  "suggested_tools": e.suggested_tools})
            raise
        self.outcomes.append({"outcome": "ok"})
        return out

    def _replayed(self) -> dict[str, Any]:
        rec = self.queue.pop(0) if self.queue else {"outcome": "ok"}
        if rec.get("outcome") == "refused":
            raise StorageRefused(str(rec.get("message", "")), rec.get("code") or "PRECONDITION_FAILED",
                                 rec.get("suggested_tools") or [])
        return {}

    # ------------------------------------------------------------------ helpers
    def _render_files(self, rid: str) -> dict[str, str]:
        entry = self.engine.renders.get(Handle.parse(rid))
        return png_paths(entry.paths) if entry is not None else {}

    def _overview(self) -> tuple[str | None, list[str]]:
        """``(relative path of the o:0 overview, its tile render IDs)``."""
        rel = getattr(self.engine, "composites", {}).get("o:0")
        tiles = list(self.session.state.get("overview_tiles") or [])
        return rel, tiles

    def _remove(self, rel: str, report: dict[str, Any]) -> str:
        """Delete one recorded file under the rules; returns ``deleted`` / ``already`` / ``kept``."""
        s = self.session
        entry = s.files.get(rel)
        if entry is None:   # made in this call, not copied yet: it is simply never written
            self.dropped.add(rel)
            tmp = self.tmp_dir / rel
            sha = sha256_file(tmp) if tmp.is_file() else ""
            s.files[rel] = {"sha256": sha, "recorded_sha256": sha, "kind": "render", "status": "deleted"}
            return "deleted"
        if entry.get("status") == "deleted":
            return "already"
        p = s.path(rel)
        if not p.is_file():
            entry["status"] = "deleted"
            report.setdefault("already_missing", []).append(rel)
            return "already"
        if sha256_file(p) != entry.get("sha256"):
            report.setdefault("not_deleted", []).append(
                {"file": rel, "reason": "its content changed since pcs wrote it; pcs deletes only its own files"})
            return "kept"
        size = p.stat().st_size
        p.unlink()
        entry["status"] = "deleted"
        report["freed_bytes"] = report.get("freed_bytes", 0) + size
        report["files_deleted"] = report.get("files_deleted", 0) + 1
        return "deleted"

    def scan_copy_problem(self) -> str | None:
        """Why deleting the scan copy could lose data (None when every original matches its copy)."""
        for f in self.session.scan_files():
            orig = Path(f["original"])
            copy = self.session.root / SCAN_DIR / f["path"]
            if not orig.is_file():
                return (f"the original {orig} is missing, so the copy {copy} may be the only one left; "
                        f"pass \"force\": true to delete it anyway")
            if sha256_file(orig) != f["sha256"]:
                return (f"the original {orig} differs from the copy {copy} (sha256), so the copy may be the only "
                        f"version of the scan the session used; pass \"force\": true to delete it anyway")
        return None

    def _delete_scan(self, report: dict[str, Any]) -> None:
        files = self.session.scan_files()
        if not files:
            report["scene_copy"] = "none: this scene has no scan files"
            return
        results = [self._remove(f"{SCAN_DIR}/{f['path']}", report) for f in files]
        if all(r == "already" for r in results):
            report["scene_copy"] = "already deleted"
        elif "kept" in results:
            report["scene_copy"] = "partly kept (see not_deleted)"
        else:
            report["scene_copy"] = "deleted"
            report["scene_copy_note"] = "later calls load the original scan files after checking their sha256"

    # ------------------------------------------------------------------ live operations
    def _delete(self, renders: list[str], scene_copy: bool, force: bool) -> dict[str, Any]:
        s = self.session
        if scene_copy and s.scan_files() and s.scan_copy_present() and not force:
            problem = self.scan_copy_problem()
            if problem is not None:
                raise StorageRefused(f"scan copy not deleted: {problem}")
        report: dict[str, Any] = {}
        deleted, already = [], []
        for rid in renders:
            res = [self._remove(rel, report) for rel in self._render_files(rid).values()]
            if "deleted" in res:
                deleted.append(rid)
            elif res and all(r == "already" for r in res):
                already.append(rid)
        rel, tiles = self._overview()
        if rel and tiles and set(tiles) & set(renders):
            if all(s.files.get(p, {}).get("status") == "deleted"
                   for t in tiles for p in self._render_files(t).values()):
                r = self._remove(rel, report)
                if r == "deleted":
                    report["overview"] = "deleted (all four tiles are deleted)"
        if scene_copy:
            self._delete_scan(report)
        out: dict[str, Any] = {}
        if deleted:
            out["deleted"] = deleted
        if already:
            out["already_deleted"] = already
        out.update(report)
        out.setdefault("files_deleted", 0)
        out.setdefault("freed_bytes", 0)
        return out

    def _restore(self, rel: str) -> dict[str, Any]:
        s = self.session
        src = self.tmp_dir / rel
        if not src.is_file():
            raise StorageRefused(f"the rebuild did not produce {rel}", "INTERNAL")
        sha = sha256_file(src)
        entry = s.files.get(rel)
        dst = s.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        self.restored.add(rel)
        self.dropped.discard(rel)
        if entry is None:
            s.files[rel] = {"sha256": sha, "recorded_sha256": sha, "kind": "render", "status": "present"}
            return {"path": rel, "identical": True}
        first = entry.get("recorded_sha256") or entry.get("sha256")
        entry["sha256"] = sha
        entry["status"] = "present"
        return {"path": rel, "identical": sha == first}

    def _regenerate(self, renders: list[str]) -> dict[str, Any]:
        out: list[dict[str, Any]] = []
        for rid in renders:
            for variant, rel in self._render_files(rid).items():
                out.append({"render_id": rid, "variant": variant, **self._restore(rel)})
        result: dict[str, Any] = {"renders": out}
        rel, tiles = self._overview()
        if rel and set(tiles) & set(renders) and self.session.file_status(rel) != "present":
            result["overview"] = {"obs": "o:0", **self._restore(rel)}
        return result

    def cleanup(self) -> dict[str, Any]:
        """``answer.final`` with ``cleanup``: delete every render, the overview and the scan copy (the scan copy only
        when its original is still there and identical; otherwise it is kept and the report says why)."""
        report: dict[str, Any] = {}
        for h in sorted(self.engine.renders):
            for rel in self._render_files(str(h)).values():
                self._remove(rel, report)
        rel, _ = self._overview()
        if rel:
            self._remove(rel, report)
        if self.session.scan_files() and self.session.scan_copy_present():
            problem = self.scan_copy_problem()
            if problem is not None:
                report["scene_copy"] = "kept: " + problem.split("; pass")[0]
            else:
                self._delete_scan(report)
        elif self.session.scan_files():
            report["scene_copy"] = "already deleted"
        report.setdefault("files_deleted", 0)
        report.setdefault("freed_bytes", 0)
        report.pop("scene_copy_note", None)
        return report


__all__ = ["LIVE", "REPLAY", "SessionStorage", "png_paths"]
