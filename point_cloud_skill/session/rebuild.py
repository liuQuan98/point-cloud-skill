"""Rebuild: every pcs call re-creates its session by re-executing the logged calls in a fresh engine.

:class:`Rebuild` (a context manager, used under the session lock):

1. loads the scene (the scan copy, or the original after a sha256 check once the copy was deleted) and builds the
   engine (:func:`point_cloud_skill.session.factory.build_engine`) writing into a temporary folder inside the session
   folder, removed on exit;
2. :meth:`replay` issues ``o:0`` and re-executes each logged call exactly as it was sent, with the storage hook in
   replay mode, so observation numbers, render numbers and temporary-selection expiry come out as before;
3. :meth:`live` runs the new actions with the storage hook live;
4. :meth:`commit` copies only the new observation's files into the session folder (render PNGs, the ``o:0``
   overview, the answer and its grounding; never the renders' pick buffers or candidate-set files, which every
   rebuild recomputes), writes ``obs/o_NNNN.json``, appends the new events and the call to the logs.

Rendering differences between machines are not detected (agent renders use the CPU z-buffer, bit-identical on one
machine).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from point_cloud_skill.data import sha256_file
from point_cloud_skill.session import output
from point_cloud_skill.session.factory import build_engine
from point_cloud_skill.session.record import (ENDED, EVENTS_FILE, FINISHED, MANIFEST_FILE, OPEN,
                                              SessionFolder, append_lines, obs_name, write_json)
from point_cloud_skill.session.storage import LIVE, REPLAY, SessionStorage, png_paths

#: Artifact kinds copied into the session folder (the GIF and the agent need them; the rest is recomputed).
COPY_KINDS = {"first_view_composite": "overview", "answer": "artifact", "grounding": "artifact"}
#: Reason recorded when ``pcs end`` closes a session.
END_REASON = "ended with pcs end"
TMP_PREFIX = ".rebuild-"


def actions_text(actions: list[dict[str, Any]]) -> str:
    """The text handed to the engine for a call's actions (one compact JSON object per line), the same on the first
    run and on every replay."""
    return "\n".join(json.dumps(a, separators=(",", ":"), ensure_ascii=False) for a in actions)


def single_tool(actions: list[dict[str, Any]]) -> str | None:
    """The tool name of a one-action call (None for a batch or a nameless action)."""
    if len(actions) == 1 and isinstance(actions[0].get("tool"), str):
        return actions[0]["tool"]
    return None


class Rebuild:
    """One rebuilt engine of ``session`` (module docstring). ``runs``: the runs folder."""

    def __init__(self, session: SessionFolder, runs: Path, *, clock: Any = None) -> None:
        self.session = session
        self.runs = Path(runs)
        self.clock = clock
        self.tmp = self.session.root / f"{TMP_PREFIX}{os.getpid()}-{secrets.token_hex(3)}"
        self.engine: Any = None
        self.hook: SessionStorage | None = None
        #: Every observation of the rebuilt session so far (``Observation.to_dict()``), ``o:0`` first.
        self.observations: list[dict[str, Any]] = []
        self._mark = 0
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ context
    def __enter__(self) -> "Rebuild":
        self.tmp.mkdir(parents=True)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:  # noqa: BLE001  (closing never hides the real error)
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------ build
    def _events(self) -> list[str]:
        p = self.tmp / EVENTS_FILE
        if not p.is_file():
            return []
        with open(p, encoding="utf-8") as f:
            return [line for line in f.read().splitlines() if line.strip()]

    def replay(self, initial: bool = False) -> None:
        """Build the engine, issue ``o:0`` and (unless ``initial``: ``pcs start``) re-execute the logged calls."""
        t0 = time.perf_counter()
        scene = self.session.load_scene()
        t1 = time.perf_counter()
        self.hook = SessionStorage(self.session, self.tmp)
        self.engine = build_engine(scene, self.tmp, run_id=self.session.id, task=self.session.meta,
                                   storage=self.hook, runs_dir=self.runs, clock=self.clock)
        self.hook.engine = self.engine
        self.hook.mode = REPLAY
        self.observations = [self.engine.initial_observation(str(self.session.meta.get("task") or "")).to_dict()]
        if not initial:
            for call in self.session.calls():
                if call.get("kind") == "end":
                    self.engine.finish("no_answer", END_REASON)
                    continue
                self.hook.queue = list(call.get("storage") or [])
                self.observations.append(self.engine.execute(actions_text(call["actions"])).to_dict())
            self._mark = len(self._events())
        self.timings = {"load_s": t1 - t0, "replay_s": time.perf_counter() - t1}

    def live(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        """Run the new actions; returns their observation (``Observation.to_dict()``)."""
        assert self.hook is not None
        self.hook.mode = LIVE
        self.hook.outcomes = []
        t0 = time.perf_counter()
        obs = self.engine.execute(actions_text(actions)).to_dict()
        self.timings["live_s"] = time.perf_counter() - t0
        self.observations.append(obs)
        return obs

    def renders_info(self) -> dict[str, dict[str, Any]]:
        """``{render_id: {"paths", "camera", "action_id"}}`` of every render of the rebuilt session."""
        out: dict[str, dict[str, Any]] = {}
        for h, e in self.engine.renders.items():
            cam = e.record.camera.to_dict() if e.record.camera is not None else None
            out[str(h)] = {"paths": dict(e.paths), "camera": cam, "action_id": e.action_id}
        return out

    def tmp_path(self, rel: str) -> Path:
        """A file of the rebuild's temporary run folder."""
        return self.tmp / rel

    # ------------------------------------------------------------------ commit
    def _copy_new_files(self, events: list[dict[str, Any]]) -> None:
        s = self.session
        hook = self.hook
        dropped = hook.dropped if hook is not None else set()
        restored = hook.restored if hook is not None else set()
        for ev in events:
            typ, p = ev.get("type"), ev.get("payload") or {}
            if typ == "render":
                rid = str((p.get("record") or {}).get("render_id"))
                for rel in png_paths(p.get("paths") or {}).values():
                    if rel in dropped or rel in restored:
                        continue
                    self._copy(rel, "render", rid)
            elif typ == "artifact" and p.get("kind") in COPY_KINDS:
                self._copy(str(p["path"]), COPY_KINDS[p["kind"]], None)

    def _copy(self, rel: str, kind: str, render: str | None) -> None:
        src = self.tmp / rel
        if not src.is_file():
            return
        dst = self.session.path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        sha = sha256_file(dst)
        entry: dict[str, Any] = {"sha256": sha, "recorded_sha256": sha, "kind": kind, "status": "present"}
        if render is not None:
            entry["render"] = render
        self.session.files[rel] = entry

    def _new_events(self) -> tuple[list[str], list[dict[str, Any]]]:
        lines = self._events()[self._mark:]
        return lines, [json.loads(line) for line in lines]

    def _write_logs(self, lines: list[str]) -> None:
        s = self.session
        append_lines(s.root / EVENTS_FILE, lines)
        man = self.tmp / MANIFEST_FILE
        if man.is_file():
            shutil.copyfile(man, s.root / MANIFEST_FILE)

    def commit(self, obs: dict[str, Any], actions: list[dict[str, Any]] | None,
               initial: dict[str, Any] | None = None) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
        """Write the new observation ``obs`` into the session: files, ``obs/o_NNNN.json``, events, the call log
        (``actions``; None for ``o:0``) and ``state.json``. ``initial``: the ``o:0`` extras of :func:`output.record`.
        Returns ``(record, record path, new events)``."""
        s = self.session
        lines, events = self._new_events()
        self._copy_new_files(events)
        n = int(str(obs["observation_id"]).split(":")[1])
        prev = self.observations[-2].get("view_state") if len(self.observations) >= 2 else None
        tool = single_tool(actions) if actions else None
        rec = output.record(obs, tool=tool, renders=self.renders_info(), prev_view=prev, initial=initial)
        path = s.root / obs_name(n)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, rec)
        self._write_logs(lines)
        if actions is not None:
            s.append_call({"obs": f"o:{n}", "actions": actions,
                           "storage": list(self.hook.outcomes) if self.hook is not None else [], "t": time.time()})
        s.state["last_obs"] = n
        if obs.get("run_status") not in (None, "RUNNING"):
            s.state["status"] = FINISHED
        if initial is not None:
            fv = (obs.get("result") or {}).get("first_view") or {}
            s.state["overview_tiles"] = [str(t.get("render_id")) for t in fv.get("tiles") or []]
        s.save_state()
        return rec, path, events


def end_session(session: SessionFolder) -> None:
    """Close ``session`` without an answer (``pcs end``): log the end, append the engine's closing events to the event
    log and mark it ended. No rebuild (it works even when the scene can no longer be loaded); deletes nothing."""
    ev_path = session.root / EVENTS_FILE
    seq = -1
    if ev_path.is_file():
        with open(ev_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        seq = max(seq, int(json.loads(line).get("seq", seq)))
                    except (ValueError, TypeError):
                        pass
    now = time.time()
    base = {"run_id": session.id, "t": now, "action_id": None}
    lines = [json.dumps({"seq": seq + 1, **base, "type": "run_state", "payload": {"from": "RUNNING", "to": "FINISHED"}},
                        separators=(",", ":")),
             json.dumps({"seq": seq + 2, **base, "type": "run_finished",
                         "payload": {"outcome": "no_answer", "reason": END_REASON, "state": "FINISHED"}},
                        separators=(",", ":"))]
    append_lines(ev_path, lines)
    session.append_call({"kind": "end", "t": now})
    session.state["status"] = ENDED
    session.save_state()


__all__ = ["COPY_KINDS", "END_REASON", "OPEN", "Rebuild", "actions_text", "end_session", "single_tool"]
