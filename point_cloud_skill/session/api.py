"""The pcs commands as functions (the command line in :mod:`point_cloud_skill.cli.main` prints what they return).

Each function raises :class:`point_cloud_skill.session.errors.PcsError` subclasses for failures that never reached the
engine (bad input, unknown or closed session, environment problems) and :class:`InternalError` (after writing the
traceback to the session's ``errors.log``) for crashes. Engine errors are observations, never exceptions.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from point_cloud_skill.session import output, runs as runs_mod
from point_cloud_skill.session.errors import (EXIT_INTERNAL, EnvironmentProblem, InputError, PcsError, SessionError,
                                              exit_code_for)
from point_cloud_skill.session.record import (ENDED, ERRORS_FILE, FINISHED, OPEN, SCAN_DIR, SESSION_FILE, STATE_FILE,
                                              SessionFolder, write_json)
from point_cloud_skill.session.rebuild import Rebuild, end_session, single_tool

DATASETS = ("scannet", "s3dis", "structured3d", "synthetic")


class InternalError(PcsError):
    """An unexpected exception; the traceback is in :attr:`log_path` (or only in :attr:`trace` without one)."""

    exit_code = EXIT_INTERNAL

    def __init__(self, message: str, trace: str, log_path: Path | None) -> None:
        super().__init__(message)
        self.trace = trace
        self.log_path = log_path


def _flush_c_stdio() -> None:
    try:
        import ctypes

        ctypes.CDLL(None).fflush(None)
    except Exception:  # noqa: BLE001  (no C library handle, e.g. on Windows: nothing buffered there to worry about)
        pass


@contextmanager
def stdout_to_stderr() -> Iterator[None]:
    """Send everything written to file descriptor 1 (also by native libraries, e.g. Open3D's renderer) to stderr
    while the block runs, so stdout carries only pcs's JSON."""
    import sys

    try:
        sys.stdout.flush()
        saved = os.dup(1)
    except (OSError, ValueError, AttributeError):
        yield
        return
    try:
        os.dup2(2, 1)
        yield
    finally:
        try:
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
        _flush_c_stdio()   # native code buffers its stdout; flush it while fd 1 still points at stderr
        os.dup2(saved, 1)
        os.close(saved)


@contextmanager
def crash_log(target: Path | None) -> Iterator[None]:
    """Turn unexpected exceptions into :class:`InternalError`, appending the traceback to ``target/errors.log``."""
    try:
        yield
    except PcsError:
        raise
    except KeyboardInterrupt:
        raise
    except Exception as e:  # noqa: BLE001
        trace = traceback.format_exc()
        log = None
        if target is not None and Path(target).is_dir():
            log = Path(target) / ERRORS_FILE
            try:
                with open(log, "a", encoding="utf-8") as f:
                    f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{trace.rstrip()}\n")
            except OSError:
                log = None
        where = f" (details in {log})" if log else ""
        raise InternalError(f"internal error: {type(e).__name__}: {e}{where}", trace, log) from None


# ---------------------------------------------------------------------------------------------- stdin
def parse_actions(text: str) -> list[dict[str, Any]]:
    """The JSON objects on stdin (one per line; objects spread over several lines are accepted too). Raises
    :class:`InputError` for anything that is not a sequence of JSON objects (nothing is logged then)."""
    dec = json.JSONDecoder()
    text = text.lstrip("\ufeff")
    out: list[dict[str, Any]] = []
    i, n = 0, len(text)
    while True:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        try:
            obj, j = dec.raw_decode(text, i)
        except json.JSONDecodeError as e:
            line = text.count("\n", 0, e.pos) + 1
            raise InputError(f"stdin line {line}: not valid JSON ({e.msg}); send one JSON action object per line, "
                             f"e.g. {{\"tool\": \"view.preset\", \"args\": {{\"preset\": \"top\"}}}}") from None
        if not isinstance(obj, dict):
            line = text.count("\n", 0, i) + 1
            raise InputError(f"stdin line {line}: expected a JSON object ({{\"tool\": ..., \"args\": ...}}), got "
                             f"{type(obj).__name__}; send one object per line, not an array")
        out.append(obj)
        i = j
    if not out:
        raise InputError("no actions on stdin; send one JSON action object per line")
    return out


# ---------------------------------------------------------------------------------------------- start
def _source(file: str | None, dataset: str | None, root: str | None, scene: str | None) -> Any:
    from point_cloud_skill.data import scene_source

    if file and (dataset or scene):
        raise InputError("give either --file PATH or --dataset/--scene, not both")
    if file:
        adapter, sid, r = "file", file, None
        if not str(file).lower().endswith(".ply"):
            raise InputError(f"--file must be a PLY file (.ply), got {file!r}; convert other formats first")
    else:
        if not dataset or not scene:
            raise InputError("name the scene: pcs start --file cloud.ply, or pcs start --dataset DATASET --root PATH "
                             "--scene SCENE")
        if dataset not in DATASETS:
            raise InputError(f"unknown dataset {dataset!r}; one of {', '.join(DATASETS)} (or --file for a PLY file)")
        if dataset != "synthetic" and not root:
            raise InputError(f"--root is required for {dataset}: the folder of your copy of the dataset")
        adapter, sid, r = dataset, scene, (root if dataset != "synthetic" else None)
        if r is not None and not Path(r).expanduser().is_dir():
            raise EnvironmentProblem(f"--root {r} is not a folder")
    try:
        return scene_source(adapter, sid, root=r)
    except FileNotFoundError as e:
        raise EnvironmentProblem(f"scene not found: {e}") from None
    except (ValueError, KeyError) as e:
        msg = e.args[0] if e.args else str(e)
        raise InputError(f"bad scene: {msg}") from None


def _question(bench: str, folder: str, scene: str, idx: int, scannet_root: Path) -> Any:
    from point_cloud_skill.questions import read_question

    if not Path(folder).expanduser().exists():
        raise EnvironmentProblem(f"--questions {folder} does not exist")
    try:
        return read_question(bench, Path(folder).expanduser(), scene, idx, scannet_root=scannet_root)
    except FileNotFoundError as e:
        raise EnvironmentProblem(f"{bench}: {e}") from None
    except IndexError as e:
        raise InputError(str(e)) from None
    except ValueError as e:
        raise InputError(f"{bench}: {e}") from None


def unfinished_notes(runs: Path, exclude: str | None = None) -> list[str]:
    """One line per open session in ``runs`` (id, scene, idle time)."""
    notes = []
    now = time.time()
    for sid in runs_mod.session_ids(runs):
        if sid == exclude:
            continue
        try:
            s = SessionFolder(runs / sid)
        except (OSError, ValueError, KeyError):
            continue
        if s.status == OPEN:
            idle = runs_mod.idle_text(now - float(s.state.get("updated") or now))
            notes.append(f"unfinished session {sid} ({s.scene_label}, idle {idle})")
    return notes


def start(*, file: str | None = None, dataset: str | None = None, root: str | None = None,
          scene: str | None = None, bench: str | None = None, questions: str | None = None,
          idx: int | None = None, clock: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """``pcs start``: returns ``(stdout object, record)`` of ``o:0``."""
    from point_cloud_skill.data import sha256_file
    from point_cloud_skill.render.composite import COMPOSITE_H, COMPOSITE_W

    runs = runs_mod.check_runs_dir()       # a foreign folder stops everything before any write
    if bench is not None or questions is not None or idx is not None:
        if bench is None or questions is None or idx is None:
            raise InputError("a benchmark question needs all of --bench BENCH --questions FOLDER --idx N")
        if dataset != "scannet":
            raise InputError("--bench works with a ScanNet start: --dataset scannet --root PATH --scene SCENE")
        from point_cloud_skill.questions import BENCHES
        if bench not in BENCHES:
            raise InputError(f"unknown benchmark {bench!r}; one of {', '.join(BENCHES)}")
    src = _source(file, dataset, root, scene)
    q = _question(bench, questions, src.scene_id, int(idx), src.root) if bench is not None else None  # type: ignore
    notes = unfinished_notes(runs) if runs.is_dir() else []
    files = []
    for rel, p in zip(src.files, src.paths):
        files.append({"path": rel, "original": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size})
    runs = runs_mod.ensure_runs_dir(runs)
    sid, sdir = runs_mod.new_session_dir(runs)
    meta: dict[str, Any] = {
        "session": sid, "created": time.time(), "pcs_version": _version(),
        "scene": {"adapter": src.adapter, "scene_id": src.scene_id, "label": f"{src.adapter}:{src.scene_id}"},
        "source": {"root": str(src.root) if src.root is not None else None, "files": files},
        "task": q.task if q is not None else "",
        "question": None, "observer": None, "given": None}
    if q is not None:
        meta["question"] = {"bench": q.bench, "idx": q.idx, "item_id": q.item_id, "template_id": q.template_id,
                            "answer_kind": q.answer_kind, "question": q.question, "situation": q.situation,
                            "folder": str(Path(questions).expanduser().resolve())}  # type: ignore[arg-type]
        meta["observer"] = q.observer
        if q.given_object is not None:
            meta["given"] = {"ids": [int(i) for i in q.given_object.point_ids], "source": q.given_object.source}
    ok = False
    try:
        with crash_log(sdir):
            state: dict[str, Any] = {"status": OPEN, "last_obs": 0, "files": {}}
            for f in files:   # byte-identical copy, verified
                dst = sdir / SCAN_DIR / f["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f["original"], dst)
                sha = sha256_file(dst)
                if sha != f["sha256"]:
                    raise EnvironmentProblem(f"{f['original']} changed while it was being copied; start again")
                state["files"][f"{SCAN_DIR}/{f['path']}"] = {"sha256": sha, "recorded_sha256": sha, "kind": "scan",
                                                              "status": "present"}
            write_json(sdir / SESSION_FILE, meta)
            write_json(sdir / STATE_FILE, {**state, "updated": time.time()})
            sess = SessionFolder(sdir)
            try:
                with sess.lock(), Rebuild(sess, runs, clock=clock) as rb:
                    rb.replay(initial=True)
                    o0 = rb.observations[0]
                    label = (o0.get("scene_card") or {}).get("scene_id")
                    if label:
                        sess.meta["scene"]["label"] = label
                        write_json(sdir / SESSION_FILE, sess.meta)
                    initial = {"session": sid, "overview": rb.engine.composites.get("o:0"),
                               "overview_size": [COMPOSITE_W, COMPOSITE_H], "task": meta["task"],
                               "question": ({k: getattr(q, k) for k in ("bench", "idx", "item_id")}
                                            if q is not None else None),
                               "notes": notes}
                    rec, path, _ = rb.commit(o0, None, initial=initial)
            except ValueError as e:
                if "given point IDs" in str(e):
                    raise InputError(f"the question's given object does not fit this scene: {e}") from None
                raise
        ok = True
    finally:
        if not ok and not (sdir / ERRORS_FILE).exists():
            shutil.rmtree(sdir, ignore_errors=True)   # the folder this call created, nothing else
        elif not ok:
            _mark_failed(sdir)
    return output.stdout_form(rec, sdir, path), rec


def _mark_failed(sdir: Path) -> None:
    try:
        st = json.loads((sdir / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st = {}
    st.update({"status": ENDED, "note": "pcs start failed (see errors.log)", "updated": time.time()})
    try:
        write_json(sdir / STATE_FILE, st)
        if not (sdir / SESSION_FILE).exists():
            write_json(sdir / SESSION_FILE, {"session": sdir.name, "scene": {"label": ""}})
    except OSError:
        pass


def _version() -> str:
    from point_cloud_skill import __version__

    return __version__


# ---------------------------------------------------------------------------------------------- act
def _open(session_id: str) -> tuple[Path, Path]:
    runs = runs_mod.check_runs_dir()
    return runs, runs_mod.session_dir(session_id, runs)


def _closed_message(s: SessionFolder) -> str:
    how = "answered (answer.final)" if s.status == FINISHED else "ended (pcs end)"
    return (f"session {s.id} is closed: it was {how}. Start a new session with pcs start and redo the question "
            f"from the beginning")


def act(session_id: str, text: str, *, clock: Any = None) -> tuple[dict[str, Any], int]:
    """``pcs act S``: run the actions in ``text`` (stdin). Returns ``(stdout object, exit code)``."""
    runs, sdir = _open(session_id)
    actions = parse_actions(text)
    with crash_log(sdir):
        s = SessionFolder(sdir)
        with s.lock():
            s = SessionFolder(sdir)
            if s.closed:
                raise SessionError(_closed_message(s))
            with Rebuild(s, runs, clock=clock) as rb:
                rb.replay()
                obs = rb.live(actions)
                tool = single_tool(actions)
                res = obs.get("result")
                if (tool == "answer.final" and obs.get("status") == "ok" and isinstance(res, dict)
                        and res.get("cleanup")):
                    obs["result"] = {**res, "cleanup_result": rb.hook.cleanup()}  # type: ignore[union-attr]
                rec, path, events = rb.commit(obs, actions)
                _debug_timings(rb)
        err = obs.get("error") or {}
        code = exit_code_for(str(obs.get("status")), err.get("code"))
        if err.get("code") == "INTERNAL":
            traces = [str((e.get("payload") or {}).get("traceback") or (e.get("payload") or {}).get("message"))
                      for e in events if e.get("type") == "error"]
            s.log_error("\n".join(traces) or json.dumps(err))
        return output.stdout_form(rec, sdir, path), code


def _debug_timings(rb: Rebuild) -> None:
    """With ``PCS_DEBUG`` set: the rebuild's timings on stderr."""
    import sys

    if os.environ.get("PCS_DEBUG", "").strip() not in ("", "0"):
        parts = ", ".join(f"{k} {v:.2f}" for k, v in rb.timings.items())
        print(f"pcs: timings (s): {parts}; replayed calls: {len(rb.observations) - 2}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------- end
def end(session_id: str) -> dict[str, Any]:
    """``pcs end S``: close the session without an answer; deletes nothing."""
    _runs, sdir = _open(session_id)
    with crash_log(sdir):
        s = SessionFolder(sdir)
        with s.lock():
            s = SessionFolder(sdir)
            if s.closed:
                raise SessionError(_closed_message(s))
            end_session(s)
        return {"session": s.id, "status": ENDED, "last_obs": f"o:{s.last_obs}",
                "note": "nothing was deleted; pcs gif can still replay the session"}


# ---------------------------------------------------------------------------------------------- show
def show(session_id: str, *, clock: Any = None) -> dict[str, Any]:
    """``pcs show S``: live handles (selections, temporary selections with the calls they are still usable for,
    candidate sets), renders with their file status, memos."""
    runs, sdir = _open(session_id)
    with crash_log(sdir):
        s = SessionFolder(sdir)
        with s.lock():
            s = SessionFolder(sdir)
            with Rebuild(s, runs, clock=clock) as rb:
                rb.replay()
                return _describe(s, rb)


def _describe(s: SessionFolder, rb: Rebuild) -> dict[str, Any]:
    from point_cloud_skill.runtime.protocol import PREVIEW_TTL_OBSERVATIONS

    eng = rb.engine
    st = eng.store.state
    latest = int(str(eng.latest_observation).split(":")[1])
    ledger = eng.ledger.to_dict().get("handles") or {}
    selections = []
    for table in (st.selections, st.objects):
        for h, sel in table.items():
            entry = ledger.get(str(h)) or {}
            selections.append(output.compact({
                "handle": str(h), "name": getattr(sel, "name", None), "label": getattr(sel, "label", None),
                "n_points": entry.get("n_active"), "box": entry.get("bbox")}))
    temporary = []
    for h, p in sorted(eng.previews.items()):
        left = p.created_at_obs + PREVIEW_TTL_OBSERVATIONS + 1 - latest
        if left > 0:
            temporary.append(output.compact({"handle": str(h), "n_points": int(len(p.ids)), "usable_for_calls": left,
                                             "stale": True if p.scene_rev != st.rev else None}))
    sets = []
    for h, ps in sorted(eng.proposal_sets.items()):
        meta = ps.meta or {}
        sets.append(output.compact({"handle": str(h), "n_candidates": len(ps.candidates),
                                    "scale": meta.get("scale") or meta.get("algorithm"),
                                    "stale": True if ps.scene_rev != st.rev else None}))
    renders = []
    for h, e in sorted(eng.renders.items()):
        files = {v: rel for v, rel in e.paths.items() if str(rel).endswith(".png")}
        status = {v: s.file_status(rel) for v, rel in files.items()}
        vals = set(status.values())
        overall = vals.pop() if len(vals) == 1 else "partly deleted"
        renders.append(output.compact({
            "render_id": str(h), "file": overall,
            "paths": {v: str(s.path(rel)) for v, rel in files.items() if status[v] == "present"},
            "stale": True if e.record.scene_rev != st.rev else None}))
    memos = []
    for m in eng.memos:
        memos.append(output.compact({"obs": f"o:{int(m.source.n) + 1}", "text": m.text,
                                     "not_run": True if m.not_run else None}))
    view = eng.view.to_dict()
    overview = eng.composites.get("o:0")
    return output.round_numbers(output.compact({
        "session": s.id, "scene": s.scene_label, "status": s.status, "last_obs": f"o:{latest}",
        "scene_rev": int(st.rev), "task": s.meta.get("task") or None,
        "observer": s.meta.get("observer") or None,
        "selections": selections, "temporary": temporary, "candidate_sets": sets,
        "view": output.compact({"active": view.get("proposal_set"), "crop": view.get("crop"),
                                "cutaway": output._cutaway(view.get("cutaway"))}),
        "overview": output.compact({"obs": "o:0", "file": s.file_status(overview) if overview else None,
                                    "path": str(s.path(overview)) if overview and s.file_status(overview) == "present"
                                    else None}),
        "renders": renders, "memos": memos,
        "scan_copy": ("present" if s.scan_copy_present() else "deleted") if s.scan_files() else None}))


# ---------------------------------------------------------------------------------------------- gif
def gif(session_id: str, steps_per_file: int = 20, out: str | None = None, *, backend: str = "o3d",
        clock: Any = None) -> dict[str, Any]:
    """``pcs gif S``: write the GIF parts. Images are the session's PNGs while they exist; deleted ones are
    re-rendered by one rebuild. The left panel's scene comes from the scan copy or, once it was deleted, from the
    original files after a sha256 check (exit 4 on a mismatch)."""
    from point_cloud_skill.gif import make_gifs
    from point_cloud_skill.gif.make_gif import recorded_images

    if steps_per_file < 1:
        raise InputError(f"--steps-per-file must be at least 1, got {steps_per_file}")
    runs, sdir = _open(session_id)
    with crash_log(sdir):
        s = SessionFolder(sdir)
        with s.lock():
            s = SessionFolder(sdir)
            scene = s.load_scene()
            recorded = recorded_images(sdir)
            holder: dict[str, Rebuild] = {}
            try:
                def render_path(rid: str, variant: str) -> Path:
                    p = Path(recorded(rid, variant))
                    rel = p.resolve().relative_to(sdir.resolve()).as_posix()
                    if s.file_status(rel) == "present":
                        return p
                    if "rb" not in holder:
                        rb = Rebuild(s, runs, clock=clock).__enter__()
                        holder["rb"] = rb
                        rb.replay()
                    return holder["rb"].tmp_path(rel)

                out_dir = Path(out).expanduser() if out else sdir / "gif"
                with stdout_to_stderr():
                    paths = make_gifs(sdir, out_dir, steps_per_file, render_path=render_path, scene=scene,
                                      backend=backend)
            finally:
                if "rb" in holder:
                    holder["rb"].__exit__(None, None, None)
        return output.compact({"session": s.id, "gif": [str(p.resolve()) for p in paths],
                               "rerendered": True if "rb" in holder else None})


# ---------------------------------------------------------------------------------------------- sessions
def sessions() -> list[dict[str, Any]]:
    """``pcs sessions``: every session in the runs folder (id, scene, status, idle time, size); deletes nothing."""
    runs = runs_mod.check_runs_dir()
    out = []
    now = time.time()
    for sid in runs_mod.session_ids(runs):
        try:
            s = SessionFolder(runs / sid)
        except (OSError, ValueError, KeyError):
            out.append({"session": sid, "status": "unreadable"})
            continue
        size = runs_mod.folder_size(s.root)
        out.append(output.compact({"session": sid, "scene": s.scene_label, "status": s.status,
                                   "last_obs": f"o:{s.last_obs}",
                                   "idle": runs_mod.idle_text(now - float(s.state.get("updated") or now)),
                                   "size_bytes": size, "size": _size_text(size)}))
    return out


def _size_text(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n} B"


# ---------------------------------------------------------------------------------------------- listings
def questions(bench: str, folder: str, scene: str) -> list[dict[str, Any]]:
    """``pcs questions``: the scene's questions with their ``idx``."""
    from point_cloud_skill.questions import BENCHES, list_questions

    if bench not in BENCHES:
        raise InputError(f"unknown benchmark {bench!r}; one of {', '.join(BENCHES)}")
    if not Path(folder).expanduser().exists():
        raise EnvironmentProblem(f"--questions {folder} does not exist")
    try:
        return list_questions(bench, Path(folder).expanduser(), scene)
    except FileNotFoundError as e:
        raise EnvironmentProblem(f"{bench}: {e}") from None
    except ValueError as e:
        raise InputError(f"{bench}: {e}") from None


def scenes(dataset: str, root: str | None) -> list[str]:
    """``pcs scenes``: the scene ids of a dataset folder."""
    from point_cloud_skill.data import list_scenes

    if dataset not in DATASETS + ("file",):
        raise InputError(f"unknown dataset {dataset!r}; one of {', '.join(DATASETS)}")
    if dataset not in ("synthetic",) and not root:
        raise InputError(f"--root is required for {dataset}")
    if root and dataset != "synthetic" and not Path(root).expanduser().is_dir():
        raise EnvironmentProblem(f"--root {root} is not a folder")
    try:
        return list_scenes(dataset, Path(root).expanduser() if root and dataset != "synthetic" else None)
    except FileNotFoundError as e:
        raise EnvironmentProblem(str(e)) from None
    except (ValueError, KeyError) as e:
        raise InputError(str(e)) from None


# ---------------------------------------------------------------------------------------------- check
def check(*, probe_o3d: bool = True) -> tuple[dict[str, Any], bool]:
    """``pcs check``: what works and what to fix. Returns ``(report, ok)``; ``ok`` is false when sessions cannot
    run (a required package missing, the agent renderer failing, the runs folder unusable)."""
    import importlib
    import platform

    from point_cloud_skill.render import o3d_offscreen

    report: dict[str, Any] = {"pcs": _version(), "python": platform.python_version()}
    ok = True
    pkgs: dict[str, str] = {}
    for mod, name in (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "pillow"), ("plyfile", "plyfile"),
                      ("yaml", "PyYAML"), ("jsonschema", "jsonschema"), ("filelock", "filelock")):
        try:
            importlib.import_module(mod)
            try:
                from importlib.metadata import version

                pkgs[name] = version(name)
            except Exception:  # noqa: BLE001  (importable but without distribution metadata)
                pkgs[name] = "ok"
        except Exception as e:  # noqa: BLE001
            pkgs[name] = f"missing ({type(e).__name__}); install with pip install {name}"
            ok = False
    report["packages"] = pkgs
    try:
        from point_cloud_skill.data import load_scene
        from point_cloud_skill.render import Renderer
        from point_cloud_skill.runtime.observe import ImagePolicy, default_camera
        from point_cloud_skill.scene import SceneStore

        st = SceneStore(load_scene("synthetic", "boxes3"), seed=0).state
        cam = default_camera(st, ImagePolicy())
        Renderer(cam.width, cam.height, backend="cpu").render(st, cam)
        report["renderer"] = {"agent_renders": "ok (CPU z-buffer; needs no GPU or display)"}
    except Exception as e:  # noqa: BLE001
        report["renderer"] = {"agent_renders": f"failed: {type(e).__name__}: {e}"}
        ok = False
    try:
        o3d = importlib.import_module("open3d")
        report["open3d"] = str(getattr(o3d, "__version__", "ok"))
    except Exception as e:  # noqa: BLE001
        o3d = None
        report["open3d"] = (f"missing ({type(e).__name__}): GIF overviews use the CPU renderer; install open3d "
                            f"(0.18, Python 3.11) for nicer GIFs")
    if o3d is not None and not report["open3d"].startswith(o3d_offscreen.TESTED_VERSION + "."):
        report["open3d"] += (f" (pcs is tested with {o3d_offscreen.TESTED_VERSION}, which bundles its own EGL driver; "
                             f"with another version GIF overviews may need a GPU, else they use the CPU renderer)")
    if o3d is not None and probe_o3d:
        good, detail = o3d_offscreen.probe(cached=False)     # the same probe pcs gif runs, in the same environment
        report["renderer"]["gif_overview"] = ("ok (Open3D offscreen)" if good else
                                              f"CPU fallback: pcs gif draws the overview with the CPU renderer "
                                              f"(Open3D offscreen failed: {detail})")
    runs = runs_mod.runs_dir()
    rinfo: dict[str, Any] = {"path": str(runs)}
    if runs.exists():
        if not runs.is_dir() or not runs_mod.has_marker(runs):
            rinfo["status"] = runs_mod.foreign_message(runs)
            ok = False
        elif os.access(runs, os.W_OK):
            rinfo["status"] = "ok (made by pcs, writable)"
            rinfo["sessions"] = len(runs_mod.session_ids(runs))
        else:
            rinfo["status"] = "not writable; fix the permissions or set PCS_RUNS_DIR"
            ok = False
    else:
        parent = runs.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if os.access(parent, os.W_OK):
            rinfo["status"] = "not created yet (the first pcs start creates it)"
        else:
            rinfo["status"] = f"cannot be created ({parent} is not writable); set PCS_RUNS_DIR"
            ok = False
    report["runs_folder"] = rinfo
    try:
        from point_cloud_skill.segment import mask3d

        report["mask3d"] = mask3d.status(runs_dir=runs)
    except Exception as e:  # noqa: BLE001
        report["mask3d"] = {"available": False, "reason": f"status failed: {type(e).__name__}: {e}"}
    report["ok"] = ok
    return report, ok


__all__ = ["DATASETS", "InternalError", "act", "check", "crash_log", "end", "gif", "parse_actions", "questions",
           "scenes", "sessions", "show", "start", "unfinished_notes"]
