"""Animated GIFs of a recorded session, for people (headless).

:func:`make_gifs` writes the session as ``part_01.gif``, ``part_02.gif``, ... Each frame is a dark 1280x800 dashboard
(drawn by :mod:`point_cloud_skill.gif.dashboard`) with four panels:

- **scene** (top left): the task in full, with the situation of a situated question, then the scene from a fixed
  overview camera that frames the scene and every camera drawn on it: the four starting views, the agent's camera path
  (one dot per view it was shown, joined in order), the current view's frustum (a pyramid for a perspective view, a
  box for an orthographic one), the observer of a situated task as a blue arrow and, at the end, the points
  the answer is about (grounding role ``target``) in cyan with the answer on a card. The card is in neutral colours: pcs
  does not know whether an answer is right. The overview shows the scene as it was when the session started; edits show
  in the agent's images only. It is rendered with Open3D offscreen (``backend="o3d"``, the default), falling back to the
  CPU z-buffer renderer when a probe in a child process finds that Open3D cannot render offscreen here
  (:func:`point_cloud_skill.render.o3d_offscreen.probe`), or with the CPU renderer directly (``backend="cpu"``).
- **agent** (top right): the session time so far, split into time inside pcs calls and time between them (the agent
  reading and thinking, and pcs starting up); the image the agent saw; the steps in plain language
  (:func:`point_cloud_skill.gif.narrate.plain_card`) with the agent's memos as notes; a table of the actions.
- **progress** (bottom left): one slot per call of this part, coloured by tool family, one stripe per action of a
  batch, red for a failed action.
- **tool call** (bottom right): the current action as ``tool(argument=value)`` and its result.

Between two views the camera moves along the path for a few short frames.

**Split rule.** Steps are numbered by their observation ``o:n``. With ``N = steps_per_file``, part ``k`` (1-based)
covers ``o:N(k-1)`` to ``o:Nk`` inclusive (the last part ends at the session's last observation), so consecutive parts
share their boundary step and each part starts from the view the previous one ended on: with ``N = 20``,
``part_01.gif`` is ``o:0``-``o:20``, ``part_02.gif`` is ``o:20``-``o:40``, ... The number of parts is
``max(1, ceil(last / N))``; parts are numbered with at least two digits. Every part is self-contained: its own
header, its own camera path (starting at its first step) and, when the answer falls in it, the answer frame. The log,
the table and the clock carry on from the part before.

**Storage actions** (tools named ``storage.*``) manage files, not the scene: they are not shown as steps (no frame, no
log line), but they have a slot in the progress panel and their observations keep their ``o:n``, so the numbering (and
the split) matches the session log.

**Inputs.** Only the session log is read from ``session_dir`` (``events.jsonl``, ``run.json``, ``session.json`` for
the situation of a situated question, ``answer.json`` and the grounding point-id file when present); unknown fields
are ignored. Every image comes from the caller's ``render_path(render_id, variant)`` and the scene from the caller's
``scene``, so a closed session whose renders were deleted still makes its GIFs when the caller can re-render them.
Nothing is executed and no model is called.

Each GIF is at most :data:`MAX_WIDTH` (1280) pixels wide and is written without metadata (no comment, no colour
profile, no EXIF or XMP; only the standard looping extension).

Command line (renders taken from the session folder; the scene from a pcs session folder's scan copy, else from
``--scene ADAPTER:SCENE --root DATASET_FOLDER`` or the run's recorded scene id)::

    python -m point_cloud_skill.gif.make_gif SESSION_DIR [--out-dir DIR] [--backend cpu]

(On Linux without a display, ``EGL_PLATFORM=surfaceless`` is set for Open3D unless the variable is already set.)

``pcs gif S`` is the usual way: it also re-renders images the agent deleted.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from point_cloud_skill.gif import dashboard as db

#: Widest GIF frame (pixels): the dashboard's design size.
MAX_WIDTH = db.W
#: Narrowest frame :func:`make_gifs` accepts (the text is hard to read well before this).
MIN_WIDTH = 320
#: Default steps per GIF file.
STEPS_PER_FILE = 20
#: Default size target per GIF file: fewer colours are used until a part fits (bytes).
MAX_BYTES = 8_000_000
#: Tools with this prefix are file management, never shown as steps.
STORAGE_PREFIX = "storage."

#: Cut height above the floor for the overview, so walls do not hide the room (metres).
CUT_ABOVE_FLOOR_M = 1.9

#: ``render_path(render_id, variant) -> path of that PNG``. ``render_id`` is ``r:n`` with the variant the agent was
#: shown (``clean``, ``marked``, ``highlight``, ...), or ``o:0`` with variant ``composite`` for the first-view
#: overview (a provider without one raises ``LookupError``; the GIF then tiles the overview's ``clean`` tile renders).
RenderPath = Callable[[str, str], "str | Path"]


def is_storage(tool: Any) -> bool:
    """Whether ``tool`` is a ``storage.*`` action (file management, not shown as a step)."""
    return str(tool or "").startswith(STORAGE_PREFIX)


@dataclass
class Step:
    """One view the agent was shown (or one step without a new image): the observation number ``obs``, the image
    as ``(render_id, variant)`` for the provider, its camera, the caption and note, and the index ``op`` of its action
    in :attr:`Recording.ops`."""

    obs: int
    image: tuple[str, str] | None
    camera: Any | None
    caption: str
    note: str | None = None
    final: bool = False
    op: int = 0


@dataclass
class Recording:
    """What the GIF needs from a session log: the steps, every action (storage and not-run ones included), the last
    observation number, the task (empty without one), the situation of a situated question and the scene id, the
    answer (``answer.json`` or the answer action's arguments), the observer pose, the first-view tiles with the
    cameras of those views, the manifest, and the fingerprint of the geometry the session started with."""

    root: Path
    steps: list[Step]
    ops: list[db.Op]
    last_obs: int
    task: str
    situation: str
    scene_id: str
    answer: dict[str, Any] | None
    ego: dict[str, Any] | None
    tiles: list[dict[str, Any]]
    starter: list[Any]
    manifest: dict[str, Any]
    finished: bool
    fingerprint: str | None = None

    def board(self) -> db.Board:
        """The dashboard's view of the session."""
        views, seen = [0] * len(self.ops), 0
        by_op: dict[int, int] = {}
        for s in self.steps:
            by_op[s.op] = by_op.get(s.op, 0) + (s.image is not None)
        for j in range(len(self.ops)):
            seen += by_op.get(j, 0)
            views[j] = seen
        title, text = ("TASK", self.task) if self.task else ("SCENE", self.scene_id or "recorded session")
        return db.Board(title, text, self.scene_id, self.ops, self.ego, views, self.situation)


# ---------------------------------------------------------------------------------------------- session -> steps
def _cam(d: Any) -> Any | None:
    """A ``Camera`` from a recorded camera dict (keys outside the camera model are ignored), else None."""
    from dataclasses import fields

    from point_cloud_skill.contracts import Camera

    if not isinstance(d, dict):
        return None
    names = {f.name for f in fields(Camera)}
    try:
        return Camera.from_dict({k: v for k, v in d.items() if k in names})
    except (KeyError, TypeError, ValueError):
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    import json

    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _clocks(events: list[dict[str, Any]]) -> tuple[dict[int, tuple[float, float]], float]:
    """``({n: (elapsed, inside pcs)}, total)`` in seconds since the first event, at each observation ``o:n``. A call
    runs from its first event to its observation; everything between two calls is the agent's (and pcs starting up).
    Times never run backwards, whatever the log says."""
    at: dict[int, tuple[float, float]] = {}
    t0 = now = start = None
    inside = 0.0
    for e in events:
        t = e.get("t")
        if isinstance(t, (int, float)) and not isinstance(t, bool):
            now = float(t) if now is None else max(now, float(t))
        if now is None:
            continue
        t0 = now if t0 is None else t0
        start = now if start is None else start
        if e.get("type") == "observation":
            inside += now - start
            start = None
            p = e.get("payload") if isinstance(e.get("payload"), dict) else {}
            n = str(p.get("observation_id")).partition(":")[2]
            if n.isdigit():
                at.setdefault(int(n), (now - t0, inside))
    return at, (now - t0 if now is not None and t0 is not None else 0.0)


def collect_steps(session_dir: str | Path) -> Recording:
    """The steps of a session (images in observation order, captions from the plain-language cards, storage
    actions and not-run batch actions left out) and its context. Works on open and closed sessions: a closed
    session gets a closing step (the answer, or how it ended); an open one ends at its last step."""
    from point_cloud_skill.gif.narrate import outcome_sentence, plain_card
    from point_cloud_skill.gif.viewmodel import RunModel, ascii_text, read_events, read_manifest

    root = Path(session_dir)
    if not (root / "events.jsonl").is_file():
        raise FileNotFoundError(f"no events.jsonl in {root}")
    man = read_manifest(root)
    cfg = man.get("config") if isinstance(man.get("config"), dict) else {}
    model = RunModel(question=cfg.get("question") or None, ego=cfg.get("ego_pose"))
    events = list(read_events(root))
    model.apply_all(events)
    clock, total_s = _clocks(events)
    cards = model.card_list()
    last_obs = max([c.obs_index for c in cards if c.obs_index is not None], default=0)
    shown = [c for c in cards if c.status != "not_run" and not is_storage(c.tool) and c.obs_index is not None]
    fv = model.first_view or {}
    primary = (model.renders.get(str(fv.get("primary"))) or {}).get("record") or {}
    steps: list[Step] = []
    ops: list[db.Op] = []
    for c in cards:
        if c.obs_index is None:                   # an action whose observation was never recorded (a crash)
            continue
        n = int(c.obs_index)
        text = plain_card(c, model.handle_info, model.finished and bool(shown) and c is shown[-1])
        caption = text if n == 0 else f"Step {n}: {text}"
        note = ascii_text(" ".join(c.memo.split())) if c.memo else None
        wall, inside = clock.get(n, (0.0, 0.0))
        tool = ascii_text(c.tool or "unreadable action") if c.key != "o:0" else "start"
        ops.append(db.Op(c.key, n, tool, db.family(c.tool), c.status, db.call_args(c.args), db.outcome_text(c), caption,
                         note, c.batch_id, f"{c.batch_index}/{c.batch_len}" if c.batch_id else None, wall, inside))
        if c.status == "not_run" or is_storage(c.tool):
            continue
        op = len(ops) - 1
        imgs: list[tuple[tuple[str, str], Any]] = []
        for im in c.images:
            if im.variant == "composite":
                imgs.append(((str(c.observation_id), "composite"), _cam(primary.get("camera"))))
            else:
                rec = (model.renders.get(im.render_id) or {}).get("record") or {}
                imgs.append(((im.render_id, im.variant), _cam(rec.get("camera"))))
        final = c.tool == "answer.final" and c.status == "ok"
        if not imgs:
            steps.append(Step(n, None, None, caption, note, final=final, op=op))
        for k, (key, cam) in enumerate(imgs):
            steps.append(Step(n, key, cam, caption, note if k == 0 else None, op=op))
    answer = None
    oc = model.outcome or {}
    if oc.get("outcome") == "answer":
        answer = _read_json(root / str(oc.get("answer_path") or "artifacts/answer.json"))
        if answer is None:   # answer.json gone: the action's own arguments still hold the answer text
            fin = next((c for c in reversed(shown) if c.tool == "answer.final" and c.status == "ok"), None)
            answer = dict(fin.args or {}) if fin is not None else None
    if model.finished and not any(s.final for s in steps):
        text = outcome_sentence(oc)
        inside = ops[-1].pcs_s if ops else 0.0
        ops.append(db.Op("end", last_obs, "session end", "start", "ok", [], "ended", text, wall_s=total_s,
                         pcs_s=inside))
        steps.append(Step(last_obs, None, None, text, final=True, op=len(ops) - 1))
    task = model.question_text or (str(model.task_text or cfg.get("task") or "").strip().splitlines() or [""])[0]
    scene_id = model.scene_id or (man.get("scene") or {}).get("scene_id") or ""
    # the event log holds only the bare question; who "me" is stands in the session's own record
    asked = (_read_json(root / "session.json") or {}).get("question")
    started = next((e["payload"].get("geometry_fingerprint") for e in events
                    if e.get("type") == "run_started" and isinstance(e.get("payload"), dict)), None)
    situation = asked.get("situation") if isinstance(asked, dict) else None
    starter = [_cam(((model.renders.get(str(t.get("render_id"))) or {}).get("record") or {}).get("camera"))
               for t in fv.get("tiles") or []]
    return Recording(root, steps, ops, last_obs, " ".join(ascii_text(task).split()),
                     " ".join(ascii_text(situation or "").split()), ascii_text(scene_id), answer, model.ego,
                     list(fv.get("tiles") or []), [c for c in starter if c is not None], man, model.finished, started)


def part_ranges(last_obs: int, steps_per_file: int = STEPS_PER_FILE) -> list[tuple[int, int]]:
    """``[(first, last), ...]`` observation numbers of each part (inclusive), by the module's split rule:
    part ``k`` covers ``o:N(k-1)`` to ``o:min(Nk, last_obs)``."""
    n = int(steps_per_file)
    if n < 1:
        raise ValueError(f"steps_per_file must be >= 1, got {steps_per_file!r}")
    count = max(1, math.ceil(int(last_obs) / n))
    return [(n * k, min(n * (k + 1), int(last_obs))) for k in range(count)]


def part_steps(steps: Sequence[Step], first: int, last: int) -> list[Step]:
    """The steps whose observation lies in ``[first, last]``."""
    return [s for s in steps if first <= s.obs <= last]


# ---------------------------------------------------------------------------------------------- images
class _Images:
    """The caller's provider with a cache (each image asked once) and the first-view fallback."""

    def __init__(self, render_path: RenderPath, tiles: list[dict[str, Any]]) -> None:
        self.render_path = render_path
        self.tiles = tiles
        self.cache: dict[tuple[str, str], Image.Image] = {}

    def _path(self, rid: str, variant: str) -> Path:
        p = self.render_path(rid, variant)
        if p is None or not Path(p).is_file():
            raise FileNotFoundError(f"render_path({rid!r}, {variant!r}) gave {p!r}, which is not a file")
        return Path(p)

    def get(self, key: tuple[str, str]) -> Image.Image:
        if key not in self.cache:
            rid, variant = key
            if variant == "composite":
                try:
                    p = self._path(rid, variant)
                except (LookupError, FileNotFoundError):
                    self.cache[key] = self._tiled()
                    return self.cache[key]
            else:
                p = self._path(rid, variant)
            with Image.open(p) as im:
                self.cache[key] = im.convert("RGB")
        return self.cache[key]

    def _tiled(self) -> Image.Image:
        """The first-view overview rebuilt from its tile renders (``clean`` variant) at their recorded origins."""
        from point_cloud_skill.render.composite import COMPOSITE_H, COMPOSITE_W

        canvas = Image.new("RGB", (COMPOSITE_W, COMPOSITE_H), (140, 140, 140))
        if not self.tiles:
            raise FileNotFoundError("no first-view overview image and no tile renders to rebuild it from")
        for t in self.tiles:
            with Image.open(self._path(str(t.get("render_id")), "clean")) as im:
                ox, oy = (t.get("origin") or (0, 0))[:2]
                canvas.paste(im.convert("RGB"), (int(ox), int(oy)))
        return canvas


def recorded_images(session_dir: str | Path) -> RenderPath:
    """A ``render_path`` that returns the PNGs recorded in ``session_dir`` (the files must still exist): render
    variants from the ``render`` events, ``o:0``/``composite`` from the first-view artifact. Raises ``KeyError``
    for an image the log does not record."""
    from point_cloud_skill.gif.viewmodel import RunModel, read_events

    root = Path(session_dir)
    model = RunModel().apply_all(read_events(root))
    composite = (model.first_view or {}).get("path")

    def render_path(rid: str, variant: str) -> Path:
        if variant == "composite":
            if rid != "o:0" or not composite:
                raise KeyError(f"no recorded overview for {rid}")
            return root / composite
        rec = model.renders.get(rid)
        rel = None if rec is None else ((rec.get("paths") or {}).get(variant)
                                        or ((rec.get("record") or {}).get("variants") or {}).get(variant))
        if rel is None:
            raise KeyError(f"no recorded {variant} image for {rid}")
        return root / rel

    return render_path


# ---------------------------------------------------------------------------------------------- scene + overview
def scene_state(scene: Any, manifest: dict[str, Any] | None = None, fingerprint: str | None = None) -> Any:
    """The scene state to draw from ``scene``: a ``SceneState``, a ``SceneStore`` (its state), a ``LoadedScene``
    (rebuilt with the recorded initial transform when ``run.json`` has one) or a zero-argument callable returning
    one of these. ``fingerprint`` is the geometry the session started with (its ``run_started`` event); ``run.json``
    holds the geometry after the session's edits, so it is only the fallback."""
    from point_cloud_skill.scene import LoadedScene, SceneStore

    if callable(scene) and not isinstance(scene, (LoadedScene, SceneStore)) and not hasattr(scene, "xyz"):
        scene = scene()
    if isinstance(scene, LoadedScene):
        from point_cloud_skill.scene.transform import reconstruct_initial

        man = manifest or {}
        rebuilt, warning = reconstruct_initial(scene, man, fingerprint)
        if warning:
            print(f"gif: warning: {warning}", file=sys.stderr)
        return SceneStore(rebuilt, seed=0).state
    if isinstance(scene, SceneStore):
        return scene.state
    if hasattr(scene, "xyz"):
        return scene
    raise TypeError(f"scene must be a SceneState, SceneStore, LoadedScene or a callable returning one, "
                    f"got {type(scene).__name__}")


def _fits(cam: Any, pois: np.ndarray, width: int, height: int, m: float = 0.04) -> bool:
    from point_cloud_skill.render import cameras

    uv, depth, _ = cameras.project(cam, pois)
    return bool((depth > 0).all() and (uv[:, 0] >= width * m).all() and (uv[:, 0] <= width * (1 - m)).all()
                and (uv[:, 1] >= height * m).all() and (uv[:, 1] <= height * (1 - m)).all())


def overview_camera(lo: np.ndarray, hi: np.ndarray, extra: np.ndarray, width: int, height: int,
                    toward: np.ndarray | None) -> Any:
    """A perspective camera 55 deg above the horizon that sees the cut scene box and every ``extra`` point, from
    the side ``toward`` points to (default south-west)."""
    from point_cloud_skill.contracts import Camera

    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pois = np.vstack([corners, extra]) if len(extra) else corners
    centre = (pois.min(axis=0) + pois.max(axis=0)) / 2.0
    az = math.atan2(toward[1], toward[0]) if toward is not None and np.linalg.norm(toward[:2]) > 1e-6 \
        else math.radians(225.0)
    el = math.radians(55.0)
    fwd = -np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    radius = float(np.max(np.linalg.norm(pois - centre, axis=1))) or 1.0
    fov = 45.0
    dist = radius / math.sin(math.radians(fov / 2.0))

    def at(d: float) -> Any:
        return Camera("perspective", tuple(centre - fwd * d), tuple(centre), (0.0, 0.0, 1.0), fov, None, width,
                      height, 0.05, max(200.0, d * 4))

    cam = at(dist)
    for _ in range(40):
        if _fits(cam, pois, width, height):
            for _ in range(30):   # pull in while everything still fits (the bounding sphere is conservative)
                closer = at(dist * 0.95)
                if not _fits(closer, pois, width, height):
                    break
                cam, dist = closer, dist * 0.95
            break
        dist *= 1.1
        cam = at(dist)
    return cam


def render_overview(state: Any, cam: Any, cut: Any, backend: str) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb uint8[H,W,3], ids int64[H,W])`` of the overview. ``o3d`` falls back to ``cpu`` when Open3D cannot render
    offscreen: it is probed in a child process first, since where EGL cannot start Open3D crashes the process instead
    of raising."""
    from point_cloud_skill.render import Renderer, RenderOpts
    from point_cloud_skill.render import o3d_offscreen

    opts = RenderOpts(point_size_px=2.0, background=tuple(c / 255.0 for c in db.PANEL), crop=cut)
    if backend in ("o3d", "auto"):
        works, why = o3d_offscreen.probe()
        if not works:
            print(f"gif: Open3D offscreen rendering is not available here ({why}); using the CPU renderer",
                  file=sys.stderr)
        else:
            try:
                _, img = Renderer(cam.width, cam.height, backend="o3d").render(state, cam, opts)
                return img["rgb"], img["ids"]
            except Exception as e:  # noqa: BLE001  (no EGL/OpenGL: the CPU z-buffer draws the same points)
                print(f"gif: Open3D offscreen rendering unavailable ({e}); using the CPU renderer", file=sys.stderr)
    _, img = Renderer(cam.width, cam.height, backend="cpu").render(state, cam, opts)
    return img["rgb"], img["ids"]


# ---------------------------------------------------------------------------------------------- frames
@dataclass
class _Canvas:
    """What every part shares: the layout, the overview camera with its rendered image(s) and the drawn poses."""

    board: db.Board
    layout: db.Layout
    chrome: Image.Image
    view: Any
    lo: np.ndarray
    hi: np.ndarray
    floor_z: float
    size: float                                   # drawn frustum size (metres)
    starter: list[db.Pose]
    poses: dict[int, db.Pose]                     # by id() of the step
    base: Image.Image
    ground: Image.Image | None


def answer_sets(answer: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The grounded point sets to highlight as the answer: those with role ``target`` (the objects the answer is
    about, not the references that locate them), or all of them when none is a target."""
    sets = [g for g in (answer or {}).get("grounding") or [] if isinstance(g, dict) and g.get("point_ids")]
    return [g for g in sets if g.get("role", "target") == "target"] or sets


def _canvas(rec: Recording, state: Any, backend: str) -> _Canvas:
    """The overview, rendered once for the whole session (every part shows the same scene picture)."""
    from point_cloud_skill.contracts import Box

    board = rec.board()
    L = db.make_layout(board.task, board.situation)
    xyz = np.asarray(state.xyz, float)
    act = np.asarray(getattr(state, "active", np.ones(len(xyz), bool)), bool)
    xyz = xyz[act] if act.any() else xyz
    floor_z = float(np.percentile(xyz[:, 2], 1.0))
    lo = np.percentile(xyz, 0.5, axis=0)
    hi = np.percentile(xyz, 99.5, axis=0)
    top = min(hi[2], floor_z + CUT_ABOVE_FLOOR_M) if hi[2] - floor_z > CUT_ABOVE_FLOOR_M + 0.3 else hi[2] + 0.01
    lo[2], hi[2] = floor_z - 0.05, top
    cut = Box(tuple(np.min(xyz, axis=0) - 0.01), (float(np.max(xyz[:, 0]) + 0.01), float(np.max(xyz[:, 1]) + 0.01),
                                                    float(top)))
    starter = [db.cam_pose(c, lo, hi) for c in rec.starter]
    # the first view's own camera is one of the starting views: it is not a point of the path
    poses = {id(s): db.cam_pose(s.camera, lo, hi) for s in rec.steps
             if s.camera is not None and not (s.image is not None and s.image[1] == "composite" and starter)}
    size = db.frustum_size(float(np.linalg.norm(hi - lo)))
    drawn = [*poses.values(), *starter]
    extra = np.array([p for pose in drawn for p in db.frustum_geom(pose, size)[0].reshape(-1, 3)]).reshape(-1, 3)
    toward = (np.mean([p.apex for p in poses.values()], axis=0) - (lo + hi) / 2.0) if poses else None
    x0, y0, x1, y1 = L.scene_img
    view = overview_camera(lo, hi, extra, x1 - x0, y1 - y0 - 30, toward)
    base_rgb, ids = render_overview(state, view, cut, backend)
    gids = []
    for g in answer_sets(rec.answer):
        try:
            gids.append(np.load(rec.root / str(g["point_ids"]), allow_pickle=False).astype(np.int64).ravel())
        except (OSError, ValueError):
            pass
    ground = None
    if gids:
        mask = np.isin(ids, np.concatenate(gids)) & (ids >= 0)
        grown = mask.copy()                       # 1 px dilation so a small object stays visible
        grown[1:] |= mask[:-1]
        grown[:-1] |= mask[1:]
        grown[:, 1:] |= mask[:, :-1]
        grown[:, :-1] |= mask[:, 1:]
        arr = base_rgb.astype(np.float64)
        arr[~grown] = 0.55 * arr[~grown] + 0.45 * np.array(db.PANEL)      # the rest steps back
        arr[grown] = 0.2 * arr[grown] + 0.8 * np.array(db.GROUND_RGB)
        ground = Image.fromarray(arr.astype(np.uint8))
    return _Canvas(board, L, db.chrome(L), view, lo, hi, floor_z, size, starter, poses, Image.fromarray(base_rgb),
                   ground)


def part_frames(rec: Recording, cv: _Canvas, images: _Images, first: int, last: int, part: str, width: int,
                start_image: Image.Image | None = None, hold_ms: int = 2600, tween: int = 5, tween_ms: int = 90,
                final_ms: int = 5000) -> tuple[list[Callable[[], Image.Image]], list[int]]:
    """The frames of the part ``o:first`` .. ``o:last`` as functions that draw them, and their durations
    (milliseconds). ``start_image``: the image the agent saw last before the part (shown until the part's first
    image)."""
    from point_cloud_skill.gif.viewmodel import ascii_text

    b, L, ops = cv.board, cv.layout, cv.board.ops
    iw, ih = L.agent_img[2] - L.agent_img[0], L.agent_img[3] - L.agent_img[1]
    steps = part_steps(rec.steps, first, last)
    end = max((j for j, o in enumerate(ops) if o.obs <= last), default=0)
    ans = rec.answer or {}
    frames: list[Callable[[], Image.Image]] = []
    durs: list[int] = []

    def draw(k: int, img: Image.Image | None, tag: str, done: int, path: tuple[np.ndarray, ...] = (),
             current: db.Pose | None = None, moving: db.Pose | None = None, t: float = 1.0, starting: bool = False,
             grounded: bool = False, card: tuple[str, str, str] | None = None) -> Image.Image:
        fr = cv.chrome.copy()
        src = cv.ground if grounded and cv.ground is not None else cv.base
        fr.paste(db.draw_overlay(src, cv.view, path, current, cv.starter, starting, cv.size, b.ego, cv.floor_z, moving,
                                 t if moving is not None else 0.0), L.scene_img[:2])
        d = ImageDraw.Draw(fr)
        db.draw_scene_panel(d, L, b, grounded and cv.ground is not None)
        db.draw_agent_panel(fr, L, b, k, img, tag, t, t)
        db.draw_progress(fr, L, b, k, first, last, done, part)
        db.draw_call(d, L, b, k)
        if card is not None:
            db.draw_card(fr, L, *card)
        return fr if width == db.W else fr.resize((width, round(db.H * width / db.W)), Image.LANCZOS)

    def add(ms: int, *args: Any, **kw: Any) -> None:
        frames.append(lambda: draw(*args, **kw))
        durs.append(ms)

    img = db.fit_into(start_image, iw, ih) if start_image is not None else None
    tag = ""
    if not steps:
        k = max((j for j, o in enumerate(ops) if o.obs <= last and o.family != "storage"), default=0)
        add(hold_ms, k, img, tag, end, card=("FILES", "No scene steps in this part (only file management).", ""))
        return frames, durs
    n_views = sum(1 for s in steps if s.image is not None)
    k_view = 0
    path: tuple[np.ndarray, ...] = ()
    pose: db.Pose | None = None
    last_op = -1
    for at, s in enumerate(steps):
        new_op, last_op = s.op != last_op, s.op
        done = s.op                               # a batch that stopped here: its other actions are settled too
        while done + 1 < len(ops) and ops[done + 1].status == "not_run" and ops[done + 1].obs == s.obs:
            done += 1
        if at == len(steps) - 1:
            done = end
        if s.final:
            for t in range(1, tween + 1 if at else 1):
                add(tween_ms, s.op, img, tag, done, path, pose, t=t / (tween + 1))
            card = ("END", s.caption, "")
            if rec.answer is not None:
                lim = " ".join(ascii_text(ans.get("limitations") or "").split())
                said = ascii_text(ans["answer"]) if ans.get("answer") is not None else s.caption
                card = ("ANSWER", said, f"Limitations: {lim}" if lim else "")
            add(final_ms, s.op, img, tag, done, path, grounded=True, card=card)
            continue
        cur = cv.poses.get(id(s))
        starting = s.image is not None and s.image[1] == "composite"
        src = pose
        if cur is not None and src is None and first == 0 and cv.starter:     # the first move leaves a starting view
            src = min(cv.starter, key=lambda p: float(np.linalg.norm(p.apex - cur.apex)))
        moves = cur is not None and src is not None
        if at and (new_op or moves):              # a part opens on its first step, complete
            for t in range(1, tween + 1):
                f = t / (tween + 1)
                ease = 0.5 - 0.5 * math.cos(math.pi * f)
                add(tween_ms, s.op, img, tag, s.op, path, pose, db.pose_lerp(src, cur, ease) if moves else None,
                    t=f if new_op else 1.0)
        if cur is not None:
            path, pose = (*path, cur.apex), cur
        if s.image is not None:
            k_view += 1
            img = db.fit_into(images.get(s.image), iw, ih)
            tag = f"{'overview' if starting else s.image[0]}, {k_view}/{n_views}"
        add(hold_ms, s.op, img, tag, done, path, None if starting else pose, starting=starting)
    return frames, durs


# ---------------------------------------------------------------------------------------------- API
def make_gifs(session_dir: str | Path, out_dir: str | Path, steps_per_file: int = STEPS_PER_FILE, *,
              render_path: RenderPath | None = None, scene: Any, width: int = MAX_WIDTH, backend: str = "o3d",
              max_bytes: int = MAX_BYTES, hold_ms: int = 2600, tween: int = 5) -> list[Path]:
    """Write the GIF parts of the session recorded in ``session_dir`` into ``out_dir`` and return their paths.

    - ``session_dir``: a folder with the session's ``events.jsonl`` (and ``run.json``); open or closed (also after
      ``answer.final`` with ``cleanup``, when the provider can still supply the images).
    - ``out_dir``: created if needed; ``part_01.gif``, ``part_02.gif``, ... are written (overwritten) there and
      nothing else in it is touched. Split rule and storage-action skipping: see the module docstring.
    - ``steps_per_file``: ``N`` of the split rule (>= 1).
    - ``render_path``: ``render_path(render_id, variant) -> path`` of every image shown (:data:`RenderPath`); each
      image is asked for once, only when a part shows it. None = the PNGs recorded in ``session_dir``
      (:func:`recorded_images`).
    - ``scene``: the scene for the left panel: a ``SceneState``, ``SceneStore``, ``LoadedScene`` or a zero-argument
      callable returning one (called once, after the log was read).
    - ``width``: frame width, clamped to ``[MIN_WIDTH, MAX_WIDTH]``. ``backend``: ``"o3d"`` (CPU fallback) or
      ``"cpu"``.
    - ``max_bytes``: size target per part: the palette shrinks (255, 160, 96, 64 colours) until a part fits; a part
      still larger at 64 colours is kept.

    Raises ``FileNotFoundError`` (no ``events.jsonl``; the provider gave no file for an image) and ``ValueError``
    (bad ``steps_per_file``)."""
    rec = collect_steps(session_dir)
    ranges = part_ranges(rec.last_obs, steps_per_file)
    width = max(MIN_WIDTH, min(int(width), MAX_WIDTH))
    state = scene_state(scene, rec.manifest, rec.fingerprint)
    cv = _canvas(rec, state, backend)
    images = _Images(render_path or recorded_images(rec.root), rec.tiles)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    digits = max(2, len(str(len(ranges))))
    paths: list[Path] = []
    for k, (first, last) in enumerate(ranges, start=1):
        before = next((s for s in reversed(rec.steps) if s.obs < first and s.image is not None), None)
        start = images.get(before.image) if before is not None and before.image is not None else None
        part = f"part {k}/{len(ranges)}: steps {first}-{last}" if len(ranges) > 1 else ""
        frames, durs = part_frames(rec, cv, images, first, last, part, width, start, hold_ms=hold_ms,
                                   tween=max(0, int(tween)))
        path = out / f"part_{k:0{digits}d}.gif"
        db.save_gif(frames, durs, path, max_bytes)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m point_cloud_skill.gif.make_gif",
                                 description="Write the GIF parts of a recorded session (renders from the session "
                                             "folder, scene from its recorded id).")
    ap.add_argument("session_dir", help="a session folder (events.jsonl, run.json, renders/)")
    ap.add_argument("--out-dir", default=None, help="where the parts go (default SESSION_DIR/gif)")
    ap.add_argument("--steps-per-file", type=int, default=STEPS_PER_FILE, help="observations per part")
    ap.add_argument("--scene", default=None, help="scene id ADAPTER:SCENE (default: the pcs session's own scene)")
    ap.add_argument("--root", default=None, help="dataset folder for --scene (not needed for synthetic scenes)")
    ap.add_argument("--width", type=int, default=MAX_WIDTH, help=f"frame width in pixels (max {MAX_WIDTH})")
    ap.add_argument("--backend", default="o3d", choices=("o3d", "cpu"),
                    help="overview renderer: Open3D offscreen (falls back to cpu) or the CPU z-buffer")
    ap.add_argument("--hold-ms", type=int, default=2600, help="how long each step is shown")
    ap.add_argument("--tween", type=int, default=5, help="camera-move frames between two views (0: none)")
    ap.add_argument("--max-mb", type=float, default=MAX_BYTES / 1e6, help="size target per part")
    args = ap.parse_args(argv)
    run = Path(args.session_dir)
    if not (run / "events.jsonl").is_file():
        print(f"gif: no events.jsonl in {run}", file=sys.stderr)
        return 1
    scene_id = args.scene
    if scene_id is None and not (run / "session.json").is_file():   # another recorded run: its recorded scene id
        from point_cloud_skill.gif.viewmodel import read_manifest

        scene_id = (read_manifest(run).get("scene") or {}).get("scene_id")
        if not scene_id or scene_id == "fake":
            print("gif: the run has no scene to draw; pass --scene ADAPTER:SCENE (and --root)", file=sys.stderr)
            return 1

    def load() -> Any:
        if scene_id is None:
            from point_cloud_skill.session.record import SessionFolder

            return SessionFolder(run).load_scene()
        from point_cloud_skill.session.factory import load_store

        return load_store(scene_id, args.root).scene

    try:
        paths = make_gifs(run, Path(args.out_dir) if args.out_dir else run / "gif", args.steps_per_file,
                          scene=load, width=args.width, backend=args.backend, max_bytes=int(args.max_mb * 1e6),
                          hold_ms=args.hold_ms, tween=args.tween)
    except Exception as e:  # noqa: BLE001  (one line for the user; PcsError, OSError, KeyError, ValueError, ...)
        print(f"gif: {getattr(e, 'message', None) or e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
