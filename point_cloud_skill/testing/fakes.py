"""Deterministic fakes so the runtime, the agent loop and the CLI can be tested without the real scene, renderer and
tools.

Nothing here renders with Open3D, reads data or calls an LLM.

- :class:`FakeScene`: a ``SceneState`` with 1,000 points: a floor plane (400) and 3 boxes (200 each).
- :class:`FakeStore`: a tiny single-writer store over a FakeScene (``selection.create``/``selection.delete``/
  ``points.delete``/``undo`` only, revision-checked). Its payload formats are **fake-only**, not a contract.
- :class:`FakeRenderer`: a solid image plus a deterministic ID grid and depth; exact picking on that grid.
- :class:`FakeTool`: ``view.preset``, ``select.pick`` and ``answer.final`` against the fakes, returning
  contract ``ToolResult`` objects.

Frames and units: ``world``, metres, +Z up; pixels top-left origin. The ID grid has no geometric meaning: it maps pixels
to point IDs deterministically so pick round trips are testable.
"""

from __future__ import annotations

import hashlib
from typing import Any

import jsonschema
import numpy as np

from point_cloud_skill.contracts import (
    ARGS_FORMAT_CHECKER,
    HANDLE_ARG_SCHEMA,
    Box,
    Camera,
    Command,
    CommitResult,
    CoordinateContract,
    ErrorCode,
    ErrorInfo,
    Handle,
    HandleCounters,
    HandleError,
    ObjectHypothesis,
    PickResult,
    Provenance,
    RenderRecord,
    Selection,
    ToolResult,
    ToolSpec,
)

# --------------------------------------------------------------------------------------------------------------
# Scene

#: (centre xyz, size xyz, rgb) of the three fake boxes, metres. Box 0 red, 1 green, 2 blue.
FAKE_BOXES: tuple[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]], ...] = (
    ((1.0, 1.0, 0.25), (0.5, 0.5, 0.5), (200, 40, 40)),
    ((3.0, 1.0, 0.40), (0.6, 0.4, 0.8), (40, 180, 60)),
    ((2.0, 2.2, 0.30), (0.4, 0.8, 0.6), (40, 70, 200)),
)
#: Floor extent (x, y) in metres; the floor is the plane z = 0.
FAKE_FLOOR_XY: tuple[float, float] = (4.0, 3.0)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


class FakeScene:
    """A ``SceneState`` with a floor (``n_floor`` points at z=0) and 3 boxes (``n_per_box`` points each).

    Point IDs 0..n_floor-1 are floor; then box 0, box 1, box 2 in order. Arrays are read-only. ``rev`` starts at 0;
    only :class:`FakeStore` changes it. ``geometry_fingerprint`` is sha256 over the float64 bytes of active
    positions followed by the active mask bytes (the fake's choice; :mod:`point_cloud_skill.scene.store` defines the real
    one).
    """

    def __init__(self, seed: int = 0, n_floor: int = 400, n_per_box: int = 200) -> None:
        rng = np.random.default_rng(seed)
        self.seed = seed
        fx, fy = FAKE_FLOOR_XY
        floor = np.column_stack([rng.uniform(0, fx, n_floor), rng.uniform(0, fy, n_floor), np.zeros(n_floor)])
        parts, colours = [floor], [np.full((n_floor, 3), 128, dtype=np.uint8)]
        for centre, size, rgb in FAKE_BOXES:
            c, s = np.array(centre), np.array(size)
            parts.append(c + (rng.uniform(-0.5, 0.5, (n_per_box, 3)) * s))
            colours.append(np.tile(np.array(rgb, dtype=np.uint8), (n_per_box, 1)))
        self.scene_id = "fake:boxes3"
        self.rev = 0
        self.membership_rev = 0
        self.xyz = _readonly(np.ascontiguousarray(np.vstack(parts), dtype=np.float64))
        self.rgb = _readonly(np.vstack(colours))
        self.normals: np.ndarray | None = None
        self.intensity: np.ndarray | None = None
        self.active = _readonly(np.ones(len(self.xyz), dtype=bool))
        self.selections: dict[Handle, Selection] = {}
        self.objects: dict[Handle, ObjectHypothesis] = {}
        self.coord = CoordinateContract()
        self.n_floor = n_floor
        self.n_per_box = n_per_box

    @property
    def geometry_fingerprint(self) -> str:
        """sha256 hex of active positions (float64 bytes) + active mask (bool bytes)."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.xyz[self.active]).tobytes())
        h.update(self.active.tobytes())
        return h.hexdigest()

    def box_ids(self, k: int) -> np.ndarray:
        """Sorted point IDs of fake box ``k`` (0, 1, 2)."""
        start = self.n_floor + k * self.n_per_box
        return np.arange(start, start + self.n_per_box, dtype=np.int64)

    def active_bbox(self, ids: np.ndarray | None = None) -> Box | None:
        """World AABB of the active points (optionally restricted to ``ids``), or None if empty."""
        mask = self.active.copy()
        if ids is not None:
            sub = np.zeros_like(mask)
            sub[np.asarray(ids, dtype=np.int64)] = True
            mask &= sub
        if not mask.any():
            return None
        pts = self.xyz[mask]
        return Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))


class FakeStore:
    """Minimal single writer over a :class:`FakeScene`. Fake-only payloads (:mod:`point_cloud_skill.scene.store` owns the real
    ones):

    - ``selection.create``: ``{"kind": "sel"|"obj", "ids": [int], "name": str, "provenance": {...}}`` plus
      ``label``, ``confidence``, ``evidence`` for ``obj``. **The store allocates** the handle and
      returns it in ``CommitResult.created``;
    - ``selection.delete``: ``{"handle": "sel:n"|"obj:n"}``;
    - ``points.delete``: ``{"handle": "sel:n"|"obj:n"}`` clears ``active`` for that membership;
    - ``undo``: ``{}`` (reverts the last command; bound 32).

    Revisions: ``points.delete`` and its undo increment ``rev`` (``scene_rev``); selection commands and their undos
    increment ``membership_rev`` only. ``expected_rev`` is checked against ``rev`` for every kind; a stale one returns
    ``STALE_STATE`` and changes nothing. Other kinds return ``PRECONDITION_FAILED``.
    """

    UNDO_BOUND = 32
    _GEOMETRY_KINDS = frozenset({"points.transform", "points.delete"})

    def __init__(self, scene: FakeScene | None = None) -> None:
        self.scene = scene if scene is not None else FakeScene()
        # each entry: (kind of the reverted command, private restore payload)
        self._undo: list[tuple[str, dict[str, Any]]] = []
        self._next = {"sel": 1, "obj": 1}
        self.history: list[Command] = []

    @property
    def state(self) -> FakeScene:
        """The live scene (read-only arrays)."""
        return self.scene

    def commit(self, cmd: Command) -> CommitResult:
        """Apply ``cmd`` atomically if ``cmd.expected_rev`` equals the current ``rev``."""
        s = self.scene
        if cmd.expected_rev != s.rev:
            return CommitResult(False, s.rev, error=ErrorInfo(
                ErrorCode.STALE_STATE, f"expected rev {cmd.expected_rev}, current {s.rev}", retryable=True))
        created: list[Handle] = []
        inverse: Command | None = None
        try:
            if cmd.kind == "undo":
                if not self._undo:
                    raise _Precondition("nothing to undo")
                kind, restore = self._undo[-1]
                self._restore(kind, restore)
                self._undo.pop()
                domain = kind
            elif cmd.kind == "selection.create":
                h = self._create(cmd.payload, None)
                created = [h]
                self._push("selection.create", {"handle": str(h)})
                inverse = Command.create(f"{cmd.command_id}:inv", "selection.delete", {"handle": str(h)}, s.rev)
                domain = cmd.kind
            elif cmd.kind == "selection.delete":
                self._push("selection.delete", self._delete(cmd.payload))
                domain = cmd.kind
            elif cmd.kind == "points.delete":
                self._push("points.delete", self._points_delete(cmd.payload))
                domain = cmd.kind
            else:
                raise _Precondition(f"FakeStore does not support {cmd.kind}")
        except (_Precondition, HandleError, KeyError, ValueError) as e:
            return CommitResult(False, s.rev, error=ErrorInfo(ErrorCode.PRECONDITION_FAILED, str(e)))
        if domain in self._GEOMETRY_KINDS:
            s.rev += 1
        else:
            s.membership_rev += 1
        self.history.append(cmd)
        return CommitResult(True, s.rev, inverse=inverse, created=created)

    def _push(self, kind: str, restore: dict[str, Any]) -> None:
        self._undo = (self._undo + [(kind, restore)])[-self.UNDO_BOUND:]

    def _table(self, h: Handle) -> dict:
        if h.kind not in ("sel", "obj"):
            raise _Precondition(f"{h} is not a sel/obj handle")
        return self.scene.selections if h.kind == "sel" else self.scene.objects

    def _create(self, payload: dict[str, Any], h: Handle | None) -> Handle:
        """Create a membership. ``h`` is None for a fresh allocation, or a previously issued handle on undo."""
        s = self.scene
        if h is None:
            kind = payload["kind"]
            if kind not in ("sel", "obj"):
                raise _Precondition(f"selection kind must be 'sel' or 'obj', got {kind!r}")
            h = Handle(kind, self._next[kind])
        table = self._table(h)
        ids = np.unique(np.asarray(payload["ids"], dtype=np.int64))
        common = dict(ids=ids, name=payload["name"], provenance=Provenance.from_dict(payload["provenance"]),
                      rev_created=payload.get("rev_created", s.rev))
        if h.kind == "obj":
            table[h] = ObjectHypothesis(**common, label=payload["label"], confidence=payload["confidence"],
                                        evidence=tuple(Handle.parse(e) for e in payload.get("evidence", [])))
        else:
            table[h] = Selection(**common)
        self._next[h.kind] = max(self._next[h.kind], h.n + 1)  # handles are never reused
        return h

    def _delete(self, payload: dict[str, Any]) -> dict[str, Any]:
        h = Handle.parse(payload["handle"])
        sel = self._table(h).pop(h)  # KeyError -> precondition
        restore = {"handle": str(h), "ids": sel.ids.tolist(), "name": sel.name,
                   "provenance": sel.provenance.to_dict(), "rev_created": sel.rev_created}
        if isinstance(sel, ObjectHypothesis):
            restore.update(label=sel.label, confidence=sel.confidence, evidence=[str(e) for e in sel.evidence])
        return restore

    def _points_delete(self, payload: dict[str, Any]) -> dict[str, Any]:
        h = Handle.parse(payload["handle"])
        ids = self._table(h)[h].ids
        before = self.scene.active.copy()
        after = before.copy()
        after[ids] = False
        self.scene.active = _readonly(after)
        return {"active": before}

    def _restore(self, kind: str, restore: dict[str, Any]) -> None:
        if kind == "selection.create":
            h = Handle.parse(restore["handle"])
            self._table(h).pop(h)
        elif kind == "selection.delete":
            self._create(restore, Handle.parse(restore["handle"]))
        elif kind == "points.delete":
            self.scene.active = _readonly(restore["active"])
        else:  # pragma: no cover
            raise _Precondition(f"cannot undo {kind}")


class _Precondition(Exception):
    pass


# --------------------------------------------------------------------------------------------------------------
# Renderer


class FakeRenderer:
    """Solid-colour image plus a deterministic ID grid. Not a projection: pixel → point mapping is synthetic.

    The foreground is the central rectangle ``[W/4, 3W/4) x [H/4, 3H/4)`` split into ``cell_px`` square cells;
    cell ``c`` (row-major) shows active point ``active_ids[c % n_active]``. Background pixels have ID -1 and depth
    +inf; foreground depth is ``1 + 0.01 * (id % 97)`` metres. Image size comes from the camera.
    """

    def __init__(self, cell_px: int = 8, foreground_rgb: tuple[int, int, int] = (90, 90, 90),
                 background: tuple[float, float, float] = (0.55, 0.55, 0.55)) -> None:
        self.cell_px = cell_px
        self.foreground_rgb = foreground_rgb
        self.background = background
        self.backend = "fake"

    def render(self, state: Any, camera: Camera, render_id: Handle, *, point_size_px: float = 2.0,
               color_mode: str = "rgb", marks: dict[int, Handle] | None = None,
               proposal_set: Handle | None = None, highlight: list[Handle] | None = None,
               ) -> tuple[RenderRecord, dict[str, np.ndarray]]:
        """Return ``(record, {"rgb": uint8[H,W,3], "depth": float32[H,W], "ids": int64[H,W]})``."""
        W, H = camera.width, camera.height
        ids = np.full((H, W), -1, dtype=np.int64)
        active_ids = np.flatnonzero(state.active).astype(np.int64)
        x0, x1, y0, y1 = W // 4, (3 * W) // 4, H // 4, (3 * H) // 4
        if active_ids.size and x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            ncols = -(-(x1 - x0) // self.cell_px)
            cell = ((yy - y0) // self.cell_px) * ncols + (xx - x0) // self.cell_px
            ids[y0:y1, x0:x1] = active_ids[cell % active_ids.size]
        hit = ids >= 0
        depth = np.full((H, W), np.inf, dtype=np.float32)
        depth[hit] = (1.0 + 0.01 * (ids[hit] % 97)).astype(np.float32)
        bg = np.array([round(c * 255) for c in self.background], dtype=np.uint8)
        rgb = np.empty((H, W, 3), dtype=np.uint8)
        rgb[:] = bg
        rgb[hit] = np.array(self.foreground_rgb, dtype=np.uint8)
        rec = RenderRecord(render_id=render_id, scene_rev=state.rev, camera=camera, point_size_px=point_size_px,
                           background=self.background, color_mode=color_mode, marks=dict(marks or {}),
                           proposal_set=proposal_set, highlight=list(highlight or []), variants={})
        return rec, {"rgb": rgb, "depth": depth, "ids": ids}

    @staticmethod
    def pick(state: Any, record: RenderRecord, ids: np.ndarray, depth: np.ndarray, pixel: tuple[int, int],
             radius_px: int = 0) -> PickResult:
        """Exact pick on the ID buffer (protocol ``select.pick`` rule): within the square radius, the hit whose
        pixel centre is nearest the query pixel centre; ties by smaller depth, then lower point ID. Raises
        ValueError if ``pixel`` is outside the image."""
        H, W = ids.shape
        x, y = int(pixel[0]), int(pixel[1])
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"pixel {pixel} outside {W}x{H}")
        r = int(radius_px)
        ys, xs = np.mgrid[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
        win = ids[ys, xs]
        m = win >= 0
        if not m.any():
            return PickResult("miss", None, None, None, [], 0.0)
        d2 = ((xs - x) ** 2 + (ys - y) ** 2)[m]
        dep = depth[ys, xs][m]
        pid = win[m]
        order = np.lexsort((pid, dep, d2))
        best = int(pid[order[0]])
        others = sorted({int(p) for p in pid} - {best})
        return PickResult("exact", best, tuple(state.xyz[best]), float(dep[order[0]]), others, 0.0)


# --------------------------------------------------------------------------------------------------------------
# Tools

_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_VARIANTS = {"type": "array", "items": {"enum": ["clean", "marked"]}, "minItems": 1, "maxItems": 2,
             "uniqueItems": True}

#: Fake specs for the three tools, following the real tool shapes. :mod:`point_cloud_skill.tools.specs` owns the real
#: schemas.
FAKE_TOOL_SPECS: dict[str, ToolSpec] = {
    "view.preset": ToolSpec(
        name="view.preset",
        summary="Tightly framed view of the scene, or of the focus.",
        semantics="top+ortho is a plan view, +X right, +Y up.\nfront looks along +Y, left along +X.",
        args_schema={
            "type": "object",
            "properties": {
                "preset": {"enum": ["top", "front", "back", "left", "right", "oblique"]},
                "projection": {"enum": ["ortho", "perspective"]},
                "focus": {"oneOf": [HANDLE_ARG_SCHEMA, _VEC3]},
                "radius_m": {"type": "number", "minimum": 0.2, "maximum": 50},
                "variants": _VARIANTS,
            },
            "required": ["preset"],
            "additionalProperties": False,
        },
        effects="view", renders="always", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("INVALID_ARGS", "UNKNOWN_HANDLE"),
    ),
    "select.pick": ToolSpec(
        name="select.pick",
        summary="One visible-point seed -> prev:n.",
        semantics="Within the radius, takes the hit nearest the pixel centre (ties: nearest depth, then lowest ID).\n"
                  "No hit -> empty. Never selects occluded points.",
        args_schema={
            "type": "object",
            "properties": {
                "render_id": HANDLE_ARG_SCHEMA,
                "pixel": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2},
                "radius_px": {"type": "integer", "minimum": 0, "maximum": 16},
            },
            "required": ["render_id", "pixel"],
            "additionalProperties": False,
        },
        effects="selection", renders="never", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_RENDER"),
    ),
    "answer.final": ToolSpec(
        name="answer.final",
        summary="Ends the episode with a grounded answer.",
        semantics="Grounding accepts only sel/obj handles valid in the current scene.\n"
                  "Previews and candidates must be saved first.",
        args_schema={
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "grounding": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"handle": HANDLE_ARG_SCHEMA,
                                       "role": {"enum": ["target", "reference", "other"]}},
                        "required": ["handle", "role"],
                        "additionalProperties": False,
                    },
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "limitations": {"type": "string"},
                "abstain": {"type": "boolean"},
                "cleanup": {"type": "boolean"},
            },
            "required": ["answer", "grounding", "confidence", "limitations"],
            "additionalProperties": False,
        },
        effects="final", renders="never", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("INVALID_ARGS", "UNKNOWN_HANDLE", "PRECONDITION_FAILED"),
    ),
}


def _err(code: ErrorCode, message: str, retryable: bool = True, suggested: list[str] | None = None) -> ToolResult:
    return ToolResult("error", error=ErrorInfo(code, message, retryable, list(suggested or [])))


class FakeTool:
    """``view.preset``, ``select.pick`` and ``answer.final`` against a :class:`FakeScene`.

    Keeps the agent camera, the renders it made (record + images) and previews. Handles come from ``counters``
    (``r`` and ``prev``). ``final_answer`` is set once ``answer.final`` succeeds. Errors are returned as
    ``ToolResult(status="error")``, never raised.
    """

    specs = FAKE_TOOL_SPECS

    def __init__(self, scene: FakeScene, renderer: FakeRenderer | None = None,
                 counters: HandleCounters | None = None) -> None:
        self.scene = scene
        self.renderer = renderer if renderer is not None else FakeRenderer()
        self.counters = counters if counters is not None else HandleCounters()
        self.camera: Camera | None = None
        self.renders: dict[Handle, tuple[RenderRecord, dict[str, np.ndarray]]] = {}
        self.previews: dict[Handle, np.ndarray] = {}
        self.final_answer: dict[str, Any] | None = None

    # -- dispatch
    def call(self, name: str, args: dict[str, Any], action_id: str | None = None) -> ToolResult:
        """Validate ``args`` against the fake spec and run the tool."""
        spec = self.specs.get(name)
        if spec is None:
            return _err(ErrorCode.UNKNOWN_TOOL, f"unknown tool {name!r}", suggested=sorted(self.specs))
        validator = jsonschema.Draft202012Validator(spec.args_schema, format_checker=ARGS_FORMAT_CHECKER)
        errors = sorted(validator.iter_errors(args), key=lambda e: e.message)
        if errors:
            # a pch-handle format failure is UNKNOWN_HANDLE, everything else INVALID_ARGS
            fmt = [e for e in errors if e.validator == "format"
                   or any(c.validator == "format" for c in (e.context or []))]
            if fmt:
                return _err(ErrorCode.UNKNOWN_HANDLE, f"{name}: {fmt[0].message}")
            return _err(ErrorCode.INVALID_ARGS, f"{name}: {errors[0].message}")
        return getattr(self, "_" + name.replace(".", "_"))(args, action_id)

    # -- tools
    def _view_preset(self, args: dict[str, Any], action_id: str | None) -> ToolResult:
        preset = args["preset"]
        projection = args.get("projection", "ortho" if preset == "top" else "perspective")
        focus = args.get("focus")
        if isinstance(focus, str):
            try:
                ids = self._membership(Handle.parse(focus))
            except HandleError as e:
                return _err(ErrorCode.UNKNOWN_HANDLE, str(e))
            if ids is None:
                return _err(ErrorCode.UNKNOWN_HANDLE, f"unknown handle {focus}")
            box = self.scene.active_bbox(ids)
        elif focus is not None:
            r = float(args.get("radius_m", 1.0))
            c = np.array(focus, dtype=float)
            box = Box(tuple(c - r), tuple(c + r))
        else:
            box = self.scene.active_bbox()
        if box is None:
            return ToolResult("empty", data={"reason": "no active points in focus"})
        self.camera = _preset_camera(preset, projection, box)
        rid = self.counters.next("r")
        rec, images = self.renderer.render(self.scene, self.camera, rid)
        self.renders[rid] = (rec, images)
        return ToolResult("ok", data={"render_id": str(rid), "preset": preset, "projection": projection},
                          renders=[rec])

    def _select_pick(self, args: dict[str, Any], action_id: str | None) -> ToolResult:
        try:
            rid = Handle.parse(args["render_id"])
        except HandleError as e:
            return _err(ErrorCode.UNKNOWN_HANDLE, str(e), suggested=["view.preset"])
        if rid.kind != "r" or rid not in self.renders:
            return _err(ErrorCode.UNKNOWN_HANDLE, f"unknown render {rid}", suggested=["view.preset"])
        rec, images = self.renders[rid]
        if rec.scene_rev != self.scene.rev:
            return _err(ErrorCode.STALE_RENDER, f"{rid} shows scene_rev {rec.scene_rev}; current is {self.scene.rev}",
                        suggested=["view.preset", "view.set"])
        try:
            res = self.renderer.pick(self.scene, rec, images["ids"], images["depth"], tuple(args["pixel"]),
                                     args.get("radius_px", 0))
        except ValueError as e:
            return _err(ErrorCode.INVALID_ARGS, str(e))
        if res.status == "miss":
            return ToolResult("empty", data={"render_id": str(rid), "pixel": list(args["pixel"])})
        prev = self.counters.next("prev")
        self.previews[prev] = np.array([res.point_id], dtype=np.int64)
        return ToolResult("ok", data={"preview": str(prev), "pick_status": res.status, "n_total": 1, "n_active": 1},
                          created=[prev])

    def _answer_final(self, args: dict[str, Any], action_id: str | None) -> ToolResult:
        for g in args["grounding"]:
            try:
                h = Handle.parse(g["handle"])
            except HandleError as e:
                return _err(ErrorCode.UNKNOWN_HANDLE, str(e))
            if h.kind not in ("sel", "obj"):
                return _err(ErrorCode.PRECONDITION_FAILED, f"{h}: previews and candidates must be saved first",
                            suggested=["select.save"])
            table = self.scene.selections if h.kind == "sel" else self.scene.objects
            if h not in table:
                return _err(ErrorCode.UNKNOWN_HANDLE, f"unknown handle {h}")
        self.final_answer = dict(args)
        self.final_answer.setdefault("abstain", False)
        return ToolResult("ok", data=dict(self.final_answer))

    # -- helpers
    def _membership(self, h: Handle) -> np.ndarray | None:
        if h.kind == "prev":
            return self.previews.get(h)
        if h.kind == "sel" and h in self.scene.selections:
            return self.scene.selections[h].ids
        if h.kind == "obj" and h in self.scene.objects:
            return self.scene.objects[h].ids
        return None


def _preset_camera(preset: str, projection: str, box: Box) -> Camera:
    """Deterministic fake framing of ``box`` (not the renderer's preset math)."""
    lo, hi = np.array(box.min), np.array(box.max)
    c = (lo + hi) / 2
    ext = float(max(np.max(hi - lo), 0.2))
    dirs = {"top": (0, 0, 1), "front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0), "right": (1, 0, 0),
            "oblique": (-0.6, -0.6, 0.53)}
    d = np.array(dirs[preset], dtype=float)
    d /= np.linalg.norm(d)
    eye = c + d * (2.0 * ext + 1.0)
    up = (0.0, 1.0, 0.0) if preset == "top" else (0.0, 0.0, 1.0)
    if projection == "ortho":
        return Camera("ortho", tuple(eye), tuple(c), up, None, round(ext * 1.05, 6))
    return Camera("perspective", tuple(eye), tuple(c), up, 60.0, None)
