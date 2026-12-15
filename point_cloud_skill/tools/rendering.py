"""Render pipeline of the tool layer: agent view state -> render -> marks -> overlays -> registration.

Overlays (mark labels, tint, scale bar, axis glyph, isolated mode) come from ``point_cloud_skill.render.overlays.compose``. The
ID and depth buffers registered with the engine are always the ones the returned images show
(``out["ids"]``/``out["depth"]``), so picks and marks resolve against what the agent saw.

Cutaway (``view.crop cutaway:"auto"``): the points to hide are chosen by ``overlays.cutaway_mask`` from the plane
proposals; the render pass itself excludes them (a read-only restricted state), so hidden points are absent from RGB,
depth and IDs. What was hidden is recorded in detail (plane names, point counts) in ``RenderRecord.cutaway`` and
``hidden_note``. The tool result's ``cutaway`` entry, which the agent reads, is the short plain-language note of
``overlays.plain_cutaway_note``: which walls were hidden (world-axis room side, camera side) and the ceiling, that what
is mounted on a hidden wall is hidden with it, and how to see a hidden wall.

Marks: a mark number is valid only with the ``render_id`` of the image that shows it. The tool layer chooses the marked
candidates: among the active proposal set's ``primary`` candidates, those with at least :data:`MIN_MARK_POINTS` points
and :data:`MIN_MARK_PIXELS` visible pixels, the :data:`MAX_MARKS` most visible, numbered 1, 2, ... in that order. The
point floor keeps marks off scan fragments and wall slivers. Deterministic for the same scene, camera and set.

Seeded mark permutation: with ``ctx.mark_permutation_seed`` set (an engine option), the numbers shown are a seeded
permutation of that visibility order, fixed per proposal set handle (:func:`permute_marks`). The record's ``marks`` map
the *shown* numbers to candidates, so every tool taking mark numbers resolves what the agent saw. With the default
``None`` nothing changes (byte-identical renders).

Cutaway hidden set: a cutaway render also registers ``cutaway_hidden`` (sorted int64 canonical point IDs hidden by the
cutaway), which the engine stores in the render's ``ids`` ``.npz`` for locked 3D.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from point_cloud_skill import segment
from point_cloud_skill.contracts import Camera, CutawaySpec, ErrorCode, Handle, WarningCode
from point_cloud_skill.render import RenderOpts, cameras, overlays
from point_cloud_skill.render.renderer import background_u8, drawable_mask
from point_cloud_skill.runtime.errors import ActionAborted
from point_cloud_skill.tools.common import fail, visible_mask

#: At most this many marks per image.
MAX_MARKS = overlays.MAX_MARKS
#: A candidate needs at least this many visible pixels to get a mark ...
MIN_MARK_PIXELS = 30
#: ... and at least this many points.
MIN_MARK_POINTS = 50
#: Highlight colour names, in the order handles are listed (colours: ``overlays.HIGHLIGHT_PALETTE``).
PALETTE_NAMES: tuple[str, ...] = ("orange", "blue", "magenta", "yellow", "green", "red")
assert len(PALETTE_NAMES) == len(overlays.HIGHLIGHT_PALETTE)


def tint_name(i: int) -> str:
    """Name of the ``i``-th highlight colour."""
    return PALETTE_NAMES[i % len(PALETTE_NAMES)]


# ------------------------------------------------------------------------------------------------ session

@dataclass
class Session:
    """Per-run tool-layer memory (keyed by run directory): the last render the agent was shown, the last plain
    view render (``last_view``: no highlight, not isolated; the visibility reference of results that name no render,
   ), renders drawn with a restricted point set (isolated close-ups, cutaways) and the renders each preview
    came from."""

    last_render: Handle | None = None
    last_view: Handle | None = None
    restricted: dict[Handle, np.ndarray] = field(default_factory=dict)
    preview_renders: dict[Handle, list[Handle]] = field(default_factory=dict)
    crop_warned: tuple | None = None


# ------------------------------------------------------------------------------------------------ point size

_SPACING: dict[tuple[str, str], float] = {}
#: Point size bounds (pixels). Overviews keep the renderer's 2 px default; close-ups grow splats so surfaces stay solid.
MIN_POINT_PX, MAX_POINT_PX = 2.0, 8.0


def point_spacing(state: Any) -> float:
    """Median nearest-neighbour distance (metres) of up to 4000 evenly strided active points; cached per scene and
    geometry fingerprint. Deterministic."""
    key = (str(getattr(state, "scene_id", "")), str(getattr(state, "geometry_fingerprint", "")))
    if key not in _SPACING:
        from scipy.spatial import cKDTree

        ids = np.flatnonzero(np.asarray(state.active))
        if ids.size < 2:
            return 0.0
        pts = np.asarray(state.xyz, dtype=np.float64)[ids]
        sub = pts[:: max(1, ids.size // 4000)]
        d, _ = cKDTree(pts).query(sub, k=2)
        if len(_SPACING) > 8:
            _SPACING.clear()
        _SPACING[key] = float(np.median(d[:, 1]))
    return _SPACING[key]


def point_size_for(state: Any, camera: Camera) -> float:
    """Splat size so neighbouring points touch at the camera's scale: ``1.25 * spacing * pixels_per_metre`` (at the
    target distance for perspective), rounded, clamped to [2, 8] px."""
    f = cameras.focal_px(camera)
    if camera.projection == "ortho":
        px_per_m = f
    else:
        px_per_m = f / max(float(np.linalg.norm(np.subtract(camera.target, camera.eye))), 1e-3)
    return float(np.clip(round(1.25 * point_spacing(state) * px_per_m), MIN_POINT_PX, MAX_POINT_PX))


# ------------------------------------------------------------------------------------------------ restricted state

class RestrictedState:
    """Read-only proxy of a ``SceneState`` whose ``active`` mask is ANDed with ``keep`` (bool[N]). Used for the
    cutaway render pass: hidden points are absent from the RGB, depth and ID passes, so they cannot be picked or
    marked. Never committed anywhere; every other attribute is the real state's."""

    def __init__(self, state: Any, keep: np.ndarray) -> None:
        self._state = state
        act = np.asarray(state.active) & keep
        act.flags.writeable = False
        self.active = act

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state, name)


# ------------------------------------------------------------------------------------------------ marks

def choose_marks(ids_buf: np.ndarray, candidates: dict[int, np.ndarray], primary: list[int], n_points: int,
                 max_marks: int = MAX_MARKS, min_pixels: int = MIN_MARK_PIXELS,
                 min_points: int = MIN_MARK_POINTS) -> tuple[dict[int, int], dict]:
    """Choose the marked candidates from the ID buffer (see the module docstring for the rule). Returns
    ``({alias: k}, info)`` with aliases 1..m ordered by visible pixels (descending, ties by ``k``) and ``info =
    {n_markable, marks_omitted}``: candidates passing both floors, and how many of them the cap left unmarked."""
    owner = np.zeros(n_points + 1, dtype=np.int64)
    for k in primary:
        owner[candidates[k]] = k
    pix = ids_buf[ids_buf >= 0]
    counts = np.bincount(owner[pix], minlength=max(primary, default=0) + 1) if pix.size else np.zeros(1, np.int64)
    ok = [(int(counts[k]), k) for k in primary
          if k < len(counts) and counts[k] >= min_pixels and len(candidates[k]) >= min_points]
    ok.sort(key=lambda t: (-t[0], t[1]))
    chosen = ok[:max_marks]
    return {i + 1: k for i, (_, k) in enumerate(chosen)}, {"n_markable": len(ok),
                                                           "marks_omitted": max(0, len(ok) - max_marks)}


def permute_marks(chosen: dict[int, int], seed: int, proposal_set: Handle) -> dict[int, int]:
    """Seeded mark numbering: ``{alias: k}`` in visibility order (aliases 1..m) -> ``{shown: k}``
    with the shown numbers a permutation of 1..m. One permutation ``P`` of 1..:data:`MAX_MARKS` is drawn per
    ``(seed, proposal set n)``; the i-th most visible candidate shows the rank of ``P[i]`` among ``P[:m]``, so the
    relative order of any two visibility positions is fixed for the proposal set whatever ``m`` is."""
    m = len(chosen)
    if m == 0:
        return {}
    if m > MAX_MARKS:
        raise ValueError(f"at most {MAX_MARKS} marks can be permuted, got {m}")
    perm = np.random.default_rng([int(seed), int(proposal_set.n)]).permutation(MAX_MARKS)[:m]
    ranks = np.argsort(np.argsort(perm, kind="stable"), kind="stable") + 1
    return {int(ranks[a - 1]): int(chosen[a]) for a in sorted(chosen)}


# ------------------------------------------------------------------------------------------------ render pipeline

@dataclass
class Rendered:
    """A render plus what the tool reports about it. ``record.render_id`` is None until :func:`register`."""

    record: Any
    info: dict[str, Any]
    images: dict[str, np.ndarray]
    keep: np.ndarray | None = None
    crop_active: bool = False
    #: Cutaway of this render in short form: hidden wall sides (``"-x"``...) and the ceiling.
    cutaway_sides: tuple[str, ...] = ()
    cutaway_ceiling: bool = False
    #: True when :func:`produce` drew the run's observer arrow.
    observer_drawn: bool = False


def fresh_state(ctx: Any) -> Any:
    """The store's current state. ``ToolContext.state`` is the state at dispatch; after this action's own commit
    (edit tools) the post-commit state is needed for the "after" render. Falls back to ``ctx.state``."""
    return getattr(ctx, "current_state", ctx.state)


def active_proposal_set(ctx: Any, notes: dict[str, Any]) -> tuple[Handle | None, Any]:
    """The view's active proposal set and its engine entry. A stale or unknown one is dropped from the view and
    reported in ``notes``."""
    ps = ctx.view.proposal_set
    if ps is None:
        return None, None
    try:
        return ps, ctx.proposal_set(ps)
    except ActionAborted as e:
        ctx.set_view(proposal_set=None)
        notes["proposal_set_dropped"] = f"{ps}: {e.error.message}; re-propose to get marks"
        return None, None


def check_images(ctx: Any, n: int) -> None:
    """``BUDGET_EXHAUSTED`` when ``n`` images do not fit in this observation."""
    if n > ctx.images_allowed:
        raise fail(ErrorCode.BUDGET_EXHAUSTED, f"{n} image(s) requested but only {ctx.images_allowed} left for "
                                               f"this observation; request fewer variants", False)


def produce(ctx: Any, camera: Camera, *, main: str = "view", use_marks: bool = True,
            highlight: list[tuple[Handle, np.ndarray]] | None = None, isolated: bool = False,
            state: Any = None, seed: int = 0, dim_others: bool = True,
            highlight_colors: list[tuple[int, int, int]] | None = None, tint: bool = True,
            given_mark: bool = True, markers: list[list[float]] | None = None,
            observer: dict[str, Any] | None = None) -> Rendered:
    """Render ``camera`` with the agent view's crop and cutaway (not registered yet).

    - ``main="view"``: variants ``clean`` (+ ``marked`` when the active proposal set has marks);
      ``use_marks=False`` draws no marks.
    - ``main="highlight"``: only the ``highlight`` variant (``highlight`` memberships tinted, others dimmed); no
      ``clean`` variant is returned. ``isolated`` draws only the highlighted members (``record.isolated``).
    - ``dim_others=False`` keeps the rest of the scene undimmed; ``highlight_colors`` replaces the palette (the
      first-view tiles tint and outline a given object in ``overlays.GIVEN_COLOR`` on any ``main``).
    - ``tint=False``: highlighted members keep their true colours (an isolated close-up of one membership).
    - ``given_mark``: on a ``main="view"`` render of a run with a given object (``ctx.given``), outline its visible
      pixels in ``overlays.GIVEN_COLOR`` (``GIVEN_OUTLINE_PX`` wide, true colours inside) on ``clean`` and
      ``marked`` (not over mark labels) and report ``given_visible_px``; ``False`` gives an unmarked render
      (``given_mark: false``).
    - ``markers``: world points ``[[x, y, z], ...]`` supplied by the agent, drawn on ``clean``
      and ``marked`` as numbered magenta crosshairs ``m1``.. (``overlays.draw_markers``); ``info["markers"]`` lists
      each one's ``pixel`` (None: off-screen) and ``occluded`` (rendered depth closer by > 5 cm). Generic: the points
      are whatever the agent asked for.
    - ``observer``: ``{"position", "yaw_deg", "z", "length_m", "scale"?}``: draw the run's observer arrow
      (``overlays.draw_observer``) on a ``main="view"`` render;
      ``Rendered.observer_drawn`` says whether it landed in the image.
    - ``main="before"``/``"after"``: the image is registered under that variant name (edit renders).
    - ``state``: scene state to render (default: the store's current state); ``seed``: plane proposals for the
      cutaway.
    """
    ctx.check_cancel()
    view = ctx.view
    state = fresh_state(ctx) if state is None else state
    notes: dict[str, Any] = {}
    ps, entry = (None, None)
    if main == "view" and use_marks:
        ps, entry = active_proposal_set(ctx, notes)
    n_points = len(state.xyz)
    keep = None
    cutaway = None
    cutaway_hidden = None
    drawn = drawable_mask(state, view.crop)
    # CROP_ACTIVE only when the crop hides active points (the initial extent crop hides none)
    crop_hides = view.crop is not None and int(np.count_nonzero(drawn)) < int(np.count_nonzero(state.active))
    if view.cutaway is not None and view.cutaway.mode == "auto":
        planes = segment.propose(state, "planes", seed=seed)
        cut = overlays.compute_cutaway(state, camera, drawn, planes, None)
        cutaway = CutawaySpec("auto", list(cut.handles), cut.note)
        cutaway_hidden = np.flatnonzero(cut.hide).astype(np.int64)
        if cut.hide.any():
            keep = ~cut.hide
    rstate = RestrictedState(state, keep) if keep is not None else state
    rec, images = ctx.renderer.render(rstate, camera, RenderOpts(point_size_px=point_size_for(state, camera),
                                                                 crop=view.crop))
    ids, depth, rgb = images["ids"], images["depth"], images["rgb"]
    info: dict[str, Any] = {}
    marks: dict[int, np.ndarray] = {}
    handles_by_alias: dict[int, Handle] = {}
    if entry is not None:
        primary = [int(k) for k in entry.meta.get("primary", sorted(entry.candidates))]
        chosen, minfo = choose_marks(ids, entry.candidates, primary, n_points)
        perm_seed = getattr(ctx, "mark_permutation_seed", None)
        if perm_seed is not None:
            chosen = permute_marks(chosen, perm_seed, ps)
        handles_by_alias = {a: Handle("ps", ps.n, "c", k) for a, k in chosen.items()}
        marks = {a: entry.candidates[k] for a, k in chosen.items()}
        info.update(minfo)
    hl = list(highlight or [])
    rec = replace(rec, proposal_set=ps if entry is not None else None, highlight=[h for h, _ in hl])
    spec = overlays.OverlaySpec(marks=marks, mark_handles=handles_by_alias,
                                highlights=[ids_ for _, ids_ in hl], isolated=isolated and bool(hl),
                                dim_others=dim_others, highlight_colors=highlight_colors, tint=tint)
    out = overlays.compose(rgb, rec, ids, depth, rstate, spec)
    record = out["record"]
    hidden = []
    if view.crop is not None:
        hidden.append(f"crop hides {int(np.count_nonzero(state.active)) - int(np.count_nonzero(drawn))} active "
                      f"points")
    if cutaway is not None:
        hidden.append(cutaway.note)
    if out.get("hidden_note"):
        hidden.append(out["hidden_note"])
    record = replace(record, cutaway=cutaway, hidden_note="; ".join(hidden) or None)
    if isolated and hl:
        iso = np.zeros(n_points, dtype=bool)
        for _, ids_ in hl:
            iso[np.asarray(ids_, dtype=np.int64)] = True
        keep = iso if keep is None else (keep & iso)
    if entry is not None:
        info["n_marked"] = len(record.marks)
        omitted = info.get("marks_omitted", 0) + len(out["marks_omitted"])
        info["marks_omitted"] = omitted
        if omitted:
            notes["marks"] = (f"{omitted} more candidates are visible but unmarked (max {MAX_MARKS} per image); "
                              f"zoom in or crop to mark them")
        if out["not_visible"]:
            info["not_visible"] = len(out["not_visible"])
    if cutaway is not None:
        info["cutaway"] = cut.plain   # plain words for the agent; the detailed note stays in the record
    given = getattr(ctx, "given", None) if main == "view" else None
    if given is not None:
        gids = np.asarray(given[1], dtype=np.int64)
        gids = gids[np.asarray(state.active, dtype=bool)[gids]]
        band, n_vis = overlays.given_outline_mask(out["ids"], n_points, gids)
        info["given_visible_px"] = n_vis
        if given_mark:
            clean_before = np.array(out["clean"], copy=True)
            out["clean"] = np.array(out["clean"], copy=True)
            out["clean"][band] = overlays.GIVEN_COLOR
            if out.get("marked") is not None:
                mk = np.array(out["marked"], copy=True)
                free = np.all(mk == clean_before, axis=-1)
                mk[band & free] = overlays.GIVEN_COLOR
                out["marked"] = mk
        else:
            info["given_mark"] = False
    variants = [k for k in ("clean", "marked") if out.get(k) is not None]
    observer_drawn = False
    if observer is not None and main == "view":
        for k in variants:
            out[k] = np.array(out[k], copy=True)
            observer_drawn = overlays.draw_observer(out[k], record.camera, observer["position"],
                                                    observer["yaw_deg"], observer["z"], observer["length_m"],
                                                    observer.get("scale", 1.0))
    if markers:
        mk = overlays.project_markers(record.camera, out["depth"], markers)
        for k in variants:
            out[k] = np.array(out[k], copy=True)
            overlays.draw_markers(out[k], mk)
        info["markers"] = mk
    reg: dict[str, np.ndarray] = {"ids": out["ids"], "depth": out["depth"]}
    if cutaway_hidden is not None:
        reg["cutaway_hidden"] = cutaway_hidden
    if main == "view":
        reg["clean"] = out["clean"]
        if record.marks:
            reg["marked"] = out["marked"]
    elif main == "highlight":
        reg["highlight"] = out["clean"]
    else:
        reg[main] = out["clean"]
    info.update(notes)
    sides, ceiling = (tuple(cut.sides), bool(cut.ceiling)) if cutaway is not None else ((), False)
    return Rendered(record, info, reg, keep, crop_hides, sides, ceiling, observer_drawn)


def register(ctx: Any, session: Session, r: Rendered, show: list[str]) -> Rendered:
    """Register a produced render (``r:n``), attach the ``show`` variants (``marked`` degrades to ``clean`` when no
    mark is drawn) and remember it as the agent's last render."""
    shown: list[str] = []
    for v in show:
        if v == "marked" and v not in r.images:
            v = "clean"
        if v in r.images and v not in shown:
            shown.append(v)
    r.record = ctx.register_render(r.record, r.images, show=shown)
    session.last_render = r.record.render_id
    if not r.record.highlight and not r.record.isolated:
        session.last_view = r.record.render_id
    if r.keep is not None:
        session.restricted[r.record.render_id] = r.keep
    if r.crop_active and session.crop_warned != (ctx.action_id, id(ctx)):
        session.crop_warned = (ctx.action_id, id(ctx))
        ctx.warn(WarningCode.CROP_ACTIVE, "a render-only crop is active (view.crop clear:true removes it)")
    return r


def render(ctx: Any, session: Session, camera: Camera, *, show: list[str], **kw: Any) -> Rendered:
    """:func:`check_images`, :func:`produce` and :func:`register` in one step (keywords as in :func:`produce`)."""
    check_images(ctx, len(show))
    return register(ctx, session, produce(ctx, camera, **kw), show)


def default_variants(ctx: Any, requested: list[str] | None) -> tuple[list[str], dict[str, Any]]:
    """Variants to attach for a view tool: the request, else ``marked`` when a proposal set is
    active, else ``clean``. ``marked`` without an active proposal set falls back to ``clean`` (reported)."""
    notes: dict[str, Any] = {}
    has_ps = ctx.view.proposal_set is not None
    if not requested:
        return (["marked"] if has_ps else ["clean"]), notes
    out = []
    for v in requested:
        if v == "marked" and not has_ps:
            notes["variants"] = "no active proposal set: marked is the clean image"
            v = "clean"
        if v not in out:
            out.append(v)
    return out, notes


def visible_in(ctx: Any, session: Session, active_ids: np.ndarray, render_id: Handle | None = None) -> int | None:
    """How many of ``active_ids`` are visible in ``render_id`` (default: the agent's last plain view render, never a
    highlight or isolated close-up). None when there is no such render or it is stale (renders are bound
    to their ``scene_rev``)."""
    h = render_id if render_id is not None else session.last_view
    if h is None:
        return None
    try:
        e = ctx.render(h)
    except ActionAborted:
        return None
    if e.images is None or "ids" not in e.images:
        return None
    vis = visible_mask(fresh_state(ctx), e.record, e.images["ids"], e.images["depth"], active_ids,
                       session.restricted.get(h))
    return int(np.count_nonzero(vis))


def background_rgb() -> np.ndarray:
    """The renderer's default background as uint8[3] (for tests)."""
    return background_u8(RenderOpts().background)
