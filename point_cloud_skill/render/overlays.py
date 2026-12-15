"""Overlays: marks with leader lines, membership tint, scale bar, axis glyph, cutaway, isolated mode.

Pure numpy (plus the camera model and z-buffer); deterministic, no randomness, no fonts from the system
(digits and the few letters needed are an embedded 5x7 bitmap font), never label colours.

Entry point::

    out = compose(rgb, rec, ids, depth, state, spec)
    out["clean"]   # uint8[H,W,3]: the render plus view content (cutaway / isolated, tint, dim, silhouettes) and the
                   # corner annotations (scale bar, axis glyph); **no marks**
    out["marked"]  # uint8[H,W,3]: ``clean`` plus mark labels, leader lines and anchor dots (== clean if no marks)

The returned dict also carries (the tool layer must persist ``ids``/``depth`` from here, not the renderer's, because
a cutaway or isolated view re-renders):

- ``"ids"`` int64[H,W], ``"depth"`` float32[H,W]: the buffers that ``clean``/``marked`` show (the inputs, unchanged,
  unless points were hidden);
- ``"record"``: a copy of ``rec`` with ``marks`` (exactly the drawn aliases whose handle is known from
  ``spec.mark_handles`` or ``rec.marks``; empty when nothing is drawn), ``cutaway``,
  ``hidden_note``, ``isolated`` and (after a re-render) ``backend`` updated;
- ``"marks_drawn"``: ``{alias: {"anchor": [x, y], "label_center": [x, y], "label_radius": r, "visible_px": n,
  "handle": "ps:n/c:k" | None}}``;
- ``"marks_omitted"``: aliases that are visible but were not drawn because more than ``spec.max_marks`` marks were
  visible (the most visible ones are drawn; the tool layer can suggest a zoomed view), or (rarely) because no
  collision-free label position existed; sorted ascending;
- ``"not_visible"``: aliases with no visible member pixel (no mark is drawn), sorted ascending;
- ``"hidden_note"``: the note also stored in the record (None when nothing was hidden or isolated).

Pixel conventions: ``[x, y]``, origin top-left. Images are never resized.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from point_cloud_skill.contracts import CutawaySpec, Handle, RenderRecord
from point_cloud_skill.render import cameras
from point_cloud_skill.render.colors import point_colors
from point_cloud_skill.render.picking import StaleRenderError, stale_error
from point_cloud_skill.render.renderer import background_u8, drawable_mask
from point_cloud_skill.render.zbuffer import zbuffer

#: Default maximum number of marks drawn per image.
MAX_MARKS = 12
#: Membership tint blend factor (keeps RGB recognisable).
TINT_ALPHA = 0.35
#: Distinct tint colours for highlighted memberships, in order (``select.show`` takes up to 6). Never label colours.
HIGHLIGHT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 140, 0), (0, 150, 255), (235, 40, 200), (255, 225, 0), (40, 205, 80), (240, 50, 50))
#: Tint and outline colour of a task's given object in first-view tiles (cyan). Not in :data:`HIGHLIGHT_PALETTE`,
#: so it never collides with ``select.show`` tints.
GIVEN_COLOR: tuple[int, int, int] = (0, 230, 255)
#: Label disc colours.
LABEL_FILL = (255, 255, 255)
LABEL_INK = (20, 20, 20)
#: Axis glyph size in pixels (square, fixed bottom-left corner; at most 48).
GLYPH_PX = 44
_MARGIN = 6  # corner annotations' distance from the image border, px

# --------------------------------------------------------------------------------------------- spec


@dataclass(frozen=True)
class OverlaySpec:
    """What :func:`compose` draws. All fields optional; the default draws only the corner annotations.

    Marks (``marked`` variant only):

    - ``marks``: alias -> member point IDs (int64, any order). Aliases are the mark numbers shown in the image:
      ints in 1..99. Each mark is anchored on a visible member pixel.
    - ``mark_handles``: alias -> candidate handle ``ps:n/c:k``, recorded in ``record.marks`` for drawn aliases
      (falls back to ``rec.marks``).
    - ``max_marks``: at most this many marks are drawn (the most visible first); the rest go to ``marks_omitted``.
    - ``mark_outline``: draw a thin dark silhouette (ID-buffer boundary) around each drawn mark's visible pixels.
      Default True: it shows each candidate's extent (marks are point sets, not objects).

    Membership display (both variants):

    - ``highlights``: memberships (point ID arrays) tinted in :data:`HIGHLIGHT_PALETTE` order (or
      ``highlight_colors``) with :data:`TINT_ALPHA`; overlapping pixels take the first membership's colour.
    - ``dim_others``: dim foreground pixels outside every highlight (only when there are highlights).
    - ``silhouette``: 1 px outline in the highlight colour just outside each highlight's visible pixels.
    - ``isolated``: draw only the highlighted members (re-renders; recorded in ``hidden_note``). Needs highlights.

    Corner annotations (both variants):

    - ``scale_bar``: True / False / None (= only for ortho cameras). A round metric length of 15-25% of the width,
      bottom-right corner.
    - ``axis_glyph``: world +X/+Y/+Z as seen by the camera, fixed bottom-left corner, :data:`GLYPH_PX` px.

    Cutaway (both variants; re-renders):

    - ``cutaway``: ``"none"`` or ``"auto"``: hide wall-like / ceiling-like planes that separate the camera from the
      scene, from ``planes`` (a ``ProposalSet`` of scale ``"planes"``; duck-typed: ``candidates`` with ``index``,
      ``ids`` and ``stats.plane``/``orientation``/``z_range``/``area_m2``) when given, else a z-band heuristic.
      ``planes_handle`` (``ps:n``) names the hidden candidates in ``CutawaySpec.hidden_handles``. Always recorded
      in ``hidden_note``; never silent.
    """

    marks: Mapping[int, Any] = field(default_factory=dict)
    mark_handles: Mapping[int, Handle] = field(default_factory=dict)
    max_marks: int = MAX_MARKS
    mark_outline: bool = True
    highlights: Sequence[Any] = ()
    highlight_colors: Sequence[tuple[int, int, int]] | None = None
    dim_others: bool = True
    #: False: highlighted members keep their true colours (no tint blend); used by an isolated close-up of one
    #: membership, where nothing else is drawn and the tint would only distort the object's colours.
    tint: bool = True
    silhouette: bool = True
    isolated: bool = False
    scale_bar: bool | None = None
    axis_glyph: bool = True
    cutaway: str = "none"
    planes: Any = None
    planes_handle: Handle | None = None

    def __post_init__(self) -> None:
        marks = {}
        for alias, ids in dict(self.marks).items():
            if isinstance(alias, bool) or not isinstance(alias, (int, np.integer)) or not 1 <= int(alias) <= 99:
                raise ValueError(f"mark aliases must be ints in 1..99 (numbering starts at 1), got {alias!r}")
            marks[int(alias)] = _as_ids(ids)
        object.__setattr__(self, "marks", marks)
        object.__setattr__(self, "mark_handles", {int(k): v for k, v in dict(self.mark_handles).items()})
        object.__setattr__(self, "highlights", tuple(_as_ids(h) for h in self.highlights))
        if self.max_marks < 0:
            raise ValueError("max_marks must be >= 0")
        if self.cutaway not in ("auto", "none"):
            raise ValueError(f"cutaway must be 'auto' or 'none', got {self.cutaway!r}")
        if self.isolated and not self.highlights:
            raise ValueError("isolated mode needs at least one highlight membership")
        if self.highlight_colors is not None and len(self.highlight_colors) < len(self.highlights):
            raise ValueError("highlight_colors needs one colour per highlight")


def _as_ids(ids: Any) -> np.ndarray:
    a = np.unique(np.asarray(ids, dtype=np.int64).reshape(-1))
    if a.size and a[0] < 0:
        raise ValueError("point IDs must be >= 0")
    return a


# --------------------------------------------------------------------------------------------- bitmap font

_GLYPHS: dict[str, tuple[str, ...]] = {
    "0": (" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "),
    "1": ("  #  ", " ##  ", "# #  ", "  #  ", "  #  ", "  #  ", "#####"),
    "2": (" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"),
    "3": (" ### ", "#   #", "    #", "  ## ", "    #", "#   #", " ### "),
    "4": ("   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "),
    "5": ("#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "),
    "6": ("  ## ", " #   ", "#    ", "#### ", "#   #", "#   #", " ### "),
    "7": ("#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "),
    "8": (" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "),
    "9": (" ### ", "#   #", "#   #", " ####", "    #", "   # ", " ##  "),
    "c": ("     ", "     ", " ####", "#    ", "#    ", "#    ", " ####"),
    "m": ("     ", "     ", "## # ", "# # #", "# # #", "# # #", "# # #"),
    "k": ("#    ", "#    ", "#  # ", "# #  ", "##   ", "# #  ", "#  # "),
    ".": ("     ", "     ", "     ", "     ", "     ", " ##  ", " ##  "),
    "X": ("#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"),
    "Y": ("#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "),
    "Z": ("#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"),
    " ": ("   ",) * 7,
}
_GLYPH_BITS = {ch: np.array([[c == "#" for c in row] for row in rows], dtype=bool) for ch, rows in _GLYPHS.items()}


def text_mask(text: str, scale: int = 2, gap: int = 1) -> np.ndarray:
    """bool[h, w] bitmap of ``text`` in the embedded 5x7 font, each font pixel ``scale`` x ``scale`` image pixels,
    ``gap`` font pixels between characters. Supported: digits, ``c k m . X Y Z`` and space."""
    parts = []
    for i, ch in enumerate(text):
        if ch not in _GLYPH_BITS:
            raise ValueError(f"character {ch!r} is not in the overlay font")
        if i:
            parts.append(np.zeros((7, gap), dtype=bool))
        parts.append(_GLYPH_BITS[ch])
    bits = np.concatenate(parts, axis=1) if parts else np.zeros((7, 0), dtype=bool)
    return np.kron(bits, np.ones((scale, scale), dtype=bool)).astype(bool)


# --------------------------------------------------------------------------------------------- raster helpers


def _paint(img: np.ndarray, mask: np.ndarray, y0: int, x0: int, color: Sequence[int], alpha: float = 1.0) -> None:
    """Paint ``color`` where ``mask`` (placed with its top-left at ``[x0, y0]``) is True, clipped to the image."""
    H, W = img.shape[:2]
    h, w = mask.shape
    ya, xa, yb, xb = max(0, y0), max(0, x0), min(H, y0 + h), min(W, x0 + w)
    if ya >= yb or xa >= xb:
        return
    m = mask[ya - y0:yb - y0, xa - x0:xb - x0]
    region = img[ya:yb, xa:xb]
    if alpha >= 1.0:
        region[m] = color
    else:
        region[m] = np.round(region[m] * (1.0 - alpha) + np.asarray(color, float) * alpha).astype(np.uint8)


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary dilation with a (2r+1)^2 square (pure numpy, separable; no wrap-around)."""
    out = mask.copy()
    for d in range(1, r + 1):  # rows
        out[d:] |= mask[:-d]
        out[:-d] |= mask[d:]
    tmp = out.copy()
    for d in range(1, r + 1):  # columns
        out[:, d:] |= tmp[:, :-d]
        out[:, :-d] |= tmp[:, d:]
    return out


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return ~_dilate(~mask, r)


def _disc(radius: float) -> tuple[np.ndarray, int]:
    """bool mask of a disc of ``radius`` centred in a square of side ``2 * ceil(radius) + 1``; returns (mask, half)."""
    h = int(math.ceil(radius))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return (xx * xx + yy * yy) <= radius * radius, h


def _line_pixels(p: Sequence[float], q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Integer pixels (xs, ys) of a 1 px line from continuous point ``p`` to ``q`` (dense sampling, deduplicated)."""
    n = max(2, int(math.ceil(2 * max(abs(q[0] - p[0]), abs(q[1] - p[1])))) + 1)
    t = np.linspace(0.0, 1.0, n)
    xs = np.floor(p[0] + (q[0] - p[0]) * t).astype(np.int64)
    ys = np.floor(p[1] + (q[1] - p[1]) * t).astype(np.int64)
    keep = np.ones(n, dtype=bool)
    keep[1:] = (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])
    return xs[keep], ys[keep]


def _draw_line(img: np.ndarray, p, q, color, halo=None) -> None:
    H, W = img.shape[:2]
    xs, ys = _line_pixels(p, q)
    if halo is not None:
        m = np.zeros((H, W), dtype=bool)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        m[ys[ok], xs[ok]] = True
        img[_dilate(m, 1) & ~m] = halo
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    img[ys[ok], xs[ok]] = color


def _outer_contour(mask: np.ndarray) -> np.ndarray:
    """Pixels just outside ``mask`` (4-neighbourhood dilation minus the mask)."""
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out & ~mask


def silhouette(mask: np.ndarray, fragments: bool = False) -> np.ndarray:
    """1 px outline just outside the visible region ``mask`` bool[H,W] (from the ID buffer).

    Sparse splats leave gaps, so the mask is morphologically closed (2, 3, 4, 6 or 8 px: the smallest that makes it
    coherent, i.e. at most 6 connected parts or one part with >= 90% of the area, and smooth, i.e. an outline no
    longer than twice the bounding-box perimeter) and its holes are filled; only the outer silhouette is returned.
    A region that stays fragmented gets no outline (empty mask), never a speckle of contours, unless ``fragments``:
    then each fragment of the 8 px closing is outlined (the given object's outline must never vanish while it is
    visible).
    """
    from scipy.ndimage import binary_fill_holes, label

    out = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return out
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    sub = mask[y0:y1, x0:x1]
    bbox_perimeter = 2 * ((ys.max() - ys.min() + 1) + (xs.max() - xs.min() + 1))
    for r in (2, 3, 4, 6, 8):
        closed = binary_fill_holes(_erode(_dilate(sub, r), r) | sub)
        lab, n = label(closed)
        sizes = np.bincount(lab.ravel())[1:]
        if n > 6 and sizes.max() < 0.9 * sizes.sum():
            continue
        contour = _outer_contour(closed)
        if contour.sum() <= 2 * bbox_perimeter:
            out[y0:y1, x0:x1] = contour
            return out
    if fragments:  # closed: the 8 px closing of the last pass; every fragment gets its own outline
        out[y0:y1, x0:x1] = _outer_contour(closed)
    return out


def _member_lookup(n_points: int, ids: np.ndarray) -> np.ndarray:
    lut = np.zeros(n_points + 1, dtype=bool)  # last slot: the -1 (no hit) pixels
    ids = ids[ids < n_points]
    lut[ids] = True
    return lut


def _visible_mask(ids_img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """bool[H,W]: pixels whose ID is a member (``lut`` from :func:`_member_lookup`; ``-1`` maps to the last slot)."""
    return lut[ids_img]


# --------------------------------------------------------------------------------------------- cutaway


def _scene_box(state: Any, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not keep.any():
        return None
    pts = np.asarray(state.xyz, dtype=np.float64)[keep]
    return pts.min(axis=0), pts.max(axis=0)


#: Room-side labels are given for a horizontal direction component of at least this (cos 67.5 deg), so a diagonal
#: wall reads e.g. ``"-x+y"``.
_SIDE_COMPONENT = 0.38


@dataclass(frozen=True)
class CutawayResult:
    """Outcome of :func:`compute_cutaway`.

    - ``hide`` bool[N], ``handles`` and ``note``: exactly :func:`cutaway_mask`'s triple (``note`` is the detailed
      record text with plane names and point counts, for ``CutawaySpec.note`` / ``hidden_note``).
    - ``sides``: room sides of the hidden walls, relative to the centre of the drawn points' box, as world-axis
      labels (``"-y"``, ``"+x"``, ``"-x+y"`` for a diagonal wall), sorted and unique. Every hidden wall separates
      the camera from that centre, so these are the camera-side walls.
    - ``ceiling``: a ceiling (plane or z band) was hidden.
    - ``drawn``: some point was drawable at all.
    """

    hide: np.ndarray
    handles: list[Handle]
    note: str
    sides: tuple[str, ...] = ()
    ceiling: bool = False
    drawn: bool = True

    @property
    def plain(self) -> str:
        """Short plain-language note for the agent's observation (:func:`plain_cutaway_note`)."""
        return plain_cutaway_note(self.sides, self.ceiling, self.drawn)


def side_label(direction: Sequence[float]) -> str:
    """World-axis label of a horizontal ``direction`` (x, y[, z]; need not be unit): ``"+x"``, ``"-y"``, or both
    components (x first) when each is at least :data:`_SIDE_COMPONENT` of the unit horizontal direction."""
    v = np.asarray(direction, dtype=np.float64)[:2]
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-9:
        return "?"
    v = v / nrm
    out = "".join(f"{'+' if c > 0 else '-'}{a}" for a, c in zip("xy", v) if abs(c) >= _SIDE_COMPONENT)
    return out or ("+x" if v[0] > 0 else "-x")


def _and_join(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def plain_cutaway_note(sides: Sequence[str], ceiling: bool, drawn: bool = True) -> str:
    """One or two short sentences telling the agent which walls the cutaway hid, in words (world-axis room sides,
    camera side), that what is mounted on them is hidden too, and how to see a hidden wall. Deterministic."""
    if not drawn:
        return "Cutaway: nothing drawn in this view."
    sides = list(sides)
    if not sides and not ceiling:
        return "Cutaway: nothing hidden in this view."
    what = []
    if sides:
        what.append(f"the wall on the {sides[0]} side" if len(sides) == 1
                    else f"the walls on the {_and_join(sides)} sides")
        what[-1] += " (camera side)"
    if ceiling:
        what.append("the ceiling")
    text = f"Hidden to see inside: {_and_join(what)}."
    if sides:
        text += (" Anything mounted on a hidden wall is hidden with it; to see that wall, view it from the other "
                 "side (e.g. view.orbit d_yaw_deg 180).")
    return text


def cutaway_mask(state: Any, camera: Any, drawable: np.ndarray, planes: Any = None,
                 planes_handle: Handle | None = None) -> tuple[np.ndarray, list[Handle], str]:
    """Points to hide for ``cutaway="auto"``: ``(hide bool[N], hidden_handles, note)`` (see :func:`compute_cutaway`,
    which also describes the hidden walls in words)."""
    r = compute_cutaway(state, camera, drawable, planes, planes_handle)
    return r.hide, r.handles, r.note


def compute_cutaway(state: Any, camera: Any, drawable: np.ndarray, planes: Any = None,
                    planes_handle: Handle | None = None) -> CutawayResult:
    """Points to hide for ``cutaway="auto"`` (``CutawayResult``; ``hide``, ``handles`` and ``note`` as below).

    A plane is hidden when it is wall-like (vertical, z extent >= max(1.2 m, half the scene height), area >= 1 m^2)
    or ceiling-like (horizontal, within the top 20% of the scene height, area >= 1 m^2) **and** separates the camera
    eye from the centre of the drawable points' box (so it faces the camera and would block the view). A hidden
    ceiling also hides every point at or above its lower z bound minus 5 cm (recessed lights, fixtures). With
    ``planes`` (a ``"planes"`` proposal set) whole plane candidates are hidden and named in ``hidden_handles``
    (when ``planes_handle`` is given). Without planes, a z-band / side-band heuristic hides a ceiling layer (top
    0.15 m when it covers >= 50% of the plan area and the eye is above it) and wall bands (0.15 m inside each box
    side the eye is outside of, when the band is densely occupied). ``note`` always says what was hidden.
    World frame, metres. ``drawable``: bool[N] of points the render draws.
    """
    n = len(drawable)
    hide = np.zeros(n, dtype=bool)
    box = _scene_box(state, drawable)
    if box is None:
        return CutawayResult(hide, [], "cutaway auto: nothing hidden (no points drawn)", drawn=False)
    lo, hi = box
    centre = (lo + hi) / 2.0
    height = float(hi[2] - lo[2])
    eye = np.asarray(camera.eye, dtype=np.float64)
    xyz = np.asarray(state.xyz, dtype=np.float64)
    if planes is not None:
        hidden: list[tuple[int, int]] = []
        sides: set[str] = set()
        ceil_z = math.inf
        for cand in planes.candidates:
            st = cand.stats
            if st.plane is None:
                continue
            nx, ny, nz, d = (float(v) for v in st.plane)
            nrm = np.array([nx, ny, nz])
            area = float(st.area_m2) if st.area_m2 is not None else 0.0
            z0, z1 = (float(v) for v in st.z_range)
            if area < 1.0:
                continue
            if st.orientation == "vertical":
                if z1 - z0 < max(1.2, 0.5 * height):
                    continue
            elif st.orientation == "horizontal":
                if (z0 + z1) / 2.0 < hi[2] - 0.2 * height or eye[2] <= z1:
                    continue
            else:
                continue
            s_eye, s_c = float(nrm @ eye + d), float(nrm @ centre + d)
            if s_eye * s_c >= 0 or abs(s_eye) < 0.05:
                continue
            ids = np.asarray(cand.ids, dtype=np.int64)
            ids = ids[drawable[ids]]
            if ids.size == 0:
                continue
            hide[ids] = True
            hidden.append((int(cand.index), int(ids.size)))
            if st.orientation == "horizontal":  # fixtures recessed above / mounted on the ceiling go with it
                ceil_z = min(ceil_z, z0 - 0.05)
            else:  # the wall lies from the centre towards -sign(s_c) * n
                sides.add(side_label(-math.copysign(1.0, s_c) * nrm))
        extra = ""
        if math.isfinite(ceil_z):
            above = drawable & ~hide & (xyz[:, 2] >= ceil_z)
            if above.any():
                hide |= above
                extra = f", plus {int(above.sum())} points at z >= {ceil_z:.2f} m (at or above the ceiling)"
        if not hidden:
            return CutawayResult(hide, [], "cutaway auto: nothing hidden (no wall or ceiling plane faces the camera)")
        handles = [Handle("ps", planes_handle.n, "c", k) for k, _ in hidden] if planes_handle is not None else []
        names = ", ".join(str(h) for h in handles) if handles else ", ".join(f"c:{k}" for k, _ in hidden)
        return CutawayResult(hide, handles,
                             f"cutaway auto: hid {len(hidden)} camera-facing wall/ceiling plane(s) {names}{extra} "
                             f"({int(hide.sum())} points in all); hidden points still exist",
                             tuple(sorted(sides)), math.isfinite(ceil_z))
    # ------------------------------------------------------------ z-band heuristic (no plane proposals)
    parts: list[str] = []
    band_sides: list[str] = []
    ceiling = False
    band = 0.15
    pts_idx = np.flatnonzero(drawable)
    p = xyz[pts_idx]
    if eye[2] > hi[2] and height > 0.5:
        top = p[:, 2] >= hi[2] - band
        if _occupancy(p[top][:, :2], lo[:2], hi[:2]) >= 0.5:
            hide[pts_idx[top]] = True
            parts.append(f"ceiling band z >= {hi[2] - band:.2f} m")
            ceiling = True
    for axis, name in ((0, "x"), (1, "y")):
        other = 1 - axis
        for side, sgn in ((lo[axis], -1.0), (hi[axis], 1.0)):
            if (eye[axis] - side) * sgn <= 0:  # eye not outside this side
                continue
            sel = np.abs(p[:, axis] - side) <= band
            if not sel.any():
                continue
            occ = _occupancy(p[sel][:, [other, 2]], np.array([lo[other], lo[2]]), np.array([hi[other], hi[2]]))
            if occ >= 0.3 and height > 1.2:
                hide[pts_idx[sel]] = True
                parts.append(f"wall band {name} {'<=' if sgn < 0 else '>='} {side - sgn * band:.2f} m")
                band_sides.append(f"{'-' if sgn < 0 else '+'}{name}")
    if not parts:
        return CutawayResult(hide, [], "cutaway auto (z-band heuristic): nothing hidden")
    return CutawayResult(hide, [], f"cutaway auto (z-band heuristic, no plane proposals): hid {', '.join(parts)} "
                                   f"({int(hide.sum())} points); hidden points still exist",
                         tuple(sorted(set(band_sides))), ceiling)


def _occupancy(p2: np.ndarray, lo: np.ndarray, hi: np.ndarray, cell: float = 0.25) -> float:
    """Fraction of ``cell``-sized grid cells over the 2D box [lo, hi] containing at least one point of ``p2``."""
    ext = np.maximum(hi - lo, 1e-6)
    nx, ny = (int(max(1, math.ceil(e / cell))) for e in ext)
    if len(p2) == 0:
        return 0.0
    ix = np.clip(((p2[:, 0] - lo[0]) / cell).astype(np.int64), 0, nx - 1)
    iy = np.clip(((p2[:, 1] - lo[1]) / cell).astype(np.int64), 0, ny - 1)
    return float(np.unique(ix * ny + iy).size) / float(nx * ny)


def _rerender(state: Any, rec: RenderRecord, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU z-buffer re-render of ``rec``'s camera drawing only drawable points with ``keep``; returns rgb, ids, depth
    (same semantics as :meth:`Renderer.render` with the CPU backend)."""
    cam = rec.camera
    mask = drawable_mask(state, rec.crop) & keep
    pid = np.flatnonzero(mask).astype(np.int64)
    ids, depth = zbuffer(cam, np.asarray(state.xyz, dtype=np.float64)[pid], pid, rec.point_size_px)
    hit = ids >= 0
    colours, _ = point_colors(state, ids[hit], rec.color_mode)
    rgb = np.empty((cam.height, cam.width, 3), dtype=np.uint8)
    rgb[:] = background_u8(rec.background)
    rgb[hit] = colours
    return rgb, ids, depth


# --------------------------------------------------------------------------------------------- tint / dim


def _tint(img: np.ndarray, ids_img: np.ndarray, n_points: int, spec: OverlaySpec) -> None:
    if not spec.highlights:
        return
    colors = list(spec.highlight_colors) if spec.highlight_colors is not None else list(HIGHLIGHT_PALETTE)
    hit = ids_img >= 0
    taken = np.zeros(ids_img.shape, dtype=bool)
    masks = []
    for i, ids in enumerate(spec.highlights):
        m = _visible_mask(ids_img, _member_lookup(n_points, ids)) & ~taken
        taken |= m
        masks.append((m, colors[i % len(colors)]))
    if spec.dim_others:
        other = hit & ~taken
        px = img[other].astype(np.float64)
        lum = px @ np.array([0.299, 0.587, 0.114])
        img[other] = np.round(0.55 * (0.5 * px + 0.5 * lum[:, None]) + 0.45 * 70.0).astype(np.uint8)
    for m, col in masks:
        img[m] = np.round(img[m] * (1.0 - TINT_ALPHA) + np.asarray(col, float) * TINT_ALPHA).astype(np.uint8)
    if spec.silhouette:
        for m, col in masks:
            img[silhouette(m) & ~taken] = col


# --------------------------------------------------------------------------------------------- given outline
#: Width in pixels of the given object's outline.
GIVEN_OUTLINE_PX = 2


def given_outline_mask(ids_img: np.ndarray, n_points: int, ids: np.ndarray, width: int = GIVEN_OUTLINE_PX
                       ) -> tuple[np.ndarray, int]:
    """``(outline pixels, visible pixels)`` of point set ``ids`` in an ID buffer: a ``width``-pixel band just outside
    the visible pixels' silhouette (the object itself keeps its true colours). The band is drawn whenever the object
    is visible: a silhouette with more than 6 fragments outlines each fragment."""
    m = _visible_mask(ids_img, _member_lookup(n_points, ids))
    n = int(np.count_nonzero(m))
    if n == 0:
        return np.zeros(ids_img.shape, dtype=bool), 0
    band = silhouette(m, fragments=True)
    for _ in range(max(0, width - 1)):
        grown = band.copy()
        grown[1:, :] |= band[:-1, :]
        grown[:-1, :] |= band[1:, :]
        grown[:, 1:] |= band[:, :-1]
        grown[:, :-1] |= band[:, 1:]
        band = grown
    return band & ~m, n


# --------------------------------------------------------------------------------------------- corner annotations

_MANTISSA_TIER = {1.0: 0, 2.0: 0, 5.0: 0, 2.5: 1, 1.5: 2, 3.0: 2, 4.0: 2, 6.0: 3, 8.0: 3}
#: Candidate scale-bar lengths in metres (1 cm .. 800 m); consecutive steps differ by at most 1.5x, so one always
#: falls in the 15-25% band.
_SCALE_STEPS_M = tuple(sorted(round(m * 10.0 ** e, 6) for e in range(-2, 3) for m in _MANTISSA_TIER))


def _tier(metres: float) -> int:
    mant = metres / 10.0 ** math.floor(math.log10(metres) + 1e-9)
    return _MANTISSA_TIER.get(round(mant, 6), 4)


def scale_bar_length(camera: Any) -> tuple[float, int] | None:
    """Round metric length (metres) and its pixel length for an ortho camera, or None for perspective cameras.

    Among lengths whose bar is 15-25% of the image width it prefers the roundest mantissa (1/2/5, then 2.5, then
    1.5/3/4, then 6/8), then the one closest to 20%. Outside the 1 cm .. 800 m range it falls back to the closest.
    """
    if camera.projection != "ortho":
        return None
    ppm = cameras.focal_px(camera)
    W = camera.width
    target = 0.2 * W
    ok = [m for m in _SCALE_STEPS_M if 0.15 * W <= m * ppm <= 0.25 * W]
    if ok:
        best = min(ok, key=lambda m: (_tier(m), abs(m * ppm - target), m))
    else:
        best = min(_SCALE_STEPS_M, key=lambda m: (abs(m * ppm - target), m))
    return best, int(round(best * ppm))


def _length_text(m: float) -> str:
    if m >= 1000:
        return f"{m / 1000:g} km"
    if m >= 1.0:
        return f"{m:g} m"
    return f"{m * 100:g} cm"


def _plate(img: np.ndarray, x0: int, y0: int, w: int, h: int, alpha: float = 0.72) -> None:
    _paint(img, np.ones((h, w), dtype=bool), y0, x0, (255, 255, 255), alpha)


def _draw_scale_bar(img: np.ndarray, camera: Any) -> tuple[int, int, int, int] | None:
    sb = scale_bar_length(camera)
    if sb is None:
        return None
    metres, L = sb
    H, W = img.shape[:2]
    txt = text_mask(_length_text(metres), scale=2)
    pw = max(L, txt.shape[1]) + 12
    ph = txt.shape[0] + 16
    x0, y0 = W - _MARGIN - pw, H - _MARGIN - ph
    _plate(img, x0, y0, pw, ph)
    bx = x0 + (pw - L) // 2
    by = y0 + ph - 7
    img[by:by + 3, bx:bx + L] = LABEL_INK
    img[by - 4:by + 3, bx:bx + 2] = LABEL_INK
    img[by - 4:by + 3, bx + L - 2:bx + L] = LABEL_INK
    _paint(img, txt, y0 + 3, x0 + (pw - txt.shape[1]) // 2, LABEL_INK)
    return x0, y0, pw, ph


_AXIS_COLORS = {"X": (215, 30, 30), "Y": (20, 150, 40), "Z": (30, 70, 225)}


def _draw_axis_glyph(img: np.ndarray, camera: Any) -> tuple[int, int, int, int]:
    H, W = img.shape[:2]
    x0, y0 = _MARGIN, H - _MARGIN - GLYPH_PX
    _plate(img, x0, y0, GLYPH_PX, GLYPH_PX)
    right, up, _ = cameras.view_basis(camera)
    cx, cy = x0 + GLYPH_PX / 2.0, y0 + GLYPH_PX / 2.0 + 1
    arm = 13.0
    axes = []
    for name, v in (("X", (1.0, 0.0, 0.0)), ("Y", (0.0, 1.0, 0.0)), ("Z", (0.0, 0.0, 1.0))):
        v = np.asarray(v)
        dx, dy = float(v @ right), -float(v @ up)  # image direction of the world axis (orthographic at the target)
        axes.append((math.hypot(dx, dy), name, dx, dy))
    # draw the most foreshortened axis first so the in-plane axes stay on top
    for length, name, dx, dy in sorted(axes):
        col = _AXIS_COLORS[name]
        if length < 0.25:  # axis points (almost) along the view direction: a ring marks it
            ring = _disc(3.5)[0] & ~np.pad(_disc(2.0)[0], 2)
            _paint(img, ring, int(cy) - 4, int(cx) - 4, col)
            tx, ty = cx + 5, cy - 12
        else:
            ex, ey = cx + arm * dx, cy + arm * dy
            _draw_line(img, (cx, cy), (ex, ey), col)
            _draw_line(img, (cx + 0.5, cy), (ex + 0.5, ey), col)
            ux, uy = dx / length, dy / length
            tx, ty = cx + (arm + 6) * ux - 2.5, cy + (arm + 6) * uy - 3.5
        _paint(img, text_mask(name, scale=1), int(round(ty)), int(round(tx)), col)
    return x0, y0, GLYPH_PX, GLYPH_PX


# --------------------------------------------------------------------------------------------- coordinate markers
#: Colour of the coordinate markers: magenta, unlike the given outline (cyan), the mark
#: labels (white discs) and the ``select.show`` palette's softer magenta.
MARKER_COLOR: tuple[int, int, int] = (255, 0, 255)
#: Dark halo around markers and the observer arrow, so they read on any background.
OVERLAY_HALO: tuple[int, int, int] = (20, 20, 20)
#: Crosshair arm length (px from the centre) and the empty gap around the centre (the marked point stays visible).
MARKER_ARM_PX = 11
MARKER_GAP_PX = 3
#: A marker counts as occluded when the rendered depth at its pixel is closer than the point by more than this (m).
MARKER_OCCLUSION_M = 0.05


def _round3(x: float) -> float:
    return round(float(x), 3) + 0.0


def project_markers(camera: Any, depth: np.ndarray, xyz: Sequence[Sequence[float]],
                    occlusion_m: float = MARKER_OCCLUSION_M) -> list[dict[str, Any]]:
    """Where world points land in a render: ``[{"id": "m1", "xyz": [..], "pixel": [u, v] | None, "occluded": bool}]``
    in input order. ``pixel`` is ``floor(uv)`` (None when the point is outside the image or the depth range);
    ``occluded`` is True when ``depth`` (the render's depth buffer, metres along the view axis, +inf for background)
    at that pixel is closer than the point by more than ``occlusion_m`` (False when off-screen)."""
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    out: list[dict[str, Any]] = []
    if not len(pts):
        return out
    uv, d, inv = cameras.project(camera, pts)
    H, W = depth.shape[:2]
    for i, p in enumerate(pts):
        pixel, occ = None, False
        if inv[i]:
            u, v = min(int(math.floor(uv[i, 0])), W - 1), min(int(math.floor(uv[i, 1])), H - 1)
            pixel = [u, v]
            shown = float(depth[v, u])
            occ = bool(np.isfinite(shown) and shown < float(d[i]) - occlusion_m)
        out.append({"id": f"m{i + 1}", "xyz": [_round3(c) for c in p], "pixel": pixel, "occluded": occ})
    return out


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def draw_markers(img: np.ndarray, markers: Sequence[Mapping[str, Any]]) -> None:
    """Draw each on-screen marker of :func:`project_markers` in place: a :data:`MARKER_COLOR` crosshair (3 px arms,
    hollow with a white core when occluded) with a dark halo and an empty centre at its pixel, and its id (``m1``..)
    on a small white plate beside it (the first corner that stays inside the image and clear of the other
    markers)."""
    H, W = img.shape[:2]
    shown = [m for m in markers if m.get("pixel") is not None]
    a, g = MARKER_ARM_PX, MARKER_GAP_PX
    side = 2 * a + 1
    taken: list[tuple[int, int, int, int]] = [(m["pixel"][0] - a, m["pixel"][1] - a, side, side) for m in shown]
    for m in shown:
        cx, cy = int(m["pixel"][0]), int(m["pixel"][1])
        cross = np.zeros((side, side), dtype=bool)
        core = np.zeros((side, side), dtype=bool)
        arms = np.ones(side, dtype=bool)
        arms[a - g:a + g + 1] = False
        cross[a - 1:a + 2, :] |= arms[None, :]
        cross[:, a - 1:a + 2] |= arms[:, None]
        core[a, :] |= arms
        core[:, a] |= arms
        _paint(img, _dilate(cross, 1) & ~cross, cy - a, cx - a, OVERLAY_HALO)
        _paint(img, cross, cy - a, cx - a, MARKER_COLOR)
        if m.get("occluded"):  # hollow arms: the point is behind the surface drawn there
            _paint(img, core, cy - a, cx - a, (255, 255, 255))
        txt = text_mask(str(m["id"]), scale=2)
        pw, ph = txt.shape[1] + 6, txt.shape[0] + 6
        best = None
        for dx, dy in ((a - 2, -a + 2 - ph), (-a + 2 - pw, -a + 2 - ph), (a - 2, a - 2), (-a + 2 - pw, a - 2)):
            r = (cx + dx, cy + dy, pw, ph)
            inside = r[0] >= 0 and r[1] >= 0 and r[0] + pw <= W and r[1] + ph <= H
            if not inside:
                continue
            if best is None:
                best = r
            if not any(_rects_overlap(r, t) for t in taken if t != (cx - a, cy - a, side, side)):
                best = r
                break
        if best is None:
            best = (min(max(cx + a - 2, 0), max(W - pw, 0)), min(max(cy - a + 2 - ph, 0), max(H - ph, 0)), pw, ph)
        x0, y0 = best[0], best[1]
        _paint(img, np.ones((ph, pw), dtype=bool), y0, x0, MARKER_COLOR)
        _paint(img, np.ones((ph - 2, pw - 2), dtype=bool), y0 + 1, x0 + 1, (255, 255, 255))
        _paint(img, txt, y0 + 3, x0 + 3, LABEL_INK)
        taken.append(best)


# --------------------------------------------------------------------------------------------- observer arrow
#: Colour of the observer arrow in the first view.
OBSERVER_COLOR: tuple[int, int, int] = (0, 230, 255)


def _segment_mask(shape: tuple[int, int], p: Sequence[float], q: Sequence[float], r: float) -> np.ndarray:
    """bool[H, W]: pixels whose centre is within ``r`` px of the segment ``p``-``q`` (continuous coordinates)."""
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    x0, x1 = int(max(0, math.floor(min(p[0], q[0]) - r - 1))), int(min(W, math.ceil(max(p[0], q[0]) + r + 1)))
    y0, y1 = int(max(0, math.floor(min(p[1], q[1]) - r - 1))), int(min(H, math.ceil(max(p[1], q[1]) + r + 1)))
    if x0 >= x1 or y0 >= y1:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    px, py = xx + 0.5, yy + 0.5
    dx, dy = q[0] - p[0], q[1] - p[1]
    L2 = dx * dx + dy * dy
    t = np.zeros_like(px) if L2 < 1e-12 else np.clip(((px - p[0]) * dx + (py - p[1]) * dy) / L2, 0.0, 1.0)
    m[y0:y1, x0:x1] = (px - (p[0] + t * dx)) ** 2 + (py - (p[1] + t * dy)) ** 2 <= r * r
    return m


def _triangle_mask(shape: tuple[int, int], a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> np.ndarray:
    """bool[H, W]: pixel centres inside the triangle ``a b c`` (either winding)."""
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    xs, ys = (a[0], b[0], c[0]), (a[1], b[1], c[1])
    x0, x1 = int(max(0, math.floor(min(xs)))), int(min(W, math.ceil(max(xs)) + 1))
    y0, y1 = int(max(0, math.floor(min(ys)))), int(min(H, math.ceil(max(ys)) + 1))
    if x0 >= x1 or y0 >= y1:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    px, py = xx + 0.5, yy + 0.5

    def side(p, q):
        return (q[0] - p[0]) * (py - p[1]) - (q[1] - p[1]) * (px - p[0])

    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    m[y0:y1, x0:x1] = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return m


def draw_observer(img: np.ndarray, camera: Any, position: Sequence[float], yaw_deg: float, z: float,
                  length_m: float, scale: float = 1.0) -> bool:
    """Draw an observer pose in place as an :data:`OBSERVER_COLOR` arrow with a dark halo: a disc at
    ``(position x, y, z)`` (world metres) and a shaft of ``length_m`` along the heading ``yaw_deg`` (degrees from +X
    toward +Y) ending in an arrowhead; ``scale`` multiplies the pixel widths (an image shown downscaled). Drawn on
    top of the scene (no occlusion test). Returns False (nothing drawn) when the position is behind the camera or
    the arrow lies outside the image."""
    H, W = img.shape[:2]
    th = math.radians(float(yaw_deg))
    tail = np.array([float(position[0]), float(position[1]), float(z)])
    head = tail + float(length_m) * np.array([math.cos(th), math.sin(th), 0.0])
    uv, d, _ = cameras.project(camera, np.stack([tail, head]))
    if not (np.all(np.isfinite(uv)) and np.all(d > camera.near)):
        return False
    (tx, ty), (hx, hy) = uv
    if max(tx, hx) < 0 or min(tx, hx) >= W or max(ty, hy) < 0 or min(ty, hy) >= H:
        return False
    s = max(1.0, float(scale))
    vx, vy = hx - tx, hy - ty
    L = math.hypot(vx, vy)
    shape = (H, W)
    disc = _segment_mask(shape, (tx, ty), (tx, ty), 6.0 * s)
    body = disc.copy()
    if L > 1.0:
        ux, uy = vx / L, vy / L
        hl = min(14.0 * s, 0.6 * L + 6.0 * s)
        base = (hx - ux * hl, hy - uy * hl)
        body |= _segment_mask(shape, (tx, ty), base, 2.0 * s)
        hw = 8.0 * s
        body |= _triangle_mask(shape, (hx, hy), (base[0] - uy * hw, base[1] + ux * hw),
                               (base[0] + uy * hw, base[1] - ux * hw))
    halo = _dilate(body, max(1, int(round(1.5 * s)))) & ~body
    img[halo] = OVERLAY_HALO
    img[body] = OBSERVER_COLOR
    img[_segment_mask(shape, (tx, ty), (tx, ty), 2.0 * s)] = OVERLAY_HALO   # dark centre: the exact position
    return True


# --------------------------------------------------------------------------------------------- marks


@dataclass(eq=False)
class _Mark:
    alias: int
    visible_px: int
    anchor: tuple[int, int]
    mask: np.ndarray
    center: tuple[float, float] | None = None
    radius: float = 0.0
    label: np.ndarray | None = None


def label_radius(alias: int) -> float:
    """Radius (px) of the label disc of ``alias`` (one digit: 11, two digits: 14.5): the 10 x 14 px digits stay
    inside the dark ring."""
    return 11.0 if alias < 10 else 14.5


def _anchor(state: Any, members: np.ndarray, vis: np.ndarray, drawn: np.ndarray, camera: Any) -> tuple[int, int]:
    """The visible member pixel nearest the projected centroid of the drawn members (interior pixels preferred)."""
    ys, xs = np.nonzero(vis)
    inner = _erode(vis, 1)
    if inner.any():
        ys, xs = np.nonzero(inner)
    mem = members[(members < len(drawn))]
    mem = mem[drawn[mem]]
    c_uv = None
    if mem.size:
        uv, d, _ = cameras.project(camera, np.asarray(state.xyz, dtype=np.float64)[mem].mean(axis=0)[None])
        if np.isfinite(uv).all() and d[0] > 0:
            c_uv = uv[0]
    if c_uv is None:
        c_uv = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
    d2 = (xs + 0.5 - c_uv[0]) ** 2 + (ys + 0.5 - c_uv[1]) ** 2
    i = int(np.lexsort((xs, ys, d2))[0])  # nearest; ties: smaller y, then smaller x
    return int(xs[i]), int(ys[i])


def _seg_point_dist(p: np.ndarray, q: np.ndarray, c: np.ndarray) -> float:
    pq = q - p
    L2 = float(pq @ pq)
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((c - p) @ pq) / L2))
    return float(np.linalg.norm(p + t * pq - c))


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _segment_hits_rects(p: np.ndarray, q: np.ndarray, rects: list[tuple[int, int, int, int]]) -> bool:
    """Whether the segment p-q passes through any (x, y, w, h) rectangle (sampled every 0.5 px)."""
    n = max(2, int(2 * np.abs(q - p).max()) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = p + (q - p) * t
    for rx, ry, rw, rh in rects:
        if np.any((pts[:, 0] >= rx - 1) & (pts[:, 0] <= rx + rw + 1) & (pts[:, 1] >= ry - 1)
                  & (pts[:, 1] <= ry + rh + 1)):
            return True
    return False


def _box_sum(sat: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    """Sum over [x0, x1) x [y0, y1) from a summed-area table with a zero first row/column."""
    return float(sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0])


def _sat(mask: np.ndarray) -> np.ndarray:
    s = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(mask, axis=0, dtype=np.float64), axis=1)
    return s


_EXTRAS = (5, 10, 16, 24, 34, 46, 60, 80, 105, 135, 170, 220, 280)
_ANGLES = tuple(math.radians(a) for a in (-45, -135, 45, 135, -90, 0, 180, 90, -22.5, -67.5, -112.5, -157.5,
                                           22.5, 67.5, 112.5, 157.5))


def _place_labels(marks: list[_Mark], fg: np.ndarray, marked_px: np.ndarray,
                  reserved: list[tuple[int, int, int, int]], shape: tuple[int, int]) -> list[_Mark]:
    """Greedy collision-free label placement in alias order. Returns marks that could not be placed.

    Hard constraints: the disc lies inside the image and outside reserved rectangles; it does not overlap any
    placed label (2 px gap); it covers no anchor (own or other, 3 px gap); its leader does not pass through a placed
    label or a reserved rectangle, and no placed leader passes through it. Cost: leader length + penalties for
    covering marked-candidate pixels, other foreground, and crossing placed leaders.
    """
    H, W = shape
    sat_fg, sat_mk = _sat(fg), _sat(marked_px)
    anchors = np.array([[m.anchor[0] + 0.5, m.anchor[1] + 0.5] for m in marks], dtype=np.float64)
    placed: list[_Mark] = []
    failed: list[_Mark] = []
    for mi, m in enumerate(marks):
        R = m.radius
        a = anchors[mi]
        best: tuple[float, float, float] | None = None
        for ei, extra in enumerate(_EXTRAS):
            dist = R + extra
            for ang in _ANGLES:
                cx, cy = a[0] + dist * math.cos(ang), a[1] + dist * math.sin(ang)
                cx, cy = math.floor(cx) + 0.5, math.floor(cy) + 0.5
                c = np.array([cx, cy])
                if cx - R < 1 or cy - R < 1 or cx + R > W - 1 or cy + R > H - 1:
                    continue
                if any(cx + R > rx - 2 and cx - R < rx + rw + 2 and cy + R > ry - 2 and cy - R < ry + rh + 2
                       for rx, ry, rw, rh in reserved):
                    continue
                if np.any(np.hypot(anchors[:, 0] - cx, anchors[:, 1] - cy) < R + 4):
                    continue
                if any(math.hypot(o.center[0] - cx, o.center[1] - cy) < R + o.radius + 2 for o in placed):
                    continue
                if any(_seg_point_dist(c, a, np.array(o.center)) < o.radius + 1.5 for o in placed):
                    continue
                if any(_seg_point_dist(np.array(o.center), anchors[marks.index(o)], c) < R + 1.5 for o in placed):
                    continue
                if reserved and _segment_hits_rects(c, a, reserved):
                    continue
                x0, y0, x1, y1 = int(cx - R), int(cy - R), int(cx + R) + 1, int(cy + R) + 1
                area = float((x1 - x0) * (y1 - y0))
                cover_mk = _box_sum(sat_mk, x0, y0, x1, y1) / area
                cover_fg = _box_sum(sat_fg, x0, y0, x1, y1) / area
                crossings = sum(_segments_cross(c, a, np.array(o.center), anchors[marks.index(o)]) for o in placed)
                cost = dist + 60.0 * cover_mk + 25.0 * cover_fg + 50.0 * crossings
                if best is None or cost < best[0]:
                    best = (cost, cx, cy)
            if best is not None and ei + 1 < len(_EXTRAS) and best[0] <= R + _EXTRAS[ei + 1]:
                break  # every farther position costs at least its leader length
        if best is None:
            failed.append(m)
            continue
        m.center = (best[1], best[2])
        placed.append(m)
    return failed


def _draw_label(img: np.ndarray, m: _Mark) -> None:
    R = m.radius
    cx, cy = m.center
    disc, h = _disc(R)
    inner, hi_ = _disc(R - 1.6)
    ring = disc & ~np.pad(inner, h - hi_)
    top, left = int(math.floor(cy)) - h, int(math.floor(cx)) - h
    _paint(img, disc, top, left, LABEL_FILL)
    _paint(img, ring, top, left, LABEL_INK)
    txt = text_mask(str(m.alias), scale=2, gap=1)
    th, tw = txt.shape
    _paint(img, txt, int(math.floor(cy)) - th // 2, int(math.floor(cx)) - tw // 2, LABEL_INK)


def _draw_leader(img: np.ndarray, m: _Mark) -> None:
    ax, ay = m.anchor[0] + 0.5, m.anchor[1] + 0.5
    cx, cy = m.center
    d = math.hypot(ax - cx, ay - cy)
    ux, uy = (ax - cx) / d, (ay - cy) / d
    p = (cx + ux * (m.radius + 0.5), cy + uy * (m.radius + 0.5))
    q = (ax - ux * 2.5, ay - uy * 2.5)
    if math.hypot(q[0] - p[0], q[1] - p[1]) >= 1.0:
        _draw_line(img, p, q, LABEL_INK, halo=LABEL_FILL)


def _draw_anchor(img: np.ndarray, m: _Mark) -> None:
    """Small dot on the anchor pixel: dark disc of radius 2.5 px with a light 3 x 3 centre (the anchor itself)."""
    ax, ay = m.anchor
    dot, h = _disc(2.5)
    _paint(img, dot, ay - h, ax - h, LABEL_INK)
    centre, h = _disc(1.0)
    _paint(img, centre, ay - h, ax - h, LABEL_FILL)


# --------------------------------------------------------------------------------------------- compose


def rank_visible(ids: np.ndarray, memberships: Sequence[Any], n_points: int) -> list[tuple[int, int]]:
    """Visible pixel count of each membership in an ID buffer: ``[(index, visible_px)]`` sorted by visible pixels
    descending (ties: lower index), memberships with no visible pixel omitted. Helper for the tool layer to choose
    which candidates get mark numbers 1..k."""
    out = []
    for i, mem in enumerate(memberships):
        n = int(_visible_mask(ids, _member_lookup(n_points, _as_ids(mem))).sum())
        if n:
            out.append((i, n))
    return sorted(out, key=lambda t: (-t[1], t[0]))


def compose(rgb: np.ndarray, rec: RenderRecord, ids: np.ndarray, depth: np.ndarray, state: Any,
            spec: OverlaySpec | None = None) -> dict[str, Any]:
    """Compose the ``clean`` and ``marked`` variants of one render (see the module docstring for every key).

    Inputs: ``rgb`` uint8[H,W,3], ``ids`` int64[H,W], ``depth`` float32[H,W] and ``rec`` from
    :meth:`Renderer.render` for ``state`` (the same ``SceneState``); inputs are not modified. ``spec``: an
    :class:`OverlaySpec` (default: corner annotations only). Raises :class:`StaleRenderError` when ``rec.scene_rev``
    differs from ``state.rev``, ValueError on shape mismatch.

    Order: cutaway / isolated (re-render through the CPU z-buffer with the record's camera, point size, crop,
    colour mode and background) -> tint / dim / silhouettes -> corner annotations -> marks (``marked`` only).
    """
    spec = spec or OverlaySpec()
    err = stale_error(rec, state)
    if err is not None:
        raise StaleRenderError(err)
    cam = rec.camera
    H, W = cam.height, cam.width
    if rgb.shape != (H, W, 3) or ids.shape != (H, W) or depth.shape != (H, W):
        raise ValueError("rgb/ids/depth shapes do not match the record's camera")
    n_points = len(state.xyz)
    drawable = drawable_mask(state, rec.crop)
    notes: list[str] = []
    cutaway = None
    keep = np.ones(n_points, dtype=bool)
    if spec.cutaway == "auto":
        hide, handles, note = cutaway_mask(state, cam, drawable, spec.planes, spec.planes_handle)
        keep &= ~hide
        cutaway = CutawaySpec("auto", handles, note)
        notes.append(note)
    if spec.isolated:
        iso = np.zeros(n_points, dtype=bool)
        for h in spec.highlights:
            iso[h[h < n_points]] = True
        keep &= iso
        notes.append(f"isolated: only the {len(spec.highlights)} highlighted membership(s) are drawn "
                     f"({int((iso & drawable).sum())} points); all other points are hidden")
    backend = rec.backend
    if not keep.all():
        base, ids, depth = _rerender(state, rec, keep)
        backend = "cpu_zbuffer"
    else:
        base = np.array(rgb, dtype=np.uint8, copy=True)
    drawn = drawable & keep

    if spec.tint:
        _tint(base, ids, n_points, spec)
    reserved: list[tuple[int, int, int, int]] = []
    show_bar = spec.scale_bar if spec.scale_bar is not None else cam.projection == "ortho"
    if show_bar and cam.projection == "ortho":
        r = _draw_scale_bar(base, cam)
        if r is not None:
            reserved.append(r)
    if spec.axis_glyph:
        reserved.append(_draw_axis_glyph(base, cam))
    clean = base
    marked = base.copy()

    # ---------------------------------------------------------------- marks
    visible: list[_Mark] = []
    not_visible: list[int] = []
    for alias in sorted(spec.marks):
        vis = _visible_mask(ids, _member_lookup(n_points, spec.marks[alias]))
        n = int(vis.sum())
        if n == 0:
            not_visible.append(alias)
            continue
        visible.append(_Mark(alias, n, (0, 0), vis))
    ranked = sorted(visible, key=lambda m: (-m.visible_px, m.alias))
    chosen = sorted(ranked[:spec.max_marks], key=lambda m: m.alias)
    omitted = [m.alias for m in ranked[spec.max_marks:]]
    free = np.ones((H, W), dtype=bool)  # anchors avoid the corner annotations when the mark is visible elsewhere
    for rx, ry, rw, rh in reserved:
        free[max(0, ry - 2):ry + rh + 2, max(0, rx - 2):rx + rw + 2] = False
    for m in chosen:
        vis = m.mask & free
        m.anchor = _anchor(state, spec.marks[m.alias], vis if vis.any() else m.mask, drawn, cam)
        m.radius = label_radius(m.alias)
    marked_px = np.zeros((H, W), dtype=bool)
    for m in chosen:
        marked_px |= m.mask
    failed = _place_labels(chosen, ids >= 0, marked_px, reserved, (H, W)) if chosen else []
    omitted += [m.alias for m in failed]
    chosen = [m for m in chosen if m not in failed]
    if spec.mark_outline:
        for m in chosen:
            marked[silhouette(m.mask) & ~marked_px & free] = LABEL_INK
    for m in chosen:
        _draw_leader(marked, m)
    for m in chosen:
        _draw_anchor(marked, m)
    for m in chosen:
        _draw_label(marked, m)

    handles = {**{int(k): v for k, v in rec.marks.items()}, **spec.mark_handles}
    rec_marks = {m.alias: handles[m.alias] for m in chosen if m.alias in handles}
    hidden_note = "; ".join(notes) if notes else rec.hidden_note
    record = replace(rec, marks=rec_marks,
                     cutaway=cutaway if cutaway is not None else rec.cutaway, hidden_note=hidden_note,
                     backend=backend, isolated=bool(spec.isolated or rec.isolated))
    return {
        "clean": clean,
        "marked": marked,
        "ids": ids,
        "depth": depth,
        "record": record,
        "marks_drawn": {m.alias: {"anchor": [m.anchor[0], m.anchor[1]],
                                  "label_center": [int(math.floor(m.center[0])), int(math.floor(m.center[1]))],
                                  "label_radius": m.radius, "visible_px": m.visible_px,
                                  "handle": str(handles[m.alias]) if m.alias in handles else None}
                        for m in chosen},
        "marks_omitted": sorted(omitted),
        "not_visible": not_visible,
        "hidden_note": hidden_note if notes else None,
    }
