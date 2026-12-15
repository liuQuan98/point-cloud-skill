"""Drawing of the GIF frames: one dark :data:`W` x :data:`H` dashboard with four panels.

- **scene** (top left): the task, then the overview with the starting views, the agent's camera path, the current
  view's frustum, the observer arrow and, at the end, the answer card;
- **agent** (top right): the session clock, the image the agent saw, the agent log and the table of actions;
- **progress** (bottom left): one slot per ``pcs act`` call of the part, coloured by tool family;
- **tool call** (bottom right): the current action as ``tool(argument=value)`` with its result.

Nothing here reads a session: :mod:`point_cloud_skill.gif.make_gif` collects the :class:`Op` list and the images and
calls the ``draw_*`` functions. All text drawn is ASCII (the fallback font has few other glyphs). The layout follows
point-cloud-harness's ``scripts/make_gif.py``. The answer is drawn in neutral colours on purpose: green or red would
read as a verdict, and pcs does not know whether an answer is right. Red marks failed actions only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------------------------- theme
#: Design size of a frame (pixels); smaller widths scale the finished frames.
W, H = 1280, 800
M, G = 12, 10                         # outer margin, gap between panels
BOTTOM_H, RIGHT_W, PROG_W, RADIUS = 150, 440, 712, 10

RGB = tuple[int, int, int]
BG: RGB = (9, 10, 13)
PANEL: RGB = (23, 25, 31)
EDGE: RGB = (40, 44, 54)
ROW: RGB = (33, 37, 47)
WELL: RGB = (16, 17, 22)
TEXT: RGB = (228, 231, 238)
DIM: RGB = (128, 134, 149)
FAINT: RGB = (78, 83, 97)
GHOST: RGB = (44, 48, 58)
ACCENT: RGB = (64, 142, 255)
GREEN: RGB = (88, 222, 128)
YELLOW: RGB = (240, 200, 80)
RED: RGB = (240, 84, 84)
ORANGE: RGB = (255, 166, 77)
STRING: RGB = (152, 214, 120)
PATH_RGB: RGB = (255, 196, 64)
FRUSTUM_RGB: RGB = (255, 240, 200)
EGO_RGB: RGB = (90, 160, 255)
ANSWER_RGB: RGB = (236, 239, 246)
GROUND_RGB: RGB = (40, 205, 255)
NOT_RUN_RGB: RGB = (70, 74, 86)

#: Tool family -> (four-letter tag, colour); the order is the legend's.
FAMILIES: dict[str, tuple[str, RGB]] = {
    "start": ("init", (150, 156, 172)),
    "view": ("view", (88, 166, 255)),
    "candidate": ("cand", (178, 132, 255)),
    "select": ("sel", (64, 204, 192)),
    "measure": ("meas", ORANGE),
    "edit": ("edit", (240, 112, 176)),
    "storage": ("file", (112, 118, 134)),
    "answer": ("ans", ANSWER_RGB),
}
FAILED = ("error", "rejected")
#: Rows of the actions table; log entries looked at per frame (older ones never fit).
TABLE_ROWS, LOG_OPS = 5, 24
#: Most slots the progress panel shows at once (longer parts show the page holding the current call).
MAX_SLOTS = 120


def family(tool: str | None) -> str:
    """Tool family of a tool name (the colour of its slot); ``relation.*`` counts as ``measure``."""
    head = str(tool or "").split(".", 1)[0]
    if head == "relation":
        return "measure"
    return head if head in FAMILIES else "start"


@dataclass
class Op:
    """One action of the session (or the initial view, or the closing step) in compact form."""

    key: str
    obs: int                                  # n of its observation o:n
    tool: str
    family: str
    status: str
    args: list[tuple[str, str]]               # (key, short value) of the arguments worth showing
    outcome: str                              # short result
    caption: str                              # plain-language sentence
    note: str | None = None                   # the agent's memo
    batch_id: str | None = None
    batch: str | None = None                  # "1/2" for an action of a batch
    wall_s: float = 0.0                       # time since the session started when its result was shown
    pcs_s: float = 0.0                        # of which spent inside pcs calls

    @property
    def failed(self) -> bool:
        return self.status in FAILED

    @property
    def short(self) -> str:
        """The action in a few words for the table: verb and its first two argument values."""
        verb = self.tool.split(".")[-1]
        return " ".join([verb, *(v for _, v in self.args[:2])])


@dataclass
class Board:
    """What every frame of a session shows: the task (``title`` names the text, e.g. ``TASK``) with the observer's
    ``situation`` if the question has one, the actions and, per action index, how many images had been shown."""

    title: str
    task: str
    scene: str
    ops: list[Op]
    ego: dict[str, Any] | None = None
    views: list[int] = field(default_factory=list)
    situation: str = ""


# ---------------------------------------------------------------------------------------------- text
_FONT_CACHE: dict[tuple[str, int], Any] = {}
_SANS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Helvetica.ttc"]
_BOLD = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "C:/Windows/Fonts/segoeuib.ttf"]
_MONO = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf", "C:/Windows/Fonts/consola.ttf",
         "/System/Library/Fonts/Menlo.ttc"]
_MONOB = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
          "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf", "C:/Windows/Fonts/consolab.ttf"]
_FONTS = {"sans": _SANS, "bold": _BOLD + _SANS, "mono": _MONO, "monob": _MONOB + _MONO}


def font(kind: str, size: int) -> Any:
    """``kind`` in sans|bold|mono|monob: the first installed font of its list, else Pillow's default font."""
    key = (kind, size)
    if key not in _FONT_CACHE:
        f = None
        for p in _FONTS[kind]:
            try:
                f = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except TypeError:  # pragma: no cover  (Pillow without FreeType)
                f = ImageFont.load_default()
        _FONT_CACHE[key] = f
    return _FONT_CACHE[key]


def ellipsize(d: ImageDraw.ImageDraw, text: str, f: Any, width: float) -> str:
    """``text`` cut to ``width`` pixels with a trailing ``...``."""
    if d.textlength(text, font=f) <= width:
        return text
    while text and d.textlength(text + "...", font=f) > width:
        text = text[:-1]
    return text.rstrip() + "..."


def wrap_px(d: ImageDraw.ImageDraw, text: str, f: Any, width: float, max_lines: int | None = None) -> list[str]:
    """Greedy word wrap to ``width`` pixels (a word longer than a line is split); at most ``max_lines``, the last one
    ending with ``...`` if the text was cut."""
    lines: list[str] = []
    cur = ""
    for w in str(text).split():
        t = f"{cur} {w}".strip()
        if d.textlength(t, font=f) <= width:
            cur = t
            continue
        if cur:
            lines.append(cur)
        cur = w
        while len(cur) > 1 and d.textlength(cur, font=f) > width:
            k = len(cur)
            while k > 1 and d.textlength(cur[:k], font=f) > width:
                k -= 1
            lines.append(cur[:k])
            cur = cur[k:]
    if cur:
        lines.append(cur)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = ellipsize(d, lines[-1] + " ...", f, width) if d.textlength(lines[-1] + " ...", font=f) > width \
            else lines[-1] + " ..."
    return lines


def mix(a: Sequence[float], b: Sequence[float], t: float) -> RGB:
    """``a`` blended towards ``b`` by ``t``."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))  # type: ignore[return-value]


def fmt_time(s: float) -> str:
    """``m:ss`` or ``h:mm:ss`` (an agent may leave a session open for hours)."""
    n = int(max(0.0, s))
    h, m, sec = n // 3600, n // 60 % 60, n % 60
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


# ---------------------------------------------------------------------------------------------- values and results
def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        s = f"{v:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return str(v)


_HANDLE = re.compile(r"(?:r|prev|sel|obj):\d+")


def short_handle(h: Any) -> str:
    """``ps:1/c:19`` -> ``c:19`` (the set's name is noise in a brief)."""
    s = str(h)
    return s.split("/", 1)[1] if s.startswith("ps:") and "/" in s else s


def brief_value(v: Any, depth: int = 0) -> str:
    """An argument value on one short line."""
    if isinstance(v, dict):
        if "min" in v and "max" in v:
            return f"{brief_value(v['min'], depth + 1)}->{brief_value(v['max'], depth + 1)}"
        if "handle" in v:
            return short_handle(v["handle"]) + (f":{v['role']}" if v.get("role") else "")
        items = [f"{k}={brief_value(x, depth + 1)}" for k, x in v.items()]
        return "{" + ", ".join(items[:3]) + (", ..." if len(items) > 3 else "") + "}"
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return "[" + ",".join(_num(x) for x in v) + "]"
        parts = [brief_value(x, depth + 1) for x in v]
        return "[" + " ".join(parts[:3] + ([f"+{len(v) - 3}"] if len(parts) > 3 else [])) + "]"
    if isinstance(v, str):
        if v.startswith("ps:"):
            return short_handle(v)
        return f'"{v}"' if depth == 0 and not _HANDLE.fullmatch(v) else v
    return "null" if v is None else _num(v)


#: Arguments left out of the brief form of a call.
SKIP_ARGS = {"variants", "confidence", "limitations"}


def call_args(args: dict[str, Any] | None) -> list[tuple[str, str]]:
    """``[(key, short value)]`` of the arguments worth showing (ASCII)."""
    from point_cloud_skill.gif.viewmodel import ascii_text

    return [(str(k), " ".join(ascii_text(brief_value(v)).split())) for k, v in (args or {}).items()
            if k not in SKIP_ARGS and v is not None and v != [] and v != {}]


def outcome_text(card: Any) -> str:
    """The result of a step card in a few words: the error code, the key numbers, or the new handle or render."""
    from point_cloud_skill.gif.viewmodel import ascii_text

    if card.status in FAILED:
        return "failed: " + str(card.error_code or card.status).lower().replace("_", " ")
    if card.status == "not_run":
        return "not run"
    res = card.result or {}
    if card.tool == "answer.final":
        a = (card.args or {}).get("answer")
        return ascii_text(f'"{a}"') if a is not None else "answered"
    bits: list[str] = []
    if "n_candidates" in res:
        bits.append(f"{res['n_candidates']} candidates")
    if isinstance(res.get("stats"), dict):
        bits.append(f"{len(res['stats'])} inspected")
    for k in ("distance_m", "height_m"):
        if isinstance(res.get(k), (int, float)):
            bits.append(f"{_num(float(res[k]))} m")
    size = res.get("size_m")
    if isinstance(size, (list, tuple)) and size and all(isinstance(x, (int, float)) for x in size):
        bits.append(" x ".join(_num(float(x)) for x in size) + " m")
    if res.get("relation") is not None and isinstance(res.get("holds"), bool):
        bits.append(f"{res['relation']}: {'yes' if res['holds'] else 'no'}")
    if isinstance(res.get("n_points"), int):
        bits.append(f"{res['n_points']:,} pts")
    if card.created and "n_candidates" not in res:
        bits.append(" ".join(short_handle(c) for c in card.created[:2]))
    if res.get("render_id") and not bits:
        bits.append(str(res["render_id"]))
    if card.status == "empty":
        bits.append("empty")
    return ascii_text(", ".join(bits)) if bits else "ok"


# ---------------------------------------------------------------------------------------------- layout
Box4 = tuple[int, int, int, int]


@dataclass
class Layout:
    scene: Box4
    right: Box4
    prog: Box4
    call: Box4
    scene_img: Box4
    agent_img: Box4


#: Most lines of a task (far more than any benchmark question needs); in a longer one the situation, then the
#: question, ends with ``...``.
MAX_TASK_LINES = 18


def task_lines(task: str, width: float, situation: str = "") -> tuple[Any, int, list[tuple[str, RGB]]]:
    """``(font, line height, [(line, colour)])`` of the task: the observer's situation (if any) in grey, then the
    question. The largest size (17 to 13 px) at which all of it fits in three lines; a longer task keeps every line at
    13 px (the header grows)."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for size in (17, 16, 15, 14, 13):
        f = font("sans", size)
        said, asked = wrap_px(d, situation, f, width), wrap_px(d, task, f, width)
        if len(said) + len(asked) <= 3:
            break
    else:
        size = 13
        asked = wrap_px(d, task, f, width, MAX_TASK_LINES - min(1, len(said)))
        said = wrap_px(d, situation, f, width, MAX_TASK_LINES - len(asked))
    return f, size + 4, [(ln, DIM) for ln in said] + [(ln, TEXT) for ln in asked]


def make_layout(task: str = "", situation: str = "") -> Layout:
    """The panel boxes; the scene panel's header grows with the task."""
    top_h, lw = H - 2 * M - G - BOTTOM_H, W - 2 * M - G - RIGHT_W
    _, lh, lines = task_lines(task, lw - 30, situation)
    header = max(74, 32 + lh * len(lines) + 8)
    scene = (M, M, M + lw, M + top_h)
    right = (M + lw + G, M, W - M, M + top_h)
    iw = RIGHT_W - 28
    return Layout(scene, right, (M, H - M - BOTTOM_H, M + PROG_W, H - M),
                  (M + PROG_W + G, H - M - BOTTOM_H, W - M, H - M),
                  (scene[0] + 2, scene[1] + header, scene[2] - 2, scene[3] - 2),
                  (right[0] + 14, right[1] + 66, right[0] + 14 + iw, right[1] + 66 + round(iw * 0.62)))


def chrome(L: Layout) -> Image.Image:
    """The static background: four rounded panels, drawn at 2x and downsampled."""
    S = 2
    im = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(im)
    for box in (L.scene, L.right, L.prog, L.call):
        d.rounded_rectangle([v * S for v in box], radius=RADIUS * S, fill=PANEL, outline=EDGE, width=S)
    return im.resize((W, H), Image.LANCZOS)


def panel_title(d: ImageDraw.ImageDraw, x: int, y: int, text: str, extra: str = "") -> None:
    d.rounded_rectangle([x, y + 2, x + 3, y + 16], radius=1, fill=ACCENT)
    f = font("bold", 14)
    d.text((x + 10, y), text, fill=TEXT, font=f)
    if extra:
        d.text((x + 18 + d.textlength(text, font=f), y + 1), extra, fill=DIM, font=font("sans", 13))


def fit_into(im: Image.Image, w: int, h: int) -> Image.Image:
    """``im`` scaled to fit ``w x h`` (aspect kept)."""
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def _rounded_paste(frame: Image.Image, img: Image.Image, x: int, y: int, r: int = 8) -> None:
    mask = Image.new("L", (img.width * 2, img.height * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, img.width * 2 - 1, img.height * 2 - 1], radius=r * 2, fill=255)
    frame.paste(img, (x, y), mask.resize(img.size, Image.LANCZOS))


def _chip(d: ImageDraw.ImageDraw, x: float, y: float, text: str, fg: tuple, bg: tuple, f: Any,
          right: bool = False) -> None:
    """A small rounded label; ``right``: ``x`` is its right edge."""
    tw = int(d.textlength(text, font=f))
    if right:
        x -= tw + 12
    d.rounded_rectangle([x, y, x + tw + 12, y + 19], radius=5, fill=bg)
    d.text((x + 6, y + 2), text, fill=fg, font=f)


# ---------------------------------------------------------------------------------------------- frusta on the overview
@dataclass
class Pose:
    """A camera as drawn on the overview: apex (its path point), forward/up unit vectors, projection, field of view."""

    apex: np.ndarray
    fwd: np.ndarray
    up: np.ndarray
    persp: bool
    fov_deg: float
    aspect: float


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) or 1.0)


def path_point(cam: Any, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Where a view is drawn: its eye, at most a third of the scene diagonal from an orthographic target, and pulled
    along the eye-target ray to at most 0.12 diagonals outside the scene box ``[lo, hi]`` (a distant eye would
    otherwise shrink the overview)."""
    eye, tgt = np.asarray(cam.eye, float), np.asarray(cam.target, float)
    diag = float(np.linalg.norm(hi - lo))
    d = eye - tgt
    n = float(np.linalg.norm(d))
    if n <= 0:
        return tgt
    if cam.projection != "perspective":
        eye = tgt + d / n * min(n, diag / 3.0)
    pad = 0.12 * diag

    def inside(p: np.ndarray) -> bool:
        return bool((p >= lo - pad).all() and (p <= hi + pad).all())

    if inside(eye):
        return eye
    a, b = 0.0, 1.0
    for _ in range(30):
        m = (a + b) / 2
        a, b = (m, b) if inside(tgt + m * (eye - tgt)) else (a, m)
    return tgt + a * (eye - tgt)


def cam_pose(cam: Any, lo: np.ndarray, hi: np.ndarray) -> Pose:
    f = _unit(np.asarray(cam.target, float) - np.asarray(cam.eye, float))
    u = np.asarray(cam.up, float)
    u = u - f * float(np.dot(u, f))
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 0.0, 1.0]) - f * f[2]
    if np.linalg.norm(u) < 1e-6:                 # looking straight up or down with a vertical up vector
        u = np.array([0.0, 1.0, 0.0])
    return Pose(path_point(cam, lo, hi), f, _unit(u), cam.projection == "perspective", float(cam.fov_v_deg or 60.0),
                float(cam.width) / float(cam.height or 1))


def pose_lerp(a: Pose, b: Pose, t: float) -> Pose:
    """An in-between pose of a camera move."""
    f = _unit(a.fwd + (b.fwd - a.fwd) * t)
    u = a.up + (b.up - a.up) * t
    return Pose(a.apex + (b.apex - a.apex) * t, f, _unit(u - f * float(np.dot(u, f))), b.persp if t > 0.5 else a.persp,
                a.fov_deg + (b.fov_deg - a.fov_deg) * t, a.aspect + (b.aspect - a.aspect) * t)


def frustum_size(diag: float) -> float:
    return float(min(1.0, max(0.3, diag * 0.085)))


def frustum_geom(p: Pose, size: float) -> tuple[np.ndarray, np.ndarray]:
    """``(segments[n,2,3], image_rect[4,3])``: a pyramid for a perspective view, a box for an orthographic one, with a
    tick on the edge that is up in the image."""
    r = np.cross(p.fwd, p.up)
    hh = size * (math.tan(math.radians(min(p.fov_deg, 100.0)) / 2.0) if p.persp else 0.42)
    hw = hh * p.aspect
    corners = np.array([r * hw + p.up * hh, -r * hw + p.up * hh, -r * hw - p.up * hh, r * hw - p.up * hh])
    rect = p.apex + p.fwd * size + corners
    near = np.repeat(p.apex[None], 4, axis=0) if p.persp else p.apex + corners
    segs = [[near[i], rect[i]] for i in range(4)] + [[rect[i], rect[(i + 1) % 4]] for i in range(4)]
    if not p.persp:
        segs += [[near[i], near[(i + 1) % 4]] for i in range(4)]
    top = (rect[0] + rect[1]) / 2.0
    segs.append([top, top + p.up * size * 0.18])
    return np.array(segs), rect


def _proj(cam: Any, pts: Any) -> tuple[np.ndarray, np.ndarray]:
    from point_cloud_skill.render import cameras

    uv, depth, _ = cameras.project(cam, np.atleast_2d(np.asarray(pts, float)))
    return uv, depth > 0


def _ego_points(ego: dict[str, Any] | None, floor_z: float) -> np.ndarray | None:
    """The observer arrow (base, tip, two barbs) 1 m above the floor; None without a usable pose."""
    if not ego or len(ego.get("position") or []) < 2 or ego.get("yaw_deg") is None:
        return None
    p = np.array([float(ego["position"][0]), float(ego["position"][1]), floor_z + 1.0])
    yaw = math.radians(float(ego["yaw_deg"]))
    f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    s = np.array([-f[1], f[0], 0.0])
    tip = p + 0.8 * f
    return np.array([p, tip, tip - 0.25 * f + 0.15 * s, tip - 0.25 * f - 0.15 * s])


def draw_overlay(base: Image.Image, view: Any, path: Sequence[np.ndarray], current: Pose | None,
                 starter: Sequence[Pose], starter_on: bool, size: float, ego: dict[str, Any] | None, floor_z: float,
                 moving: Pose | None = None, pulse: float = 0.0) -> Image.Image:
    """``base`` with the starting views (bright while ``starter_on``), the camera path, the frustum of ``current`` (or
    of the in-between pose ``moving``) and the observer arrow, drawn at 2x with a soft glow on the path's head."""
    S = 2
    layer = Image.new("RGBA", (base.width * S, base.height * S), (0, 0, 0, 0))
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d, g = ImageDraw.Draw(layer), ImageDraw.Draw(glow)
    frusta = [(p, FRUSTUM_RGB + ((230,) if starter_on else (70,)), 2 if starter_on else 1) for p in starter]
    cur = moving or current
    if cur is not None:
        frusta.append((cur, FRUSTUM_RGB + (240,), 2))
    for pose, rgba, w in frusta:
        segs, rect = frustum_geom(pose, size)
        uv, ok = _proj(view, np.vstack([segs.reshape(-1, 3), rect]))
        uv, n = uv * S, len(segs) * 2
        if ok[n:].all():
            d.polygon([tuple(q) for q in uv[n:]], fill=rgba[:3] + (int(rgba[3] * 0.22),))
        for k in range(0, n, 2):
            if ok[k] and ok[k + 1]:
                d.line([tuple(uv[k]), tuple(uv[k + 1])], fill=rgba, width=w * S)

    def dot(p: np.ndarray, r: float, **kw: Any) -> None:
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], **kw)

    for pose in starter:
        uv, ok = _proj(view, pose.apex)
        if ok[0]:
            a = 255 if starter_on else 110
            dot(uv[0] * S, 4 * S, fill=PANEL + (a,), outline=FRUSTUM_RGB + (a,), width=2 * S)
    pts = [*path, *([moving.apex] if moving is not None else [])]
    if pts:
        uv, ok = _proj(view, np.array(pts))
        n = len(pts)
        for i in range(1, n):
            if ok[i - 1] and ok[i]:
                d.line([tuple(uv[i - 1] * S), tuple(uv[i] * S)], fill=PATH_RGB + (110 + int(145 * i / max(1, n - 1)),),
                       width=3 * S)
        for i in np.flatnonzero(ok):
            head = i == n - 1
            if head:
                rr = 13 + 6 * pulse
                x, y = uv[i]
                g.ellipse([x - rr, y - rr, x + rr, y + rr], fill=PATH_RGB + (120,))
            dot(uv[i] * S, (7 if head else 4) * S, fill=PATH_RGB + (255,), outline=PANEL + (255,), width=S)
    arrow = _ego_points(ego, floor_z)
    if arrow is not None:
        uv, ok = _proj(view, arrow)
        if ok.all():
            x, y = uv[0]
            g.ellipse([x - 16, y - 16, x + 16, y + 16], fill=EGO_RGB + (90,))
            q = [tuple(p * S) for p in uv]
            d.line(q[:2], fill=EGO_RGB + (255,), width=4 * S)
            d.polygon(q[1:], fill=EGO_RGB + (255,))
            dot(uv[0] * S, 6 * S, fill=EGO_RGB + (255,))
    out = base.convert("RGBA")
    out.alpha_composite(glow.filter(ImageFilter.GaussianBlur(6)))
    out.alpha_composite(layer.resize(base.size, Image.LANCZOS))
    return out.convert("RGB")


# ---------------------------------------------------------------------------------------------- scene panel
def draw_scene_panel(d: ImageDraw.ImageDraw, L: Layout, b: Board, grounded: bool) -> None:
    """The task in full and the legend (the overview itself is pasted by the caller)."""
    x0, y0, x1, y1 = L.scene
    extra = ellipsize(d, b.scene, font("sans", 13), x1 - x0 - 120) if b.scene != b.task else ""
    panel_title(d, x0 + 14, y0 + 10, b.title, extra)
    f, lh, lines = task_lines(b.task, x1 - x0 - 30, b.situation)
    for i, (ln, col) in enumerate(lines):
        d.text((x0 + 16, y0 + 32 + i * lh), ln, fill=col, font=f)
    items = [(PATH_RGB, "agent camera path"), (FRUSTUM_RGB, "current view")]
    if _ego_points(b.ego, 0.0) is not None:
        items.append((EGO_RGB, "observer"))
    if grounded:
        items.append((GROUND_RGB, "answer points"))
    x: float = x1 - 14
    f = font("sans", 12)
    for col, lab in reversed(items):
        x -= d.textlength(lab, font=f)
        d.text((x, y1 - 24), lab, fill=DIM, font=f)
        x -= 14
        d.ellipse([x, y1 - 19, x + 8, y1 - 11], fill=col)
        x -= 14


def draw_card(frame: Image.Image, L: Layout, label: str, text: str, detail: str = "") -> None:
    """A card over the bottom of the scene: a label, the text and a grey detail line, in neutral colours."""
    x0, _, x1, y1 = L.scene
    d = ImageDraw.Draw(frame, "RGBA")
    f, fs = font("sans", 17), font("sans", 13)
    lines = wrap_px(d, text, f, x1 - x0 - 150, 4)
    small = wrap_px(d, detail, fs, x1 - x0 - 150, 2) if detail else []
    h = 22 + 22 * len(lines) + 18 * len(small) + (2 if small else 0)
    x, y = x0 + 14, y1 - 40 - h
    d.rounded_rectangle([x, y, x1 - 14, y + h], radius=8, fill=PANEL + (235,), outline=ANSWER_RGB + (255,), width=2)
    _chip(d, x + 12, y + 12, label, PANEL, ANSWER_RGB, font("bold", 12))
    for i, ln in enumerate(lines):
        d.text((x + 100, y + 10 + i * 22), ln, fill=TEXT, font=f)
    for i, ln in enumerate(small):
        d.text((x + 100, y + 12 + len(lines) * 22 + i * 18), ln, fill=DIM, font=fs)


# ---------------------------------------------------------------------------------------------- agent panel
def draw_agent_panel(frame: Image.Image, L: Layout, b: Board, k: int, img: Image.Image | None, tag: str,
                     typed: float = 1.0, clock: float = 1.0) -> None:
    """The right panel at action ``k``: the clock (``clock``: how far it has run from the previous action's time to
    this one's), the image ``img`` with its ``tag``, the log (the current sentence typed up to the fraction ``typed``)
    and the table of actions. Storage actions are not listed."""
    x0, y0, x1, y1 = L.right
    d = ImageDraw.Draw(frame, "RGBA")
    op, prev = b.ops[k], b.ops[k - 1] if k else None
    w0, p0 = (prev.wall_s, prev.pcs_s) if prev else (0.0, 0.0)
    wall = w0 + (op.wall_s - w0) * clock
    pcs = min(p0 + (op.pcs_s - p0) * clock, wall)
    # header: total time, split into time between calls and time inside pcs
    d.text((x0 + 14, y0 + 10), "agent", fill=TEXT, font=font("bold", 19))
    fb, f11, f12, m12 = font("monob", 24), font("sans", 11), font("sans", 12), font("mono", 12)
    big = fmt_time(wall)
    bw = d.textlength(big, font=fb)
    d.text((x1 - 14 - bw, y0 + 6), big, fill=GREEN, font=fb)
    d.text((x1 - 22 - bw - d.textlength("total", font=f11), y0 + 15), "total", fill=FAINT, font=f11)
    ty = y0 + 38
    lab, val = "between calls", fmt_time(wall - pcs)
    d.ellipse([x0 + 15, ty + 4, x0 + 23, ty + 12], fill=ACCENT)
    d.text((x0 + 29, ty - 1), lab, fill=DIM, font=f12)
    d.text((x0 + 37 + d.textlength(lab, font=f12), ty), val, fill=TEXT, font=m12)
    lab, val = "in pcs", fmt_time(pcs)
    x = x1 - 14 - d.textlength(val, font=m12)
    d.text((x, ty), val, fill=TEXT, font=m12)
    x -= 8 + d.textlength(lab, font=f12)
    d.text((x, ty - 1), lab, fill=DIM, font=f12)
    d.ellipse([x - 14, ty + 4, x - 6, ty + 12], fill=YELLOW)
    bx0, bx1, by = x0 + 14, x1 - 14, y0 + 55
    d.rounded_rectangle([bx0, by, bx1, by + 4], radius=2, fill=YELLOW if wall > 0 else GHOST)
    split = bx0 + (bx1 - bx0) * (wall - pcs) / wall if wall > 0 else bx0
    if split > bx0 + 1:
        d.rounded_rectangle([bx0, by, split, by + 4], radius=2, fill=ACCENT)
    # what the agent saw
    ax0, ay0, ax1, ay1 = L.agent_img
    d.rounded_rectangle([ax0, ay0, ax1, ay1], radius=8, fill=WELL)
    if img is not None:
        _rounded_paste(frame, img, ax0 + (ax1 - ax0 - img.width) // 2, ay0 + (ay1 - ay0 - img.height) // 2)
    else:
        msg, f13 = "no image yet", font("sans", 13)
        d.text(((ax0 + ax1 - d.textlength(msg, font=f13)) / 2, (ay0 + ay1) / 2 - 8), msg, fill=FAINT, font=f13)
    _chip(d, ax0 + 8, ay1 - 27, "what the agent saw", TEXT, WELL + (200,), f11)
    if tag:
        _chip(d, ax1 - 8, ay1 - 27, tag, TEXT, WELL + (200,), font("mono", 11), right=True)
    listed = [j for j in range(k + 1) if b.ops[j].family != "storage"]
    table_y = y1 - (24 + TABLE_ROWS * 19) - 10
    _draw_log(d, L, b, k, listed[-LOG_OPS:], ay1 + 12, table_y - 4, typed)
    _draw_table(d, L, b, k, listed, table_y)


def _draw_log(d: ImageDraw.ImageDraw, L: Layout, b: Board, k: int, listed: list[int], y: int, bottom: int,
              typed: float) -> None:
    """The last sentences and notes that fit, the current one bright."""
    x0, _, x1, _ = L.right
    panel_title(d, x0 + 14, y, "agent log")
    f, lh = font("mono", 12), 16
    lines: list[tuple[str, RGB, bool]] = []       # (text, colour, first line of the current entry)
    for j in listed:
        o, cur = b.ops[j], j == k
        text = o.caption[: max(1, int(len(o.caption) * typed))] if cur else o.caption
        lines += [(ln, TEXT if cur else DIM, cur and i == 0) for i, ln in enumerate(wrap_px(d, text, f, x1 - x0 - 50))]
        if o.note and (not cur or typed >= 1.0):
            col = YELLOW if cur else mix(YELLOW, PANEL, 0.45)
            lines += [(ln, col, False) for ln in wrap_px(d, "note: " + o.note, f, x1 - x0 - 50)]
    y += 24
    n_fit = max(1, (bottom - y) // lh)
    for text, col, first in lines[-n_fit:]:
        if first:
            d.text((x0 + 16, y), ">", fill=ACCENT, font=f)
        d.text((x0 + 30, y), text, fill=col, font=f)
        y += lh


def _draw_table(d: ImageDraw.ImageDraw, L: Layout, b: Board, k: int, listed: list[int], y: int) -> None:
    """The last actions: family, short call, short result."""
    x0, _, x1, _ = L.right
    d.line([(x0 + 14, y - 6), (x1 - 14, y - 6)], fill=EDGE, width=1)

    def count(ops: list[Op]) -> int:
        return sum(1 for o in ops if o.family != "storage" and o.key not in ("o:0", "end"))

    panel_title(d, x0 + 14, y, "actions", f"{count(b.ops[: k + 1])}/{count(b.ops)}")
    y += 24
    fm, fmb, ow = font("mono", 12), font("monob", 12), 150
    for j in listed[-TABLE_ROWS:]:
        o, cur = b.ops[j], j == k
        if cur:
            d.rounded_rectangle([x0 + 10, y - 2, x1 - 10, y + 17], radius=4, fill=ROW)
        tag, col = FAMILIES[o.family]
        col = RED if o.failed else col
        d.text((x0 + 16, y), tag, fill=col if cur else mix(col, PANEL, 0.25), font=fmb)
        d.text((x0 + 56, y), ellipsize(d, o.short, fm, x1 - x0 - 80 - ow), fill=TEXT if cur else DIM, font=fm)
        oc = RED if o.failed else YELLOW if cur else FAINT
        if o.family == "answer" and o.status != "not_run":
            oc = ANSWER_RGB
        d.text((x1 - 14 - ow, y), ellipsize(d, o.outcome, fm, ow), fill=oc, font=fm)
        y += 19


# ---------------------------------------------------------------------------------------------- progress panel
def _draw_icon(d: ImageDraw.ImageDraw, fam: str, x: float, y: float, s: float, col: RGB, failed: bool) -> None:
    """A tiny line icon of a tool family centred in the ``s`` x ``s`` box at ``(x, y)`` (a cross when failed)."""
    cx, cy, r, w = x + s / 2, y + s / 2, s * 0.26, max(2, int(s // 11))
    if failed:
        d.line([(cx - r, cy - r), (cx + r, cy + r)], fill=col, width=w + 1)
        d.line([(cx + r, cy - r), (cx - r, cy + r)], fill=col, width=w + 1)
    elif fam == "view":                           # an eye
        d.arc([cx - r * 1.4, cy - r * 1.1, cx + r * 1.4, cy + r * 1.3], 200, 340, fill=col, width=w)
        d.arc([cx - r * 1.4, cy - r * 1.3, cx + r * 1.4, cy + r * 1.1], 20, 160, fill=col, width=w)
        d.ellipse([cx - r * 0.4, cy - r * 0.4, cx + r * 0.4, cy + r * 0.4], fill=col)
    elif fam == "candidate":                      # four masks
        for dx in (-1.0, 0.15):
            for dy in (-1.0, 0.15):
                d.rectangle([cx + dx * r, cy + dy * r, cx + (dx + 0.85) * r, cy + (dy + 0.85) * r], fill=col)
    elif fam == "select":                         # a pointer
        d.polygon([(cx - r * 0.7, cy - r), (cx + r * 0.9, cy + r * 0.1), (cx + r * 0.05, cy + r * 0.3),
                   (cx - r * 0.3, cy + r * 1.1)], fill=col)
    elif fam == "measure":                        # a ruler
        d.line([(cx - r * 1.2, cy + r * 0.6), (cx + r * 1.2, cy + r * 0.6)], fill=col, width=w)
        for t in (-1.2, 0.0, 1.2):
            d.line([(cx + r * t, cy + r * 0.6), (cx + r * t, cy - r * (0.6 if t else 0.1))], fill=col, width=w)
    elif fam == "edit":                           # a pencil stroke
        d.line([(cx - r, cy + r), (cx + r, cy - r)], fill=col, width=w + 2)
    elif fam == "storage":                        # a file
        d.rectangle([cx - r * 0.7, cy - r, cx + r * 0.7, cy + r], outline=col, width=w)
    elif fam == "answer":                         # a speech bubble: an answer, not a verdict
        d.rectangle([cx - r * 1.1, cy - r * 0.9, cx + r * 1.1, cy + r * 0.5], fill=col)
        d.polygon([(cx - r * 0.5, cy + r * 0.4), (cx + r * 0.2, cy + r * 0.4), (cx - r * 0.5, cy + r * 1.2)], fill=col)
    else:                                         # start: play
        d.polygon([(cx - r * 0.6, cy - r), (cx + r, cy), (cx - r * 0.6, cy + r)], fill=col)


def slot_grid(n: int, width: int, height: int) -> tuple[int, int, int]:
    """``(slots per row, slot size, gap)`` that shows ``n`` slots as large as possible (at most 32 px)."""
    best = (n, 1, 1)
    for rows in range(1, 6):
        per = math.ceil(n / rows)
        for gap in (6, 3):
            s = min(32, (width - (per - 1) * gap) // per, (height - (rows - 1) * gap) // rows)
            if s > best[1]:
                best = (per, s, gap)
    return best


def draw_progress(frame: Image.Image, L: Layout, b: Board, k: int, first: int, last: int, done: int,
                  part: str = "") -> None:
    """One slot per observation ``o:first`` .. ``o:last`` at action ``k``, one stripe per action of a batch; actions up
    to index ``done`` are filled, later ones outlined. Storage actions have slots, as they count as calls."""
    x0, y0, x1, y1 = L.prog
    d = ImageDraw.Draw(frame)
    cur = b.ops[k].obs
    total = max((o.obs for o in b.ops), default=0)
    panel_title(d, x0 + 14, y0 + 10, "progress", f"call {cur} / {total}" + (f"   {part}" if part else ""))
    legend_w = 170
    if last - first + 1 > MAX_SLOTS:              # the page of slots that holds the current call
        first += max(0, cur - first) // MAX_SLOTS * MAX_SLOTS
        last = min(last, first + MAX_SLOTS - 1)
    slots = list(range(first, last + 1))
    per, size, gap = slot_grid(len(slots), x1 - legend_w - 42 - x0, 62)
    by_obs: dict[int, list[int]] = {}
    for j, o in enumerate(b.ops):
        if o.key != "end":
            by_obs.setdefault(o.obs, []).append(j)
    for i, n in enumerate(slots):
        x, y = x0 + 18 + (i % per) * (size + gap), y0 + 44 + (i // per) * (size + gap)
        members, rad = by_obs.get(n, []), max(1, size // 5)
        if members and members[0] <= done:
            tile = Image.new("RGB", (size, size), PANEL)
            td = ImageDraw.Draw(tile)
            m = len(members)
            for s, j in enumerate(members):
                o = b.ops[j]
                col = RED if o.failed else NOT_RUN_RGB if o.status == "not_run" else FAMILIES[o.family][1]
                col = col if j == k else mix(col, PANEL, 0.22 if j <= done else 0.8)
                td.rectangle([s * size // m, 0, (s + 1) * size // m - (2 if s < m - 1 and size >= 6 * m else 1), size],
                             fill=col)
            mask = Image.new("L", (size * 4, size * 4), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, size * 4 - 1, size * 4 - 1], radius=rad * 4, fill=255)
            frame.paste(tile, (x, y), mask.resize((size, size), Image.LANCZOS))
            if m == 1 and size >= 14:
                o = b.ops[members[0]]
                _draw_icon(d, o.family, x, y, size, PANEL, o.failed)
        else:
            d.rounded_rectangle([x, y, x + size - 1, y + size - 1], radius=rad, outline=GHOST, width=1)
        if n == cur:
            e = 3 if gap >= 6 else 1
            d.rounded_rectangle([x - e, y - e, x + size - 1 + e, y + size - 1 + e], radius=rad + e, outline=TEXT,
                                width=2 if gap >= 6 else 1)
    f12, m13, x = font("sans", 12), font("mono", 13), x0 + 16.0
    n_act = sum(1 for o in b.ops[: done + 1] if o.status != "not_run" and o.key not in ("o:0", "end"))
    for lab, val in (("calls", cur), ("actions run", n_act), ("images seen", b.views[k] if b.views else 0)):
        d.text((x, y1 - 24), lab, fill=FAINT, font=f12)
        x += d.textlength(lab, font=f12) + 6
        d.text((x, y1 - 25), str(val), fill=TEXT, font=m13)
        x += d.textlength(str(val), font=m13) + 22
    _draw_legend(d, L, b, done, x1 - legend_w)


def _draw_legend(d: ImageDraw.ImageDraw, L: Layout, b: Board, done: int, x: int) -> None:
    """The families the session uses, with the number of actions so far."""
    _, y0, x1, y1 = L.prog
    d.line([(x - 10, y0 + 14), (x - 10, y1 - 14)], fill=EDGE, width=1)
    ops = [o for o in b.ops if o.key not in ("o:0", "end")]
    seen = [o for o in b.ops[: done + 1] if o.key not in ("o:0", "end")]

    def kind(o: Op) -> str:
        return "failed" if o.failed else "not run" if o.status == "not_run" else o.family

    kinds = {kind(o) for o in ops}
    items = [(c, fam) for fam, (_, c) in FAMILIES.items() if fam in kinds]
    items += [(c, lab) for c, lab in ((RED, "failed"), (NOT_RUN_RGB, "not run")) if lab in kinds]
    rows = [(c, lab, sum(1 for o in seen if kind(o) == lab)) for c, lab in items]
    rows.append((GHOST, "to come", len(ops) - len(seen)))
    rowh = min(19, (y1 - y0 - 20) // len(rows))
    y, f12, m12 = y0 + 12, font("sans", 12), font("mono", 12)
    for col, lab, n in rows:
        box = [x, y + 3, x + 10, y + 13]
        d.rounded_rectangle(box, radius=2, outline=FAINT, width=1) if lab == "to come" else \
            d.rounded_rectangle(box, radius=2, fill=col)
        d.text((x + 18, y), lab, fill=DIM, font=f12)
        d.text((x1 - 16 - d.textlength(str(n), font=m12), y), str(n), fill=TEXT if n else FAINT, font=m12)
        y += rowh


# ---------------------------------------------------------------------------------------------- tool call panel
def _value_colour(v: str) -> RGB:
    if v.startswith('"'):
        return STRING
    return ORANGE if v[:1].isdigit() or v[:1] in ("-", "[") else TEXT


def draw_call(d: ImageDraw.ImageDraw, L: Layout, b: Board, k: int) -> None:
    """The current action (with the other actions of its batch dimmed), its result and the agent's note."""
    x0, y0, x1, y1 = L.call
    op = b.ops[k]
    panel_title(d, x0 + 14, y0 + 10, "tool call")
    m12, fm, fmb = font("mono", 12), font("mono", 14), font("monob", 14)
    meta = f"o:{op.obs}" + (f", action {op.batch}" if op.batch else "")
    d.text((x1 - 14 - d.textlength(meta, font=m12), y0 + 12), meta, fill=FAINT, font=m12)
    left, right = x0 + 20, x1 - 16
    group = [j for j, o in enumerate(b.ops) if op.batch_id and o.batch_id == op.batch_id] or [k]
    at = group.index(k)
    group = group[max(0, at - 1): max(0, at - 1) + 3]     # at most three lines: the current action is always among them
    y = y0 + 36
    for j in group:
        o, cur = b.ops[j], j == k
        fade = 0.0 if cur else 0.55
        rows_left = 2 if len(group) == 1 else 0           # extra lines an action may wrap onto
        x: float = left
        for text, col, f in ((o.tool, FAMILIES[o.family][1], fmb), ("(", DIM, fm)):
            d.text((x, y), text, fill=mix(col, PANEL, fade), font=f)
            x += d.textlength(text, font=f)
        for i, (key, val) in enumerate(o.args):
            seg = [(key + "=", DIM), (val, _value_colour(val)), (", " if i < len(o.args) - 1 else "", DIM)]
            need = sum(d.textlength(s, font=fm) for s, _ in seg)
            if x + need > right - 10 and x > left + 20:
                if rows_left:
                    rows_left -= 1
                    x, y = left + 20, y + 19
                elif right - x < 90:
                    d.text((x, y), "...", fill=mix(DIM, PANEL, fade), font=fm)
                    x += d.textlength("...", font=fm)
                    break
            full = True
            for s, col in seg:
                t = ellipsize(d, s, fm, right - 10 - x) if s else s
                d.text((x, y), t, fill=mix(col, PANEL, fade), font=fm)
                x += d.textlength(t, font=fm)
                if t != s:
                    full = False
                    break
            if not full and not rows_left:
                break
        d.text((x, y), ")", fill=mix(DIM, PANEL, fade), font=fm)
        y += 21
    col = RED if op.failed else ANSWER_RGB if op.family == "answer" else GREEN
    y += 2
    d.text((left, y), "->", fill=col, font=fm)
    d.text((left + 24, y), ellipsize(d, op.outcome, fm, right - left - 24), fill=col, font=fm)
    if op.note and y + 38 < y1:
        f13 = font("mono", 13)
        d.text((left, y + 21), ellipsize(d, "note: " + op.note, f13, right - left), fill=mix(YELLOW, PANEL, 0.2),
               font=f13)


# ---------------------------------------------------------------------------------------------- output
def _fixed_colours() -> list[RGB]:
    cols = [BG, PANEL, EDGE, ROW, WELL, TEXT, DIM, FAINT, GHOST, ACCENT, GREEN, YELLOW, RED, STRING, PATH_RGB,
            FRUSTUM_RGB, EGO_RGB, GROUND_RGB, NOT_RUN_RGB, *(c for _, c in FAMILIES.values()),
            *(mix(c, PANEL, 0.22) for _, c in FAMILIES.values())]
    return list(dict.fromkeys(cols))


def _palette(mosaic: Image.Image, colours: int) -> Image.Image:
    """A palette image: an entry for each theme colour (thin lines are too few pixels for a median cut), the rest from
    ``mosaic``. Index 255 is kept free for "unchanged since the last frame"."""
    fixed = _fixed_colours()
    n_free = max(16, min(colours, 255) - len(fixed))
    pal = mosaic.quantize(colors=n_free, method=Image.Quantize.MEDIANCUT)
    free = (pal.getpalette() or [])[: 3 * n_free]
    entries = free + [v for c in fixed for v in c]
    entries += entries[:3] * ((768 - len(entries)) // 3)      # unused entries repeat a real colour
    pal.putpalette(entries)
    return pal


def _write_gif(frames: list[np.ndarray], palette: list[int], durs: list[int], out: Path) -> int:
    """Each frame stores only the pixels that differ from the one before; the rest is the transparent index."""
    clear = 255
    images, prev = [], None
    for a in frames:
        im = Image.fromarray(a if prev is None else np.where(a == prev, np.uint8(clear), a), "P")
        im.putpalette(palette)
        images.append(im)
        prev = a
    images[0].save(out, format="GIF", save_all=True, append_images=images[1:], duration=durs, loop=0, optimize=False,
                   disposal=1, transparency=clear)
    return out.stat().st_size


def save_gif(frames: Sequence[Callable[[], Image.Image]], durs: list[int], out: Path, max_bytes: int) -> int:
    """Draw ``frames`` (functions returning an RGB image, called one at a time, so a long part never holds all its
    full-colour frames) and write them with one shared palette, no dithering and no metadata. The palette shrinks (255,
    160, 96, 64 colours) until the file fits ``max_bytes``; at 64 colours it is kept whatever its size. Returns the
    file size."""
    step = max(1, math.ceil(len(frames) / 14))
    sample = []
    for f in [*frames[::step], frames[-1]]:
        im = f()
        sample.append(im.resize((im.width // 2, im.height // 2)))
    mosaic = Image.new("RGB", (sample[0].width, sample[0].height * len(sample)))
    for i, im in enumerate(sample):
        mosaic.paste(im, (0, i * im.height))
    pal = _palette(mosaic, 255)
    entries = (pal.getpalette() or [])[:768]

    def indices(im: Image.Image, palette: Image.Image) -> np.ndarray:
        a = np.array(im.quantize(palette=palette, dither=Image.Dither.NONE), dtype=np.uint8)
        a[a == 255] = 0                          # entry 255 repeats entry 0 (see _palette)
        return a

    idx = [indices(f(), pal) for f in frames]
    size = _write_gif(idx, entries, durs, out)
    swatch = Image.fromarray(np.array(entries, np.uint8).reshape(1, 256, 3), "RGB")
    for colours in (160, 96, 64):
        if size <= max_bytes:
            break
        small = _palette(mosaic, colours)
        lut = indices(swatch, small)[0]
        size = _write_gif([lut[a] for a in idx], (small.getpalette() or [])[:768], durs, out)
    return size
