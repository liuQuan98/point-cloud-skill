"""Composite first-view image: four 640x478 tiles in one 1280x956 image, labels and view-direction arrows.

Image composition only (Pillow + numpy); the tiles are renders made and registered elsewhere
(:mod:`point_cloud_skill.tools.first_view`). The tile pixels are pasted unscaled, so a tile's pixel ``[x, y]`` is the tile
render's own pixel ``[x, y]`` (the composite itself is never a render and has no ID buffer).

Layouts:

- ``composite_a``: four obliques 90 degrees apart, each tile where its camera stands (NW top-left, NE top-right,
  SW bottom-left, SE bottom-right), plus a small floor-plan locator (the top view at 0.4 scale) in the centre with
  the four view directions as numbered arrows.
- ``composite_b``: the top view (ortho, scale bar) as the top-left tile with three arrows, then three obliques
  120 degrees apart in the other tiles.

Conventions: bearings in degrees, 0 = +X, counter-clockwise seen from above (the ego-frame convention); N = +Y.
A plan image has +X right and +Y up (the ``top`` preset), so bearing ``b`` points along ``(cos b, -sin b)`` in
image coordinates.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

TILE_W, TILE_H = 640, 478
COMPOSITE_W, COMPOSITE_H = 2 * TILE_W, 2 * TILE_H
#: Tile origins (top-left pixel in the composite) by slot: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
SLOT_ORIGINS: tuple[tuple[int, int], ...] = ((0, 0), (TILE_W, 0), (0, TILE_H), (TILE_W, TILE_H))
#: 16-point compass, starting at E (bearing 0) and going counter-clockwise.
COMPASS16: tuple[str, ...] = ("E", "ENE", "NE", "NNE", "N", "NNW", "NW", "WNW", "W", "WSW", "SW", "SSW", "S",
                              "SSE", "SE", "ESE")
#: Second label line of every oblique tile.
CUTAWAY_LINE = "walls nearest the camera are cut away"
#: Scale of the layout-A floor-plan locator relative to a tile.
LOCATOR_SCALE = 0.4
ARROW_RGB = (200, 0, 0)
LAYOUTS: tuple[str, ...] = ("composite_a", "composite_b")


def compass(bearing: float) -> str:
    """16-point compass name of a bearing (degrees, 0 = +X = E, 90 = +Y = N)."""
    return COMPASS16[int(((float(bearing) + 11.25) % 360.0) // 22.5) % 16]


def view_bearing(eye: Sequence[float], target: Sequence[float]) -> float:
    """Horizontal viewing direction ``target - eye`` as a bearing in ``[0, 360)``."""
    return math.degrees(math.atan2(target[1] - eye[1], target[0] - eye[0])) % 360.0


def view_words(eye: Sequence[float], target: Sequence[float]) -> dict[str, Any]:
    """Where a camera stands relative to its target, where it looks, and the integer bearing:
    ``{"camera_at": "SW", "looking": "NE", "bearing_deg": 45}``."""
    b = view_bearing(eye, target)
    return {"camera_at": compass(b + 180.0), "looking": compass(b), "bearing_deg": int(round(b)) % 360}


def tile_label(view: int, render_id: str, eye: Sequence[float], target: Sequence[float]) -> str:
    """First label line of an oblique tile: ``View k · r:n: camera SW, looking NE (45 deg)``."""
    w = view_words(eye, target)
    return f"View {view} · {render_id}: camera {w['camera_at']}, looking {w['looking']} ({w['bearing_deg']} deg)"


def plan_label(render_id: str) -> str:
    """First label line of the layout-B plan tile."""
    return f"Floor plan · {render_id} (top view, N = +Y)"


def slot_a(eye: Sequence[float], target: Sequence[float]) -> int:
    """Layout-A slot of a view: the quadrant where the camera stands (0 NW, 1 NE, 2 SW, 3 SE)."""
    cb = (view_bearing(eye, target) + 180.0) % 360.0   # direction from the target to the eye
    return (1, 0, 2, 3)[int(cb // 90.0) % 4]


def arrow_geometry(box: tuple[float, float, float, float], bearings: Sequence[float],
                   size: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Arrow ``(tail, head)`` points (image pixels) for view bearings over a plan image placed at ``box = (x, y,
    w, h)``. Every arrow lies on a ray from the box centre at the exact image angle of its bearing: the tail (where
    the numbered circle of radius ``size`` goes) on a circle of radius ``R = min(w, h) / 2 - size - 4`` that fits
    inside the box, the head at ``0.45 R``, so the arrow points along the view direction. Never clamped."""
    x, y, w, h = (float(v) for v in box)
    cx, cy = x + w / 2.0, y + h / 2.0
    r = min(w, h) / 2.0 - size - 4.0
    out = []
    for b in bearings:
        vx, vy = math.cos(math.radians(b)), -math.sin(math.radians(b))
        out.append(((cx - vx * r, cy - vy * r), (cx - vx * r * 0.45, cy - vy * r * 0.45)))
    return out


@lru_cache(maxsize=8)
def _font(bold: bool, size: int) -> Any:
    from PIL import ImageFont

    for name in (("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        import matplotlib

        from pathlib import Path

        p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return ImageFont.truetype(str(p), size)
    except Exception:  # noqa: BLE001  (no DejaVu anywhere: Pillow's built-in font)
        return ImageFont.load_default(size=size)


def _label(draw: Any, origin: tuple[int, int], right: bool, bottom: bool, line1: str, line2: str) -> None:
    fb, fn = _font(True, 15), _font(False, 12)
    x, y = origin
    tw = max(draw.textlength(line1, font=fb), draw.textlength(line2, font=fn))
    lx = x + TILE_W - 16 - tw if right else x + 6
    ly = y + TILE_H - 52 if bottom else y + 6
    draw.rectangle([lx, ly, lx + 10 + tw, ly + 40], fill=(255, 255, 255), outline=(0, 0, 0))
    draw.text((lx + 5, ly + 3), line1, fill=(0, 0, 0), font=fb)
    draw.text((lx + 5, ly + 23), line2, fill=(60, 60, 60), font=fn)


def _arrows(draw: Any, box: tuple[float, float, float, float], bearings: Sequence[float], numbers: Sequence[int],
            size: int) -> None:
    width = max(3, size // 3)
    big = size > 14
    f = _font(True, 20 if big else 15)
    for n, (tail, head) in zip(numbers, arrow_geometry(box, bearings, size)):
        (sx, sy), (ex, ey) = tail, head
        draw.line([sx, sy, ex, ey], fill=ARROW_RGB, width=width)
        a = math.atan2(ey - sy, ex - sx)
        for da in (2.6, -2.6):
            draw.line([ex, ey, ex + size * math.cos(a + da), ey + size * math.sin(a + da)], fill=ARROW_RGB,
                      width=width)
        draw.ellipse([sx - size, sy - size, sx + size, sy + size], fill=(255, 255, 255), outline=ARROW_RGB,
                     width=3)
        t = str(n)
        tw = draw.textlength(t, font=f)
        draw.text((sx - tw / 2.0, sy - (12 if big else 9)), t, fill=ARROW_RGB, font=f)


def _tile(img: Any, rgb: np.ndarray, origin: tuple[int, int]) -> None:
    from PIL import Image, ImageDraw

    a = np.asarray(rgb, dtype=np.uint8)
    if a.shape[:2] != (TILE_H, TILE_W):
        raise ValueError(f"tiles must be {TILE_W}x{TILE_H}, got {a.shape[1]}x{a.shape[0]}")
    img.paste(Image.fromarray(np.ascontiguousarray(a[:, :, :3])), origin)
    x, y = origin
    ImageDraw.Draw(img).rectangle([x, y, x + TILE_W - 1, y + TILE_H - 1], outline=(0, 0, 0), width=2)


def compose_a(views: Sequence[dict[str, Any]], locator_rgb: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Layout A. ``views``: four dicts ``{"rgb", "render_id", "eye", "target"}`` in view order (View 1 is the
    standard oblique). Returns ``(uint8[956, 1280, 3], slots)`` with each view's slot (see :data:`SLOT_ORIGINS`).
    Raises ValueError when two views fall in the same quadrant."""
    from PIL import Image, ImageDraw

    if len(views) != 4:
        raise ValueError("layout A needs 4 views")
    slots = [slot_a(v["eye"], v["target"]) for v in views]
    if len(set(slots)) != 4:
        raise ValueError(f"layout A: two views in one quadrant (slots {slots})")
    img = Image.new("RGB", (COMPOSITE_W, COMPOSITE_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for k, (v, s) in enumerate(zip(views, slots), 1):
        _tile(img, v["rgb"], SLOT_ORIGINS[s])
        _label(draw, SLOT_ORIGINS[s], s != 0, s >= 2, tile_label(k, v["render_id"], v["eye"], v["target"]),
               CUTAWAY_LINE)
    loc = Image.fromarray(np.ascontiguousarray(np.asarray(locator_rgb, dtype=np.uint8)[:, :, :3]))
    iw, ih = int(TILE_W * LOCATOR_SCALE), int(TILE_H * LOCATOR_SCALE)
    ix, iy = TILE_W - iw // 2, TILE_H - ih // 2
    img.paste(loc.resize((iw, ih), Image.LANCZOS), (ix, iy))
    draw.rectangle([ix - 3, iy - 3, ix + iw + 2, iy + ih + 22], outline=(0, 0, 0), width=3)
    draw.rectangle([ix - 1, iy + ih, ix + iw, iy + ih + 20], fill=(255, 255, 255))
    draw.text((ix + 4, iy + ih + 2), "floor plan: view directions, 90 deg apart", fill=(0, 0, 0),
              font=_font(False, 12))
    _arrows(draw, (ix, iy, iw, ih), [view_bearing(v["eye"], v["target"]) for v in views], range(1, 5), 11)
    return np.asarray(img, dtype=np.uint8), slots


def locator_box() -> tuple[int, int, int, int]:
    """``(x, y, w, h)`` of the layout-A locator in the composite (the arrows' box)."""
    iw, ih = int(TILE_W * LOCATOR_SCALE), int(TILE_H * LOCATOR_SCALE)
    return TILE_W - iw // 2, TILE_H - ih // 2, iw, ih


def compose_b(plan: dict[str, Any], views: Sequence[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    """Layout B. ``plan``: ``{"rgb", "render_id"}`` (top-ortho tile, slot 0); ``views``: three dicts as in
    :func:`compose_a`, in slots 1, 2, 3. Returns ``(uint8[956, 1280, 3], slots of the views)``."""
    from PIL import Image, ImageDraw

    if len(views) != 3:
        raise ValueError("layout B needs 3 views")
    img = Image.new("RGB", (COMPOSITE_W, COMPOSITE_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    _tile(img, plan["rgb"], SLOT_ORIGINS[0])
    _arrows(draw, (0, 0, TILE_W, TILE_H), [view_bearing(v["eye"], v["target"]) for v in views], range(1, 4), 16)
    _label(draw, SLOT_ORIGINS[0], True, False, plan_label(plan["render_id"]),
           "arrows: view directions, 120 deg apart (0 deg = +X)")
    slots = [1, 2, 3]
    for k, (v, s) in enumerate(zip(views, slots), 1):
        _tile(img, v["rgb"], SLOT_ORIGINS[s])
        _label(draw, SLOT_ORIGINS[s], True, s >= 2, tile_label(k, v["render_id"], v["eye"], v["target"]),
               CUTAWAY_LINE)
    return np.asarray(img, dtype=np.uint8), slots


__all__ = ["COMPASS16", "COMPOSITE_H", "COMPOSITE_W", "CUTAWAY_LINE", "LAYOUTS", "SLOT_ORIGINS", "TILE_H", "TILE_W",
           "arrow_geometry", "compass", "compose_a", "compose_b", "locator_box", "plan_label", "slot_a",
           "tile_label", "view_bearing", "view_words"]
