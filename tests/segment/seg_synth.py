"""Synthetic surface-sampled scenes for the segmentation tests (no dependency on the scene fixtures).

``table_chairs_scene()``: a 5 x 4 m room (floor + walls with a 1 m door gap), a table (top, apron, 4 legs) and 4
chairs (seat, back, 4 legs). Chairs A and B touch the table top with their backs; chairs C and D touch a table leg
with their seats. Point IDs of each object are known, which stands in for GT in these tests only.
"""

from __future__ import annotations

import hashlib

import numpy as np

from point_cloud_skill.contracts import CoordinateContract

DENSITY = 2500.0   # points per m^2 (about 2 cm spacing)


class SynthScene:
    """Minimal ``SceneState`` over given arrays (read-only)."""

    def __init__(self, xyz: np.ndarray, rgb: np.ndarray | None, scene_id: str = "synth") -> None:
        self.scene_id = scene_id
        self.rev = 0
        self.membership_rev = 0
        self.xyz = np.array(xyz, dtype=np.float64, order="C")
        self.xyz.flags.writeable = False
        self.rgb = None if rgb is None else np.array(rgb, dtype=np.uint8, order="C")
        if self.rgb is not None:
            self.rgb.flags.writeable = False
        self.normals = None
        self.active = np.ones(len(self.xyz), bool)
        self.active.flags.writeable = False
        self.selections: dict = {}
        self.objects: dict = {}
        self.coord = CoordinateContract()

    @property
    def geometry_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.xyz[self.active]).tobytes())
        h.update(self.active.tobytes())
        return h.hexdigest()

    def with_active(self, active: np.ndarray, rev: int = 1) -> "SynthScene":
        """A copy with another active mask and ``rev``."""
        s = SynthScene(self.xyz, self.rgb, self.scene_id)
        s.active = np.array(active, bool)
        s.active.flags.writeable = False
        s.rev = rev
        return s


def box_surface(rng: np.random.Generator, lo, hi, density: float = DENSITY, faces: str = "xXyYzZ") -> np.ndarray:
    """Points sampled uniformly on the faces of the axis-aligned box ``lo``-``hi`` (metres). Lower-case face letters
    are the min faces, upper-case the max faces."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    out = []
    for f in faces:
        ax = "xyz".index(f.lower())
        o = [i for i in range(3) if i != ax]
        area = (hi[o[0]] - lo[o[0]]) * (hi[o[1]] - lo[o[1]])
        n = max(int(round(area * density)), 1)
        p = np.empty((n, 3))
        p[:, o[0]] = rng.uniform(lo[o[0]], hi[o[0]], n)
        p[:, o[1]] = rng.uniform(lo[o[1]], hi[o[1]], n)
        p[:, ax] = hi[ax] if f.isupper() else lo[ax]
        out.append(p)
    return np.concatenate(out)


def _chair(rng, x0, y0, back_side: str, density: float = DENSITY) -> list[np.ndarray]:
    """Chair with seat [x0, x0+.45] x [y0, y0+.45] (z 0.42-0.46), 4 legs and a back on ``back_side``
    (``-x``/``+x``/``-y``/``+y`` edge of the seat)."""
    s = 0.45
    parts = [box_surface(rng, (x0, y0, 0.42), (x0 + s, y0 + s, 0.46), density)]
    for dx in (0.0, s - 0.04):
        for dy in (0.0, s - 0.04):
            parts.append(box_surface(rng, (x0 + dx, y0 + dy, 0.0), (x0 + dx + 0.04, y0 + dy + 0.04, 0.42),
                                     density, faces="xXyY"))
    t = 0.03
    back = {"-x": ((x0, y0, 0.46), (x0 + t, y0 + s, 0.92)),
            "+x": ((x0 + s - t, y0, 0.46), (x0 + s, y0 + s, 0.92)),
            "-y": ((x0, y0, 0.46), (x0 + s, y0 + t, 0.92)),
            "+y": ((x0, y0 + s - t, 0.46), (x0 + s, y0 + s, 0.92))}[back_side]
    parts.append(box_surface(rng, *back, density))
    return parts


def table_chairs_scene(seed: int = 0, noise_m: float = 0.003, chair_colours: tuple | None = None,
                       density: float = DENSITY) -> tuple[SynthScene, dict[str, np.ndarray]]:
    """Return ``(scene, objects)`` where ``objects`` maps names (floor, walls, table, chair_a..chair_d) to point IDs.
    ``chair_colours`` (4 RGB tuples) overrides the default chair colours (``"table"`` uses the table colour);
    ``density`` is the surface sampling density in points per m^2."""
    rng = np.random.default_rng(seed)

    def box_surface(r, lo, hi, faces="xXyYzZ"):
        return _box_surface(r, lo, hi, density, faces)

    objs: dict[str, list[np.ndarray]] = {}
    objs["floor"] = [box_surface(rng, (0, 0, 0), (5, 4, 0), faces="Z")]
    objs["walls"] = [box_surface(rng, (0, 0, 0), (0, 4, 2.5), faces="x"),
                     box_surface(rng, (5, 0, 0), (5, 4, 2.5), faces="x"),
                     box_surface(rng, (0, 4, 0), (5, 4, 2.5), faces="y"),
                     box_surface(rng, (0, 0, 0), (2.0, 0, 2.5), faces="y"),
                     box_surface(rng, (3.0, 0, 0), (5, 0, 2.5), faces="y"),
                     box_surface(rng, (2.0, 0, 2.1), (3.0, 0, 2.5), faces="y")]
    tx0, tx1, ty0, ty1 = 1.9, 3.1, 1.6, 2.4
    table = [box_surface(rng, (tx0, ty0, 0.72), (tx1, ty1, 0.75))]
    table.append(box_surface(rng, (tx0 + 0.05, ty0 + 0.05, 0.62), (tx1 - 0.05, ty1 - 0.05, 0.72), faces="xXyY"))
    for lx in (tx0 + 0.05, tx1 - 0.10):
        for ly in (ty0 + 0.05, ty1 - 0.10):
            table.append(box_surface(rng, (lx, ly, 0.0), (lx + 0.05, ly + 0.05, 0.62), faces="xXyY"))
    objs["table"] = table
    # chairs A, B: backs touching the table top's long sides (seat outside the table footprint)
    objs["chair_a"] = _chair(rng, 2.0, ty1 + 0.003, "-y", density)
    objs["chair_b"] = _chair(rng, 2.6, ty0 - 0.453, "+y", density)
    # chairs C, D: seats touching a table leg
    objs["chair_c"] = _chair(rng, tx0 + 0.05 - 0.453, ty0 + 0.05, "-x", density)
    objs["chair_d"] = _chair(rng, tx1 - 0.05 + 0.003, ty1 - 0.50, "+x", density)
    table_rgb = (130, 85, 50)
    colours = {"floor": (170, 170, 165), "walls": (225, 225, 220), "table": table_rgb}
    cc = chair_colours or ((40, 60, 150), (40, 60, 150), (150, 40, 40), (40, 130, 60))
    for name, c in zip(("chair_a", "chair_b", "chair_c", "chair_d"), cc):
        colours[name] = table_rgb if c == "table" else c
    xyz, rgb, ids = [], [], {}
    start = 0
    for name, parts in objs.items():
        p = np.concatenate(parts)
        xyz.append(p)
        c = np.clip(np.array(colours[name]) + rng.normal(0, 6, (len(p), 3)), 0, 255)
        rgb.append(c.astype(np.uint8))
        ids[name] = np.arange(start, start + len(p), dtype=np.int64)
        start += len(p)
    allp = np.concatenate(xyz)
    allp = allp + rng.normal(0, noise_m, allp.shape)
    return SynthScene(allp, np.concatenate(rgb), "synth:table_chairs"), ids


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two sorted unique point-ID sets."""
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / max(len(a) + len(b) - inter, 1)


_box_surface = box_surface
