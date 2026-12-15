"""Deterministic synthetic scenes for tests.

``make(name)`` returns a :class:`LoadedScene` in the ``world`` frame (metres, +Z up, identity
``source_to_world``), built from a fixed seed with ``numpy.random.default_rng``, so it is identical across runs
and processes. Results are cached per process (the scene is immutable).

On request (``make(name, gt_dir=...)``) a fixture also writes a GT sidecar ``<gt_dir>/<name>_gt.npz`` (written
atomically, only when missing or different) holding ``instance`` (int32[N], 1-based instance IDs), ``semantic``
(int32[N], index into ``classes``) and ``classes`` (unicode[C]); ``LoadedScene.gt_sidecar_path`` then points there.
Without ``gt_dir`` nothing is written (``gt_sidecar_path`` is None).

Fixtures (point ID ranges are fixed and documented so tests can address parts):

``boxes3`` (N=7500)
    Floor 4 x 3 m at z=0 (IDs 0-2999, grey, floor under the boxes removed) plus three boxes standing on it,
    sampled on their 5 visible faces: red 0.5^3 m box centred (1.0, 1.0, 0.25) (IDs 3000-4499), green
    0.6 x 0.4 x 0.8 m at (3.0, 1.0, 0.4) (4500-5999), blue 0.4 x 0.8 x 0.6 m at (2.0, 2.2, 0.3) (6000-7499).
    Normals are the face normals.
``table_chairs`` (N=25450)
    A 5 x 4 m room (x in [0,5], y in [0,4]) with floor (0-5999), four 2.5 m walls with inward normals (wall y=0
    with a 0.9 x 2.05 m door gap at x in [3.6, 4.5]: 6000-9199; y=4: 9200-12949; x=0: 12950-15949; x=5:
    15950-18949), a 1.6 x 0.9 m table centred (2.5, 2.0) with top at z=0.75 (18950-21449) and four identical
    dark chairs (seat, back, 4 legs; 1000 points each, 21450-25449) pushed in so each chair back touches the table
    top's long edge.
``overlap`` (N=2900)
    A 30 x 30 grid (0.05 m pitch, z=0) present three times (coincident duplicates, different colours) plus a
    10 x 10 plate at z=0.3 present twice. IDs are deterministically shuffled so duplicates are not adjacent.
    For picking tie-breaks: at equal depth the smaller ID must win.
``sparse_lidar`` (N varies, deterministic)
    A 16-beam spinning lidar at (0, 0, 1.7) (elevations -15..15 deg, 1 deg azimuth steps) over ground z=0, a box
    [4,6]x[-1,1]x[0,1.5], a pole of radius 0.15 at (-3, 3) and a cylindrical wall of radius 25 m and height 5 m.
    ``rgb`` and ``normals`` are None; ``intensity`` is float32 in [0, 1]. Points are in ring-major scan order.
"""

from __future__ import annotations

import functools
import hashlib
import io
import os
from pathlib import Path
from typing import Callable

import numpy as np

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.scene.loaded import LoadedScene

ADAPTER = "synthetic"
ADAPTER_VERSION = "1"
NAMES: tuple[str, ...] = ("boxes3", "table_chairs", "overlap", "sparse_lidar")


class _Builder:
    """Accumulates parts (points, colours, normals, instance, semantic) in ID order."""

    def __init__(self, classes: list[str]) -> None:
        self.classes = classes
        self.xyz: list[np.ndarray] = []
        self.rgb: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.inst: list[np.ndarray] = []
        self.sem: list[np.ndarray] = []

    def add(self, pts: np.ndarray, normals: np.ndarray, rgb: tuple[int, int, int], instance: int, cls: str) -> None:
        n = len(pts)
        self.xyz.append(pts)
        self.nrm.append(normals)
        self.rgb.append(np.tile(np.array(rgb, dtype=np.uint8), (n, 1)))
        self.inst.append(np.full(n, instance, dtype=np.int32))
        self.sem.append(np.full(n, self.classes.index(cls), dtype=np.int32))

    def arrays(self) -> dict[str, np.ndarray]:
        return {"xyz": np.vstack(self.xyz).astype(np.float64), "rgb": np.vstack(self.rgb),
                "normals": np.vstack(self.nrm).astype(np.float32), "instance": np.concatenate(self.inst),
                "semantic": np.concatenate(self.sem)}


def _split(n: int, weights: list[float]) -> list[int]:
    """Split ``n`` into integer counts proportional to ``weights`` (largest remainder, ties to the first)."""
    w = np.asarray(weights, dtype=np.float64)
    raw = n * w / w.sum()
    base = np.floor(raw).astype(int)
    rem = n - int(base.sum())
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base.tolist()


_FACES = {"+x": (0, 1.0), "-x": (0, -1.0), "+y": (1, 1.0), "-y": (1, -1.0), "+z": (2, 1.0), "-z": (2, -1.0)}


def _box_surface(rng: np.random.Generator, lo, hi, n: int, faces=("+x", "-x", "+y", "-y", "+z")):
    """``n`` uniform samples on the listed faces of the box ``[lo, hi]`` (counts proportional to face area)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    size = hi - lo
    areas = []
    for f in faces:
        ax = _FACES[f][0]
        o = [i for i in range(3) if i != ax]
        areas.append(size[o[0]] * size[o[1]])
    pts, nrm = [], []
    for f, k in zip(faces, _split(n, areas)):
        ax, sign = _FACES[f]
        p = lo + rng.random((k, 3)) * size
        p[:, ax] = hi[ax] if sign > 0 else lo[ax]
        nn = np.zeros((k, 3))
        nn[:, ax] = sign
        pts.append(p)
        nrm.append(nn)
    return np.vstack(pts), np.vstack(nrm)


def _plane_xy(rng, x0, x1, y0, y1, z, n, reject: Callable[[np.ndarray], np.ndarray] | None = None):
    """``n`` uniform samples on the horizontal rectangle at height ``z`` (rejecting ``reject(p)`` True)."""
    out = np.zeros((0, 3))
    while len(out) < n:
        p = np.column_stack([rng.uniform(x0, x1, 2 * n), rng.uniform(y0, y1, 2 * n), np.full(2 * n, float(z))])
        if reject is not None:
            p = p[~reject(p)]
        out = np.vstack([out, p])
    out = out[:n]
    return out, np.tile([0.0, 0.0, 1.0], (n, 1))


def _boxes3() -> tuple[dict[str, np.ndarray], list[str]]:
    rng = np.random.default_rng(0)
    b = _Builder(["floor", "box"])
    boxes = [((1.0, 1.0, 0.25), (0.5, 0.5, 0.5), (200, 40, 40)),
             ((3.0, 1.0, 0.40), (0.6, 0.4, 0.8), (40, 180, 60)),
             ((2.0, 2.2, 0.30), (0.4, 0.8, 0.6), (40, 70, 200))]

    def under_box(p):
        m = np.zeros(len(p), bool)
        for c, s, _ in boxes:
            c, s = np.array(c), np.array(s)
            m |= np.all(np.abs(p[:, :2] - c[:2]) <= s[:2] / 2, axis=1)
        return m

    pts, nrm = _plane_xy(rng, 0.0, 4.0, 0.0, 3.0, 0.0, 3000, under_box)
    b.add(pts, nrm, (128, 128, 128), 1, "floor")
    for i, (c, s, rgb) in enumerate(boxes):
        c, s = np.array(c), np.array(s)
        pts, nrm = _box_surface(rng, c - s / 2, c + s / 2, 1500)
        b.add(pts, nrm, rgb, 2 + i, "box")
    return b.arrays(), b.classes


def _wall(rng, axis: int, coord: float, inward: float, span: tuple[float, float], height: float, n: int,
          gap: tuple[float, float, float] | None = None):
    """Vertical wall at ``x=coord`` (axis 0) or ``y=coord`` (axis 1), spanning ``span`` along the other horizontal
    axis, z in [0, height]; ``gap=(u0, u1, z1)`` removes a door opening."""
    other = 1 - axis
    out = np.zeros((0, 3))
    while len(out) < n:
        p = np.zeros((2 * n, 3))
        p[:, axis] = coord
        p[:, other] = rng.uniform(span[0], span[1], 2 * n)
        p[:, 2] = rng.uniform(0.0, height, 2 * n)
        if gap is not None:
            p = p[~((p[:, other] >= gap[0]) & (p[:, other] <= gap[1]) & (p[:, 2] <= gap[2]))]
        out = np.vstack([out, p])
    out = out[:n]
    nrm = np.zeros((n, 3))
    nrm[:, axis] = inward
    return out, nrm


def _table_chairs() -> tuple[dict[str, np.ndarray], list[str]]:
    rng = np.random.default_rng(1)
    b = _Builder(["floor", "wall", "table", "chair"])
    floor_rgb, wall_rgb, table_rgb, chair_rgb = (150, 140, 120), (220, 220, 215), (120, 80, 45), (60, 60, 70)
    pts, nrm = _plane_xy(rng, 0.0, 5.0, 0.0, 4.0, 0.0, 6000)
    b.add(pts, nrm, floor_rgb, 1, "floor")
    walls = [(1, 0.0, 1.0, (0.0, 5.0), 3200, (3.6, 4.5, 2.05)), (1, 4.0, -1.0, (0.0, 5.0), 3750, None),
             (0, 0.0, 1.0, (0.0, 4.0), 3000, None), (0, 5.0, -1.0, (0.0, 4.0), 3000, None)]
    for i, (axis, c, inward, span, n, gap) in enumerate(walls):
        pts, nrm = _wall(rng, axis, c, inward, span, 2.5, n, gap)
        b.add(pts, nrm, wall_rgb, 2 + i, "wall")
    # table: top slab (all 6 faces) + 4 legs (4 side faces)
    tx, ty, tl, tw, top_z, thick, leg = 2.5, 2.0, 1.6, 0.9, 0.75, 0.04, 0.05
    parts = [_box_surface(rng, (tx - tl / 2, ty - tw / 2, top_z - thick), (tx + tl / 2, ty + tw / 2, top_z), 1700,
                          tuple(_FACES))]
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = tx + sx * (tl / 2 - 0.05 - leg / 2), ty + sy * (tw / 2 - 0.05 - leg / 2)
            parts.append(_box_surface(rng, (cx - leg / 2, cy - leg / 2, 0.0), (cx + leg / 2, cy + leg / 2,
                                      top_z - thick), 200, ("+x", "-x", "+y", "-y")))
    b.add(np.vstack([p for p, _ in parts]), np.vstack([q for _, q in parts]), table_rgb, 6, "table")
    # chairs: back's inner face lies in the table's long-edge plane, so the back touches the table top
    seat, seat_z, seat_t, back_t, back_top, cleg = 0.42, 0.45, 0.03, 0.03, 0.95, 0.03
    k = 7
    for side in (-1, 1):  # -1: y- side of the table, +1: y+ side
        edge = ty + side * tw / 2
        for cx in (tx - 0.4, tx + 0.4):
            y_in, y_out = edge - side * seat, edge  # seat spans from under the table to the edge
            ylo, yhi = min(y_in, y_out), max(y_in, y_out)
            parts = [_box_surface(rng, (cx - seat / 2, ylo, seat_z - seat_t), (cx + seat / 2, yhi, seat_z), 400,
                                  tuple(_FACES))]
            blo, bhi = (edge, edge + back_t) if side > 0 else (edge - back_t, edge)
            parts.append(_box_surface(rng, (cx - seat / 2, blo, seat_z), (cx + seat / 2, bhi, back_top), 400,
                                      tuple(_FACES)))
            for lx in (cx - seat / 2 + 0.02, cx + seat / 2 - 0.02 - cleg):
                for ly in (ylo + 0.02, yhi - 0.02 - cleg):
                    parts.append(_box_surface(rng, (lx, ly, 0.0), (lx + cleg, ly + cleg, seat_z - seat_t), 50,
                                              ("+x", "-x", "+y", "-y")))
            b.add(np.vstack([p for p, _ in parts]), np.vstack([q for _, q in parts]), chair_rgb, k, "chair")
            k += 1
    return b.arrays(), b.classes


def _overlap() -> tuple[dict[str, np.ndarray], list[str]]:
    rng = np.random.default_rng(2)
    g = np.arange(30) * 0.05
    gx, gy = np.meshgrid(g, g, indexing="xy")
    grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    p = np.arange(10) * 0.05 + 0.5
    px, py = np.meshgrid(p, p, indexing="xy")
    plate = np.column_stack([px.ravel(), py.ravel(), np.full(px.size, 0.3)])
    xyz = np.vstack([grid, grid, grid, plate, plate])
    cols = [(200, 50, 50), (50, 200, 50), (50, 50, 200), (230, 210, 40), (230, 120, 40)]
    sizes = [len(grid)] * 3 + [len(plate)] * 2
    rgb = np.vstack([np.tile(np.array(c, np.uint8), (n, 1)) for c, n in zip(cols, sizes)])
    inst = np.concatenate([np.full(len(grid) * 3, 1), np.full(len(plate) * 2, 2)]).astype(np.int32)
    perm = rng.permutation(len(xyz))
    nrm = np.tile([0.0, 0.0, 1.0], (len(xyz), 1))
    return {"xyz": xyz[perm], "rgb": rgb[perm], "normals": nrm[perm].astype(np.float32), "instance": inst[perm],
            "semantic": (inst[perm] - 1).astype(np.int32)}, ["ground", "plate"]


def _sparse_lidar() -> tuple[dict[str, np.ndarray], list[str]]:
    rng = np.random.default_rng(3)
    origin = np.array([0.0, 0.0, 1.7])
    elev = np.radians(np.linspace(-15.0, 15.0, 16))
    azim = np.radians(np.arange(360, dtype=np.float64))
    E, A = np.meshgrid(elev, azim, indexing="ij")  # ring-major
    d = np.column_stack([(np.cos(E) * np.cos(A)).ravel(), (np.cos(E) * np.sin(A)).ravel(), np.sin(E).ravel()])
    n = len(d)
    best = np.full(n, np.inf)
    label = np.zeros(n, dtype=np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        # ground z = 0
        t = -origin[2] / d[:, 2]
        ok = (d[:, 2] < 0) & (t > 0) & (t < 30.0)
        upd = ok & (t < best)
        best[upd], label[upd] = t[upd], 1
        # box (slab method)
        lo, hi = np.array([4.0, -1.0, 0.0]), np.array([6.0, 1.0, 1.5])
        t1, t2 = (lo - origin) / d, (hi - origin) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        ok = (tmax >= tmin) & (tmin > 0)
        upd = ok & (tmin < best)
        best[upd], label[upd] = tmin[upd], 2

    def cyl(cx, cy, r, zmax, inside):
        ox, oy = origin[0] - cx, origin[1] - cy
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        bq = 2 * (ox * d[:, 0] + oy * d[:, 1])
        c = ox ** 2 + oy ** 2 - r ** 2
        disc = bq ** 2 - 4 * a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.sqrt(disc)
            tt = (-bq + s) / (2 * a) if inside else (-bq - s) / (2 * a)
        z = origin[2] + tt * d[:, 2]
        return np.where((disc >= 0) & (a > 0) & (tt > 0) & (z >= 0) & (z <= zmax), tt, np.inf)

    for t, lab in ((cyl(-3.0, 3.0, 0.15, 4.0, False), 3), (cyl(0.0, 0.0, 25.0, 5.0, True), 4)):
        upd = t < best
        best[upd], label[upd] = t[upd], lab
    hit = np.isfinite(best)
    rng_noise = rng.normal(0.0, 0.005, n)
    xyz = origin + (best[hit] + rng_noise[hit])[:, None] * d[hit]
    lab = label[hit]
    base = np.array([0.0, 0.15, 0.7, 0.9, 0.4])[lab]
    intensity = np.clip(base + rng.normal(0.0, 0.03, n)[hit], 0.0, 1.0).astype(np.float32)
    return {"xyz": xyz, "rgb": None, "normals": None, "intensity": intensity, "instance": lab.astype(np.int32),
            "semantic": (lab - 1).astype(np.int32)}, ["ground", "box", "pole", "wall"]


_BUILDERS: dict[str, Callable[[], tuple[dict[str, np.ndarray], list[str]]]] = {
    "boxes3": _boxes3, "table_chairs": _table_chairs, "overlap": _overlap, "sparse_lidar": _sparse_lidar}


def _write_gt(name: str, arrays: dict[str, np.ndarray], classes: list[str], gt_dir: Path) -> Path:
    """Write the GT sidecar atomically unless an identical file exists."""
    path = gt_dir / f"{name}_gt.npz"
    buf = io.BytesIO()
    np.savez(buf, instance=arrays["instance"], semantic=arrays["semantic"], classes=np.array(classes))
    data = buf.getvalue()
    if path.exists() and hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(data).digest():
        return path
    gt_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


@functools.lru_cache(maxsize=None)
def _make(name: str, gt_dir: str) -> LoadedScene:
    arrays, classes = _BUILDERS[name]()
    gt = _write_gt(name, arrays, classes, Path(gt_dir)) if gt_dir else None
    n = len(arrays["xyz"])
    return LoadedScene(xyz=arrays["xyz"], rgb=arrays.get("rgb"), normals=arrays.get("normals"),
                       coord=CoordinateContract(), source_index=np.arange(n, dtype=np.int64),
                       scene_id=f"{ADAPTER}:{name}", adapter=ADAPTER, adapter_version=ADAPTER_VERSION,
                       gt_sidecar_path=str(gt) if gt is not None else None, intensity=arrays.get("intensity"),
                       meta={"fixture": name, "seed": NAMES.index(name)})


def make(name: str, gt_dir: str | os.PathLike | None = None) -> LoadedScene:
    """Build (or return the cached) synthetic scene ``name`` (one of :data:`NAMES`). With ``gt_dir``, also ensure its
    GT sidecar exists there; without it nothing is written. Raises KeyError for unknown names."""
    if name not in _BUILDERS:
        raise KeyError(f"unknown fixture {name!r}; expected one of {NAMES}")
    return _make(name, str(Path(gt_dir)) if gt_dir is not None else "")
