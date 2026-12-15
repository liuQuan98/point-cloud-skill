"""Synthetic SceneState implementations for the renderer tests.

``boxes3`` is the testing package's FakeScene. ``table_chairs`` and ``overlap`` are local stand-ins for the scene
fixtures of the same names; ``overlap`` contains exactly coincident points with IDs in arbitrary order (tie-break
tests). Also holds the brute-force reference used for round-trip checks (independent of the vectorised z-buffer).
"""

from __future__ import annotations

import hashlib

import numpy as np

from point_cloud_skill.contracts import Camera, CoordinateContract
from point_cloud_skill.render import cameras
from point_cloud_skill.testing.fakes import FakeScene


def _ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


class SynthScene:
    """Minimal ``SceneState``: read-only arrays, ``rev``/``membership_rev`` counters, no selections."""

    def __init__(self, xyz: np.ndarray, rgb: np.ndarray | None = None, scene_id: str = "synth", rev: int = 0,
                 active: np.ndarray | None = None, coord: CoordinateContract | None = None,
                 intensity: np.ndarray | None = None) -> None:
        self.scene_id = scene_id
        self.rev = rev
        self.membership_rev = 0
        self.xyz = _ro(np.ascontiguousarray(xyz, dtype=np.float64))
        self.rgb = None if rgb is None else _ro(np.asarray(rgb, dtype=np.uint8))
        self.normals = None
        self.active = _ro(np.ones(len(self.xyz), bool) if active is None else np.asarray(active, bool).copy())
        self.selections: dict = {}
        self.objects: dict = {}
        self.coord = coord if coord is not None else CoordinateContract()
        if intensity is not None:
            self.intensity = _ro(np.asarray(intensity, dtype=np.float64))

    @property
    def geometry_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.xyz[self.active]).tobytes())
        h.update(self.active.tobytes())
        return h.hexdigest()


def _box_points(rng, centre, size, n):
    return np.asarray(centre) + rng.uniform(-0.5, 0.5, (n, 3)) * np.asarray(size)


def table_chairs(seed: int = 0, table_offset=(0.0, 0.0, 0.0)) -> tuple[SynthScene, np.ndarray]:
    """Floor 4 x 3 m, a 1.2 x 0.8 m table centred at (2.0, 1.5) (top at z 0.72-0.75, 4 legs) and 4 chairs.
    ``table_offset`` translates the table only. Returns ``(scene, table_ids)``."""
    rng = np.random.default_rng(seed)
    parts, cols = [], []
    floor = np.column_stack([rng.uniform(0, 4, 3000), rng.uniform(0, 3, 3000), np.zeros(3000)])
    parts.append(floor)
    cols.append(np.full((3000, 3), 120))
    off = np.asarray(table_offset, dtype=np.float64)
    table = [_box_points(rng, (2.0, 1.5, 0.735), (1.2, 0.8, 0.03), 2000)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            table.append(_box_points(rng, (2.0 + sx * 0.55, 1.5 + sy * 0.35, 0.36), (0.05, 0.05, 0.72), 100))
    table = np.vstack(table) + off
    t0 = sum(len(p) for p in parts)
    parts.append(table)
    cols.append(np.tile([150, 100, 50], (len(table), 1)))
    table_ids = np.arange(t0, t0 + len(table), dtype=np.int64)
    for cx, cy in ((2.0, 0.8), (2.0, 2.2), (1.1, 1.5), (2.9, 1.5)):
        seat = _box_points(rng, (cx, cy, 0.45), (0.45, 0.45, 0.04), 400)
        back = _box_points(rng, (cx, cy + (0.2 if cy > 1.5 else -0.2), 0.7), (0.45, 0.04, 0.5), 300)
        parts += [seat, back]
        cols.append(np.tile([40, 60, 160], (700, 1)))
    return SynthScene(np.vstack(parts), np.vstack(cols), "synth:table_chairs"), table_ids


def overlap(seed: int = 0) -> SynthScene:
    """FakeScene geometry plus 600 exact duplicates of random points, then a random permutation of all IDs, so
    coincident partners appear in both ID orders. Also contains a flat floor (equal depths in a top ortho view)."""
    base = FakeScene(seed=seed)
    rng = np.random.default_rng(seed + 1)
    dup = rng.choice(len(base.xyz), 600, replace=False)
    xyz = np.vstack([base.xyz, base.xyz[dup]])
    rgb = np.vstack([base.rgb, base.rgb[dup]])
    perm = rng.permutation(len(xyz))
    return SynthScene(xyz[perm], rgb[perm], "synth:overlap")


def boxes3(seed: int = 0) -> FakeScene:
    return FakeScene(seed=seed)


SCENES = {"boxes3": boxes3, "table_chairs": lambda: table_chairs()[0], "overlap": overlap}


def reference_hit(state, cam: Camera, size_px: float, x: int, y: int, drawable: np.ndarray | None = None) -> int:
    """Brute force: the point whose splat covers pixel ``[x, y]`` with minimum depth (ties: lowest ID), or -1.

    Coverage is written out independently of ``point_cloud_skill.render.zbuffer``: the pixel centre ``(x+0.5, y+0.5)``
    lies in the half-open square ``(u - s/2, u + s/2] x (v - s/2, v + s/2]`` and ``near <= depth <= far``."""
    ids = np.flatnonzero(state.active) if drawable is None else drawable
    uv, d, _ = cameras.project(cam, np.asarray(state.xyz)[ids])
    h = size_px / 2.0
    cx, cy = x + 0.5, y + 0.5
    with np.errstate(invalid="ignore"):
        cov = ((cx > uv[:, 0] - h) & (cx <= uv[:, 0] + h) & (cy > uv[:, 1] - h) & (cy <= uv[:, 1] + h)
               & (d >= cam.near) & (d <= cam.far))
    if not cov.any():
        return -1
    cand, dd = ids[cov], d[cov]
    return int(cand[np.lexsort((cand, dd))[0]])
