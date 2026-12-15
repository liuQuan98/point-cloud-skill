"""Helpers for the tool tests: a real engine (SceneStore + Renderer + ToolRegistry) on a synthetic fixture.

``World`` drives the engine with ``pch/1`` actions (actor ``script``) and offers shortcuts that set up state the
way a human (GUI) would: ``sel`` commits a selection, ``bump`` makes a geometry edit so renders, proposals and
previews go stale.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.contracts import Handle, Observation
from point_cloud_skill.render import Renderer
from point_cloud_skill.runtime import AutoApprove, Engine, ImagePolicy
from point_cloud_skill.scene import SceneStore, fixtures
from point_cloud_skill.tools import ToolRegistry

# boxes3 point-ID ranges (point_cloud_skill/scene/fixtures.py)
FLOOR = np.arange(0, 3000)
RED = np.arange(3000, 4500)      # 0.5^3 box centred (1.0, 1.0, 0.25)
GREEN = np.arange(4500, 6000)    # 0.6 x 0.4 x 0.8 centred (3.0, 1.0, 0.4)
BLUE = np.arange(6000, 7500)     # 0.4 x 0.8 x 0.6 centred (2.0, 2.2, 0.3)


def scene(name: str = "boxes3", rot_deg: float = 0.0, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    """Fixture ``name``, optionally rotated about +Z through the origin and then shifted (a global rigid motion)."""
    base = fixtures.make(name)
    if not rot_deg and not any(shift):
        return base
    th = np.radians(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    xyz = base.xyz @ R.T + np.asarray(shift)
    normals = None if base.normals is None else (base.normals.astype(np.float64) @ R.T).astype(np.float32)
    return replace(base, xyz=xyz, normals=normals, scene_id=f"{base.scene_id}:rot{rot_deg}:{shift}")


class World:
    """An engine on a fixture plus action helpers. ``obs`` is the latest observation."""

    def __init__(self, run_dir: Path, name: str = "boxes3", track: str = "T1", edit: bool = True,
                 approval: Any = None, max_images: int = 2, loaded: Any = None, initial_view: bool = True,
                 registry: Any = None, ego_pose: Any = None, given: Any = None) -> None:
        self.store = SceneStore(loaded if loaded is not None else scene(name), seed=0)
        self.reg = registry or ToolRegistry.default(track, edit)
        kw: dict[str, Any] = {} if initial_view else {"initial_view": None}
        if ego_pose is not None:
            kw["ego_pose"] = ego_pose
        if given is not None:
            kw["given"] = given
        self.eng = Engine(self.store, Renderer(), self.reg, run_dir, track=track, edit=edit,
                          approval_policy=approval or AutoApprove(), image_policy=ImagePolicy(max_per_obs=max_images),
                          run_id="tools-test", clock=_Clock(), **kw)
        self.obs: Observation = self.eng.initial_observation("tools test")
        self.n = 0

    def act(self, tool: str, args: dict[str, Any] | None = None) -> Observation:
        self.n += 1
        self.obs = self.eng.execute({"protocol": "pch/1", "tool": tool,
                                     "args": args or {}}, actor="script")
        return self.obs

    def ok(self, tool: str, args: dict[str, Any] | None = None, status: str = "ok") -> Observation:
        o = self.act(tool, args)
        assert o.status == status, (tool, args, o.status, o.error)
        return o

    def err(self, tool: str, args: dict[str, Any] | None, code: str) -> Observation:
        o = self.act(tool, args)
        assert o.status == "error" and o.error is not None, (tool, args, o.status, o.result)
        assert o.error.code.value == code, (tool, args, o.error.code.value, o.error.message)
        assert not o.state_changed or code in ("INTERNAL",), (tool, "an error must not change state")
        return o

    # -- setup shortcuts (human commits)
    def sel(self, ids: Any, name: str = "s") -> str:
        res = self.eng.commit_human("selection.create", {"kind": "sel", "ids": [int(i) for i in ids], "name": name,
                                                         "provenance": {"tool": "test"}})
        assert res.ok, res.error
        return str(res.created[0])

    def bump(self) -> None:
        """A geometry edit (moves the far floor corner point and back is not needed): scene_rev + 1."""
        h = self.sel([0], "bump")
        res = self.eng.commit_human("points.transform", {"handle": h, "translate": [0.0, 0.0, 0.001]})
        assert res.ok, res.error

    def kill(self, ids: Any) -> str:
        """A selection whose points are all deleted (no active points). Bumps scene_rev."""
        h = self.sel(ids, "dead")
        assert self.eng.commit_human("points.delete", {"handle": h}).ok
        return h

    def top(self) -> str:
        """A fresh top-ortho render; returns its render id."""
        o = self.ok("view.preset", {"preset": "top", "projection": "ortho"})
        return str(o.images[0].render_id)

    def propose(self, scale: str = "fine") -> tuple[str, dict[int, str]]:
        o = self.ok("candidate.propose", {"scale": scale})
        img = o.images[0]
        return str(img.render_id), {int(k): str(v) for k, v in img.marks.items()}

    def preview(self) -> str:
        """A one-point preview from a pick at a foreground pixel of a fresh top render."""
        rid = self.top()
        ids = self.render_buffers(rid)["ids"]
        ys, xs = np.nonzero(ids >= 0)
        o = self.ok("select.pick", {"render_id": rid, "pixel": [int(xs[len(xs) // 2]), int(ys[len(ys) // 2])]})
        return str(o.created[0])

    def render_buffers(self, rid: str) -> dict[str, np.ndarray]:
        e = self.eng.renders[Handle.parse(rid)]
        out = {}
        for k in ("ids", "depth"):
            with np.load(self.eng.run_dir / e.paths[k]) as z:
                out[k] = z[k]
        return out

    def png(self, rid: str, variant: str) -> np.ndarray:
        from PIL import Image

        e = self.eng.renders[Handle.parse(rid)]
        return np.array(Image.open(self.eng.run_dir / e.paths[variant]).convert("RGB"))


class _Clock:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> float:
        self.n += 1
        return self.n / 1000.0
