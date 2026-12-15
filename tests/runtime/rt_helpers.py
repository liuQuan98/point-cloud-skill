"""Shared helpers for tests/runtime (fake engine construction, action builder, event log, test tools)."""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import (
    HANDLE_ARG_SCHEMA,
    Event,
    EventType,
    Observation,
    RenderRecord,
    ToolResult,
    ToolSpec,
)
from point_cloud_skill.runtime import Engine
from point_cloud_skill.runtime.approval import AskHuman, AutoApprove, AutoDeny
from point_cloud_skill.runtime.context import ToolContext
from point_cloud_skill.runtime.fakes import FakeRegistry, _CounterClock
from point_cloud_skill.testing.fakes import FakeRenderer, FakeScene, FakeStore, _preset_camera

ALL = frozenset({"T0", "T1", "T2"})


def spec(name: str, props: dict | None = None, required: tuple = (), effects: str = "read",
         tracks=ALL) -> ToolSpec:
    """A minimal ToolSpec for a test tool."""
    return ToolSpec(name=name, summary=name, semantics="", effects=effects, renders="never", cost="cheap",
                    tracks=tracks, errors=(),
                    args_schema={"type": "object", "properties": props or {}, "required": list(required),
                                 "additionalProperties": False})


def engine(run_dir, *, edit: bool = True, approval: str = "approve", timeout_s: float = 2.0,
           extra: dict[str, tuple[ToolSpec, Callable]] | None = None, **kw: Any) -> Engine:
    """Engine over FakeStore/FakeRenderer/FakeRegistry(+extra tools) with a deterministic clock."""
    policy = {"approve": AutoApprove(), "deny": AutoDeny(), "ask": AskHuman(timeout_s)}[approval]
    kw.setdefault("run_id", "test-run")
    kw.setdefault("clock", _CounterClock())
    return Engine(FakeStore(FakeScene()), FakeRenderer(), FakeRegistry(extra), run_dir, track=kw.pop("track", "T1"),
                  edit=edit, approval_policy=policy, **kw)


class Actor:
    """Builds action dicts ``{"tool", "args", "memo"?}`` (the engine assigns action IDs itself)."""

    def __init__(self, eng: Engine) -> None:
        self.eng = eng
        self.n = 0

    def act(self, tool: str, args: dict | None = None, memo: str | None = None) -> dict:
        self.n += 1
        d = {"tool": tool, "args": args or {}}
        if memo is not None:
            d["memo"] = memo
        return d

    def run(self, tool: str, args: dict | None = None, **kw: Any) -> Observation:
        return self.eng.execute(self.act(tool, args, **kw), actor="script")


class EventLog:
    """Lossless subscriber recording events; can wait for an event type (threaded tests)."""

    def __init__(self, eng: Engine | None = None) -> None:
        self.events: list[Event] = []
        self.cv = threading.Condition()
        self.hooks: dict[EventType, Callable[[Event], None]] = {}
        if eng is not None:
            eng.bus.subscribe(self, lossless=True)

    def __call__(self, ev: Event) -> None:
        with self.cv:
            self.events.append(ev)
            self.cv.notify_all()
        hook = self.hooks.get(ev.type)
        if hook is not None:
            hook(ev)

    def of(self, t: EventType | str) -> list[Event]:
        return [e for e in self.events if e.type == EventType(t)]

    def wait_for(self, t: EventType | str, timeout: float = 5.0) -> Event:
        with self.cv:
            ok = self.cv.wait_for(lambda: any(e.type == EventType(t) for e in self.events), timeout)
        assert ok, f"no {t} event within {timeout}s"
        return self.of(t)[-1]


def gated_tool(started: threading.Event, proceed: threading.Event, kind: str = "points.delete",
               payload: Callable[[dict], dict] | None = None):
    """A tool that signals ``started``, waits for ``proceed`` (<= 5 s), then submits one command."""
    def fn(args: dict, ctx: ToolContext) -> ToolResult:
        started.set()
        assert proceed.wait(5.0)
        res = ctx.submit(kind, payload(args) if payload else {"handle": args["handle"]})
        return ToolResult("ok", data={"rev": res.new_rev}, state_changed=True)
    return fn


def multi_view_tool(args: dict, ctx: ToolContext) -> ToolResult:
    """Registers one render with clean, marked and highlight images (ImagePolicy test)."""
    n_active = int(np.asarray(ctx.state.active).sum())
    cam = _preset_camera("top", "ortho", _box(ctx))
    rec, images = ctx.renderer.render(ctx.state, cam, None)
    images = dict(images)
    images["marked"] = images["rgb"].copy()
    images["highlight"] = images["rgb"].copy()
    rec = ctx.register_render(rec, images, show=["clean", "highlight", "marked"])
    return ToolResult("ok", data={"n": n_active}, renders=[rec])


def _box(ctx: ToolContext):
    from point_cloud_skill.contracts import Box

    pts = np.asarray(ctx.state.xyz)[np.asarray(ctx.state.active)]
    return Box(tuple(pts.min(0)), tuple(pts.max(0)))


def propose_tool(args: dict, ctx: ToolContext) -> ToolResult:
    """Registers a proposal set with the three fake boxes as candidates 1..3 and a marked render."""
    scene = ctx.state
    cands = {k + 1: scene.box_ids(k) for k in range(3)}
    ps = ctx.register_proposal_set(cands, cache_key="fake", meta={"algorithm": "fake-boxes"})
    ctx.set_view(proposal_set=ps)
    cam = _preset_camera("top", "ortho", _box(ctx))
    rec, images = ctx.renderer.render(ctx.state, cam, None, marks={k: ps_c(ps, k) for k in cands}, proposal_set=ps)
    images = dict(images)
    images["marked"] = images["rgb"].copy()
    rec = ctx.register_render(rec, images, show=["marked"])
    return ToolResult("ok", data={"proposal_set": str(ps), "n_candidates": 3}, created=[ps], renders=[rec])


def ps_c(ps, k):
    from point_cloud_skill.contracts import Handle

    return Handle("ps", ps.n, "c", k)


def bare_render_tool(args: dict, ctx: ToolContext) -> ToolResult:
    """Returns a RenderRecord without registering it (render_id None, a pre-existing variant path)."""
    cam = _preset_camera("top", "ortho", _box(ctx))
    rec = RenderRecord(render_id=None, scene_rev=ctx.state.rev, camera=cam, point_size_px=2.0,
                       background=(0.5, 0.5, 0.5), color_mode="rgb", variants={"clean": "renders/external.png"})
    return ToolResult("ok", renders=[rec])


H = HANDLE_ARG_SCHEMA
