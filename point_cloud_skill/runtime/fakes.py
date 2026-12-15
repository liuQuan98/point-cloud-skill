"""A ToolContext-based fake tool registry over the test fakes, so the engine can run end to end without the real tools.

Used by ``tests/runtime`` and available to the CLI (``pch manual`` headless with fakes) and the agent loop (mock
episodes). Payload formats follow :class:`point_cloud_skill.testing.fakes.FakeStore` (fake-only; :mod:`point_cloud_skill.scene.store`
owns the real ones). Tools: ``view.preset``, ``select.pick``, ``select.save``, ``edit.delete``, ``edit.undo``,
``answer.final``. Extra tools (e.g. a slow tool for cancellation tests) can be added with ``extra_tools``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import (
    HANDLE_ARG_SCHEMA,
    Box,
    ErrorCode,
    ErrorInfo,
    Handle,
    ToolResult,
    ToolSpec,
)
from point_cloud_skill.runtime.context import ToolContext
from point_cloud_skill.testing.fakes import FAKE_TOOL_SPECS, FakeRenderer, FakeScene, FakeStore, _preset_camera

ToolFn = Callable[[dict[str, Any], ToolContext], ToolResult]

#: Specs of the extra fake tools.
EXTRA_FAKE_SPECS: dict[str, ToolSpec] = {
    "select.save": ToolSpec(
        name="select.save", summary="Persists a preview or candidate as sel:n (obj:n with a label).",
        semantics="With label it becomes obj:n.",
        args_schema={"type": "object", "properties": {
            "source": HANDLE_ARG_SCHEMA, "name": {"type": "string", "minLength": 1, "maxLength": 80},
            "label": {"type": "string", "minLength": 1, "maxLength": 80},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["source", "name"], "additionalProperties": False},
        effects="selection", renders="never", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_PROPOSAL", "STALE_STATE")),
    "edit.delete": ToolSpec(
        name="edit.delete", summary="Deactivates the points of a saved selection (undoable).",
        semantics="Needs approval. Atomic.",
        args_schema={"type": "object", "properties": {"handle": HANDLE_ARG_SCHEMA}, "required": ["handle"],
                     "additionalProperties": False},
        effects="destructive", renders="never", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("UNKNOWN_HANDLE", "APPROVAL_DENIED", "APPROVAL_REQUIRED", "STALE_STATE", "CANCELLED")),
    "edit.undo": ToolSpec(
        name="edit.undo", summary="Reverts the last edit.", semantics="Increments scene_rev for geometry edits.",
        args_schema={"type": "object", "properties": {}, "additionalProperties": False},
        effects="destructive", renders="never", cost="cheap", tracks=frozenset({"T0", "T1", "T2"}),
        errors=("PRECONDITION_FAILED",)),
}

FAKE_REGISTRY_SPECS: dict[str, ToolSpec] = {**FAKE_TOOL_SPECS, **EXTRA_FAKE_SPECS}


def _err(code: ErrorCode, message: str, retryable: bool = True, suggested: list[str] | None = None) -> ToolResult:
    return ToolResult("error", error=ErrorInfo(code, message, retryable, list(suggested or [])))


def _bbox(state: Any, ids: np.ndarray | None) -> Box | None:
    mask = np.asarray(state.active).copy()
    if ids is not None:
        sub = np.zeros_like(mask)
        sub[np.asarray(ids, dtype=np.int64)] = True
        mask &= sub
    if not mask.any():
        return None
    pts = np.asarray(state.xyz)[mask]
    return Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))


class FakeRegistry:
    """``ToolRegistryLike`` over FakeStore/FakeRenderer. ``specs()`` returns every spec (the engine gates by
    track and edit flag)."""

    def __init__(self, extra_tools: dict[str, tuple[ToolSpec, ToolFn]] | None = None) -> None:
        self._specs: dict[str, ToolSpec] = dict(FAKE_REGISTRY_SPECS)
        self._fns: dict[str, ToolFn] = {
            "view.preset": self._view_preset, "select.pick": self._select_pick, "select.save": self._select_save,
            "edit.delete": self._edit_delete, "edit.undo": self._edit_undo, "answer.final": self._answer_final,
        }
        for name, (spec, fn) in (extra_tools or {}).items():
            self._specs[name] = spec
            self._fns[name] = fn
        self.calls: list[str] = []

    def specs(self) -> dict[str, ToolSpec]:
        """All specs ``{name: ToolSpec}``."""
        return dict(self._specs)

    def call(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Run tool ``name`` (args already validated by the engine)."""
        self.calls.append(name)
        return self._fns[name](args, ctx)

    # -- tools
    @staticmethod
    def _view_preset(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        preset = args["preset"]
        projection = args.get("projection", "ortho" if preset == "top" else "perspective")
        focus = args.get("focus")
        if isinstance(focus, str):
            box = _bbox(ctx.state, ctx.membership(focus))
        elif focus is not None:
            r = float(args.get("radius_m", 1.0))
            c = np.array(focus, dtype=float)
            box = Box(tuple(c - r), tuple(c + r))
        else:
            box = _bbox(ctx.state, None)
        if box is None:
            return ToolResult("empty", data={"reason": "no active points in focus"})
        camera = _preset_camera(preset, projection, box)
        rec, images = ctx.renderer.render(ctx.state, camera, None,
                                          proposal_set=ctx.view.proposal_set)
        ctx.set_view(camera=camera)
        wanted = args.get("variants") or (["marked"] if ctx.view.proposal_set is not None else ["clean"])
        show = [v for v in wanted if v == "clean"] or ["clean"]  # the fake renderer draws no marks
        if len(set(wanted)) > ctx.images_allowed:
            return _err(ErrorCode.BUDGET_EXHAUSTED, "not enough images left for the requested variants")
        rec = ctx.register_render(rec, images, show=show)
        return ToolResult("ok", data={"render_id": str(rec.render_id), "preset": preset, "projection": projection},
                          renders=[rec])

    @staticmethod
    def _select_pick(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        entry = ctx.render(args["render_id"])
        assert entry.images is not None
        try:
            res = FakeRenderer.pick(ctx.state, entry.record, entry.images["ids"], entry.images["depth"],
                                    tuple(args["pixel"]), args.get("radius_px", 0))
        except ValueError as e:
            return _err(ErrorCode.INVALID_ARGS, str(e))
        if res.status == "miss":
            return ToolResult("empty", data={"render_id": args["render_id"], "pixel": list(args["pixel"])})
        prev = ctx.add_preview([res.point_id], {"tool": "select.pick", "args": args,
                                                "render_ids": [args["render_id"]]})
        return ToolResult("ok", data={"preview": str(prev), "pick_status": res.status, "n_total": 1,
                                      "n_active": 1}, created=[prev])

    @staticmethod
    def _select_save(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ids = ctx.membership(args["source"])
        kind = "obj" if "label" in args else "sel"
        payload: dict[str, Any] = {"kind": kind, "ids": [int(i) for i in ids], "name": args["name"],
                                   "provenance": {"tool": "select.save", "args": args, "action_id": ctx.action_id,
                                                  "render_ids": []}}
        if kind == "obj":
            payload.update(label=args["label"], confidence=float(args.get("confidence", 0.5)), evidence=[])
        res = ctx.submit("selection.create", payload)
        h = res.created[0]
        active = np.asarray(ctx.state.active)
        return ToolResult("ok", data={"saved": str(h), "n_total": int(len(ids)),
                                      "n_active": int(active[ids].sum()) if len(ids) else 0},
                          created=list(res.created), state_changed=True)

    @staticmethod
    def _edit_delete(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        h = Handle.parse(args["handle"])
        if h.kind not in ("sel", "obj"):
            return _err(ErrorCode.UNKNOWN_HANDLE, f"{h}: edit.delete takes a sel/obj handle")
        ctx.membership(h)
        res = ctx.submit("points.delete", {"handle": str(h)})
        return ToolResult("ok", data={"deleted": str(h), "scene_rev": res.new_rev,
                                      "affected_selections": [str(a) for a in res.affected_selections]},
                          state_changed=True)

    @staticmethod
    def _edit_undo(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        res = ctx.submit("undo", {})
        return ToolResult("ok", data={"scene_rev": res.new_rev}, state_changed=True)

    @staticmethod
    def _answer_final(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        for g in args["grounding"]:
            h = Handle.parse(g["handle"])
            if h.kind not in ("sel", "obj"):
                return _err(ErrorCode.PRECONDITION_FAILED, f"{h}: previews and candidates must be saved first",
                            suggested=["select.save"])
            ctx.membership(h)
        return ToolResult("ok", data={"final": True, "abstain": bool(args.get("abstain", False))})


def make_fake_engine(run_dir: str | Path, track: str = "T1", edit: bool = False, approval: str = "deny",
                     approval_timeout_s: float = 5.0, seed: int = 0, run_id: str = "fake-run",
                     clock: Callable[[], float] | None = None, **kwargs: Any):
    """A picklable factory: Engine over FakeStore(FakeScene(seed)), FakeRenderer and :class:`FakeRegistry`.

    ``approval`` is ``"approve"``, ``"deny"`` or ``"ask"`` (AskHuman with ``approval_timeout_s``). ``clock``
    defaults to a deterministic counter (0.0, 0.001, ...), so transcripts are reproducible.
    """
    from point_cloud_skill.runtime.approval import AskHuman, AutoApprove, AutoDeny
    from point_cloud_skill.runtime.engine import Engine

    policy = {"approve": AutoApprove(), "deny": AutoDeny(), "ask": AskHuman(approval_timeout_s)}[approval]
    if clock is None:
        clock = _CounterClock()
    return Engine(FakeStore(FakeScene(seed=seed)), FakeRenderer(), FakeRegistry(), Path(run_dir), track=track,
                  edit=edit, approval_policy=policy, run_id=run_id, clock=clock, seed=seed, **kwargs)


class _CounterClock:
    """Deterministic clock: 0.0, 0.001, 0.002, ... seconds."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> float:
        t = self.n / 1000.0
        self.n += 1
        return t
