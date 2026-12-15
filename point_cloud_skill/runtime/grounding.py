"""Lenient ``answer.final`` grounding.

Interactive runs keep the strict rule: one unknown, expired or stale grounding handle rejects the whole answer.
With the engine option ``grounding_lenient`` (benchmark runs) the engine first drops such handles, lists them in the
action's result as ``grounding_dropped: [{"handle", "reason"}]`` and accepts the answer with the rest. A handle is
dropped when it is not a handle, not a selection / preview / candidate, fails the resolver (unknown, expired,
stale) or has no active points.

``grounding_scored`` (tasks scored on the grounding: referring segmentation) adds one exception: an answer whose
grounding was non-empty but is all invalid is rejected (``UNKNOWN_HANDLE``, retryable), unless it is the episode's
last allowed request, where it is accepted with an empty grounding. An answer sent with an empty grounding is never
affected (that is a legitimate "no object" answer).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import ActionEnvelope, ErrorCode, Handle, HandleError
from point_cloud_skill.runtime.errors import ProtocolError
from point_cloud_skill.runtime.protocol import ResolveContext, resolve_handle

#: Grounding kinds ``answer.final`` accepts (a preview or candidate is saved as ``sel:n`` first).
GROUNDING_KINDS = ("sel", "obj", "prev")
#: ``limitations`` filled in when every grounding handle was dropped and the answer gave none (``answer.final``
#: needs a reason for an empty grounding).
DROPPED_LIMITATIONS = "the grounding handles were invalid and were dropped"


def grounding_problem(raw: Any, ctx: ResolveContext, active_ids: Callable[[Handle], np.ndarray | None]) -> str | None:
    """Why grounding handle ``raw`` is unusable, or None. ``active_ids(h)``: the active point IDs of a resolvable
    selection, preview or candidate (None when unknown)."""
    try:
        h = Handle.parse(raw) if isinstance(raw, str) else None
    except HandleError:
        h = None
    if h is None:
        return "not a handle"
    if h.kind not in GROUNDING_KINDS and not (h.kind == "ps" and h.is_candidate):
        return f"{h} is not a selection, preview or candidate"
    try:
        resolve_handle(h, ctx)
    except ProtocolError as e:
        return e.message
    ids = active_ids(h)
    if ids is None:
        return f"unknown handle {h}"
    if ids.size == 0:
        return f"{h} has no active points"
    return None


def lenient_grounding(env: ActionEnvelope, ctx: ResolveContext,
                      active_ids: Callable[[Handle], np.ndarray | None], *, scored: bool = False,
                      last_request: bool = False) -> tuple[ActionEnvelope, list[dict[str, Any]], ProtocolError | None]:
    """``(envelope with the valid grounding, dropped entries, refusal)`` for one ``answer.final`` (module docstring).
    Malformed args (grounding not a list, an entry not an object) are left to the validator unchanged."""
    grounding = env.args.get("grounding")
    if not isinstance(grounding, list) or not all(isinstance(g, dict) for g in grounding):
        return env, [], None
    keep: list[Any] = []
    dropped: list[dict[str, Any]] = []
    for g in grounding:
        reason = grounding_problem(g.get("handle"), ctx, active_ids)
        if reason is None:
            keep.append(g)
        else:
            dropped.append({"handle": g.get("handle"), "reason": reason})
    if not dropped:
        return env, [], None
    if scored and not keep and not last_request:
        return env, dropped, ProtocolError(
            ErrorCode.UNKNOWN_HANDLE, "resolve",
            "every grounding handle is invalid (" + "; ".join(f"{d['handle']}: {d['reason']}" for d in dropped)
            + "); this task is scored on the grounding: select the object again and answer with a valid handle",
            suggested_tools=["select.save"])
    args = dict(env.args, grounding=keep)
    if not keep and isinstance(args.get("limitations"), str) and not args["limitations"].strip():
        args["limitations"] = DROPPED_LIMITATIONS
    return replace(env, args=args), dropped, None


__all__ = ["DROPPED_LIMITATIONS", "GROUNDING_KINDS", "grounding_problem", "lenient_grounding"]
