"""Observation builder pieces.

- :class:`ImagePolicy`: render size, variant order, and an optional ``max_per_obs`` cap (default None: every
  attachment is shown).
- :func:`select_images`: attachments -> ``ImageRef`` list.
- :func:`build_ledger`: the compact ledger (persistent ``sel``/``obj`` handles with counts, box and validity,
  plus memos). The full compact ledger is sent every time: it is small and survives image eviction.
- :func:`scene_card`: the ``o:0`` scene card.
- :class:`RepeatedFailureDetector`: the same tool, args and error code twice in a row.
- :func:`default_camera`: a top orthographic framing of the active points, used before any view tool ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from point_cloud_skill.contracts import (
    Box,
    Budget,
    Camera,
    Handle,
    ImageRef,
    Ledger,
    LedgerEntry,
    Memo,
    RenderRecord,
    SceneState,
    canonical_json,
)
#: Order in which variants win a slot when an action attached more images than the policy allows.
VARIANT_PRIORITY: tuple[str, ...] = ("marked", "highlight", "before", "after", "clean")

#: Budget used when no budget hook is installed (manual mode). Large sentinel values; the agent loop installs a real
#: hook.
UNLIMITED_BUDGET = Budget(requests_left=9999, images_left=None, must_finalize=False, warn=None)

FRAMES: tuple[str, ...] = ("world", "camera:r:n", "ego")


@dataclass(frozen=True)
class ImagePolicy:
    """Render size ``(width, height)`` in pixels and the variant order. ``max_per_obs``: None (default: no harness
    image limit) or an explicit cap for cost-controlled callers."""

    max_per_obs: int | None = None
    size: tuple[int, int] = (640, 478)
    priority: tuple[str, ...] = VARIANT_PRIORITY

    def __post_init__(self) -> None:
        if self.max_per_obs is not None and (isinstance(self.max_per_obs, bool) or self.max_per_obs < 0):
            raise ValueError("max_per_obs must be None or an int >= 0")

    def to_dict(self) -> dict[str, Any]:
        """Scene-card form ``{size}`` (plus ``max_per_obs`` when a cap is set)."""
        d: dict[str, Any] = {"size": [int(self.size[0]), int(self.size[1])]}
        if self.max_per_obs is not None:
            d["max_per_obs"] = self.max_per_obs
        return d


def select_images(attachments: Iterable[tuple[Handle, str]], records: Mapping[Handle, RenderRecord],
                  policy: ImagePolicy, limit: int | None = None) -> list[ImageRef]:
    """Pick the attachments ``(render_id, variant)`` (deduplicated; at most ``min(policy.max_per_obs, limit)`` when
    either is set), ordered by ``policy.priority`` (stable), and turn them into ``ImageRef`` with ``index`` 1, 2, ..."""
    caps = [c for c in (policy.max_per_obs, limit) if c is not None]
    cap = max(0, min(caps)) if caps else None
    rank = {v: i for i, v in enumerate(policy.priority)}
    uniq: list[tuple[Handle, str]] = []
    for a in attachments:
        if a not in uniq:
            uniq.append(a)
    ordered = sorted(enumerate(uniq), key=lambda t: (rank.get(t[1][1], len(rank)), t[0]))
    out = []
    for _, (rid, variant) in ordered[:cap]:
        rec = records[rid]
        out.append(ImageRef(index=len(out) + 1, render_id=rid, variant=variant, width=rec.camera.width,
                            height=rec.camera.height, scene_rev=rec.scene_rev, projection=rec.camera.projection,
                            camera=rec.camera, marks=dict(rec.marks)))
    return out


def _bbox(xyz: np.ndarray, ids: np.ndarray) -> Box | None:
    if ids.size == 0:
        return None
    pts = xyz[ids]
    return Box(tuple(float(v) for v in pts.min(axis=0)), tuple(float(v) for v in pts.max(axis=0)))


def ledger_entry(state: SceneState, sel: Any) -> LedgerEntry:
    """Counts and world AABB of the active part of a ``Selection``."""
    ids = np.asarray(sel.ids, dtype=np.int64)
    active = np.asarray(state.active)
    ids_active = ids[active[ids]] if ids.size else ids
    return LedgerEntry(name=sel.name, n_active=int(ids_active.size), n_total=int(ids.size),
                       bbox=_bbox(np.asarray(state.xyz), ids_active), valid=True)


def build_ledger(state: SceneState, memos: list[Memo], removed: Mapping[Handle, str] | None = None,
                 max_memos: int = 20) -> Ledger:
    """Compact ledger: every current ``sel``/``obj`` handle, plus handles that were deleted (``valid: false``,
    zero counts) so the agent learns they are gone, plus the last ``max_memos`` memos."""
    handles: dict[Handle, LedgerEntry] = {}
    for table in (state.selections, state.objects):
        for h, sel in table.items():
            handles[h] = ledger_entry(state, sel)
    for h, name in (removed or {}).items():
        if h not in handles:
            handles[h] = LedgerEntry(name=name, n_active=0, n_total=0, bbox=None, valid=False)
    return Ledger(handles=handles, memos=list(memos[-max_memos:]) if max_memos else [])


def active_extent(state: SceneState) -> Box:
    """World AABB of the active points (a unit box at the origin if none are active)."""
    active = np.asarray(state.active)
    if not active.any():
        return Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    pts = np.asarray(state.xyz)[active]
    return Box(tuple(float(v) for v in pts.min(axis=0)), tuple(float(v) for v in pts.max(axis=0)))


def default_camera(state: SceneState, policy: ImagePolicy) -> Camera:
    """Top orthographic camera framing the active points (+X right, +Y up in the image), in ``world``."""
    ext = active_extent(state)
    lo, hi = np.array(ext.min), np.array(ext.max)
    c = (lo + hi) / 2.0
    w, h = policy.size
    span = max(float(hi[1] - lo[1]), float(hi[0] - lo[0]) * h / max(w, 1), 0.2) * 1.05
    eye = (float(c[0]), float(c[1]), float(hi[2] + max(span, 1.0) * 2.0))
    return Camera("ortho", eye, (float(c[0]), float(c[1]), float(c[2])), (0.0, 1.0, 0.0), None,
                  round(span, 6), width=int(w), height=int(h))


def scene_card(state: SceneState, *, adapter: str, track: str, edit: bool, tools_enabled: list[str],
               policy: ImagePolicy, budget: dict[str, Any], max_per_batch: int | None = None) -> dict[str, Any]:
    """The ``o:0`` scene card. ``extent`` covers the active points. ``max_per_batch``
    (runs with action batches and an explicit batch image cap): that cap, as ``image_policy`` ``max_per_batch``
    (none by default)."""
    images = policy.to_dict()
    if max_per_batch is not None:
        images["max_per_batch"] = int(max_per_batch)
    return {
        "scene_id": state.scene_id,
        "adapter": adapter,
        "units": "m",
        "up": "+Z",
        "extent": active_extent(state).to_dict(),
        "n_points": int(np.asarray(state.active).sum()),
        "frames": list(FRAMES),
        "track": track,
        "edit": bool(edit),
        "tools_enabled": list(tools_enabled),
        "image_policy": images,
        "budget": dict(budget),
    }


@dataclass
class RepeatedFailureDetector:
    """Detects two consecutive failures with the same tool, args and error code. Any other outcome resets it."""

    last: tuple[str, str, str] | None = None
    history: list[tuple[str, str, str]] = field(default_factory=list)

    @staticmethod
    def key(tool: str | None, args: Any, code: str) -> tuple[str, str, str]:
        """Canonical key; ``args`` is a dict, or raw text for text-stage failures."""
        try:
            a = canonical_json(args) if not isinstance(args, str) else "raw:" + args
        except (TypeError, ValueError):
            a = repr(args)
        return (tool or "", a, code)

    def record(self, key: tuple[str, str, str] | None) -> bool:
        """Record an outcome (None for a success). Returns True when ``key`` repeats the previous failure."""
        repeated = key is not None and key == self.last
        self.last = key
        return repeated


BudgetHook = Callable[[Any], Budget]
