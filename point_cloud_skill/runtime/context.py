"""``ToolContext``: everything a tool may touch while it runs, plus the engine-owned registries.

Tools receive one :class:`ToolContext` per action. They read ``ctx.state`` and never mutate arrays; every
scene mutation goes through :meth:`ToolContext.submit`, which applies approval, cancellation and revision checks
and commits through the store (the single writer). Renders, previews and proposal sets are registered through
the context so the engine assigns their handles (``r:n``, ``prev:n``, ``ps:n``) and can check freshness.
``sel``/``obj`` handles come from the store's ``CommitResult.created``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

from point_cloud_skill.contracts import (
    ArtifactRef,
    Box,
    Camera,
    CommitResult,
    CutawaySpec,
    ErrorCode,
    ErrorInfo,
    Handle,
    HandleError,
    Ledger,
    RenderRecord,
    SceneState,
    ToolWarning,
    ViewState,
)
from point_cloud_skill.contracts.wire import IMAGE_VARIANTS
from point_cloud_skill.runtime.errors import ActionAborted

if TYPE_CHECKING:  # pragma: no cover
    from point_cloud_skill.runtime.engine import Engine

_UNSET: Any = object()


# ----------------------------------------------------------------------------------------------------------------
# Registry entries


@dataclass
class RenderEntry:
    """One registered render. ``paths`` maps variant names (and ``ids``/``depth``) to run-relative files.
    ``images`` holds in-memory buffers (``ids``, ``depth``, image variants); it may be None after eviction, in
    which case :meth:`ToolContext.render` reloads ``ids``/``depth`` from disk."""

    record: RenderRecord
    paths: dict[str, str]
    images: dict[str, np.ndarray] | None
    action_id: str | None


@dataclass
class PreviewEntry:
    """An uncommitted membership (``prev:n``): sorted unique point IDs, bound to ``scene_rev`` and expiring 3
    observations after creation (``created_at_obs``: the number of the latest observation when it was made)."""

    handle: Handle
    ids: np.ndarray
    scene_rev: int
    created_at_obs: int
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProposalSetEntry:
    """An immutable proposal set (``ps:n``). ``candidates`` maps candidate number ``k >= 1`` to sorted point IDs;
    ``meta`` is free JSON (algorithm, parents/children links, params); ``cache_key`` is
    ``sha256(geometry_fingerprint, algorithm, version, params, seed)``."""

    handle: Handle
    scene_rev: int
    geometry_fingerprint: str
    candidates: dict[int, np.ndarray]
    cache_key: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    action_id: str | None = None


@dataclass
class Hint:
    """A human hint: resolved point IDs plus the view they were made in.

    ``view_record`` is a ``RenderRecord.to_dict()`` (or at least ``{"camera": ..., "scene_rev": ...}``); the engine
    adds ``scene_rev`` if missing so the hint stays bound to its view. Point IDs are written to
    ``artifacts/hint_<n>.npy``; only the path, count and centroid reach the agent.
    """

    point_ids: np.ndarray
    view_record: dict[str, Any]


def _sorted_ids(ids: Any) -> np.ndarray:
    a = np.unique(np.asarray(ids, dtype=np.int64).reshape(-1))
    a.flags.writeable = False
    return a


def membership_hash(ids: np.ndarray) -> str:
    """sha256 of the sorted int64 point IDs (little-endian bytes)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()


class ProposalCache:
    """In-memory proposal cache keyed by ``sha256(geometry_fingerprint, algorithm, version, params, seed)``.
    Stored memberships carry their hashes; a mismatch on read is an error, never a
    silent recompute."""

    def __init__(self) -> None:
        self._d: dict[str, dict[int, tuple[np.ndarray, str]]] = {}

    def get(self, key: str) -> dict[int, np.ndarray] | None:
        """Candidates for ``key`` or None. Raises ``ActionAborted(INTERNAL)`` on a hash mismatch."""
        hit = self._d.get(key)
        if hit is None:
            return None
        out = {}
        for k, (ids, h) in hit.items():
            if membership_hash(ids) != h:
                raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, f"proposal cache {key[:12]}: candidate {k} "
                                                                  f"membership hash mismatch"))
            out[k] = ids
        return out

    def put(self, key: str, candidates: dict[int, np.ndarray]) -> None:
        """Store ``candidates`` (copied, sorted) under ``key``."""
        self._d[key] = {int(k): (_sorted_ids(v), membership_hash(_sorted_ids(v))) for k, v in candidates.items()}

    def __contains__(self, key: str) -> bool:
        return key in self._d


# ----------------------------------------------------------------------------------------------------------------
# Per-action scope (collected by the engine while a tool runs)


@dataclass
class ActionScope:
    """What one action produced, gathered for the observation and events."""

    action_id: str | None
    actor: str
    tool: str | None
    action_index: int
    base_rev: int
    attachments: list[tuple[Handle, str]] = field(default_factory=list)
    renders: list[Handle] = field(default_factory=list)
    created: list[Handle] = field(default_factory=list)
    commits: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[ArtifactRef] = field(default_factory=list)
    warnings: list[ToolWarning] = field(default_factory=list)
    state_changed: bool = False


# ----------------------------------------------------------------------------------------------------------------
# ToolContext


class ToolContext:
    """Handed to ``ToolRegistry.call(name, args, ctx)``. Valid only during that call.

    Attributes (read-only for tools):

    - ``state``: :class:`SceneState` at dispatch (``state.rev`` is the action's base ``scene_rev``);
    - ``renderer``: the engine's renderer (opaque; :class:`point_cloud_skill.render.Renderer` in production);
    - ``run_dir``: run directory (``Path``); ``cancel_token``: :class:`~point_cloud_skill.runtime.state.CancelToken`;
    - ``action_id``, ``actor`` (``"agent"|"human"|"script"``), ``tool``, ``track``, ``edit``;
    - ``proposal_cache``: :class:`ProposalCache`; ``image_policy``: :class:`~point_cloud_skill.runtime.observe.ImagePolicy`;
    - ``mark_permutation_seed``: the engine option (None, or the seed of the shown mark-number
      permutation);
    - ``ego_pose`` and ``given``: the run's observer pose and given selection.
    """

    def __init__(self, engine: "Engine", scope: ActionScope) -> None:
        self._eng = engine
        self._scope = scope
        self.state: SceneState = engine.store.state
        self.renderer = engine.renderer
        self.run_dir: Path = engine.run_dir
        self.cancel_token = engine.cancel_token
        self.action_id = scope.action_id
        self.actor = scope.actor
        self.tool = scope.tool
        self.track = engine.track
        self.edit = engine.edit
        self.proposal_cache: ProposalCache = engine.proposal_cache
        self.image_policy = engine.image_policy
        self.mark_permutation_seed: int | None = getattr(engine, "mark_permutation_seed", None)
        #: The run's observer pose (``point_cloud_skill.runtime.task_inputs.EgoPose``) or None.
        self.ego_pose = getattr(engine, "ego_pose", None)
        g, gh = getattr(engine, "given", None), getattr(engine, "given_handle", None)
        #: ``(handle, sorted point IDs, label)`` of the task's given selection once committed, else None.
        self.given: tuple[Handle, np.ndarray, str] | None = None if g is None or gh is None else (gh, g.ids, g.label)

    # -- read-only views
    @property
    def ledger(self) -> Ledger:
        """The compact ledger (persistent handles + memos) as the agent sees it."""
        return self._eng.ledger

    @property
    def view(self) -> ViewState:
        """The **agent** view state (camera, crop, cutaway, active proposal set)."""
        return self._eng.view

    @property
    def images_allowed(self) -> int:
        """How many images this observation may still carry (policy cap, and the budget hook's
        ``images_left``). A render-producing tool asked for more views than this should return an error
        (``BUDGET_EXHAUSTED``) instead of silently dropping views."""
        return self._eng._images_allowed(self._scope)

    def check_cancel(self) -> None:
        """Raise ``Cancelled`` if cancellation was requested (long tools should call this between steps)."""
        self.cancel_token.raise_if_cancelled()

    def warn(self, code: str, message: str = "") -> None:
        """Attach a warning (closed code set) to this action's observation."""
        self._scope.warnings.append(ToolWarning(code, message))

    # -- view state
    def set_view(self, camera: Camera | None = _UNSET, crop: Box | None = _UNSET,
                 cutaway: CutawaySpec | None = _UNSET, proposal_set: Handle | None = _UNSET) -> ViewState:
        """Update the agent view state; unspecified fields keep their value. Emits ``view_changed`` when
        something changed. ``camera`` may not be set to None."""
        return self._eng._set_view(camera=camera, crop=crop, cutaway=cutaway, proposal_set=proposal_set,
                                   action_id=self.action_id)

    # -- renders
    def register_render(self, record: RenderRecord, images: dict[str, np.ndarray],
                        show: Iterable[str] = ("clean",)) -> RenderRecord:
        """Assign ``r:n`` to a render, persist it and return the final record (with ``render_id`` and
        ``variants`` paths filled in).

        ``images``: ``"rgb"`` (= the clean image) and/or any of ``clean|marked|highlight|before|after`` as
        ``uint8[H, W, 3]``, plus ``"ids"`` (``int64[H, W]``) and ``"depth"`` (``float32[H, W]``) for picking.
        Every image variant is written as PNG, ``ids``/``depth`` as ``.npz``. ``show`` lists the variants
        attached to this action's observation (subject to :class:`ImagePolicy`). ``record.render_id`` may be
        None; any value given is replaced.
        """
        return self._eng._register_render(record, images, tuple(show), self._scope)

    def render(self, h: Handle | str) -> RenderEntry:
        """The registered render ``h`` with ``ids``/``depth`` buffers loaded. Raises ``ActionAborted``
        (``UNKNOWN_HANDLE``/``STALE_RENDER``) if unknown or stale."""
        return self._eng._get_render(_handle(h), check_fresh=True)

    def render_handles(self) -> list[Handle]:
        """Every render registered so far (fresh or stale), ascending."""
        with self._eng._lock:
            return sorted(self._eng.renders)

    def resolve_marks(self, render_id: Handle | str, marks: Iterable[int]) -> list[Handle]:
        """Mark aliases of ``render_id`` -> candidate handles. ``UNKNOWN_HANDLE`` for an alias not shown there."""
        entry = self._eng._get_render(_handle(render_id), check_fresh=True)
        out = []
        for m in marks:
            if m not in entry.record.marks:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"mark {m} is not shown in "
                                                                        f"{entry.record.render_id}", True))
            out.append(entry.record.marks[m])
        return out

    # -- previews and proposals
    def add_preview(self, ids: Any, provenance: dict[str, Any] | None = None) -> Handle:
        """Register an uncommitted membership; returns a fresh ``prev:n`` (bound to the current ``scene_rev``)."""
        return self._eng._add_preview(ids, provenance or {}, self._scope)

    def register_proposal_set(self, candidates: dict[int, Any], cache_key: str | None = None,
                              meta: dict[str, Any] | None = None) -> Handle:
        """Register an immutable proposal set; returns ``ps:n``. Candidate numbers must be ints ``>= 1``."""
        return self._eng._register_proposal_set(candidates, cache_key, meta or {}, self._scope)

    def proposal_set(self, h: Handle | str) -> ProposalSetEntry:
        """The proposal set ``ps:n`` (or the parent of ``ps:n/c:k``). ``UNKNOWN_HANDLE``/``STALE_PROPOSAL``."""
        return self._eng._get_proposal_set(_handle(h), check_fresh=True)

    @property
    def current_state(self) -> SceneState:
        """The store's state *now* (``state`` is the state at dispatch). Edit tools use it after their own commit."""
        return self._eng.store.state

    @property
    def undo_top(self) -> tuple[bool, str | None]:
        """``(known, kind)``: kind of the command the next ``undo`` would revert (None if nothing). ``known`` is
        False when the store cannot say (stores without ``undo_top_kind``, e.g. test fakes)."""
        store = self._eng.store
        if not hasattr(type(store), "undo_top_kind"):
            return False, None
        return True, store.undo_top_kind

    def membership(self, h: Handle | str) -> np.ndarray:
        """Sorted point IDs of ``sel:n``/``obj:n`` (store), ``prev:n`` or ``ps:n/c:k``. Raises ``ActionAborted``
        for unknown or stale handles. Callers intersect with ``state.active`` when they need active points."""
        return self._eng._membership(_handle(h), self._scope)

    # -- mutation
    def submit(self, kind: str, payload: dict[str, Any]) -> CommitResult:
        """Commit one command through the store. The engine sets ``expected_rev`` (the action's base
        ``scene_rev``, advanced by this action's own geometry commits), so a late result never applies to a
        newer revision.

        Destructive kinds (``points.transform``, ``points.delete``) first go through approval. Cancellation is
        checked immediately before the commit. On any failure (``CANCELLED``, ``APPROVAL_DENIED``,
        ``APPROVAL_REQUIRED``, ``STALE_STATE``, the store's ``PRECONDITION_FAILED``...) this raises
        :class:`ActionAborted` and nothing was committed by this call. Returns the successful ``CommitResult``.
        """
        return self._eng._submit(kind, payload, self._scope)

    def write_artifact(self, name: str, data: Any, kind: str) -> ArtifactRef:
        """Write ``artifacts/<name>``: ``np.ndarray`` -> ``.npy``, ``dict``/``list`` -> JSON, ``bytes`` as is.
        Emits an ``artifact`` event; the ref is listed in the action's artifacts."""
        return self._eng._write_artifact(name, data, kind, self._scope)


def _handle(h: Handle | str) -> Handle:
    if isinstance(h, Handle):
        return h
    try:
        return Handle.parse(h)
    except HandleError as e:
        raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, str(e), True)) from None


def image_variants(images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The image variants in a renderer's output (``rgb`` counts as ``clean``)."""
    out = {}
    if "rgb" in images:
        out["clean"] = images["rgb"]
    for v in IMAGE_VARIANTS:
        if v in images:
            out[v] = images[v]
    return out


def with_render_id(record: RenderRecord, h: Handle, variants: dict[str, str],
                   png_sha256: dict[str, str] | None = None) -> RenderRecord:
    """Copy of ``record`` with ``render_id``, ``variants`` and (when given) ``png_sha256`` set."""
    if png_sha256 is None:
        return replace(record, render_id=h, variants=dict(variants))
    return replace(record, render_id=h, variants=dict(variants), png_sha256=dict(png_sha256))
