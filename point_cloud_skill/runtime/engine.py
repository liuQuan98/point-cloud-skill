"""The execution engine: one path from a ``pch/1`` action to an observation, for every actor.

Usage::

    eng = Engine(store, renderer, tools, run_dir)  # every tool enabled, edits auto-approved, no limits
    eng.bus.subscribe(print_event)               # lossless by default
    o0 = eng.initial_observation(task)           # o:0 with the scene card
    obs = eng.execute(action_text, actor="agent")   # one or more {"tool", "args", "memo"?} objects, one per line

Threading: ``execute`` runs the tool on the calling thread, one action at a time. ``request_cancel``,
``request_pause``, ``resume``, ``resolve_approval``, ``inject_human`` and ``commit_human`` may be called from
other threads (GUI) or from a lossless event subscriber (CLI prompt) while an action runs.

Ownership: the engine assigns ``a:n`` (action IDs, never sent by the client), ``o:n``, ``r:n``, ``prev:n`` and
``ps:n`` from its :class:`HandleCounters`; the
store allocates ``sel:n``/``obj:n`` (``CommitResult.created``). The engine owns the agent view state, the render,
preview and proposal registries, memos, the human-input queue, approvals and the run directory.
"""

from __future__ import annotations

import itertools
import json
import platform
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import (
    COMMAND_KINDS,
    CONTRACTS_VERSION,
    DESTRUCTIVE_KINDS,
    PROTOCOL_VERSION,
    ActionEnvelope,
    ArtifactRef,
    Budget,
    Camera,
    Command,
    CommitResult,
    ErrorCode,
    ErrorInfo,
    EventType,
    Handle,
    HandleCounters,
    HandleError,
    Ledger,
    Memo,
    Observation,
    RenderRecord,
    RunState,
    ToolResult,
    ToolWarning,
    ViewState,
    WireError,
    canonical_json,
)
from point_cloud_skill.contracts.geometry import Box, CutawaySpec
from point_cloud_skill.contracts.wire import IMAGE_VARIANTS
from point_cloud_skill.runtime.approval import ApprovalRequest, ApprovalToken, AutoApprove, policy_name
from point_cloud_skill.runtime.artifacts import RunDir
from point_cloud_skill.runtime.batch import DEFAULT_MAX_BATCH_IMAGES, ENGINE_MAX_BATCH, check_max_batch, duplicate_of
from point_cloud_skill.runtime.context import (
    ActionScope,
    Hint,
    PreviewEntry,
    ProposalCache,
    ProposalSetEntry,
    RenderEntry,
    ToolContext,
    _sorted_ids,
    image_variants,
    membership_hash,
    with_render_id,
)
from point_cloud_skill.runtime.errors import ActionAborted, Cancelled, EngineError, IllegalTransition, ProtocolError
from point_cloud_skill.runtime.events import EventBus, TranscriptWriter
from point_cloud_skill.runtime.interfaces import snapshot_store, spec_table
from point_cloud_skill.runtime.observe import (
    UNLIMITED_BUDGET,
    ImagePolicy,
    RepeatedFailureDetector,
    active_extent,
    build_ledger,
    default_camera,
    scene_card,
    select_images,
)
from point_cloud_skill.runtime.protocol import (
    MEMO_TRUNCATED_WARNING,
    PreviewInfo,
    ProposalInfo,
    RenderInfo,
    ResolveContext,
    memo_truncated,
    parse_reply,
    tool_enabled,
    validate_envelope,
)
from point_cloud_skill.runtime.state import CancelToken, RunStateMachine

S = RunState
from point_cloud_skill.runtime.context import _UNSET  # noqa: E402  (shared sentinel with ToolContext.set_view)

#: The view tool run for ``o:0`` when it is registered and enabled (its images are attached to ``o:0``).
DEFAULT_INITIAL_VIEW: dict[str, Any] = {"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}}

#: Number of renders whose ``ids``/``depth``/image buffers stay in memory; older ones reload from disk.
RENDER_BUFFER_CACHE = 16

#: Values of the engine option ``first_view``.
from point_cloud_skill.runtime.first_view import FIRST_VIEWS, FRONT_END_FIRST_VIEW  # noqa: E402,F401  (re-exported)
#: Artifact kind of the composite first-view PNG (written by the tool layer, attached to ``o:0``).
FIRST_VIEW_KIND = "first_view_composite"
#: Tools that need the run's ``ego_pose``: left out of ``tools_enabled`` (scene card, ``run.json``) without one.
POSE_TOOLS: frozenset[str] = frozenset({"view.ego"})
#: Provenance ``tool`` of the given selection committed before ``o:0``.
GIVEN_TOOL = "task.given"
#: The view tools whose args accept ``given_mark``, named in the o:0 given note.
GIVEN_MARK_TOOLS: tuple[str, ...] = ("view.preset", "view.set", "view.orbit", "view.ego")


@dataclass
class _ActionRecord:
    """What :meth:`Engine._run_one` returns: the action's status, result data, error, scope and the run outcome if
    the run ended with it."""

    action_id: str | None
    tool: str | None
    status: str
    data: dict[str, Any]
    error: ErrorInfo | None
    scope: ActionScope
    outcome: tuple[str, str] | None


@dataclass
class _Pending:
    token: ApprovalToken
    done: bool = False
    decision: Any = None  # True | False | "void"
    action_id: str | None = None


def _new_run_id(clock: Callable[[], float]) -> str:
    t = clock()
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + "-" + uuid.uuid4().hex[:4]


def _jsonable(obj: Any) -> Any:
    """JSON round trip with NumPy values converted; raises TypeError/ValueError if impossible."""
    def default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Handle):
            return str(o)
        if isinstance(o, (tuple, set, frozenset)):
            return list(o)
        raise TypeError(f"{type(o).__name__} is not JSON-serialisable")
    return json.loads(json.dumps(obj, default=default, allow_nan=False))


class Engine:
    """Validate, dispatch, approve, cancel, observe; emit events; write the transcript and artifacts.

    Parameters
    ----------
    store, renderer, tools:
        See :mod:`point_cloud_skill.runtime.interfaces` (``StoreLike``, opaque renderer, ``ToolRegistryLike``).
    run_dir:
        Run directory (created). Layout: :mod:`point_cloud_skill.runtime.artifacts`.
    track, edit:
        Capability track (``T0``/``T1``/``T2``) and the edit flag (destructive tools). The defaults (``T2``, edit
        on) enable every tool; the gating stays for callers that want a smaller tool set.
    approval_policy:
        :class:`AutoApprove` (default: destructive tools run without asking), :class:`AutoDeny` or
        :class:`AskHuman`.
    image_policy:
        :class:`ImagePolicy` (render size; no image cap unless ``max_per_obs`` is set).
    run_id, clock, seed, config:
        Run identity, time source (seconds; inject for deterministic tests), engine seed and free config
        recorded in ``run.json``.
    stale_observation:
        Accepted for call compatibility and ignored: every action answers the latest observation.
    repeated_failure_ends_run:
        End the run (``FINISHED``, outcome ``no_answer``) on two identical failures in a row. Default False: the
        engine never ends a run on its own.
    budget_hook:
        ``hook(engine) -> Budget`` filling each observation's budget block; default unlimited.
    initial_view:
        ``{"tool", "args"}`` run for ``o:0`` (None: no initial image).
    initial_cutaway:
        Before the initial view, set the agent view's crop to the active extent (padded 1 cm) with
        ``cutaway: auto`` (as ``view.crop`` would), so ``o:0`` of an indoor scene is not a ceiling
        view. The crop persists until the agent changes or clears it.
    mark_permutation_seed:
        None (default: marks numbered in visibility order, byte-identical renders) or an int ``>= 0``: the mark
        numbers shown for a proposal set are a seeded permutation of the visibility order, fixed per proposal set
        handle. Recorded in ``run.json`` config and handed to tools as ``ToolContext.mark_permutation_seed``.
    first_view:
        ``"default"`` (the ``initial_view`` tool) or ``"composite_a"`` / ``"composite_b"`` (experimental):
        ``o:0`` carries one composite image of four tiles, made by the registry's ``first_view(layout, ctx)``; each tile
        is a registered render, the composite has no render ID (:attr:`composites`). Forces ``initial_cutaway``.
        Recorded in ``run.json`` config. If the registry cannot make it, a ``INITIAL_VIEW_FAILED`` warning is emitted
        and ``initial_view`` runs instead.
    scene_info:
        Extra keys for the ``run.json`` ``scene`` block, recorded verbatim (e.g. the eval
        runner's ``initial_transform``, ``initial_transform_fingerprint``, ``initial_state_note``). The engine's own
        keys (``scene_id``, ``adapter``, ``geometry_fingerprint``, ``n_points``) take precedence.
    ego_pose:
        None or an observer pose (:class:`point_cloud_skill.runtime.task_inputs.EgoPose`, or ``{"position", "yaw_deg"}``).
        Enables ``view.ego`` (hidden from ``tools_enabled`` without a pose) and the
        bare frame ``"ego"``; handed to tools as ``ToolContext.ego_pose``; recorded in ``run.json`` config.
    given:
        None or a :class:`point_cloud_skill.runtime.task_inputs.GivenSelection` (or ``{"ids", "label"?}``): before ``o:0``
        the engine commits it as a read-only ``obj:n`` (provenance ``task.given``, ``ground_truth: false``), names it
        in ``o:0`` ``result.given`` and records it (without point IDs) in ``run.json`` config. Tools see it as
        ``ToolContext.given`` (the composite first view highlights it; edit tools refuse it).
    max_batch, max_batch_images:
        Action batches: a reply may hold any number of actions (``max_batch`` None, the default; an int caps it),
        answered by one observation carrying every image of its actions (``max_batch_images`` None, the default: no
        cap). Both recorded in ``run.json`` config; ``run.json`` ``metrics.actions`` counts the agent actions run
        (:attr:`agent_actions`).
    grounding_lenient, grounding_scored:
        ``answer.final`` grounding rules of benchmark runs.
        ``grounding_lenient``: invalid grounding handles (unknown, expired, stale, empty) are dropped with a
        ``grounding_dropped`` entry in the result and the answer is accepted (default False: the strict interactive
        rule). ``grounding_scored`` (with lenient; tasks scored on the grounding): an all-invalid grounding is
        rejected unless the reply is the episode's last allowed request. Recorded in ``run.json`` config when set.

    Raises :class:`EngineError` when ``run_dir/events.jsonl`` already exists (a used run directory).
    """

    def __init__(self, store: Any, renderer: Any, tools: Any, run_dir: Path | str, track: str = "T2",
                 edit: bool = True, approval_policy: Any = None, image_policy: ImagePolicy | None = None, *,
                 run_id: str | None = None, clock: Callable[[], float] = time.time, seed: int = 0,
                 config: dict[str, Any] | None = None, stale_observation: str = "error",
                 repeated_failure_ends_run: bool = False, budget_hook: Callable[["Engine"], Budget] | None = None,
                 initial_view: dict[str, Any] | None = DEFAULT_INITIAL_VIEW, fsync: bool = False,
                 initial_cutaway: bool = False, mark_permutation_seed: int | None = None,
                 scene_info: dict[str, Any] | None = None, first_view: str = "default", ego_pose: Any = None,
                 given: Any = None, max_batch: int | None = ENGINE_MAX_BATCH,
                 max_batch_images: int | None = DEFAULT_MAX_BATCH_IMAGES, grounding_lenient: bool = False,
                 grounding_scored: bool = False) -> None:
        if track not in ("T0", "T1", "T2"):
            raise ValueError(f"track must be T0, T1 or T2, got {track!r}")
        #: Actions allowed per reply (None: no limit) and images per batch observation.
        self.max_batch = check_max_batch(max_batch)
        if max_batch_images is not None and (isinstance(max_batch_images, bool) or not isinstance(
                max_batch_images, int) or max_batch_images < 0):
            raise ValueError("max_batch_images must be None (no cap) or an int >= 0")
        self.max_batch_images = max_batch_images
        #: Agent actions run so far (each parsed agent action that passed the run-state gate and went through
        #: validation and dispatch; batch ``not_run`` entries, actions refused because the run was no longer RUNNING
        #: and unparseable replies excluded). ``run.json`` ``metrics.actions``.
        self.agent_actions = 0
        #: Images the agent's provider guard evicted (more than 64 images in one request).
        #: Set by the agent loop; ``run.json`` ``images_evicted_provider_guard``.
        self.images_evicted_provider_guard = 0
        self._batch_seq = 0
        #: Last action number assigned (``a:n``).
        self._action_seq = 0
        if mark_permutation_seed is not None and (isinstance(mark_permutation_seed, bool) or not isinstance(
                mark_permutation_seed, (int, np.integer)) or mark_permutation_seed < 0):
            raise ValueError(f"mark_permutation_seed must be None or an int >= 0, got {mark_permutation_seed!r}")
        if (Path(run_dir) / "events.jsonl").exists():
            raise EngineError(f"{run_dir} already holds a run (events.jsonl exists); use a new run directory")
        if first_view not in FIRST_VIEWS:
            raise ValueError(f"first_view must be one of {FIRST_VIEWS}, got {first_view!r}")
        self.first_view = first_view
        from point_cloud_skill.runtime.task_inputs import EgoPose, GivenSelection

        #: Observer pose of the run or None; ``given``: the task's given selection or None.
        self.ego_pose: EgoPose | None = EgoPose.coerce(ego_pose)
        self.given: GivenSelection | None = GivenSelection.coerce(given)
        if self.given is not None and int(self.given.ids[-1]) >= int(len(store.state.xyz)):
            raise ValueError("given point IDs are out of range for the scene")
        #: The handle the given selection was committed as (set by :meth:`initial_observation`).
        self.given_handle: Handle | None = None
        #: Composite images by observation ID (run-relative PNG path); only ``o:0`` of a composite run.
        self.composites: dict[str, str] = {}
        self.store = store
        self.renderer = renderer
        self.tools = tools
        self.run_dir = Path(run_dir)
        self.track = track
        self.edit = bool(edit)
        self.approval_policy = approval_policy if approval_policy is not None else AutoApprove()
        self.image_policy = image_policy or ImagePolicy()
        self.repeated_failure_ends_run = repeated_failure_ends_run
        self.budget_hook = budget_hook
        self.initial_view = initial_view
        self.initial_cutaway = bool(initial_cutaway) or first_view != "default"
        self.mark_permutation_seed = None if mark_permutation_seed is None else int(mark_permutation_seed)
        self.scene_info = dict(scene_info or {})
        self.seed = seed
        self.clock = clock
        self.run_id = run_id or _new_run_id(clock)

        self.counters = HandleCounters()
        self.cancel_token = CancelToken()
        self.proposal_cache = ProposalCache()
        self.renders: dict[Handle, RenderEntry] = {}
        self.previews: dict[Handle, PreviewEntry] = {}
        self.proposal_sets: dict[Handle, ProposalSetEntry] = {}
        self.outcome: dict[str, Any] | None = None

        self._specs = spec_table(tools)
        self._lock = threading.RLock()
        self._exec_lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._approval_cv = threading.Condition(self._lock)
        self._approvals: dict[str, _Pending] = {}
        self._executing = False
        self._memos: list[Memo] = []
        self._removed: dict[Handle, str] = {}
        self._seen: dict[Handle, str] = {}
        self._human_queue: list[dict[str, Any]] = []
        self._latest_obs: Handle | None = None
        self._action_index = 0
        self._failures = RepeatedFailureDetector()
        self._view: ViewState | None = None
        self._seq = itertools.count(1)
        self._finished_emitted = False

        self.rundir = RunDir(self.run_dir, fsync=fsync)
        self.bus = EventBus(self.run_id, clock=clock)
        self.transcript = TranscriptWriter(self.rundir.events_path, fsync=fsync)
        self.bus.subscribe(self.transcript, lossless=True)
        self._sm = RunStateMachine(on_change=self._on_state_change)
        self._config = dict(config or {})
        if self.ego_pose is not None:
            self._config["ego_pose"] = self.ego_pose.to_dict()
        if self.given is not None:
            self._config["given"] = self.given.describe()
        #: answer.final grounding rules: lenient drops invalid handles; scored (with
        #: lenient) refuses an all-invalid grounding before the last allowed request.
        self.grounding_lenient = bool(grounding_lenient)
        self.grounding_scored = bool(grounding_scored) and self.grounding_lenient
        if self.grounding_lenient:
            self._config["grounding"] = {"lenient": True, "scored": self.grounding_scored}
        self._write_manifest()

    # ------------------------------------------------------------------------------------------------ properties
    @property
    def state(self) -> RunState:
        """Current run state."""
        return self._sm.state

    @property
    def specs(self) -> dict[str, Any]:
        """All known tool specs ``{name: ToolSpec}``."""
        return dict(self._specs)

    @property
    def tools_enabled(self) -> list[str]:
        """Names of the tools enabled for this run's track and edit flag, sorted. The pose tools
        (:data:`POSE_TOOLS`) count only in a run with an ``ego_pose``."""
        return sorted(n for n, s in self._specs.items() if tool_enabled(s, self.track, self.edit)
                      and (self.ego_pose is not None or n not in POSE_TOOLS))

    @property
    def view(self) -> ViewState:
        """The agent view state. Before any view tool ran, a top-ortho framing of the active points."""
        if self._view is None:
            return ViewState(camera=default_camera(self.store.state, self.image_policy))
        return self._view

    @property
    def ledger(self) -> Ledger:
        """Compact ledger (persistent handles with counts/box/validity, plus memos)."""
        with self._lock:
            return self._ledger_now()

    @property
    def memos(self) -> list[Memo]:
        """All memos, oldest first."""
        return list(self._memos)

    @property
    def latest_observation(self) -> Handle | None:
        """The last issued observation handle."""
        return self._latest_obs

    @property
    def pending_approvals(self) -> list[str]:
        """Tokens currently awaiting a decision."""
        with self._lock:
            return [t for t, p in self._approvals.items() if not p.done]

    def emit(self, type: EventType | str, payload: dict[str, Any] | None = None, action_id: str | None = None):
        """Emit an event on this run's bus (the agent loop uses it for ``llm_request``/``llm_response``/``budget``)."""
        return self.bus.emit(type, payload, action_id)

    # ------------------------------------------------------------------------------------------------ lifecycle
    def initial_observation(self, task: str = "") -> Observation:
        """Start the run and return ``o:0``: scene card, the initial view image (if ``initial_view`` is
        registered), the ledger and queued human input. Callable once."""
        with self._exec_lock:
            with self._lock:
                if self._latest_obs is not None or self.state != S.IDLE:
                    raise EngineError("initial_observation was already issued (or the run is not IDLE)")
            st = self.store.state
            self.emit(EventType.RUN_STARTED, {"run_id": self.run_id, "task": task, "track": self.track,
                                              "edit": self.edit, "scene_id": st.scene_id,
                                              "geometry_fingerprint": st.geometry_fingerprint,
                                              "scene_rev": st.rev, "contracts": CONTRACTS_VERSION,
                                              "tools_enabled": self.tools_enabled,
                                              **self._display_question()})
            self._config["task"] = task
            self._write_manifest()
            with self._lock:
                self._sm.to(S.RUNNING)
            given_info = self._commit_given() if self.given is not None else None
            st = self.store.state
            if self.initial_cutaway and int(np.count_nonzero(st.active)):
                ext = active_extent(st)
                self._set_view(crop=Box(tuple(v - 0.01 for v in ext.min), tuple(v + 0.01 for v in ext.max)),
                               cutaway=CutawaySpec("auto", [], "auto: camera-facing wall/ceiling planes hidden "
                                                               "per render"))
            tool = (self.initial_view or {}).get("tool")
            scope = ActionScope(action_id=None, actor="script", tool=tool, action_index=0, base_rev=st.rev)
            data: dict[str, Any] = {}
            composite = self._composite_first_view(scope) if self.first_view != "default" else None
            if composite is not None:
                data = dict(composite[0])
            elif tool and tool in self._specs and tool_enabled(self._specs[tool], self.track, self.edit):
                try:
                    with self._lock:
                        self._executing = True
                    res = self.tools.call(tool, dict(self.initial_view.get("args", {})), ToolContext(self, scope))
                    self._absorb_result(res, scope)
                    if res.status == "error" and res.error is not None:
                        self.emit(EventType.WARNING, {"code": "INITIAL_VIEW_FAILED", "message": res.error.message})
                    elif self.first_view != "default":  # the fallback view's result reaches o:0
                        data = {**res.data, "first_view_fallback": (
                            f"the {self.first_view} composite first view could not be made; this is the default "
                            f"first view")}
                    elif "observer" in res.data:  # the default top view drew the observer
                        data = {"observer": res.data["observer"]}
                except Exception as e:  # noqa: BLE001
                    self.emit(EventType.WARNING, {"code": "INITIAL_VIEW_FAILED", "message": repr(e)})
                finally:
                    with self._lock:
                        self._executing = False
            card = scene_card(st, adapter=self._adapter(), track=self.track, edit=self.edit,
                              tools_enabled=self.tools_enabled, policy=self.image_policy,
                              budget=self._budget_card(),
                              max_per_batch=self.max_batch_images if self.max_batch != 1 else None)
            if composite is not None:
                self.composites["o:0"] = composite[1]
            if given_info is not None:
                data = {**data, "given": given_info}
            if self.ego_pose is not None and "observer" not in data:  # no first view drew it
                from point_cloud_skill.runtime.task_inputs import OBSERVER_NOT_DRAWN_NOTE

                data = {**data, "observer": {**self.ego_pose.to_dict(), "drawn": False,
                                             "note": OBSERVER_NOT_DRAWN_NOTE}}
            obs = self._observation(None, "ok", data, None, scope, scene_card=card)
            outcome = self._settle_after_action(None)
            if outcome is not None:
                self._emit_finished(*outcome)
            return obs

    def _commit_given(self) -> dict[str, Any]:
        """Commit the task's given selection as ``obj:n`` (script actor, before ``o:0``). Returns the ``o:0``
        ``result.given`` entry. Raises :class:`EngineError` when the store refuses it."""
        g = self.given
        assert g is not None
        payload = {"kind": "obj", "ids": [int(v) for v in g.ids], "name": g.name, "label": g.label,
                   "confidence": 1.0,
                   "provenance": {"tool": GIVEN_TOOL, "args": {"given_by_task": True, "ground_truth": False,
                                                               "source": g.source}}}
        cmd = Command.create(f"cmd:{next(self._seq)}", "selection.create", payload, self.store.state.rev)
        with self._commit_lock:
            res = self.store.commit(cmd)
        if not res.ok or not res.created:
            err = getattr(res, "error", None)
            raise EngineError(f"could not preload the given selection: {err.message if err else 'no handle'}")
        self._emit_committed(cmd, res, "script", None)
        h = res.created[0]
        self.given_handle = h
        self._config["given"] = {**g.describe(), "handle": str(h)}
        self._write_manifest()
        enabled = set(self.tools_enabled)
        # name only the tools that accept given_mark, and only tools of this run's track
        mark_tools = ", ".join(t for t in GIVEN_MARK_TOOLS if t in enabled)
        closer = ("candidate.inspect on it looks closer (mode isolated: it alone); select.show tints it."
                  if "candidate.inspect" in enabled else "select.show on it tints it.")
        return {"handle": str(h), "label": g.label, "n_points": int(g.ids.size),
                "note": f"{h} is given by the task as {g.label!r} (an input, not ground truth); read-only. Every "
                        f"view render outlines it in cyan, its true colours inside (given_visible_px 0: not in "
                        f"view). For one unmarked render add \"given_mark\": false to the args of {mark_tools}. "
                        + closer}

    def _composite_first_view(self, scope: ActionScope) -> tuple[dict[str, Any], str] | None:
        """Run the registry's ``first_view`` for ``o:0``. Returns ``(result data, composite path)`` or None after
        a ``INITIAL_VIEW_FAILED`` warning (the caller then runs ``initial_view``). Records the layout's wall time
        in ``run.json`` config (``first_view_render_s``)."""
        fn = getattr(self.tools, "first_view", None)
        t0 = time.perf_counter()
        try:
            with self._lock:
                self._executing = True
            if fn is None:
                raise EngineError("the tool registry has no first_view")
            res = fn(self.first_view, ToolContext(self, scope))
            if not isinstance(res, ToolResult):
                raise TypeError(f"first_view returned {type(res).__name__}, not ToolResult")
            self._absorb_result(res, scope)
            if res.status != "ok":
                raise EngineError(res.error.message if res.error is not None else f"status {res.status}")
            path = next((a.path for a in scope.artifacts if a.kind == FIRST_VIEW_KIND), None)
            if path is None:
                raise EngineError("first_view wrote no composite image")
        except Exception as e:  # noqa: BLE001  (ActionAborted included: fall back to the default initial view)
            msg = e.error.message if isinstance(e, ActionAborted) else repr(e)
            self.emit(EventType.WARNING, {"code": "INITIAL_VIEW_FAILED",
                                          "message": f"first_view {self.first_view}: {msg}; default view used"})
            return None
        finally:
            with self._lock:
                self._executing = False
        self._config["first_view_render_s"] = round(time.perf_counter() - t0, 3)
        self._write_manifest()
        return res.data, path

    def execute(self, action: str | bytes | dict[str, Any] | list[dict[str, Any]],
                actor: str = "agent") -> Observation:
        """Turn one reply into one observation. ``action``: text holding one or more ``pch/1`` action objects
        (``{"tool", "args", "memo"?, "protocol"?}``, separated by whitespace, one per line), one dict, or a list of
        dicts. Never raises for bad actions: every failure is an error observation with a contract error code.
        Raises :class:`EngineError` only if called before :meth:`initial_observation`.

        The engine gives each action its ``action_id`` (``a:1``, ``a:2``, ...) and binds it to the latest
        observation. Several actions run in order through the same path and one observation (with a ``batch``
        list) answers them all; see :meth:`_execute_batch`.
        """
        if actor not in ("agent", "human", "script"):
            raise ValueError(f"actor must be agent, human or script, got {actor!r}")
        with self._exec_lock:
            if self._latest_obs is None:
                raise EngineError("call initial_observation() before execute()")
            envs: list[ActionEnvelope] = []
            perr: ProtocolError | None = None
            try:
                envs = parse_reply(action, self.max_batch)
            except ProtocolError as e:
                perr = e
            except Exception as e:  # noqa: BLE001  (defensive: the parser must never crash the engine)
                perr = ProtocolError(ErrorCode.INVALID_JSON, "text", f"unparseable action: {e!r}")
            envs = [self._assign_ids(e) for e in envs]
            if len(envs) > 1:
                return self._execute_batch(envs, actor)
            env = envs[0] if envs else None
            raw_log = action if isinstance(action, (str, dict)) else repr(action)
            rec = self._run_one(env, perr, action, raw_log, actor, None)
            obs = self._observation(rec.action_id, rec.status, rec.data, rec.error, rec.scope)
            if rec.outcome is not None:
                self._emit_finished(*rec.outcome)
            return obs

    def _assign_ids(self, env: ActionEnvelope) -> ActionEnvelope:
        """``env`` with its engine-assigned ``action_id`` (the next ``a:n``) and ``observation_id`` (the latest
        observation, which every action answers)."""
        with self._lock:
            self._action_seq += 1
            return replace(env, action_id=f"a:{self._action_seq}", observation_id=str(self._latest_obs))

    def _run_one(self, env: ActionEnvelope | None, perr: ProtocolError | None, raw: Any, raw_log: Any, actor: str,
                 batch: dict[str, Any] | None, keep_executing: bool = False) -> "_ActionRecord":
        """One action through the normal path (``action_proposed`` .. ``action_completed`` and the post-action state
        transitions), without its observation. ``batch``: ``{batch_id, batch_index, batch_len}`` added to
        ``action_proposed``. ``keep_executing``: leave ``_executing`` set after the action
        (between the actions of a batch, so a cancel or pause from another thread waits for the batch's end)."""
        action_id = env.action_id if env is not None else None
        self.emit(EventType.ACTION_PROPOSED, {"actor": actor, "raw": raw_log,
                                              "tool": env.tool if env is not None else None, **(batch or {})},
                  action_id)
        with self._lock:
            self._action_index += 1
            scope = ActionScope(action_id=action_id, actor=actor, tool=env.tool if env else None,
                                action_index=self._action_index, base_rev=self.store.state.rev)
            gate = self._gate_error()
            if gate is None:
                self._executing = True
        if actor == "agent" and env is not None and gate is None:
            self.agent_actions += 1
        if gate is not None:
            self.emit(EventType.ACTION_REJECTED, {"stage": "run", "code": gate.code.value,
                                                  "message": gate.message}, action_id)
            return _ActionRecord(action_id, scope.tool, "error", {}, gate, scope, None)
        end: tuple[str, str] | None = None
        status, data, error = "error", {}, ErrorInfo(ErrorCode.INTERNAL, "engine failure")
        try:
            if env is not None and perr is None and env.memo is not None:
                self._add_memo(env)
            try:
                status, data, error, final = self._run(env, perr, raw, scope)
            except Exception as e:  # noqa: BLE001  (an engine bug must still yield an observation)
                self.emit(EventType.ERROR, {"code": "INTERNAL", "message": repr(e),
                                            "traceback": traceback.format_exc(limit=8)}, action_id)
                status, data, error, final = "error", {}, ErrorInfo(ErrorCode.INTERNAL, repr(e)), False
            if perr is None and memo_truncated(env):  # truncated, never rejected
                data = {**data, "warnings": [*data.get("warnings", []), MEMO_TRUNCATED_WARNING]}
            key = None
            if status == "error" and error is not None and error.code != ErrorCode.CANCELLED:
                fargs: Any = env.args if env else str(raw)
                key = self._failures.key(env.tool if env else None, fargs, error.code.value)
            if self._failures.record(key) and self.repeated_failure_ends_run:
                error = ErrorInfo(ErrorCode.REPEATED_FAILURE,
                                  f"same tool, args and error code ({key[2]}) twice in a row; the run ends",
                                  retryable=False)
                end = ("no_answer", "REPEATED_FAILURE")
            elif final:
                end = ("answer", "answer.final")
            self.emit(EventType.ACTION_COMPLETED, {
                "tool": scope.tool, "status": status, "error_code": error.code.value if error else None,
                "state_changed": scope.state_changed, "scene_rev": self.store.state.rev,
                "created": [str(h) for h in scope.created], "renders": [str(h) for h in scope.renders],
                "commits": scope.commits, "actor": actor}, action_id)
        finally:
            outcome = self._settle_after_action(end, keep_executing=keep_executing)
        return _ActionRecord(action_id, scope.tool, status, data, error, scope, outcome)

    def _execute_batch(self, envs: list[ActionEnvelope], actor: str) -> Observation:
        """Run the actions of one reply in order and answer them with one observation.

        Each action goes through :meth:`_run_one` (validation, approval, events, failure detection) and resolves
        against the observation the reply answers (no new observation is issued until the batch ends, so later
        actions are not stale because of earlier ones). The batch stops at the first action that is not ``ok`` or
        ``empty``, when the run leaves RUNNING (pause, cancel, end) or when human input is queued; the remaining
        actions are ``not_run`` with a reason. Exact duplicates (same tool and args) are collapsed first: each later
        copy is ``not_run`` "duplicate" and the first runs once. ``answer.final`` (any
        ``effects: "final"`` tool) is not run in a batch (``FINAL_IN_BATCH``) unless the reply is, after that
        collapse, that single action. Memos of actions that are not run are kept, marked ``not_run``."""
        with self._lock:
            self._batch_seq += 1
            meta = {"batch_id": f"b:{self._batch_seq}", "batch_len": len(envs)}
        entries: list[dict[str, Any]] = []
        scopes: list[ActionScope | None] = []
        first_error: ErrorInfo | None = None
        outcome: tuple[str, str] | None = None
        stop: str | None = None
        last_id: str | None = None
        dup_of = duplicate_of(envs)
        alone = sum(d is None for d in dup_of) == 1  # one distinct action: a final may run
        statuses: list[str] = []
        try:
            for i, env in enumerate(envs, 1):
                bmeta = {**meta, "batch_index": i}
                aid = env.action_id
                if dup_of[i - 1] is not None:
                    reason, code = (f"duplicate of action {dup_of[i - 1]} of this batch (same tool and args): "
                                    f"run once"), None
                elif stop is None:
                    spec = self._specs.get(env.tool)
                    if spec is not None and spec.effects == "final" and not alone:
                        reason = (f"{env.tool} must be sent alone: send it in a separate `pcs act` call after "
                                  f"seeing these results")
                        code = ErrorCode.FINAL_IN_BATCH
                        first_error = first_error or ErrorInfo(ErrorCode.FINAL_IN_BATCH, f"action {i}: {reason}",
                                                               retryable=True)
                        stop = f"stopped at action {i} ({env.tool} is never run in a batch)"
                    else:
                        reason = code = None
                    if reason is None:
                        d = env.to_dict()
                        rec = self._run_one(env, None, d, d, actor, bmeta, keep_executing=True)
                        last_id = rec.action_id
                        statuses.append(rec.status)
                        e: dict[str, Any] = {"action_id": aid, "tool": rec.tool, "status": rec.status}
                        if rec.status == "error" and rec.error is not None:
                            e["error"] = rec.error.to_dict()
                        else:
                            e["result"] = rec.data
                        if rec.scope.created:
                            e["created"] = [str(h) for h in rec.scope.created]
                        entries.append(e)
                        scopes.append(rec.scope)
                        if rec.outcome is not None:
                            outcome = rec.outcome
                        if rec.status == "error":
                            first_error = first_error or rec.error
                            stop = f"stopped after action {i} ({env.tool}) failed"
                        elif self.state != S.RUNNING:
                            stop = f"stopped: the run is {self.state.value.lower().replace('_', ' ')}"
                        elif self.human_pending:
                            stop = "stopped: human input arrived"
                        continue
                else:
                    reason, code = stop, None
                self._not_run(env, actor, bmeta, reason, code)
                if env.memo is not None:
                    self._add_memo(env, not_run=True)
                ne: dict[str, Any] = {"action_id": aid, "tool": env.tool, "status": "not_run", "reason": reason}
                if code is not None:
                    ne["code"] = code.value
                entries.append(ne)
                scopes.append(None)
        finally:
            end = self._settle_after_action(None)
            outcome = outcome or end
        if first_error is not None:
            status: str = "error"
        else:
            status = "ok" if "ok" in statuses or not statuses else "empty"
        scope = ActionScope(action_id=last_id, actor=actor, tool=None,  # None when no action ran
                            action_index=self._action_index, base_rev=self.store.state.rev)
        for sc in scopes:
            if sc is None:
                continue
            scope.state_changed = scope.state_changed or sc.state_changed
            scope.created += [h for h in sc.created if h not in scope.created]
            scope.warnings += [w for w in sc.warnings if w not in scope.warnings]
        obs = self._observation(scope.action_id, status, {}, first_error, scope, batch=(entries, scopes))
        if outcome is not None:
            self._emit_finished(*outcome)
        return obs

    def _not_run(self, env: ActionEnvelope, actor: str, batch: dict[str, Any], reason: str,
                 code: ErrorCode | None) -> None:
        """Events of a batch action that is not run: ``action_proposed`` (with the batch keys) and ``action_completed``
        with status ``not_run``, the reason and the code (``FINAL_IN_BATCH``) if any."""
        self.emit(EventType.ACTION_PROPOSED, {"actor": actor, "raw": env.to_dict(), "tool": env.tool, **batch},
                  env.action_id)
        self.emit(EventType.ACTION_COMPLETED, {
            "tool": env.tool, "status": "not_run", "error_code": code.value if code is not None else None,
            "reason": reason, "state_changed": False, "scene_rev": self.store.state.rev, "created": [],
            "renders": [], "commits": [], "actor": actor}, env.action_id)

    def _gate_error(self) -> ErrorInfo | None:
        s = self.state
        if s == S.RUNNING:
            return None
        if s in (S.CANCELLED, S.CANCEL_REQUESTED):
            return ErrorInfo(ErrorCode.CANCELLED, "the run was cancelled", retryable=False)
        if s in (S.PAUSED, S.PAUSE_REQUESTED):
            return ErrorInfo(ErrorCode.PRECONDITION_FAILED, "the run is paused; resume it first", retryable=True)
        return ErrorInfo(ErrorCode.PRECONDITION_FAILED, f"the run has ended ({s.value})", retryable=False)

    def _run(self, env: ActionEnvelope | None, perr: ProtocolError | None, raw: Any,
             scope: ActionScope) -> tuple[str, dict[str, Any], ErrorInfo | None, bool]:
        """Validate and dispatch. Returns ``(status, data, error, finalised)``."""
        action_id = scope.action_id
        spec = None
        dropped: list[dict[str, Any]] = []
        if perr is None and env is not None and self.grounding_lenient:
            env, dropped, perr = self._lenient_grounding(env)
        if perr is None and env is not None:
            try:
                with self._lock:
                    ctx = self._resolve_context()
                va = validate_envelope(env, ctx)
                spec = va.spec
            except ProtocolError as e:
                perr = e
            except Exception as e:  # noqa: BLE001
                perr = ProtocolError(ErrorCode.INVALID_ARGS, "args", f"could not validate args: {e!r}")
        if perr is not None:
            self.emit(EventType.ACTION_REJECTED, {"stage": perr.stage, "code": perr.code.value,
                                                  "message": perr.message}, action_id)
            return "error", {}, perr.to_error_info(), False
        assert env is not None and spec is not None
        if self.cancel_token.is_set():
            return "error", {}, Cancelled().error, False
        self.emit(EventType.ACTION_STARTED, {"tool": env.tool, "args": env.args, "actor": scope.actor}, action_id)
        try:
            res = self.tools.call(env.tool, env.args, ToolContext(self, scope))
            if not isinstance(res, ToolResult):
                raise TypeError(f"tool {env.tool} returned {type(res).__name__}, not ToolResult")
        except ActionAborted as e:
            res = ToolResult("error", error=e.error)
        except Exception as e:  # noqa: BLE001
            self.emit(EventType.ERROR, {"code": "INTERNAL", "tool": env.tool, "message": repr(e),
                                        "traceback": traceback.format_exc(limit=8)}, action_id)
            res = ToolResult("error", error=ErrorInfo(ErrorCode.INTERNAL, f"{env.tool} failed: {e!r}"))
        self._absorb_result(res, scope)
        if res.status == "error" and scope.commits:
            self._rollback(scope)
        final = False
        data = res.data
        if spec.effects == "final" and res.status == "ok":
            try:
                data = {**res.data, **self._finalize(env, scope, res.data.get("resolved_grounding"), dropped)}
                if dropped:
                    data["grounding_dropped"] = dropped
                final = True
                scope.state_changed = True  # the final answer is lasting state
            except ActionAborted as e:
                if scope.commits:  # e.g. answer.final auto-saved a preview/candidate
                    self._rollback(scope)
                return "error", {}, e.error, False
        return res.status, data, res.error, final

    def _lenient_grounding(self, env: ActionEnvelope) -> tuple[ActionEnvelope, list[dict[str, Any]],
                                                               ProtocolError | None]:
        """``answer.final`` under ``grounding_lenient``: the envelope with the invalid
        grounding handles dropped, the dropped entries, and the ``grounding_scored`` refusal (or None). Any other
        tool passes unchanged."""
        spec = self._specs.get(env.tool)
        if spec is None or spec.effects != "final":
            return env, [], None
        from point_cloud_skill.runtime.grounding import lenient_grounding

        with self._lock:
            ctx = self._resolve_context()
            st = self.store.state
            active = np.asarray(st.active, dtype=bool)

            def active_ids(h: Handle) -> np.ndarray | None:
                if h.kind in ("sel", "obj"):
                    table = st.selections if h.kind == "sel" else st.objects
                    ids = table[h].ids if h in table else None
                elif h.kind == "prev":
                    ids = self.previews[h].ids if h in self.previews else None
                else:
                    ps = self.proposal_sets.get(h.parent)
                    ids = ps.candidates.get(h.sub_n) if ps is not None else None
                if ids is None:
                    return None
                ids = np.asarray(ids, dtype=np.int64)
                return ids[active[ids]] if ids.size else ids

            last = self.budget_hook is not None and self._budget().requests_left <= 0
            return lenient_grounding(env, ctx, active_ids, scored=self.grounding_scored, last_request=last)

    def _settle_after_action(self, end: tuple[str, str] | None,
                             keep_executing: bool = False) -> tuple[str, str] | None:
        """Post-action state transitions. Returns ``(outcome, reason)`` if the run ended now. ``keep_executing``:
        the next action of a batch follows, so ``_executing`` stays set."""
        with self._lock:
            self._executing = keep_executing and not self._sm.terminal
            s = self.state
            if s == S.CANCEL_REQUESTED:
                self._sm.to(S.CANCELLED)
                self._approval_cv.notify_all()
                return ("cancelled", "cancel requested")
            if end is not None and s in (S.RUNNING, S.PAUSE_REQUESTED, S.PAUSED):
                self._sm.to(S.FINISHED)
                return end
            if s == S.PAUSE_REQUESTED:
                self._sm.to(S.PAUSED)
        return None

    # ------------------------------------------------------------------------------------------------ controls
    def request_cancel(self) -> RunState:
        """Request cancellation. A running action stops before its tool starts or before its next commit and
        the run becomes CANCELLED when it returns; with no action running the run is CANCELLED now."""
        end = None
        with self._lock:
            if self._sm.terminal:
                return self.state
            self.cancel_token.set()
            if self.state != S.CANCEL_REQUESTED:
                self._sm.to(S.CANCEL_REQUESTED)
            self._approval_cv.notify_all()
            if not self._executing:
                self._sm.to(S.CANCELLED)
                end = ("cancelled", "cancel requested")
        if end is not None:
            self._emit_finished(*end)
        return self.state

    def request_pause(self) -> RunState:
        """Request a pause. It takes effect between actions (PAUSED when the current action returns)."""
        with self._lock:
            s = self.state
            if s in (S.PAUSED, S.PAUSE_REQUESTED):
                return s
            if s not in (S.RUNNING, S.WAITING_FOR_APPROVAL):
                raise IllegalTransition(f"cannot pause in state {s.value}")
            self._sm.to(S.PAUSE_REQUESTED)
            if not self._executing:
                self._sm.to(S.PAUSED)
            return self.state

    def resume(self) -> RunState:
        """Leave PAUSED (or withdraw a pending pause request)."""
        with self._lock:
            s = self.state
            if s == S.RUNNING:
                return s
            if s not in (S.PAUSED, S.PAUSE_REQUESTED):
                raise IllegalTransition(f"cannot resume in state {s.value}")
            self._sm.to(S.RUNNING)
            return self.state

    def finish(self, outcome: str = "no_answer", reason: str = "") -> RunState:
        """End the run as FINISHED with ``outcome`` (e.g. ``no_answer`` when the budget ran out)."""
        with self._lock:
            if self._sm.terminal:
                return self.state
            if self.state not in (S.RUNNING, S.PAUSE_REQUESTED, S.PAUSED):
                raise IllegalTransition(f"cannot finish in state {self.state.value}")
            self._sm.to(S.FINISHED)
        self._emit_finished(outcome, reason)
        return self.state

    def fail(self, reason: str) -> RunState:
        """End the run as FAILED (infrastructure failure)."""
        with self._lock:
            if self._sm.terminal:
                return self.state
            self.cancel_token.set()
            self._sm.to(S.FAILED)
            self._approval_cv.notify_all()
        self._emit_finished("failed", reason)
        return self.state

    def close(self) -> None:
        """Flush the bus and close the transcript. The engine is unusable afterwards. ``run.json`` is rewritten
        when transcript write errors happened after its last write (``transcript_errors``)."""
        self.bus.close()
        self.transcript.close()
        if self.transcript.errors != self._manifest_transcript_errors:
            self._write_manifest()

    def set_config(self, key: str, value: Any) -> None:
        """Add ``key`` to the ``run.json`` config (e.g. the runner's ``prompt_sha256``, known only once the agent
        has built the system prompt) and rewrite ``run.json``."""
        with self._lock:
            self._config[key] = value
        self._write_manifest()

    # ------------------------------------------------------------------------------------------------ approvals
    def resolve_approval(self, token: str, approve: bool) -> bool:
        """Approve or deny a pending destructive command. Returns True if the decision was applied.

        Returns False (and the action fails with ``STALE_STATE``) when approving a token voided by an
        intervening commit, i.e. ``scene_rev`` or ``membership_rev`` differ from those recorded in the token.
        Unknown, already resolved or timed-out tokens also return False.
        """
        reason = ""
        action_id = None
        with self._lock:
            p = self._approvals.get(token)
            if p is not None:
                action_id = p.action_id
            if p is None or p.done:
                accepted = False
                reason = "unknown, expired or already resolved token"
            else:
                st = self.store.state
                p.done = True
                if approve and (st.rev != p.token.expected_rev or
                                getattr(st, "membership_rev", 0) != p.token.membership_rev):
                    p.decision = "void"
                    accepted = False
                    reason = (f"token voided: scene_rev {p.token.expected_rev}->{st.rev}, membership_rev "
                              f"{p.token.membership_rev}->{getattr(st, 'membership_rev', 0)}")
                else:
                    p.decision = bool(approve)
                    accepted = True
                self._approval_cv.notify_all()
        self.emit(EventType.APPROVAL_RESOLVED, {"token": token, "approved": bool(approve), "accepted": accepted,
                                                "by": "human", "reason": reason}, action_id)
        return accepted

    def _await_approval(self, cmd: Command, scope: ActionScope) -> ApprovalToken:
        st = self.store.state
        with self._lock:
            tok = ApprovalToken(token=f"apr:{next(self._seq)}", payload_hash=cmd.payload_hash,
                                expected_rev=cmd.expected_rev, membership_rev=getattr(st, "membership_rev", 0))
            p = _Pending(tok, action_id=scope.action_id)
            self.cancel_token.raise_if_cancelled()
            self._approvals[tok.token] = p
            if self.state in (S.RUNNING, S.PAUSE_REQUESTED):
                self._sm.to(S.WAITING_FOR_APPROVAL)
        payload = _jsonable(cmd.payload)
        req = ApprovalRequest(tok, cmd.kind, payload, scope.tool, scope.action_id, scope.actor,
                              summary=_summarise(cmd.kind, payload))
        self.emit(EventType.APPROVAL_REQUESTED, req.to_dict(), scope.action_id)
        decision = self.approval_policy.decide(req)
        auto = False
        timed_out = False
        with self._lock:
            if decision is not None and not p.done:
                p.done, p.decision, auto = True, bool(decision), True
            deadline = time.monotonic() + float(getattr(self.approval_policy, "timeout_s", 0.0))
            while not p.done and not self.cancel_token.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._approval_cv.wait(left)
            if not p.done:
                timed_out = not self.cancel_token.is_set()
                p.done = True  # void: no later resolution is accepted
            if self.state == S.WAITING_FOR_APPROVAL:
                self._sm.to(S.RUNNING)
            final = p.decision
        if auto:
            self.emit(EventType.APPROVAL_RESOLVED, {"token": tok.token, "approved": bool(final), "accepted": True,
                                                    "by": policy_name(self.approval_policy), "reason": ""},
                      scope.action_id)
        elif timed_out:
            self.emit(EventType.APPROVAL_RESOLVED, {"token": tok.token, "approved": False, "accepted": False,
                                                    "by": "timeout", "reason": "no decision in time"},
                      scope.action_id)
        if self.cancel_token.is_set():
            raise Cancelled("cancelled while waiting for approval")
        if timed_out:
            raise ActionAborted(ErrorInfo(ErrorCode.APPROVAL_REQUIRED, f"{cmd.kind} needs human approval; none "
                                          f"was given within {self.approval_policy.timeout_s:g} s", retryable=True))
        if final == "void":
            raise ActionAborted(ErrorInfo(ErrorCode.STALE_STATE, "approval token voided: the scene changed while "
                                          "waiting for approval; re-check and resubmit", retryable=True))
        if not final:
            raise ActionAborted(ErrorInfo(ErrorCode.APPROVAL_DENIED, f"{cmd.kind} was denied", retryable=False))
        self._check_token(tok)
        return tok

    def _check_token(self, tok: ApprovalToken) -> None:
        st = self.store.state
        if st.rev != tok.expected_rev or getattr(st, "membership_rev", 0) != tok.membership_rev:
            raise ActionAborted(ErrorInfo(
                ErrorCode.STALE_STATE, f"approval token voided by an intervening commit (scene_rev "
                f"{tok.expected_rev}->{st.rev}, membership_rev {tok.membership_rev}->"
                f"{getattr(st, 'membership_rev', 0)})", retryable=True))

    # ------------------------------------------------------------------------------------------------ commits
    def _submit(self, kind: str, payload: dict[str, Any], scope: ActionScope) -> CommitResult:
        self.cancel_token.raise_if_cancelled()
        if kind not in COMMAND_KINDS:
            raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, f"tool submitted unknown command kind {kind!r}"))
        try:
            cmd = Command.create(f"cmd:{next(self._seq)}", kind, payload, scope.base_rev)
        except (TypeError, ValueError) as e:
            raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, f"invalid command payload: {e}")) from None
        tok = None
        if kind in DESTRUCTIVE_KINDS:
            tok = self._await_approval(cmd, scope)
            ref = self._snapshot()
            scope.artifacts.append(ref)
        return self._commit(cmd, scope, tok)

    def _commit(self, cmd: Command, scope: ActionScope | None, tok: ApprovalToken | None) -> CommitResult:
        with self._commit_lock:
            if tok is not None:
                self._check_token(tok)
            if scope is not None:
                self.cancel_token.raise_if_cancelled()  # immediately before commit
            res = self.store.commit(cmd)
        if not res.ok:
            err = res.error or ErrorInfo(ErrorCode.STALE_STATE, "commit rejected")
            raise ActionAborted(err)
        rec = {"command": _jsonable(cmd.to_dict()), "result": _jsonable(res.to_dict())}
        # the actor of the action that made the commit (agent, human, script)
        self._emit_committed(cmd, res, scope.actor if scope is not None else "engine",
                             scope.action_id if scope is not None else None)
        if scope is not None:
            scope.commits.append(rec)
            scope.state_changed = True
            for h in res.created:
                if h not in scope.created:
                    scope.created.append(h)
            scope.base_rev = res.new_rev
        return res

    def _rollback(self, scope: ActionScope) -> None:
        """Undo this action's own commits after a later step failed (nothing commits partially)."""
        for _ in list(scope.commits):
            st = self.store.state
            try:
                undo = Command.create(f"cmd:{next(self._seq)}", "undo", {}, st.rev)
                with self._commit_lock:
                    res = self.store.commit(undo)
                if res.ok:
                    self._emit_committed(undo, res, "rollback", scope.action_id)
            except Exception as e:  # noqa: BLE001
                res = None
                self.emit(EventType.ERROR, {"code": "INTERNAL", "message": f"rollback failed: {e!r}"},
                          scope.action_id)
            self.emit(EventType.WARNING, {"code": "ROLLBACK", "message": "undid a partial commit of a failed action",
                                          "ok": bool(res and res.ok)}, scope.action_id)

    def commit_human(self, kind: str, payload: dict[str, Any]) -> CommitResult:
        """Commit a human (GUI) command through the store, outside any action. No approval is asked (the human
        is the approver); a destructive kind still gets a snapshot first. Pending approval tokens are voided
        by the revision change. Emits a ``human_input`` event with ``kind: "commit"``."""
        cmd = Command.create(f"cmd:{next(self._seq)}", kind, payload, self.store.state.rev)
        if kind in DESTRUCTIVE_KINDS:
            self._snapshot()
        with self._commit_lock:
            res = self.store.commit(cmd)
        self.emit(EventType.HUMAN_INPUT, {"kind": "commit", "command": _jsonable(cmd.to_dict()),
                                          "result": _jsonable(res.to_dict())})
        if res.ok:
            self._emit_committed(cmd, res, "human", None)
        return res

    def _emit_committed(self, cmd: Command, res: CommitResult, actor: str, action_id: str | None) -> None:
        """``command_committed``: one event per successful store commit, any actor."""
        st = self.store.state
        self.emit(EventType.COMMAND_COMMITTED, {
            "actor": actor, "command": _jsonable(cmd.to_dict()), "result": _jsonable(res.to_dict()),
            "scene_rev": int(st.rev), "membership_rev": int(st.membership_rev)}, action_id)

    def _snapshot(self) -> ArtifactRef:
        st = self.store.state
        rel = f"snapshots/rev_{st.rev:04d}.npz"
        path = self.rundir.abs(rel)
        snapshot_store(self.store, path)
        from point_cloud_skill.runtime.artifacts import sha256_bytes

        ref = ArtifactRef(path=rel, kind="snapshot", sha256=sha256_bytes(path.read_bytes()))
        self.emit(EventType.ARTIFACT, ref.to_dict())
        return ref

    # ------------------------------------------------------------------------------------------------ registries
    def _register_render(self, record: RenderRecord, images: dict[str, np.ndarray], show: tuple[str, ...],
                         scope: ActionScope) -> RenderRecord:
        with self._lock:
            h = self.counters.next("r")
        paths: dict[str, str] = {}
        png_sha: dict[str, str] = {}
        variants = image_variants(images)
        for v, arr in variants.items():
            ref = self.rundir.write_render_png(h.n, v, np.asarray(arr))
            paths[v] = ref.path
            png_sha[v] = ref.sha256
        buffers: dict[str, np.ndarray] = {}
        for name in ("ids", "depth"):
            if name in images:
                extra = {}
                if name == "ids" and images.get("cutaway_hidden") is not None:
                    extra["cutaway_hidden"] = np.sort(np.asarray(images["cutaway_hidden"], dtype=np.int64).ravel())
                paths[name] = self.rundir.write_render_buffer(h.n, name, np.asarray(images[name]), **extra).path
                buffers[name] = np.asarray(images[name])
        rec = with_render_id(record, h, paths, png_sha)
        with self._lock:
            self.renders[h] = RenderEntry(rec, paths, buffers or None, scope.action_id)
            self._evict_buffers()
            scope.renders.append(h)
            for v in show:
                if v in variants:
                    scope.attachments.append((h, v))
        self.emit(EventType.RENDER, {"record": rec.to_dict(), "paths": paths,
                                     "shown": [v for v in show if v in variants]}, scope.action_id)
        return rec

    def _register_bare_render(self, record: RenderRecord, scope: ActionScope) -> RenderRecord:
        """A render returned in ``ToolResult.renders`` without going through ``register_render``."""
        with self._lock:
            if record.render_id is not None and record.render_id in self.renders:
                return self.renders[record.render_id].record
            h = self.counters.next("r")
            rec = replace(record, render_id=h)
            self.renders[h] = RenderEntry(rec, dict(rec.variants), None, scope.action_id)
            scope.renders.append(h)
            shown = [v for v in IMAGE_VARIANTS if v in rec.variants]
            for v in shown:
                scope.attachments.append((h, v))
        self.emit(EventType.RENDER, {"record": rec.to_dict(), "paths": dict(rec.variants), "shown": shown},
                  scope.action_id)
        return rec

    def _evict_buffers(self) -> None:
        keep = sorted(self.renders)[-RENDER_BUFFER_CACHE:]
        for h, e in self.renders.items():
            if h not in keep and e.images is not None:
                e.images = None

    def _get_render(self, h: Handle, check_fresh: bool = True) -> RenderEntry:
        with self._lock:
            e = self.renders.get(h)
        if e is None or h.kind != "r":
            raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"unknown render {h}", True))
        rev = self.store.state.rev
        if check_fresh and e.record.scene_rev != rev:
            raise ActionAborted(ErrorInfo(ErrorCode.STALE_RENDER, f"{h} shows scene_rev {e.record.scene_rev}; "
                                          f"current is {rev}", True, ["view.preset", "view.set"]))
        if e.images is None:
            buffers = {}
            for name in ("ids", "depth"):
                if name in e.paths:
                    with np.load(self.rundir.abs(e.paths[name])) as z:
                        buffers[name] = z[name]
            e.images = buffers
        return e

    def _add_preview(self, ids: Any, provenance: dict[str, Any], scope: ActionScope) -> Handle:
        with self._lock:
            h = self.counters.next("prev")
            obs_n = self._latest_obs.n if self._latest_obs is not None else -1  # TTL clock
            self.previews[h] = PreviewEntry(h, _sorted_ids(ids), scope.base_rev, obs_n, _jsonable(provenance))
        return h

    def _register_proposal_set(self, candidates: dict[int, Any], cache_key: str | None, meta: dict[str, Any],
                               scope: ActionScope) -> Handle:
        cands: dict[int, np.ndarray] = {}
        for k, ids in candidates.items():
            if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1:
                raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, f"candidate numbers must be ints >= 1, got {k!r}"))
            cands[int(k)] = _sorted_ids(ids)
        with self._lock:
            h = self.counters.next("ps")
        arrays = {f"c{k}": v for k, v in sorted(cands.items())}
        hashes = {str(k): membership_hash(v) for k, v in sorted(cands.items())}
        from point_cloud_skill.runtime.artifacts import npz_bytes

        ref = self.rundir.write(f"artifacts/ps_{h.n}.npz",
                                npz_bytes(**arrays, hashes=np.array(json.dumps(hashes, sort_keys=True))),
                                "proposal_set")
        entry = ProposalSetEntry(h, scope.base_rev, self.store.state.geometry_fingerprint, cands, cache_key,
                                 _jsonable(meta), scope.action_id)
        with self._lock:
            self.proposal_sets[h] = entry
        scope.artifacts.append(ref)
        self.emit(EventType.ARTIFACT, {**ref.to_dict(), "handle": str(h), "n_candidates": len(cands),
                                       "cache_key": cache_key}, scope.action_id)
        return h

    def _get_proposal_set(self, h: Handle, check_fresh: bool = True) -> ProposalSetEntry:
        ps = h.parent or h
        with self._lock:
            e = self.proposal_sets.get(ps) if ps.kind == "ps" else None
        if e is None:
            raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"unknown proposal set {ps}", True))
        rev = self.store.state.rev
        if check_fresh and e.scene_rev != rev:
            raise ActionAborted(ErrorInfo(ErrorCode.STALE_PROPOSAL, f"{ps} was made at scene_rev {e.scene_rev}; "
                                          f"current is {rev}", True, ["candidate.propose"]))
        return e

    def _membership(self, h: Handle, scope: ActionScope) -> np.ndarray:
        st = self.store.state
        if h.kind in ("sel", "obj"):
            table = st.selections if h.kind == "sel" else st.objects
            if h not in table:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"unknown handle {h}", True))
            return np.asarray(table[h].ids, dtype=np.int64)
        if h.kind == "prev":
            with self._lock:
                e = self.previews.get(h)
            if e is None:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"unknown preview {h}", True))
            if e.scene_rev != st.rev:
                raise ActionAborted(ErrorInfo(ErrorCode.STALE_STATE, f"{h} was made at scene_rev {e.scene_rev}; "
                                              f"current is {st.rev}", True, ["select.pick"]))
            return e.ids
        if h.kind == "ps" and h.is_candidate:
            e2 = self._get_proposal_set(h)
            if h.sub_n not in e2.candidates:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"{h.parent} has no candidate c:{h.sub_n}",
                                              True))
            return e2.candidates[h.sub_n]  # type: ignore[index]
        raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"{h} is not a membership handle", True))

    def _write_artifact(self, name: str, data: Any, kind: str, scope: ActionScope | None) -> ArtifactRef:
        rel = f"artifacts/{name}"
        if isinstance(data, np.ndarray):
            ref = self.rundir.write_npy(rel, data, kind)
        elif isinstance(data, (dict, list)):
            ref = self.rundir.write_json(rel, _jsonable(data), kind)
        elif isinstance(data, (bytes, bytearray)):
            ref = self.rundir.write(rel, bytes(data), kind)
        else:
            raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, f"cannot write artifact of type {type(data).__name__}"))
        if scope is not None:
            scope.artifacts.append(ref)
        self.emit(EventType.ARTIFACT, ref.to_dict(), scope.action_id if scope else None)
        return ref

    def _set_view(self, camera: Any = _UNSET, crop: Any = _UNSET, cutaway: Any = _UNSET, proposal_set: Any = _UNSET,
                  action_id: str | None = None) -> ViewState:
        with self._lock:
            cur = self.view
            if camera is not _UNSET and not isinstance(camera, Camera):
                raise ActionAborted(ErrorInfo(ErrorCode.INTERNAL, "set_view: camera must be a Camera"))
            new = ViewState(camera=cur.camera if camera is _UNSET else camera,
                            crop=cur.crop if crop is _UNSET else crop,
                            cutaway=cur.cutaway if cutaway is _UNSET else cutaway,
                            proposal_set=cur.proposal_set if proposal_set is _UNSET else proposal_set)
            changed = self._view is None or new.to_dict() != cur.to_dict()
            self._view = new
        if changed:
            self.emit(EventType.VIEW_CHANGED, {**new.to_dict(), "scene_rev": self.store.state.rev}, action_id)
        return new

    def _absorb_result(self, res: ToolResult, scope: ActionScope) -> None:
        for rec in res.renders:
            if rec.render_id is None or rec.render_id not in self.renders:
                self._register_bare_render(rec, scope)
        for h in res.created:
            if h not in scope.created:
                scope.created.append(h)
        known = {a.path for a in scope.artifacts}
        for a in res.artifacts:
            if a.path not in known:
                scope.artifacts.append(a)
                self.emit(EventType.ARTIFACT, a.to_dict(), scope.action_id)
        for w in res.warnings:
            scope.warnings.append(w)
        for w in scope.warnings:
            self.emit(EventType.WARNING, w.to_dict(), scope.action_id)
        if res.state_changed:
            scope.state_changed = True

    # ------------------------------------------------------------------------------------------------ final answer
    def _finalize(self, env: ActionEnvelope, scope: ActionScope,
                  resolved: list[dict[str, Any]] | None = None,
                  dropped: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Grounding -> ``artifacts/grounding_<role>_<i>.npy`` + world AABB; answer.json.
        ``resolved``: the tool's grounding with previews/candidates replaced by the ``sel:n`` it saved (each entry
        keeps ``source``). Default: the action's grounding as given. ``dropped``: grounding
        handles dropped under ``grounding_lenient``, recorded as ``grounding_dropped``."""
        args = dict(env.args)
        args.setdefault("abstain", False)
        st = self.store.state
        out = []
        grounding = resolved if resolved is not None else args.get("grounding", [])
        for i, g in enumerate(grounding, 1):
            try:
                h = Handle.parse(g["handle"])
            except (HandleError, KeyError, TypeError) as e:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"grounding {i}: {e}", True)) from None
            table = st.selections if h.kind == "sel" else st.objects if h.kind == "obj" else None
            if table is None:
                raise ActionAborted(ErrorInfo(ErrorCode.PRECONDITION_FAILED, f"{h}: only sel/obj handles can ground "
                                              f"an answer; save previews and candidates first", True, ["select.save"]))
            if h not in table:
                raise ActionAborted(ErrorInfo(ErrorCode.UNKNOWN_HANDLE, f"unknown handle {h}", True))
            ids = np.asarray(table[h].ids, dtype=np.int64)
            active = ids[np.asarray(st.active)[ids]] if ids.size else ids
            ref = self._write_artifact(f"grounding_{g['role']}_{i}.npy", ids, "grounding", scope)
            box = None
            if active.size:
                pts = np.asarray(st.xyz)[active]
                box = {"min": pts.min(axis=0).tolist(), "max": pts.max(axis=0).tolist()}
            entry = {"handle": str(h), "role": g["role"], "point_ids": ref.path, "n_total": int(ids.size),
                     "n_active": int(active.size), "box": box}
            if g.get("source"):
                entry["source"] = g["source"]
            out.append(entry)
        answer = {**args, "grounding": out, "action_id": env.action_id, "run_id": self.run_id,
                  "scene_id": st.scene_id, "scene_rev": st.rev, "membership_rev": getattr(st, "membership_rev", 0)}
        if dropped:
            answer["grounding_dropped"] = list(dropped)
        ref = self._write_artifact("answer.json", answer, "answer", scope)
        self.outcome = {"outcome": "answer", "answer_path": ref.path}
        return {"answer_path": ref.path}

    # ------------------------------------------------------------------------------------------------ human input
    def inject_human(self, text: str, hint: Hint | None = None) -> dict[str, Any]:
        """Queue a human message (and optional hint) for the next observation's ``human_input``. Hint point IDs
        go to ``artifacts/hint_<n>.npy``; the entry keeps the view record (with its ``scene_rev``) so the hint
        stays bound to the view it was made in. Returns the queued entry.

        A hint whose ``view_record.scene_rev`` differs from the current ``scene_rev`` (made before a geometry
        change) raises ValueError and nothing is queued."""
        entry: dict[str, Any] = {"text": str(text), "t": float(self.clock())}
        if hint is not None:
            ids = _sorted_ids(hint.point_ids)
            if ids.size == 0:
                raise ValueError("a hint needs at least one point ID")
            st = self.store.state
            hint_rev = dict(hint.view_record).get("scene_rev")
            if hint_rev is not None and int(hint_rev) != int(st.rev):
                raise ValueError(f"stale hint: it was made on scene_rev {int(hint_rev)} but the scene is now at "
                                 f"scene_rev {int(st.rev)} (geometry changed); make the hint again")
            if ids[-1] >= len(st.xyz):
                raise ValueError("hint point ID out of range")
            n = next(self._seq)
            ref = self._write_artifact(f"hint_{n}.npy", ids, "hint", None)
            view = _jsonable(dict(hint.view_record))
            view.setdefault("scene_rev", st.rev)
            entry["hint"] = {"view_record": view, "point_ids_artifact": ref.path, "n_points": int(ids.size),
                             "xyz_centroid": [float(v) for v in np.asarray(st.xyz)[ids].mean(axis=0)]}
        with self._lock:
            self._human_queue.append(entry)
        self.emit(EventType.HUMAN_INPUT, {"kind": "text", **entry})
        return entry

    @property
    def human_pending(self) -> int:
        """Number of queued human-input entries not yet delivered."""
        return len(self._human_queue)

    def unsolicited_observation(self) -> Observation:
        """An observation with ``action_id: null`` (e.g. a human message while the agent is idle). Delivers the
        queued human input and the current state."""
        with self._exec_lock:
            if self._latest_obs is None:
                raise EngineError("call initial_observation() first")
            scope = ActionScope(action_id=None, actor="human", tool=None, action_index=self._action_index,
                                base_rev=self.store.state.rev)
            return self._observation(None, "ok", {}, None, scope)

    def _add_memo(self, env: ActionEnvelope, not_run: bool = False) -> None:
        """Keep the action's memo, tagged with its source observation; ``not_run``: the action itself was not run
        (a batch ``not_run`` entry; the memo is still the model's note)."""
        try:
            src = Handle.parse(env.observation_id)
            if src.kind != "o":
                raise HandleError("not an observation")
        except HandleError:
            src = self._latest_obs  # type: ignore[assignment]
        with self._lock:
            if not_run and any(m.text == (env.memo or "") and m.source == src for m in self._memos):
                return  # e.g. the same memo on an exact duplicate
            self._memos.append(Memo(text=env.memo or "", source=src, not_run=not_run))

    # ------------------------------------------------------------------------------------------------ observation
    def _resolve_context(self) -> ResolveContext:
        st = self.store.state
        return ResolveContext(
            track=self.track, edit=self.edit, scene_rev=st.rev, latest_observation=str(self._latest_obs),
            specs=self._specs,
            renders={h: RenderInfo(e.record.scene_rev, e.record.marks) for h, e in self.renders.items()},
            proposal_sets={h: ProposalInfo(e.scene_rev, frozenset(e.candidates)) for h, e in self.proposal_sets.items()},
            persistent=frozenset(st.selections) | frozenset(st.objects),
            previews={h: PreviewInfo(e.scene_rev, e.created_at_obs) for h, e in self.previews.items()})

    def _ledger_now(self) -> Ledger:
        st = self.store.state
        current = {h: s.name for t in (st.selections, st.objects) for h, s in t.items()}
        for h, name in self._seen.items():
            if h not in current:
                self._removed[h] = name
        for h in current:
            self._removed.pop(h, None)
        self._seen.update(current)
        return build_ledger(st, self._memos, self._removed)

    def _budget(self) -> Budget:
        if self.budget_hook is None:
            return UNLIMITED_BUDGET
        return self.budget_hook(self)

    def _budget_card(self) -> dict[str, Any]:  # images: None without an image budget
        b = self._budget()
        return {"requests": b.requests_left, "images": b.images_left}

    def _images_allowed(self, scope: ActionScope) -> int:
        caps = [c for c in (self.image_policy.max_per_obs, self._budget().images_left) if c is not None]
        if not caps:  # no harness image limit
            return 1 << 30
        return max(0, min(caps) - len(scope.attachments))

    def _not_shown_reason(self, missing: list[str], budget: Budget) -> str:
        """One line for a batch entry whose renders got no image (): why, that marks never shown must not
        be used, and how to see the render."""
        caps = [c for c in (self.max_batch_images, budget.images_left) if c is not None]
        cap = max(0, min(caps)) if caps else 0
        why = (f"the image budget allows {cap} more" if budget.images_left is not None and budget.images_left == cap
               else f"a reply's observation shows at most {cap} images")
        marked = any(self.renders[Handle.parse(h)].record.marks for h in missing
                     if Handle.parse(h) in self.renders)
        tail = "; its marks were never shown, so do not pick from them" if marked else ""
        return f"{', '.join(missing)} not shown: {why}{tail}; re-render to see it"

    def _batch_images(self, scopes: list[ActionScope | None], limit: int | None) -> list[Any]:
        """Images of an observation answering a batch: each action's own selection (the
        image policy, as for a single action), in action order, identical render+variant once, re-indexed from 1.
        No cap by default; ``min(max_batch_images, limit)`` when either is set."""
        records = {h: e.record for h, e in self.renders.items()}
        caps = [c for c in (self.max_batch_images, limit) if c is not None]
        cap = max(0, min(caps)) if caps else 1 << 30
        out: list[Any] = []
        for sc in scopes:
            if sc is None:
                continue
            for ref in select_images(sc.attachments, records, self.image_policy):
                if len(out) < cap and all((r.render_id, r.variant) != (ref.render_id, ref.variant) for r in out):
                    out.append(replace(ref, index=len(out) + 1))
        return out

    def _observation(self, action_id: str | None, status: str, data: dict[str, Any], error: ErrorInfo | None,
                     scope: ActionScope, scene_card: dict[str, Any] | None = None,
                     batch: tuple[list[dict[str, Any]], list[ActionScope | None]] | None = None) -> Observation:
        """Build, validate and emit one observation (always schema-valid; falls back to ``INTERNAL``). ``batch``:
        the entries and scopes of a batch reply: the images come from every action in
        order (:meth:`_batch_images`) and each entry lists its renders left without an image as ``not_shown``."""
        with self._lock:
            oid = self.counters.next("o")
            self._latest_obs = oid
            human, self._human_queue = self._human_queue, []
            budget = self._budget()
            entries = None
            if batch is None:
                images = select_images(scope.attachments, {h: e.record for h, e in self.renders.items()},
                                       self.image_policy, limit=budget.images_left)
            else:
                images = self._batch_images(batch[1], budget.images_left)
                shown = {r.render_id for r in images}
                entries = []
                for e, sc in zip(*batch):
                    e = dict(e)
                    if sc is not None:
                        attached = {h for h, _ in sc.attachments}
                        missing = [str(h) for h in sc.renders if h in attached and h not in shown]
                        if missing:
                            e["not_shown"] = missing
                            if isinstance(e.get("result"), dict):  # the result says so itself
                                e["result"] = {**e["result"], "image_not_shown": True,
                                               "image_not_shown_reason": self._not_shown_reason(missing,
                                                                                                budget)}
                    entries.append(e)
            ledger = self._ledger_now()
            view = self.view
            st = self.store.state

            def build(status: str, data: dict[str, Any], error: ErrorInfo | None,
                      warnings: list[ToolWarning], entries: list[dict[str, Any]] | None) -> Observation:
                return Observation(observation_id=oid, action_id=action_id, run_status=self.state, status=status,
                                   scene_rev=st.rev, state_changed=scope.state_changed, result=data,
                                   created=list(scope.created), warnings=warnings, error=error, images=images,
                                   view_state=view, ledger=ledger, budget=budget, scene_card=scene_card,
                                   human_input=human or None, batch=entries)
            try:
                obs = build(status, _jsonable(data), error, list(scope.warnings),
                            None if entries is None else _jsonable(entries))
                obs.to_json()
            except (TypeError, ValueError, WireError) as e:
                obs = build("error", {}, ErrorInfo(ErrorCode.INTERNAL, f"observation could not be built: {e}"), [],
                            None)
                obs.to_json()
        self.emit(EventType.OBSERVATION, obs.to_dict(), action_id)
        return obs

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def _on_state_change(self, old: RunState, new: RunState) -> None:
        self.bus.emit(EventType.RUN_STATE, {"from": old.value, "to": new.value})

    def _emit_finished(self, outcome: str, reason: str) -> None:
        with self._lock:
            if self._finished_emitted:
                return
            self._finished_emitted = True
            if self.outcome is None or outcome != "answer":
                self.outcome = {**(self.outcome or {}), "outcome": outcome}
            self.outcome["reason"] = reason
            self.outcome["state"] = self.state.value
        self._write_manifest()
        self.emit(EventType.RUN_FINISHED, dict(self.outcome))

    def _adapter(self) -> str:
        st = self.store.state
        a = getattr(st, "adapter", None) or getattr(self.store, "adapter", None)
        return str(a) if a else str(st.scene_id).split(":", 1)[0]

    def _display_question(self) -> dict[str, str]:
        """``{"question": text}`` when the run config carries the task's own question (display only: a benchmark's
        dataset question without the prompt around it; the GUI's plain view shows it). Never sent to the agent."""
        q = self._config.get("question")
        return {"question": q} if isinstance(q, str) and q.strip() else {}

    def _write_manifest(self) -> None:
        st = self.store.state
        versions: dict[str, str] = {"python": platform.python_version()}
        try:
            from importlib.metadata import PackageNotFoundError, version
            for pkg in ("numpy", "jsonschema", "Pillow"):
                try:
                    versions[pkg] = version(pkg)
                except PackageNotFoundError:
                    pass
        except ImportError:  # pragma: no cover
            pass
        manifest = {
            "run_id": self.run_id,
            "contracts_version": CONTRACTS_VERSION,
            "protocol": PROTOCOL_VERSION,
            "track": self.track,
            "edit": self.edit,
            "scene": {**_jsonable(self.scene_info), "scene_id": st.scene_id, "adapter": self._adapter(),
                      "geometry_fingerprint": st.geometry_fingerprint, "n_points": int(len(st.xyz))},
            "seeds": {"engine": self.seed},
            "versions": versions,
            "config": _jsonable({**self._config, "image_policy": self.image_policy.to_dict(),
                                 "approval_policy": policy_name(self.approval_policy),
                                 "repeated_failure_ends_run": self.repeated_failure_ends_run,
                                 "initial_view": self.initial_view,
                                 "initial_cutaway": self.initial_cutaway,
                                 "first_view": self.first_view,
                                 "mark_permutation_seed": self.mark_permutation_seed,
                                 "max_batch": self.max_batch, "max_batch_images": self.max_batch_images}),
            "metrics": {"actions": self.agent_actions},
            "transcript_errors": self.transcript.errors,
            "images_evicted_provider_guard": self.images_evicted_provider_guard,
            "tools": sorted(self._specs),
            "tools_enabled": self.tools_enabled,
            "outcome": self.outcome,
        }
        self._manifest_transcript_errors = self.transcript.errors
        self.rundir.write_manifest(manifest)


def _summarise(kind: str, payload: dict[str, Any]) -> str:
    """One-line description of a destructive command for an approval prompt."""
    h = payload.get("handle")
    if kind == "points.delete":
        return f"delete (deactivate) the points of {h}"
    if kind == "points.transform":
        return (f"transform {h}: translate {payload.get('translate')}, rotate_z_deg {payload.get('rotate_z_deg')}, "
                f"frame {payload.get('frame', 'world')}")
    return f"{kind} {json.dumps(payload)[:120]}"
