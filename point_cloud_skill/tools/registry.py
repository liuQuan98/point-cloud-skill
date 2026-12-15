"""``ToolRegistry``: the ``ToolRegistryLike`` over the v1 tool set.

```python
reg = ToolRegistry.default()     # every tool (track T2, edit on)
reg.specs()                      # {name: ToolSpec} for every track; the engine gates track/edit
reg.call(name, args, ctx)        # ToolResult; may raise ActionAborted (engine turns it into an error observation)
promptdoc.render(reg)            # the prompt-facing tool reference for reg.track / reg.edit
```

The registry's ``track``/``edit`` choose what the prompt documents; the engine's own ``track``/``edit`` gate
execution (``call`` re-checks them against ``ctx`` as a second line of defence). One registry may serve several
engines: per-run tool-layer memory is keyed by the run directory.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from point_cloud_skill.contracts import ErrorCode, ErrorInfo, ToolResult, ToolSpec
from point_cloud_skill.runtime.protocol import tool_enabled
from point_cloud_skill.tools import candidate, edit, measure, select, storage, view
from point_cloud_skill.tools.rendering import Session
from point_cloud_skill.tools.specs import PROMPT_META, TOOL_SPECS, PromptMeta

ToolFn = Callable[[dict[str, Any], Any, "ToolEnv"], ToolResult]

IMPLEMENTATIONS: dict[str, ToolFn] = {
    "view.preset": view.view_preset,
    "view.set": view.view_set,
    "view.orbit": view.view_orbit,
    "view.ego": view.view_ego,
    "view.crop": view.view_crop,
    "select.pick": select.select_pick,
    "select.save": select.select_save,
    "select.show": view.select_show,
    "candidate.propose": candidate.candidate_propose,
    "candidate.inspect": candidate.candidate_inspect,
    "candidate.children": candidate.candidate_children,
    "select.from_candidates": select.select_from_candidates,
    "select.grow": select.select_grow,
    "select.combine": select.select_combine,
    "select.region": select.select_region,
    "measure.distance": measure.measure_distance,
    "measure.box": measure.measure_box,
    "measure.height": measure.measure_height,
    "relation.query": measure.relation_query,
    "edit.transform": edit.edit_transform,
    "edit.delete": edit.edit_delete,
    "edit.undo": edit.edit_undo,
    "storage.delete": storage.storage_delete,
    "storage.regenerate": storage.storage_regenerate,
    "answer.final": edit.answer_final,
}

#: Tools whose backend is not available yet: kept in ``specs()`` (they validate and return ``INVALID_ARGS``
#: "not yet available"), left out of the prompt. Empty now (``select.grow`` and ``region`` are implemented).
UNAVAILABLE: dict[str, str] = {}


class ToolEnv:
    """What tool functions get besides ``args`` and ``ctx``: the proposal ``seed``, an optional on-disk proposal
    cache, the per-run :class:`Session`, ``mask3d`` (a
    :class:`point_cloud_skill.segment.mask3d_proposals.Mask3DSource` or None: the run's Mask3D condition and masks)
    and ``storage`` (the host's storage hook, :class:`point_cloud_skill.tools.storage.StorageHook`, or None: the
    ``storage.*`` tools then fail with ``PRECONDITION_FAILED``). Both may be assigned after construction."""

    def __init__(self, seed: int = 0, proposal_cache_dir: str | Path | None = None, mask3d: Any = None,
                 storage: Any = None) -> None:
        self.seed = int(seed)
        self.proposal_cache_dir = proposal_cache_dir
        self.mask3d = mask3d
        self.storage = storage
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def session(self, ctx: Any) -> Session:
        """The tool-layer memory of ``ctx``'s run (keyed by run directory)."""
        key = str(getattr(ctx, "run_dir", ""))
        with self._lock:
            return self._sessions.setdefault(key, Session())

    def disk_cache(self) -> Any:
        """A ``point_cloud_skill.segment.ProposalCache`` when a cache directory was configured, else None."""
        if self.proposal_cache_dir is None:
            return None
        from point_cloud_skill.segment import ProposalCache

        return ProposalCache(self.proposal_cache_dir)


class ToolRegistry:
    """The v1 tools. ``track`` (``T0``/``T1``/``T2``) and ``edit`` select what :func:`promptdoc.render` documents;
    ``seed`` drives the proposals (recorded in each proposal set's meta); ``proposal_cache_dir`` enables the
    verified on-disk proposal cache (default: in-process memo only). ``mask3d`` (a ``Mask3DSource``) enables
    ``candidate.propose scale:"mask3d"`` for the run's condition; the prompt offers the scale only when its masks are
    loaded (:attr:`prompt_options`). ``storage``: the host's storage hook (``ToolEnv.storage``).
    The defaults (``T2``, edit on) document every tool."""

    def __init__(self, track: str = "T2", edit: bool = True, *, seed: int = 0,
                 proposal_cache_dir: str | Path | None = None, mask3d: Any = None, storage: Any = None) -> None:
        if track not in ("T0", "T1", "T2"):
            raise ValueError(f"track must be T0, T1 or T2, got {track!r}")
        self.track = track
        self.edit = bool(edit)
        self.env = ToolEnv(seed, proposal_cache_dir, mask3d, storage)
        self._specs: dict[str, ToolSpec] = dict(TOOL_SPECS)
        self._fns: dict[str, ToolFn] = dict(IMPLEMENTATIONS)
        missing = set(self._specs) ^ set(self._fns)
        if missing:
            raise RuntimeError(f"specs and implementations differ: {sorted(missing)}")

    @classmethod
    def default(cls, track: str = "T2", edit: bool = True) -> "ToolRegistry":
        """The standard registry for a run's ``track`` and ``edit`` flag (seed 0, no disk cache; default: every
        tool)."""
        return cls(track, edit)

    # -- ToolRegistryLike
    def specs(self) -> dict[str, ToolSpec]:
        """Every tool spec ``{name: ToolSpec}``, all tracks."""
        return dict(self._specs)

    def all_specs(self) -> dict[str, ToolSpec]:
        """Same as :meth:`specs` (the engine prefers ``all_specs`` when present)."""
        return self.specs()

    def call(self, name: str, args: dict[str, Any], ctx: Any) -> ToolResult:
        """Run tool ``name`` with engine-validated ``args`` (raw JSON) and a ``ToolContext``. Returns a
        ``ToolResult``; tools may raise ``ActionAborted``. Unknown or disabled tools give an error result."""
        spec = self._specs.get(name)
        if spec is None:
            return ToolResult("error", error=ErrorInfo(ErrorCode.UNKNOWN_TOOL, f"unknown tool {name!r}"))
        track = getattr(ctx, "track", self.track)
        edit_flag = getattr(ctx, "edit", self.edit)
        if not tool_enabled(spec, track, edit_flag):
            return ToolResult("error", error=ErrorInfo(ErrorCode.TOOL_NOT_IN_TRACK,
                                                       f"{name} is not enabled for track {track} (edit={edit_flag})"))
        return self._fns[name](dict(args), ctx, self.env)

    def first_view(self, layout: str, ctx: Any) -> ToolResult:
        """The composite first view of ``o:0`` (called by the engine, never an agent tool):
        :func:`point_cloud_skill.tools.first_view.first_view`. May raise ``ActionAborted``."""
        from point_cloud_skill.tools.first_view import first_view

        return first_view(layout, ctx, self.env)

    # -- prompt support
    @property
    def prompt_options(self) -> tuple[str, ...]:
        """Prompt template option flags of this run (``@if opt:NAME``): ``mask3d`` when the Mask3D scale is usable
        (condition ``masks`` or ``labels`` and masks loaded), plus ``mask3d_labels`` in the labels condition. Only
        T1/T2 registries offer it (``candidate.propose`` is T1)."""
        m = self.env.mask3d
        if m is None or self.track not in ("T1", "T2"):
            return ()
        return tuple(m.prompt_options)

    def enabled_specs(self, track: str | None = None, edit: bool | None = None) -> dict[str, ToolSpec]:
        """Specs enabled for ``track``/``edit`` (default: the registry's), in protocol table order."""
        t = self.track if track is None else track
        e = self.edit if edit is None else edit
        return {n: s for n, s in self._specs.items() if tool_enabled(s, t, e)}

    def prompt_meta(self, name: str) -> PromptMeta:
        """Prompt presentation of tool ``name``."""
        return PROMPT_META[name]
