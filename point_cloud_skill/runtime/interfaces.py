"""Narrow interfaces the engine needs from the store, the renderer and the tool registry.

These are structural ``Protocol`` types: the real implementations do not need to inherit from them.
The fakes in :mod:`point_cloud_skill.testing.fakes` and :mod:`point_cloud_skill.runtime.fakes` satisfy them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Protocol, runtime_checkable

from point_cloud_skill.contracts import Command, CommitResult, SceneState, ToolResult, ToolSpec

if TYPE_CHECKING:  # pragma: no cover
    from point_cloud_skill.runtime.context import ToolContext


@runtime_checkable
class StoreLike(Protocol):
    """What the engine uses from ``SceneStore``.

    - ``state``: the current read-only :class:`SceneState` (``rev`` = geometry ``scene_rev``, ``membership_rev``,
      ``selections``, ``objects``, ``xyz``, ``active``, ``scene_id``, ``geometry_fingerprint``).
    - ``commit(cmd)``: atomic and revision-checked; the single writer. ``CommitResult.created`` carries the
      ``sel``/``obj`` handles the store allocated.

    Optional, used when present: ``snapshot(path)`` (full state to ``path``; the engine falls back to writing
    ``xyz``/``active``/``rgb`` itself) and ``adapter`` (str, for the scene card).
    """

    @property
    def state(self) -> SceneState: ...

    def commit(self, cmd: Command) -> CommitResult: ...


@runtime_checkable
class ToolRegistryLike(Protocol):
    """What the engine uses from ``ToolRegistry``.

    - ``specs()``: every known tool spec, as a ``Mapping[name, ToolSpec]`` or an iterable of ``ToolSpec``. It
      should include tools outside the run's track so the engine can answer ``TOOL_NOT_IN_TRACK`` rather than
      ``UNKNOWN_TOOL``; the engine does the track and edit gating itself. If the registry has ``all_specs()``,
      that is preferred over ``specs()``.
    - ``call(name, args, ctx)``: run one tool with already-validated ``args`` (raw JSON, handles as strings) and
      a :class:`~point_cloud_skill.runtime.context.ToolContext`. Returns a ``ToolResult``; may raise
      :class:`~point_cloud_skill.runtime.errors.ActionAborted`.
    """

    def specs(self) -> Mapping[str, ToolSpec] | Iterable[ToolSpec]: ...

    def call(self, name: str, args: dict[str, Any], ctx: "ToolContext") -> ToolResult: ...


#: The renderer is opaque to the engine: it is handed to tools via ``ToolContext.renderer``. The real
#: :class:`point_cloud_skill.render.Renderer` (``render(state, camera, opts) -> (RenderRecord with render_id None, images)``)
#: or the FakeRenderer both fit.
RendererLike = Any


def spec_table(tools: ToolRegistryLike) -> dict[str, ToolSpec]:
    """Normalise a registry's specs to ``{name: ToolSpec}`` (prefers ``all_specs()`` when available)."""
    raw = tools.all_specs() if hasattr(tools, "all_specs") else tools.specs()  # type: ignore[attr-defined]
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    return {s.name: s for s in raw}


def snapshot_store(store: Any, path: Path) -> None:
    """Write a snapshot of ``store`` to ``path`` (``.npz``). Uses ``store.snapshot(path)`` when it exists."""
    if hasattr(store, "snapshot"):
        store.snapshot(path)
        return
    import numpy as np

    from point_cloud_skill.runtime.artifacts import atomic_write_bytes

    s = store.state
    arrays = {"xyz": np.asarray(s.xyz), "active": np.asarray(s.active),
              "rev": np.int64(s.rev), "membership_rev": np.int64(getattr(s, "membership_rev", 0))}
    if s.rgb is not None:
        arrays["rgb"] = np.asarray(s.rgb)
    import io

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic_write_bytes(path, buf.getvalue())
