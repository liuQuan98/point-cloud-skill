"""Engine construction for a pcs session.

:func:`build_engine` makes the one engine configuration pcs uses, for ``pcs start`` and for every rebuild, so a
rebuilt session is the same session: every tool enabled (edits auto-approved), no limits, the composite 2x2 overview
as ``o:0``, the task's observer pose and given object, Mask3D candidates when the setup is installed (masks cached in
the runs folder), candidate sets cached on disk, and the session's storage hook.

:func:`load_store` loads ``ADAPTER:SCENE`` with an explicit dataset root (used by the GIF module's command line);
:func:`engine_for` builds a plain engine on such a scene with any engine options (tests, scripts).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The ``o:0`` first view of every pcs session.
FIRST_VIEW = "composite_a"


def split_scene_id(scene: str) -> tuple[str, str]:
    """``"s3dis:Area_5/office_19"`` -> ``("s3dis", "Area_5/office_19")``. Raises ValueError without a colon."""
    adapter, sep, sid = str(scene).partition(":")
    if not sep or not adapter or not sid:
        raise ValueError(f"scene id must be '<adapter>:<scene>' (e.g. scannet:scene0011_00), got {scene!r}")
    return adapter, sid


def load_store(scene: str, root: str | Path | None = None) -> Any:
    """Load ``ADAPTER:SCENE`` (dataset folder ``root``) into a :class:`point_cloud_skill.scene.SceneStore` (seed 0)."""
    from point_cloud_skill.data import load_scene
    from point_cloud_skill.scene import SceneStore

    adapter, sid = split_scene_id(scene)
    return SceneStore(load_scene(adapter, sid, root=root), seed=0)


def engine_for(scene: str, run_dir: str | Path, *, root: str | Path | None = None, **engine_kw: Any) -> Any:
    """A plain :class:`point_cloud_skill.runtime.Engine` on ``ADAPTER:SCENE`` (CPU renderer, default tool registry,
    first view ``composite_a`` unless ``engine_kw`` says otherwise; no storage hook, no Mask3D)."""
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.tools import ToolRegistry

    engine_kw.setdefault("first_view", FIRST_VIEW)
    return Engine(load_store(scene, root), Renderer(), ToolRegistry(), Path(run_dir), **engine_kw)


def build_engine(scene: Any, run_dir: str | Path, *, run_id: str, task: dict[str, Any] | None = None,
                 storage: Any = None, runs_dir: str | Path | None = None, clock: Any = None) -> Any:
    """An :class:`point_cloud_skill.runtime.Engine` over ``scene`` (a ``LoadedScene``) writing to ``run_dir``.

    ``task``: the session's task record (``session.json`` keys ``observer`` (``{"position", "yaw_deg"}``), ``given``
    (``{"ids", "label"?, "source"?}``) and ``question`` (its ``question`` text is recorded for display only)).
    ``storage``: the ``storage.*`` hook. ``runs_dir``: the runs folder; its ``cache/`` holds the Mask3D masks and the
    verified on-disk cache of geometric candidate sets (``cache/proposals``), which keeps rebuilds fast. ``clock``: the engine's time source (default ``time.time``)."""
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.runtime.task_inputs import GivenSelection
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.segment.mask3d_proposals import auto_source
    from point_cloud_skill.tools import ToolRegistry

    task = task or {}
    store = SceneStore(scene, seed=0)
    mask3d = auto_source(scene, runs_dir=runs_dir)
    cache = Path(runs_dir) / "cache" / "proposals" if runs_dir is not None else None
    registry = ToolRegistry(mask3d=mask3d, storage=storage, proposal_cache_dir=cache)
    if cache is not None:   # load (or compute once and store) the scene's candidate sets; renders reuse them
        from point_cloud_skill.segment import propose_all

        propose_all(store.state, seed=registry.env.seed, cache=registry.env.disk_cache())
    given = None
    g = task.get("given")
    if g:
        given = GivenSelection(g["ids"], **{k: g[k] for k in ("label", "source") if g.get(k)})
    config: dict[str, Any] = {"front_end": "pcs"}
    q = task.get("question") or {}
    if q.get("question"):
        config["question"] = str(q["question"])
    kw: dict[str, Any] = {}
    if clock is not None:
        kw["clock"] = clock
    return Engine(store, Renderer(), registry, Path(run_dir), run_id=run_id, first_view=FIRST_VIEW,
                  ego_pose=task.get("observer") or None, given=given, config=config, **kw)


__all__ = ["FIRST_VIEW", "build_engine", "engine_for", "load_store", "split_scene_id"]
