"""Mask3D in recorded runs: which runs used it, where their mask file is, and replay memberships.

Read-only over run directories; never runs Mask3D and needs no Mask3D env (e.g. a machine with packed masks only).
Used by replay code (say whether the masks are on this machine; rebuild a mask3d proposal set from the mask file
only when the run's own ``artifacts/ps_<n>.npz`` is missing).

- **Usage** (:func:`run_usage`): ``run.json`` ``config.proposal_mask3d`` (the condition: ``masks`` or ``labels``)
  and ``config.mask3d`` (checkpoint, plain-scene fingerprint, content digest), plus the ``action_started`` events of
  ``candidate.propose`` with ``scale: "mask3d"`` and their observations (the proposal sets they registered).
- **Mask file of a run**: keyed by the *plain* dataset scene's fingerprint and the resolved checkpoint, so a ``~rigid``
  run points at the same file as its plain run (no separate masks). In a trace pack it is
  ``<pack>/mask3d/<checkpoint_id>/<fingerprint>.npz`` (:func:`pack_relpath`; the pack root is the nearest ancestor with
  ``pack.json``: ``<pack>/<exp>/<run>``, or ``<pack>/<exp>/<bench>/<task_id>`` in a benchmark pack); elsewhere the local
  cache (:func:`point_cloud_skill.segment.mask3d.lookup`). Runs whose source was a benchmark bundle's proposal file (checkpoint
  :data:`~point_cloud_skill.segment.mask3d_bundle.BUNDLE_CHECKPOINT`) rebuild it from the bundle inputs
  (:func:`bundle_run_masks`). A file is used only when its content digest equals the run's recorded ``content_sha256``
  (a recomputed cache entry is not the file the run saw).
- **Replay memberships**: the run's ``artifacts/ps_<n>.npz`` always wins (the engine writes the exact candidate
  memberships there for every proposal set, mask3d included). :func:`rebuild_proposal_set` is the fallback for a run
  dir without that artifact: only for a set made without ``region`` and without an ``id_map``, with every point
  active, and only when the rebuilt candidate count matches the recorded one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.segment import mask3d as _m3d

#: Directory of the mask files inside a trace pack (relative to the pack root).
PACK_DIR = "mask3d"


@dataclass
class ProposalUse:
    """One ``candidate.propose scale:"mask3d"`` call of a run: its status, and for a registered set the handle,
    threshold, region flag and candidate count (from the observation)."""

    action_id: str
    status: str | None = None
    proposal_set: str | None = None
    score_min: float | None = None
    region: bool = False
    n_candidates: int | None = None


@dataclass
class Mask3DUsage:
    """Mask3D in one run dir (:func:`run_usage`).

    - ``condition``: ``"masks"`` | ``"labels"`` (``run.json`` ``config.proposal_mask3d``);
    - ``checkpoint_id``, ``policy``, ``geometry_fingerprint`` (plain dataset scene), ``content_sha256``, ``file``:
      from ``config.mask3d`` (None when the masks were not available to the run);
    - ``calls``: the run's ``candidate.propose scale:"mask3d"`` calls (``used`` = at least one).
    """

    condition: str
    checkpoint_id: str | None = None
    policy: str | None = None
    geometry_fingerprint: str | None = None
    content_sha256: str | None = None
    file: str | None = None
    id_map: bool = False
    calls: list[ProposalUse] = field(default_factory=list)

    @property
    def used(self) -> bool:
        """True when the agent called ``candidate.propose`` with ``scale: "mask3d"`` at least once."""
        return bool(self.calls)

    @property
    def key(self) -> tuple[str, str] | None:
        """``(checkpoint_id, plain fingerprint)`` of the run's mask file, or None."""
        if not self.checkpoint_id or not self.geometry_fingerprint:
            return None
        return self.checkpoint_id, self.geometry_fingerprint

    def to_dict(self) -> dict[str, Any]:
        """JSON form (``pack.json``)."""
        return {"condition": self.condition, "checkpoint_id": self.checkpoint_id, "policy": self.policy,
                "geometry_fingerprint": self.geometry_fingerprint, "calls": len(self.calls),
                "calls_ok": sum(1 for c in self.calls if c.status == "ok")}


def run_usage(run_dir: str | Path) -> Mask3DUsage | None:
    """Mask3D usage of a run dir, or None for a run outside the Mask3D conditions (``proposal_mask3d`` absent or
    ``off``). Reads ``run.json`` and ``events.jsonl`` only."""
    run_dir = Path(run_dir)
    try:
        man = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cfg = man.get("config") or {}
    cond = cfg.get("proposal_mask3d") or "off"
    if cond == "off":
        return None
    m = cfg.get("mask3d") or {}
    use = Mask3DUsage(str(cond), m.get("checkpoint_id"), m.get("checkpoint_policy"), m.get("geometry_fingerprint"),
                      m.get("content_sha256"), m.get("file"), bool(m.get("id_map")))
    ev_path = run_dir / "events.jsonl"
    if not ev_path.exists():
        return use
    open_calls: dict[str, ProposalUse] = {}
    with open(ev_path, encoding="utf-8") as f:
        for line in f:
            if '"candidate.propose"' not in line and '"observation"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            p = e.get("payload") or {}
            if e.get("type") == "action_started" and p.get("tool") == "candidate.propose" \
                    and (p.get("args") or {}).get("scale") == "mask3d":
                aid = str(e.get("action_id") or p.get("action_id") or f"seq{e.get('seq')}")
                c = ProposalUse(aid, region="region" in (p.get("args") or {}))
                open_calls[aid] = c
                use.calls.append(c)
            elif e.get("type") == "observation":
                r = p.get("result") or {}
                aid = str(e.get("action_id") or p.get("action_id") or "")
                c = open_calls.get(aid)
                if c is None and r.get("scale") == "mask3d":  # older payloads without the action id
                    c = next((x for x in reversed(use.calls) if x.status is None), None)
                if c is None:
                    continue
                c.status = p.get("status")
                if r.get("proposal_set"):
                    c.proposal_set = str(r["proposal_set"])
                c.score_min = r.get("score_min")
                c.n_candidates = r.get("n_candidates")
    return use


def pack_relpath(checkpoint_id: str, geometry_fingerprint: str) -> str:
    """``mask3d/<checkpoint_id>/<fingerprint>.npz``: where a trace pack holds a mask file (relative to its root)."""
    return _m3d.cache_path(checkpoint_id, geometry_fingerprint, PACK_DIR).as_posix()


def pack_root_of(run_dir: str | Path) -> Path:
    """The trace-pack root holding a run dir: the nearest ancestor with ``pack.json`` (a benchmark pack nests runs one
    level deeper, ``<pack>/<exp>/<bench>/<task_id>``), else two levels up (``<pack>/<exp>/<run>``)."""
    rd = Path(run_dir).resolve()
    for d in rd.parents:
        if (d / "pack.json").is_file():
            return d
    return rd.parents[1]


def find_run_masks(run_dir: str | Path, usage: Mask3DUsage | None = None,
                   cache_root: str | Path | None = None) -> tuple[_m3d.MaskSet | None, str]:
    """``(masks, where)`` for a run that used Mask3D: the trace pack's copy (``<pack>/mask3d/...``), else the local
    cache (``cache_root`` or :func:`point_cloud_skill.segment.mask3d.cache_root`). ``where`` is ``"pack"``/``"cache"`` or,
    with ``masks=None``, the reason (``"not in this pack or the local cache"``, ``"differs from the run's"``, an
    invalid file, or ``"no masks recorded"``). Validated with :func:`point_cloud_skill.segment.mask3d.load_masks` and the
    run's recorded content digest."""
    usage = usage if usage is not None else run_usage(run_dir)
    if usage is None or usage.key is None:
        return None, "no masks recorded for this run"
    ckpt, fp = usage.key
    from point_cloud_skill.segment.mask3d_bundle import BUNDLE_CHECKPOINT

    if ckpt == BUNDLE_CHECKPOINT:   # masks read from a benchmark's proposal file: never in a pack or the cache
        return None, "the run's masks came from a benchmark proposal file (not shipped with runs)"
    candidates = [("pack", pack_root_of(run_dir) / pack_relpath(ckpt, fp))]
    hit = _m3d.lookup(fp, ckpt, cache_root)
    if hit is not None:
        candidates.append(("cache", hit))
    why = "not in this pack or the local cache"
    for where, path in candidates:
        if not path.is_file():
            continue
        try:
            ms = _m3d.load_masks(path, geometry_fingerprint=fp, checkpoint_id=ckpt)
        except _m3d.Mask3DError as e:
            why = f"invalid mask file ({e})"
            continue
        if usage.content_sha256 and ms.digest() != usage.content_sha256:
            why = "the mask file found differs from the one the run used"
            continue
        return ms, where
    return None, why


def replay_note(usage: Mask3DUsage | None, masks: Any, where: str) -> str | None:
    """One short plain-language line for the replay status (fits the GUI status bar), or None for a run outside
    the Mask3D conditions."""
    if usage is None:
        return None
    cond = "masks and labels" if usage.condition == "labels" else "masks only"
    n = len(usage.calls)
    head = f"Mask3D run ({cond}, used {n} time{'' if n == 1 else 's'})" if n else f"Mask3D run ({cond}, not used)"
    if masks is not None:
        return f"{head}: Mask3D masks available ({masks.n_masks} masks, from the {where})."
    if not usage.used:
        return f"{head}: Mask3D masks not needed."
    return f"{head}: Mask3D masks not available here; proposals shown from the run's records."


def rebuild_proposal_set(run_dir: str | Path, handle_n: int, usage: Mask3DUsage | None, masks: Any,
                         n_points: int) -> dict[int, np.ndarray] | None:
    """Candidate memberships ``{k: int64 point IDs}`` of the run's mask3d proposal set ``ps:<handle_n>`` rebuilt
    from ``masks`` (a :class:`point_cloud_skill.segment.mask3d.MaskSet`), or None when that is not exact: the set was not a
    mask3d one, used a ``region`` or an ``id_map``, or the rebuilt count differs from the recorded
    ``n_candidates``. Assumes every point was active (checked through the count). Use only when
    ``artifacts/ps_<n>.npz`` is missing."""
    if usage is None or masks is None or usage.id_map:
        return None
    call = next((c for c in usage.calls if c.proposal_set == f"ps:{handle_n}"), None)
    if call is None or call.region or call.status != "ok" or call.score_min is None:
        return None
    from point_cloud_skill.segment.mask3d_proposals import mask3d_candidates

    class _AllActive:
        active = np.ones(int(n_points), dtype=bool)
        geometry_fingerprint = usage.geometry_fingerprint

    thr = float(call.score_min)
    # the recorded threshold is rounded to 3 decimals; the file's own threshold is used when it rounds the same
    if round(masks.score_min, 3) == round(thr, 3):
        thr = masks.score_min
    try:
        mc = mask3d_candidates(masks, _AllActive(), score_min=thr)
    except _m3d.Mask3DError:
        return None
    if call.n_candidates is not None and len(mc.candidates) != int(call.n_candidates):
        return None
    return {k: np.asarray(v, dtype=np.int64) for k, v in mc.candidates.items()}


__all__ = ["PACK_DIR", "Mask3DUsage", "ProposalUse", "find_run_masks", "pack_relpath", "pack_root_of",
           "rebuild_proposal_set", "replay_note", "run_usage"]
