"""Mask3D instance masks as a proposal source (``candidate.propose scale:"mask3d"``).

This module turns a validated mask file into candidate memberships of the current scene state. It never runs Mask3D and
holds no file reader of its own: :mod:`point_cloud_skill.segment.mask3d` is the one reader
(:func:`~point_cloud_skill.segment.mask3d.load_masks`, :func:`~point_cloud_skill.segment.mask3d.lookup`) and owns computing a missing
file (:func:`~point_cloud_skill.segment.mask3d.ensure_masks`, the worker in its own conda env).

Mask file ``<cache_root>/<checkpoint_id>/<geometry_fingerprint>.npz``: the ``pch-mask3d/1`` format (CSR rows sorted by
score, canonical point IDs of the plain loaded dataset scene, ``scores``, ``labels`` into ``meta.label_names``, the JSON
``__meta__``); validated on load (shapes, sorted rows and scores, IDs in range, point count, fingerprint, checkpoint).

Checkpoint: ``scannet200_val`` for every scene (:func:`point_cloud_skill.segment.mask3d.checkpoint_for`), or an
explicit checkpoint id.

The masks are computed by a learned model from xyz/rgb only; dataset labels never enter. The predicted class names
(``label_names``) reach the agent in the ``labels`` mode (the default of :func:`auto_source`), not in ``masks``
(:class:`Mask3DSource.mode`).

:func:`auto_source` is what a pcs session uses: the masks are looked up in the cache, and computed with the Mask3D
setup on a miss, the first time ``candidate.propose scale:"mask3d"`` runs (not when the session starts). Without the
setup the tool answers ``PRECONDITION_FAILED`` with the reason and a pointer to ``pcs check``.

Rigid reuse: the cache key is the fingerprint of the *plain* dataset scene (identity transform). A ``~rigid`` run
keeps every point ID, so the masks apply unchanged; ID-changing scene interventions map through their ``id_map``
(``id_map[dataset_id] -> run id`` or -1 when deleted); added points are in no mask.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import canonical_json
from point_cloud_skill.segment import mask3d as _m3d
from point_cloud_skill.segment.mask3d import FORMAT, Mask3DError, MaskSet

#: Proposal-set ``algorithm`` recorded in meta and in the cache key.
ALGORITHM = "mask3d"
#: Version of this module's candidate construction (bump when the mapping rule changes).
VERSION = "1.0.0"
#: The proposal conditions.
MODES = ("off", "masks", "labels")


# ------------------------------------------------------------------------------------------------ candidates

@dataclass(frozen=True)
class Mask3DCandidates:
    """Mask3D candidates mapped to one scene state.

    - ``candidates``: ``{k: sorted int64 run point IDs}``, ``k`` = 1.. in score order (descending), only masks with
      ``score >= score_min`` that keep at least one active point (inside ``region`` if given);
    - ``rows``/``scores``/``label_idx``: per ``k``, the mask row in the file, its score and its label index;
    - ``primary``: every ``k``, ordered by membership size descending, so a smaller (usually nested) mask owns the
      pixels it shares with a larger one when marks are chosen (masks may overlap; a merged mask then shows only
      its remainder, and stays reachable by handle);
    - ``n_masks``, ``n_below``: masks in the file, masks under the threshold; ``n_dropped``: masks above it left
      with no active point (deleted, or outside the region);
    - ``cache_key``: sha256 over the algorithm, file content, checkpoint, threshold, region, the state's
      geometry fingerprint and the id map.
    """

    candidates: dict[int, np.ndarray]
    rows: dict[int, int]
    scores: dict[int, float]
    label_idx: dict[int, int]
    primary: tuple[int, ...]
    score_min: float
    n_masks: int
    n_below: int
    n_dropped: int
    cache_key: str


def _id_map_digest(id_map: np.ndarray | None) -> str | None:
    if id_map is None:
        return None
    return hashlib.sha256(np.ascontiguousarray(id_map, dtype="<i8").tobytes()).hexdigest()


def mask3d_candidates(masks: MaskSet, state: Any, *, score_min: float | None = None,
                      region_mask: np.ndarray | None = None, region_key: Any = None,
                      id_map: np.ndarray | None = None) -> Mask3DCandidates:
    """Map the masks onto ``state`` (a ``SceneState``; read only).

    ``masks``: a validated :class:`~point_cloud_skill.segment.mask3d.MaskSet` (rows already in score order). Each mask row
    (dataset IDs) goes through ``id_map`` when given (``-1`` = deleted, dropped), then is intersected with
    ``state.active`` and with ``region_mask`` (bool[N] over run IDs) when given. Masks under ``score_min`` (default:
    the file's ``meta.score_min``) are skipped; ``score >= score_min`` is kept. Deterministic. Raises
    :class:`~point_cloud_skill.segment.mask3d.Mask3DError` (``INVALID_OUTPUT``) when the masks do not fit the scene or the
    id map."""
    thr = masks.score_min if score_min is None else float(score_min)
    active = np.asarray(state.active, dtype=bool)
    n = active.size
    if id_map is not None:
        id_map = np.asarray(id_map, dtype=np.int64)
        if masks.indices.size and int(masks.indices.max()) >= id_map.size:
            raise Mask3DError("INVALID_OUTPUT", f"mask IDs reach {int(masks.indices.max())} but the id map covers "
                                                f"{id_map.size} points")
    cands: dict[int, np.ndarray] = {}
    rows: dict[int, int] = {}
    scores: dict[int, float] = {}
    lab: dict[int, int] = {}
    n_below = n_dropped = 0
    k = 0
    for r in range(masks.n_masks):  # validated: rows are sorted by score, descending
        s = float(masks.scores[r])
        if s < thr:
            n_below += 1
            continue
        ids = masks.mask(r)
        if id_map is not None:
            ids = id_map[ids]
            ids = ids[ids >= 0]
        if ids.size and int(ids.max()) >= n:
            raise Mask3DError("INVALID_OUTPUT", f"mask {r} has point IDs beyond the scene ({n} points)")
        ids = np.unique(ids)
        ids = ids[active[ids]]
        if region_mask is not None:
            ids = ids[np.asarray(region_mask, dtype=bool)[ids]]
        if ids.size == 0:
            n_dropped += 1
            continue
        k += 1
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        ids.flags.writeable = False
        cands[k], rows[k], scores[k], lab[k] = ids, r, s, int(masks.labels[r])
    primary = tuple(sorted(cands, key=lambda j: (-cands[j].size, j)))
    doc = {"algorithm": ALGORITHM, "version": VERSION, "format": FORMAT, "checkpoint_id": masks.checkpoint_id,
           "mask_fingerprint": masks.geometry_fingerprint, "content": masks.digest(), "score_min": thr,
           "region": region_key, "geometry_fingerprint": str(getattr(state, "geometry_fingerprint", "")),
           "id_map": _id_map_digest(id_map)}
    key = hashlib.sha256(canonical_json(doc).encode("ascii")).hexdigest()
    return Mask3DCandidates(cands, rows, scores, lab, primary, thr, masks.n_masks, n_below, n_dropped, key)


# ------------------------------------------------------------------------------------------------ run source

@dataclass
class Mask3DSource:
    """What a run's tool layer knows about Mask3D (handed to ``ToolRegistry(mask3d=...)``).

    - ``mode``: ``"off"`` | ``"masks"`` (masks and scores reach the agent) | ``"labels"`` (also the predicted
      class names);
    - ``masks``: the validated :class:`~point_cloud_skill.segment.mask3d.MaskSet` of the plain dataset scene, or None with
      ``reason`` saying why (no checkpoint for the scene, missing cache, bad file, no env);
    - ``id_map``: dataset ID -> run ID (-1 deleted) for ID-changing scene interventions; None = identity (clean
      and ``~rigid`` runs);
    - ``score_min``: threshold override (None: the file's ``meta.score_min``);
    - ``policy``: the checkpoint policy or forced checkpoint id the checkpoint was resolved from;
      ``checkpoint_id``: the resolved checkpoint.
    - ``loader``: for a lazy source (:func:`auto_source`), the function that finds or computes the masks; it runs
      once, on the first :meth:`ensure` (the tool calls it before using the source).

    :attr:`available` is True only with a mode other than ``off`` and masks loaded; the prompt offers the scale
    only then (:attr:`prompt_options`)."""

    mode: str = "off"
    masks: MaskSet | None = None
    reason: str = ""
    id_map: np.ndarray | None = None
    score_min: float | None = None
    scene_fingerprint: str | None = None
    policy: str | None = None
    checkpoint_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    loader: Callable[[], "Mask3DSource"] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"proposal_mask3d must be one of {MODES}, got {self.mode!r}")
        if self.masks is not None and self.checkpoint_id is None:
            self.checkpoint_id = self.masks.checkpoint_id

    def ensure(self) -> "Mask3DSource":
        """Run a lazy source's loader once (find the cached masks or compute them) and take over its masks, reason,
        checkpoint and fingerprint. A no-op for a source without a loader. Returns ``self``."""
        if self.loader is not None:
            loader, self.loader = self.loader, None
            got = loader()
            self.masks, self.reason = got.masks, got.reason
            self.checkpoint_id = got.checkpoint_id
            self.scene_fingerprint = got.scene_fingerprint or self.scene_fingerprint
        return self

    @property
    def pending(self) -> bool:
        """True for a lazy source whose masks have not been looked for yet."""
        return self.loader is not None

    @property
    def available(self) -> bool:
        return self.mode != "off" and self.masks is not None

    @property
    def labels_visible(self) -> bool:
        """True when predicted class names may reach the agent (``labels`` condition only)."""
        return self.mode == "labels" and self.masks is not None

    @property
    def prompt_options(self) -> tuple[str, ...]:
        """Prompt template option flags: ``mask3d`` (scale offered), ``mask3d_labels`` (labels condition)."""
        if not self.available:
            return ()
        return ("mask3d", "mask3d_labels") if self.mode == "labels" else ("mask3d",)

    def describe(self) -> dict[str, Any]:
        """``run.json`` config entry (no class names): mode, checkpoint policy and resolved checkpoint, file,
        fingerprints, threshold, counts."""
        d: dict[str, Any] = {"mode": self.mode, "available": self.available}
        if self.mode != "off" and self.policy is not None:
            d["checkpoint_policy"] = self.policy
        if self.masks is not None:
            m = self.masks
            d.update(checkpoint_id=m.checkpoint_id, file=None if m.path is None else m.path.name,
                     geometry_fingerprint=m.geometry_fingerprint, content_sha256=m.digest(), n_masks=m.n_masks,
                     score_min=m.score_min if self.score_min is None else float(self.score_min),
                     id_map=self.id_map is not None)
        elif self.mode != "off":
            if self.checkpoint_id is not None:
                d["checkpoint_id"] = self.checkpoint_id
            d["reason"] = self.reason
        return d


def load_source(scene: Any, mode: str, *, cache_root: str | Path | None = None, checkpoint_id: str | None = None,
                id_map: np.ndarray | None = None, score_min: float | None = None, fingerprint: str | None = None,
                compute: bool = False, ensure_kw: dict[str, Any] | None = None) -> Mask3DSource:
    """A :class:`Mask3DSource` for the plain dataset ``scene`` (a ``LoadedScene`` as loaded, no intervention).

    - ``checkpoint_id``: an explicit checkpoint id (default ``scannet200_val``, the checkpoint of every scene);
      resolved with :func:`point_cloud_skill.segment.mask3d.checkpoint_for`.
    - The file is looked up with :func:`point_cloud_skill.segment.mask3d.lookup` by the fingerprint of ``scene`` (identity
      transform; ``fingerprint`` skips recomputing it) and read with :func:`point_cloud_skill.segment.mask3d.load_masks`
      (validated against the scene's point count, fingerprint and the checkpoint).
    - ``compute=True``: on a cache miss, :func:`point_cloud_skill.segment.mask3d.ensure_masks` runs the worker on this plain
      scene (``ensure_kw`` passed through, e.g. a timeout). It is refused for a ``SceneStore``: a run's store may
      hold a rotated scene, and ``~rigid`` runs reuse the plain scene's masks.
    - ``mode == "off"`` loads nothing. A missing or bad file, a missing Mask3D setup or a failed computation gives
      a source with ``masks=None`` and a ``reason`` (the tool then answers ``PRECONDITION_FAILED`` and the prompt
      does not offer the scale); it never raises for that."""
    if mode not in MODES:
        raise ValueError(f"proposal_mask3d must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return Mask3DSource("off")
    if hasattr(scene, "commit") and hasattr(scene, "scene"):
        raise TypeError("load_source needs the plain dataset scene (a LoadedScene), not a run's SceneStore")
    policy = checkpoint_id or _m3d.DEFAULT_POLICY
    if fingerprint is None:
        fingerprint = _m3d.plain_fingerprint(scene)
    sid = getattr(scene, "scene_id", "?")
    kw = dict(id_map=id_map, score_min=score_min, scene_fingerprint=fingerprint, policy=policy)
    try:
        ckpt = _m3d.checkpoint_for(scene, policy)
    except (Mask3DError, ValueError) as e:
        return Mask3DSource(mode, None, f"Mask3D masks for {sid} unavailable: {e}", **kw)
    try:
        p = _m3d.lookup(fingerprint, ckpt, cache_root)
        if p is None and compute:
            p = _m3d.ensure_masks(scene, ckpt, cache=cache_root, **(ensure_kw or {}))
        if p is None:
            return Mask3DSource(mode, None, f"no Mask3D masks cached for {sid} (fingerprint {fingerprint[:12]}, "
                                            f"checkpoint {ckpt})", checkpoint_id=ckpt, **kw)
        masks = _m3d.load_masks(p, n_points=int(len(scene.xyz)), geometry_fingerprint=fingerprint,
                                checkpoint_id=ckpt)
    except Mask3DError as e:
        return Mask3DSource(mode, None, f"Mask3D masks for {sid} unusable: {e}", checkpoint_id=ckpt, **kw)
    return Mask3DSource(mode, masks, "", checkpoint_id=ckpt, **kw)


def auto_source(scene: Any, *, cache_root: str | Path | None = None, runs_dir: str | Path | None = None,
                mode: str = "labels", checkpoint_id: str | None = None, score_min: float | None = None,
                ensure_kw: dict[str, Any] | None = None) -> Mask3DSource:
    """The Mask3D source of a pcs session: lazy, labels on by default, computed on a cache miss.

    ``scene``: the plain loaded scene (a ``LoadedScene``; a ``SceneStore`` is accepted and its loaded scene used).
    ``cache_root``: the mask cache root; default :func:`point_cloud_skill.segment.mask3d.cache_root` of
    ``runs_dir`` (``$PCS_MASK3D_CACHE``, else ``<runs_dir>/cache/mask3d``, else ``./.pcs_runs/cache/mask3d``).
    Nothing is read or run here: on the first :meth:`Mask3DSource.ensure` (the first ``candidate.propose
    scale:"mask3d"``) the cached file is used, or the masks are computed with the Mask3D setup and cached
    (:func:`load_source` with ``compute=True``). When that fails (no setup, no GPU, worker error) the source has no
    masks and its ``reason`` says why and points at ``pcs check``."""
    if mode not in MODES:
        raise ValueError(f"proposal_mask3d must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return Mask3DSource("off")
    plain = _m3d._scene_of(scene)
    root = Path(cache_root) if cache_root is not None else _m3d.cache_root(runs_dir)
    policy = checkpoint_id or _m3d.DEFAULT_CHECKPOINT

    def load() -> Mask3DSource:
        src = load_source(plain, mode, cache_root=root, checkpoint_id=policy, score_min=score_min, compute=True,
                          ensure_kw=ensure_kw)
        if src.masks is None and _m3d.CHECK_HINT not in src.reason:
            src.reason = f"{src.reason}; {_m3d.CHECK_HINT}"
        return src

    return Mask3DSource(mode, None, "", score_min=score_min, policy=policy, checkpoint_id=policy, loader=load)


__all__ = ["ALGORITHM", "FORMAT", "MODES", "Mask3DCandidates", "Mask3DError", "Mask3DSource", "MaskSet", "VERSION",
           "auto_source", "load_source", "mask3d_candidates"]
