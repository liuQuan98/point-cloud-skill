"""On-disk cache of immutable proposal sets.

One ``<cache_key>.npz`` per set holding the memberships (concatenated int64 IDs plus offsets), parent
links, adjacency and a JSON header with stats and the ``membership_hash``. Writes are atomic (temporary file, then
rename). On load the membership hash is recomputed; a mismatch, a key mismatch or an unreadable file raises
:class:`ProposalCacheError` and is never silently recomputed.

The cache is keyed by geometry fingerprint: memberships may be reused across scene
revisions with the same fingerprint, while agent-facing freshness stays bound to ``scene_rev`` by the runtime.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from point_cloud_skill.segment.types import (
    Candidate,
    CandidateStats,
    ProposalCacheError,
    ProposalSet,
    compute_membership_hash,
)

_FORMAT = "pch.segment.proposal_set/1"


def save_npz(ps: ProposalSet, path: str | Path) -> None:
    """Write ``ps`` to ``path`` atomically (``.npz``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(c.ids) for c in ps.candidates], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    ids = (np.concatenate([c.ids for c in ps.candidates]).astype(np.int64) if ps.candidates
           else np.zeros(0, np.int64))
    parent = np.array([-1 if c.parent is None else c.parent for c in ps.candidates], dtype=np.int64)
    meta = {"format": _FORMAT, "cache_key": ps.cache_key, "geometry_fingerprint": ps.geometry_fingerprint,
            "algorithm": ps.algorithm, "version": ps.version, "scale": ps.scale, "params": dict(ps.params),
            "seed": ps.seed, "primary": list(ps.primary), "membership_hash": ps.membership_hash,
            "n_points": ps.n_points, "info": dict(ps.info),
            "levels": [c.level for c in ps.candidates],
            "children": [list(c.children) for c in ps.candidates],
            "stats": [c.stats.to_dict() for c in ps.candidates]}
    text = json.dumps(meta, sort_keys=True)
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(text), meta_sha256=np.array(hashlib.sha256(text.encode()).hexdigest()), ids=ids, offsets=offsets, parent=parent,
             adjacency=np.asarray(ps.adjacency, np.int64))
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(buf.getvalue())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_npz(path: str | Path, expected_key: str | None = None) -> ProposalSet:
    """Read a set written by :func:`save_npz` and verify its membership hash (and ``expected_key`` if given).
    Raises :class:`ProposalCacheError` on any corruption or mismatch."""
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            text = str(z["meta"])
            if hashlib.sha256(text.encode()).hexdigest() != str(z["meta_sha256"]):
                raise ProposalCacheError(f"{path}: header checksum mismatch")
            meta = json.loads(text)
            ids, offsets, parent, adj = z["ids"], z["offsets"], z["parent"], z["adjacency"]
        if meta.get("format") != _FORMAT:
            raise ProposalCacheError(f"{path}: unknown format {meta.get('format')!r}")
        n = len(parent)
        if len(offsets) != n + 1 or offsets[-1] != len(ids) or len(meta["stats"]) != n:
            raise ProposalCacheError(f"{path}: inconsistent array sizes")
        cands = tuple(Candidate(index=k + 1, ids=ids[offsets[k]:offsets[k + 1]],
                                parent=None if parent[k] < 0 else int(parent[k]),
                                children=tuple(meta["children"][k]), level=meta["levels"][k],
                                stats=CandidateStats.from_dict(meta["stats"][k])) for k in range(n))
        ps = ProposalSet(cache_key=meta["cache_key"], geometry_fingerprint=meta["geometry_fingerprint"],
                         algorithm=meta["algorithm"], version=meta["version"], scale=meta["scale"],
                         params=meta["params"], seed=int(meta["seed"]), candidates=cands,
                         primary=tuple(meta["primary"]), adjacency=adj, membership_hash=meta["membership_hash"],
                         n_points=int(meta["n_points"]), info=meta["info"])
    except ProposalCacheError:
        raise
    except Exception as e:  # zip/JSON/key/shape corruption
        raise ProposalCacheError(f"{path}: unreadable proposal cache entry ({type(e).__name__}: {e})") from e
    if compute_membership_hash(ps.header(), ps.candidates, ps.adjacency) != ps.membership_hash:
        raise ProposalCacheError(f"{path}: membership hash mismatch")
    if expected_key is not None and ps.cache_key != expected_key:
        raise ProposalCacheError(f"{path}: cache key mismatch ({ps.cache_key} != {expected_key})")
    return ps


class ProposalCache:
    """Directory of verified proposal sets keyed by ``cache_key``. ``dir`` is resolved against the current working
    directory (default ``outputs/cache/proposals``, gitignored)."""

    def __init__(self, dir: str | Path = "outputs/cache/proposals") -> None:  # noqa: A002 (spec name)
        self.dir = Path(dir)

    def path(self, key: str) -> Path:
        """File holding ``key``."""
        if not key or any(c not in "0123456789abcdef" for c in key):
            raise ValueError(f"cache key must be a hex digest, got {key!r}")
        return self.dir / f"{key}.npz"

    def get(self, key: str) -> ProposalSet | None:
        """The verified set for ``key``, or None if absent. Raises :class:`ProposalCacheError` if present but corrupt."""
        p = self.path(key)
        if not p.exists():
            return None
        return load_npz(p, expected_key=key)

    def put(self, ps: ProposalSet) -> Path:
        """Store ``ps`` under its ``cache_key`` (atomic)."""
        p = self.path(ps.cache_key)
        save_npz(ps, p)
        return p

    def get_or_compute(self, key: str, fn: Callable[[], ProposalSet]) -> ProposalSet:
        """Return the cached set for ``key``; otherwise call ``fn()``, check that its ``cache_key`` equals ``key``,
        store it and return it. A corrupt entry raises :class:`ProposalCacheError` (never recomputed silently)."""
        hit = self.get(key)
        if hit is not None:
            return hit
        ps = fn()
        if ps.cache_key != key:
            raise ValueError(f"computed set has cache_key {ps.cache_key}, expected {key}")
        self.put(ps)
        return ps
