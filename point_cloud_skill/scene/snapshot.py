"""Atomic ``.npz`` snapshots of a ``SceneStore`` (e.g. ``snapshots/rev_0003.npz``).

Format ``pch-scene-snapshot/1``, an uncompressed ``.npz`` loadable with ``allow_pickle=False``:

- ``__meta__``: 0-d unicode array holding JSON: ``format``, ``scene_id``, ``adapter``, ``adapter_version``,
  ``gt_sidecar_path``, ``scene_meta``, ``coord``, ``seed``, ``rev``, ``membership_rev``, ``geometry_fingerprint``,
  ``next`` (handle counters), ``memberships`` (handle + Selection/ObjectHypothesis fields except ``ids``) and
  ``undo`` (undo-stack records, oldest first).
- ``xyz`` float64[N,3] (current positions), ``active`` bool[N], ``source_index`` int64[N], and when present
  ``rgb`` uint8[N,3], ``normals`` float32[N,3], ``intensity`` float32[N].
- ``m{i}_ids``: ids of ``memberships[i]``. ``u{j}_{ids,xyz,normals,active}``: geometry undo arrays.
  ``u{j}_p{k}_ids``: ids of the k-th previous membership value of undo record j.

The write goes to a temporary file in the same directory, is fsynced, then renamed over ``path``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.contracts import CoordinateContract, Handle, ObjectHypothesis, Selection
from point_cloud_skill.scene.loaded import LoadedScene, readonly

FORMAT = "pch-scene-snapshot/1"


def _sel_meta(sel: Selection) -> dict[str, Any]:
    d = sel.to_dict()
    d.pop("ids")
    d["type"] = "obj" if isinstance(sel, ObjectHypothesis) else "sel"
    return d


def _sel_from(meta: dict[str, Any], ids: np.ndarray) -> Selection:
    from point_cloud_skill.scene.store import seal

    d = dict(meta)
    typ = d.pop("type")
    d["ids"] = ids.tolist()
    return seal(ObjectHypothesis.from_dict(d) if typ == "obj" else Selection.from_dict(d))


def atomic_write_npz(path: str | os.PathLike, arrays: dict[str, np.ndarray]) -> str:
    """Write ``arrays`` to ``path`` atomically (temp file in the same directory + fsync + rename). Returns the
    file's sha256 hex digest. Parent directories are created."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_snapshot(store: Any, path: str | os.PathLike) -> str:
    """Snapshot ``store`` (a SceneStore; caller holds its lock) to ``path``. Returns the file's sha256."""
    sc: LoadedScene = store._scene
    arrays: dict[str, np.ndarray] = {"xyz": np.asarray(store._xyz), "active": np.asarray(store._active),
                                     "source_index": np.asarray(sc.source_index)}
    if sc.rgb is not None:
        arrays["rgb"] = np.asarray(sc.rgb)
    if store._normals is not None:
        arrays["normals"] = np.asarray(store._normals)
    if sc.intensity is not None:
        arrays["intensity"] = np.asarray(sc.intensity)
    memberships = []
    for i, (h, sel) in enumerate(sorted({**store._sel, **store._obj}.items())):
        memberships.append({"handle": str(h), **_sel_meta(sel)})
        arrays[f"m{i}_ids"] = sel.ids
    undo = []
    for j, rec in enumerate(store._undo):
        u: dict[str, Any] = {"kind": rec.kind, "command_id": rec.command_id, "fingerprint": rec.fingerprint}
        if rec.ids is not None:
            arrays[f"u{j}_ids"] = rec.ids
            arrays[f"u{j}_xyz"] = rec.xyz
            arrays[f"u{j}_active"] = rec.active
            if rec.normals is not None:
                arrays[f"u{j}_normals"] = rec.normals
            u["geometry"] = True
            u["has_normals"] = rec.normals is not None
        else:
            puts = []
            for k, (h, prev) in enumerate(rec.put.items()):
                if prev is None:
                    puts.append({"handle": str(h), "value": None})
                else:
                    puts.append({"handle": str(h), "value": _sel_meta(prev)})
                    arrays[f"u{j}_p{k}_ids"] = prev.ids
            u["geometry"] = False
            u["put"] = puts
        undo.append(u)
    meta = {"format": FORMAT, "scene_id": sc.scene_id, "adapter": sc.adapter,
            "adapter_version": sc.adapter_version, "gt_sidecar_path": sc.gt_sidecar_path, "scene_meta": sc.meta,
            "coord": sc.coord.to_dict(), "seed": store.seed, "rev": store._rev, "membership_rev": store._mrev,
            "geometry_fingerprint": store._fp, "next": store._next, "memberships": memberships, "undo": undo}
    arrays["__meta__"] = np.array(json.dumps(meta, sort_keys=True))
    return atomic_write_npz(path, arrays)


def load_snapshot(cls: type, path: str | os.PathLike) -> Any:
    """Rebuild a SceneStore of class ``cls`` from ``path``. Raises ValueError on a wrong format or a fingerprint
    mismatch."""
    from point_cloud_skill.scene.store import UndoRecord, compute_fingerprint

    with np.load(Path(path), allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads(str(a.pop("__meta__")))
    if meta.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file: {path}")
    scene = LoadedScene(xyz=a["xyz"], rgb=a.get("rgb"), normals=a.get("normals"),
                        coord=CoordinateContract.from_dict(meta["coord"]), source_index=a["source_index"],
                        scene_id=meta["scene_id"], adapter=meta["adapter"], adapter_version=meta["adapter_version"],
                        gt_sidecar_path=meta["gt_sidecar_path"], intensity=a.get("intensity"),
                        meta=meta["scene_meta"])
    store = cls(scene, seed=meta["seed"])
    store._active = readonly(np.array(a["active"], dtype=bool))
    for i, m in enumerate(meta["memberships"]):
        m = dict(m)
        h = Handle.parse(m.pop("handle"))
        (store._sel if h.kind == "sel" else store._obj)[h] = _sel_from(m, a[f"m{i}_ids"])
    store._rev = int(meta["rev"])
    store._mrev = int(meta["membership_rev"])
    store._next = {k: int(v) for k, v in meta["next"].items()}
    undo = []
    for j, u in enumerate(meta["undo"]):
        if u["geometry"]:
            undo.append(UndoRecord(u["kind"], u["command_id"], ids=a[f"u{j}_ids"], xyz=a[f"u{j}_xyz"],
                                   normals=a.get(f"u{j}_normals") if u["has_normals"] else None,
                                   active=a[f"u{j}_active"], fingerprint=u["fingerprint"]))
        else:
            put: dict[Handle, Selection | None] = {}
            for k, p in enumerate(u["put"]):
                put[Handle.parse(p["handle"])] = (None if p["value"] is None
                                                  else _sel_from(p["value"], a[f"u{j}_p{k}_ids"]))
            undo.append(UndoRecord(u["kind"], u["command_id"], put=put))
    store._undo = undo
    store._fp = compute_fingerprint(store._xyz, store._active)
    if store._fp != meta["geometry_fingerprint"]:
        raise ValueError(f"snapshot fingerprint mismatch: stored {meta['geometry_fingerprint']}, "
                         f"recomputed {store._fp}")
    store._view = None
    return store
