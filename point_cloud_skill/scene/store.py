"""``SceneStore``: the single writer of geometry and membership.

Every human and agent mutation goes through :meth:`SceneStore.commit`. Tools and renderers read the
immutable :class:`SceneView` returned by :attr:`SceneStore.state` and never mutate arrays.

Revisions:

- ``rev`` (= ``scene_rev``) counts geometry only: ``points.transform``, ``points.delete`` and undos of those add 1.
- ``membership_rev`` counts ``selection.create/delete/rename``, ``object.label`` and undos of those.
- ``Command.expected_rev`` is checked against ``rev`` for **every** kind (undo included). A mismatch returns
  ``STALE_STATE`` and changes nothing. ``CommitResult.new_rev`` is ``rev`` after the commit.

Command payloads (the real ones; ``FakeStore``'s are fake-only). Unknown payload keys are rejected
(``INVALID_ARGS``). Handles are wire strings ``"sel:n"``/``"obj:n"``.

``selection.create``
    ``{"kind": "sel"|"obj", "ids": [int], "name": str, "provenance": Provenance-dict}``; for ``"obj"`` also
    ``"label": str, "confidence": float in [0,1]`` and optional ``"evidence": ["r:n", ...]``. ``ids`` are canonical
    point IDs in ``[0, N)``; they are sorted and de-duplicated, must be non-empty, and may include inactive points.
    **The store allocates** the next ``sel:n``/``obj:n`` and returns it in ``CommitResult.created``.
    ``rev_created`` is the current ``rev``. Inverse: ``selection.delete``.
``selection.delete``
    ``{"handle": "sel:n"|"obj:n"}``. Removes the membership. The handle number is never reissued. Inverse: None (no
    public command re-creates a given handle; ``undo`` restores it exactly).
``selection.rename``
    ``{"handle": "sel:n"|"obj:n", "name": str}``. Inverse: ``selection.rename`` back.
``object.label``
    ``{"handle": "sel:n"|"obj:n", "label": str, "confidence": float in [0,1]}`` plus optional
    ``"evidence": ["r:n", ...]`` (default ``[]``), ``"name": str`` and ``"provenance": Provenance-dict``.
    On ``obj:n`` it replaces label/confidence/evidence in place (membership, name, provenance and ``rev_created``
    are kept unless ``name``/``provenance`` are given); inverse ``object.label`` with the previous values. On
    ``sel:n`` it allocates a new ``obj:m`` with the same membership (``sel:n`` is kept, ``name`` defaults to its
    name, provenance to ``{"tool": "object.label", "args": {"source": "sel:n"}}``) and returns ``obj:m`` in
    ``created``; inverse ``selection.delete obj:m``.
``points.transform``
    ``{"handle": "sel:n"|"obj:n"}`` plus optional ``"translate": [x,y,z]`` (metres, default 0),
    ``"rotate_z_deg": float`` (counter-clockwise seen from above, default 0), ``"pivot": [x,y,z]`` (world, default
    the centroid of the membership's active points) and ``"frame"``: ``"world"`` (default) or
    ``{"ego": {"position": [x,y,z], "yaw_deg": θ}}`` (translation expressed in the ego frame). Camera frames must be
    converted to world by the tool layer. Moves the membership's **active** points:
    ``x' = Rz(θ)(x - pivot) + pivot + t``; normals are rotated too. Inverse: ``points.transform`` in world with
    ``rotate_z_deg=-θ``, ``pivot=pivot+t``, ``translate=-t``.
``points.delete``
    ``{"handle": "sel:n"|"obj:n"}``. Clears ``active`` for the membership's active points; IDs are never
    renumbered. Inverse: None (only ``undo`` re-activates points).
``undo``
    ``{}``. Reverts the most recent undoable command exactly (stored before-values, not the inverse command), up
    to :attr:`SceneStore.UNDO_BOUND` = 32 deep. Undo itself is not undoable (no redo).

Errors: ``STALE_STATE`` (retryable), ``INVALID_ARGS`` (payload shape, or a payload mutated after its hash was
computed), ``UNKNOWN_HANDLE`` (malformed or absent handle), ``PRECONDITION_FAILED`` (wrong handle kind, no active
points to edit, nothing to undo), ``INTERNAL`` (a bug; state is unchanged). Failed commits change nothing and are
not added to :attr:`SceneStore.history`.

``affected_selections`` (geometry commits and their undos): every ``sel``/``obj`` whose membership intersects the
moved or deleted point IDs, sorted. Empty for membership commands.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from point_cloud_skill.contracts import (
    Command,
    CommitResult,
    CoordinateContract,
    ErrorCode,
    ErrorInfo,
    Handle,
    HandleError,
    ObjectHypothesis,
    Provenance,
    Selection,
)
from point_cloud_skill.contracts._util import is_number
from point_cloud_skill.contracts.commands import payload_hash
from point_cloud_skill.scene.loaded import LoadedScene, readonly

GEOMETRY_KINDS: frozenset[str] = frozenset({"points.transform", "points.delete"})
MEMBERSHIP_KINDS: frozenset[str] = frozenset({"selection.create", "selection.delete", "selection.rename",
                                              "object.label"})
MAX_NAME_LEN = 200


def compute_fingerprint(xyz: np.ndarray, active: np.ndarray) -> str:
    """``geometry_fingerprint``: sha256 hex over the little-endian float64 bytes of the active
    positions ``xyz[active]`` (row-major), followed by the active mask as one byte per point (0/1).

    Selections do not enter it. About 20 ms for 1M points, so the store caches it per revision instead of hashing
    incrementally.
    """
    h = hashlib.sha256()
    # tobytes(): same bytes as before, and also valid when no point is active (memoryview.cast fails on empty)
    h.update(np.ascontiguousarray(xyz[active], dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(active, dtype=np.bool_).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- views


@dataclass(frozen=True, eq=False)
class SceneView:
    """Immutable view of one store state; implements the ``SceneState`` protocol.

    Arrays are read-only views (``flags.writeable`` is False and cannot be set True). The store replaces arrays on
    commit instead of writing into them, so a view stays a consistent snapshot of its revision after later
    commits. ``selections``/``objects`` are read-only mappings. Positions are float64 in ``world`` (metres);
    renderers may downcast *copies*. Extensions beyond the protocol: ``intensity``, ``source_index``, ``adapter``,
    ``n_points`` and the lookup helpers.
    """

    scene_id: str
    rev: int
    membership_rev: int
    geometry_fingerprint: str
    xyz: np.ndarray
    rgb: np.ndarray | None
    normals: np.ndarray | None
    active: np.ndarray
    selections: Mapping[Handle, Selection]
    objects: Mapping[Handle, ObjectHypothesis]
    coord: CoordinateContract
    intensity: np.ndarray | None = None
    source_index: np.ndarray | None = None
    adapter: str = ""

    @property
    def n_points(self) -> int:
        """Number of canonical point IDs (active or not)."""
        return int(self.xyz.shape[0])

    def membership(self, handle: Handle | str) -> Selection | None:
        """The ``Selection``/``ObjectHypothesis`` for a ``sel``/``obj`` handle (or its wire string), else None."""
        try:
            h = handle if isinstance(handle, Handle) else Handle.parse(handle)
        except HandleError:
            return None
        if h.kind == "sel":
            return self.selections.get(h)
        if h.kind == "obj":
            return self.objects.get(h)
        return None

    def active_ids(self, handle: Handle | str) -> np.ndarray | None:
        """Sorted ``ids ∩ active`` of a ``sel``/``obj`` handle, or None if the handle is unknown."""
        sel = self.membership(handle)
        if sel is None:
            return None
        return sel.ids[self.active[sel.ids]]


# ---------------------------------------------------------------------------------------------------- records


@dataclass(frozen=True)
class CommitRecord:
    """One successful commit, in order: for transcripts and state reconstruction.

    ``seq`` starts at 1 per store. ``rev``, ``membership_rev`` and ``geometry_fingerprint`` are the values *after*
    the commit. Re-applying ``command`` for every record, in order, on a store restored from a snapshot taken at
    ``rev``/``membership_rev`` before the first record reproduces the state (see :meth:`SceneStore.replay`).
    """

    seq: int
    command: Command
    result: CommitResult
    rev: int
    membership_rev: int
    geometry_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"seq": self.seq, "command": self.command.to_dict(), "result": self.result.to_dict(),
                "rev": self.rev, "membership_rev": self.membership_rev,
                "geometry_fingerprint": self.geometry_fingerprint}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CommitRecord":
        """Inverse of :meth:`to_dict`."""
        return cls(seq=d["seq"], command=Command.from_dict(d["command"]),
                   result=CommitResult.from_dict(d["result"]), rev=d["rev"], membership_rev=d["membership_rev"],
                   geometry_fingerprint=d["geometry_fingerprint"])


@dataclass
class UndoRecord:
    """Exact before-state of one undoable commit (private to the store; serialised in snapshots).

    Membership kinds: ``put`` maps each touched handle to its previous value (None = it did not exist).
    Geometry kinds: ``ids`` are the touched point IDs, with their previous ``xyz``, ``normals`` (or None) and
    ``active`` values, plus the previous fingerprint.
    """

    kind: str
    command_id: str
    put: dict[Handle, Selection | None] = field(default_factory=dict)
    ids: np.ndarray | None = None
    xyz: np.ndarray | None = None
    normals: np.ndarray | None = None
    active: np.ndarray | None = None
    fingerprint: str | None = None


class _Fail(Exception):
    def __init__(self, code: ErrorCode, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


# ---------------------------------------------------------------------------------------------------- payload checks


def _keys(p: dict[str, Any], required: tuple[str, ...], optional: tuple[str, ...], kind: str) -> None:
    if not isinstance(p, dict):
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: payload must be an object")
    missing = [k for k in required if k not in p]
    extra = sorted(set(p) - set(required) - set(optional))
    if missing:
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: missing payload field(s) {missing}")
    if extra:
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: unknown payload field(s) {extra}")


def _str(p: dict[str, Any], key: str, kind: str, max_len: int = MAX_NAME_LEN) -> str:
    v = p[key]
    if not isinstance(v, str) or not v.strip() or len(v) > max_len:
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: {key} must be a non-empty string of at most {max_len} chars")
    return v


def _confidence(p: dict[str, Any], kind: str) -> float:
    v = p["confidence"]
    if not is_number(v) or not math.isfinite(float(v)) or not 0.0 <= float(v) <= 1.0:
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: confidence must be a number in [0, 1]")
    return float(v)


def _evidence(p: dict[str, Any], kind: str) -> tuple[Handle, ...]:
    ev = p.get("evidence", [])
    if not isinstance(ev, (list, tuple)):
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: evidence must be a list of r:n handles")
    out = []
    for e in ev:
        try:
            h = Handle.parse(e)
        except HandleError as err:
            raise _Fail(ErrorCode.UNKNOWN_HANDLE, f"{kind}: evidence: {err}") from None
        if h.kind != "r":
            raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: evidence must be r:n handles, got {h}")
        out.append(h)
    return tuple(out)


def _provenance(p: dict[str, Any], kind: str) -> Provenance:
    try:
        return Provenance.from_dict(p["provenance"])
    except (KeyError, TypeError, ValueError, HandleError, AttributeError) as e:
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: invalid provenance: {e}") from None


def _vec3(p: dict[str, Any], key: str, kind: str) -> np.ndarray:
    v = p[key]
    if (not isinstance(v, (list, tuple, np.ndarray)) or len(v) != 3
            or not all(is_number(x) and math.isfinite(float(x)) for x in v)):
        raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: {key} must be 3 finite numbers")
    return np.array([float(x) for x in v], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    """Rotation matrix about +Z, counter-clockwise seen from above. Exact for multiples of 90 degrees."""
    q = deg / 90.0
    if q == int(q):
        c, s = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(q) % 4]
    else:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------------------------------- store


class SceneStore:
    """Single writer over one :class:`LoadedScene`. See the module docstring for payloads.

    ``seed`` is recorded (in snapshots) for provenance; no store operation is stochastic. Thread-safe: commits are
    serialised by a lock. Arrays are never written in place; each commit swaps in new read-only arrays.
    """

    UNDO_BOUND = 32

    def __init__(self, scene: LoadedScene, seed: int = 0) -> None:
        if not isinstance(scene, LoadedScene):
            raise TypeError("SceneStore needs a LoadedScene")
        self._scene = scene
        self.seed = int(seed)
        self._lock = threading.RLock()
        self._xyz = scene.xyz
        self._normals = scene.normals
        self._active = readonly(np.ones(scene.n_points, dtype=bool))
        self._sel: dict[Handle, Selection] = {}
        self._obj: dict[Handle, ObjectHypothesis] = {}
        self._rev = 0
        self._mrev = 0
        self._next = {"sel": 1, "obj": 1}
        self._undo: list[UndoRecord] = []
        self._history: list[CommitRecord] = []
        self._fp = compute_fingerprint(self._xyz, self._active)
        self._view: SceneView | None = None

    # ------------------------------------------------------------------ read side

    @property
    def scene(self) -> LoadedScene:
        """The scene this store was built from (for a restored store: the snapshot's geometry)."""
        return self._scene

    @property
    def state(self) -> SceneView:
        """The current immutable :class:`SceneView`. A new object after each successful commit."""
        with self._lock:
            if self._view is None:
                self._view = SceneView(
                    scene_id=self._scene.scene_id, rev=self._rev, membership_rev=self._mrev,
                    geometry_fingerprint=self._fp, xyz=self._xyz.view(), rgb=self._scene.rgb,
                    normals=None if self._normals is None else self._normals.view(), active=self._active.view(),
                    selections=MappingProxyType(dict(self._sel)), objects=MappingProxyType(dict(self._obj)),
                    coord=self._scene.coord, intensity=self._scene.intensity, source_index=self._scene.source_index,
                    adapter=self._scene.adapter)
            return self._view

    @property
    def history(self) -> list[CommitRecord]:
        """Successful commits in order (a copy)."""
        with self._lock:
            return list(self._history)

    @property
    def undo_top_kind(self) -> str | None:
        """Kind of the command the next ``undo`` would revert, or None when there is nothing to undo."""
        with self._lock:
            return self._undo[-1].kind if self._undo else None

    @property
    def undo_depth(self) -> int:
        """How many commits :meth:`commit` with ``undo`` can currently revert (at most :attr:`UNDO_BOUND`)."""
        return len(self._undo)

    @property
    def handle_counters(self) -> dict[str, int]:
        """Next ``sel``/``obj`` number the store will allocate. Numbers are never reused."""
        return dict(self._next)

    # ------------------------------------------------------------------ write side

    def commit(self, cmd: Command) -> CommitResult:
        """Apply ``cmd`` atomically if ``cmd.expected_rev == rev``; see the module docstring for kinds, payloads,
        revisions and errors. Never raises for bad commands: failures come back as ``ok=False`` with ``error`` set
        and leave the state unchanged."""
        with self._lock:
            if not isinstance(cmd, Command):
                return self._err(ErrorCode.INVALID_ARGS, "commit needs a Command")
            if cmd.expected_rev != self._rev:
                return self._err(ErrorCode.STALE_STATE,
                                 f"expected_rev {cmd.expected_rev} but scene_rev is {self._rev}", retryable=True)
            try:
                if payload_hash(cmd.kind, cmd.payload, cmd.expected_rev) != cmd.payload_hash:
                    raise _Fail(ErrorCode.INVALID_ARGS, "payload changed after payload_hash was computed")
                plan = getattr(self, "_plan_" + cmd.kind.replace(".", "_"))(cmd)
            except _Fail as f:
                return self._err(f.code, f.message, f.retryable)
            except (TypeError, ValueError) as e:  # canonical-JSON failures etc.
                return self._err(ErrorCode.INVALID_ARGS, f"{cmd.kind}: {e}")
            except Exception as e:  # pragma: no cover - a bug; state is unchanged because plans do not mutate
                return self._err(ErrorCode.INTERNAL, f"{cmd.kind}: {type(e).__name__}: {e}")
            return self._apply(cmd, plan)

    def replay(self, commands: list[Command]) -> list[CommitResult]:
        """Re-apply logged commands in order (state reconstruction). Raises RuntimeError at
        the first failure; earlier commands stay applied."""
        out = []
        for c in commands:
            r = self.commit(c)
            if not r.ok:
                raise RuntimeError(f"replay of {c.command_id} ({c.kind}) failed: {r.error.code}: {r.error.message}")
            out.append(r)
        return out

    # ------------------------------------------------------------------ snapshots

    def snapshot(self, path: str | Any) -> str:
        """Write an atomic ``.npz`` snapshot (positions, active mask, normals, colours, selections, objects, both
        revisions, fingerprint, handle counters and undo stack) and return its sha256. See
        :mod:`point_cloud_skill.scene.snapshot`."""
        from point_cloud_skill.scene.snapshot import save_snapshot

        with self._lock:
            return save_snapshot(self, path)

    @classmethod
    def restore(cls, path: str | Any) -> "SceneStore":
        """Rebuild a store from :meth:`snapshot`. The recomputed fingerprint must equal the stored one, otherwise
        ValueError. ``history`` starts empty; ``undo`` works across the restore."""
        from point_cloud_skill.scene.snapshot import load_snapshot

        return load_snapshot(cls, path)

    # ------------------------------------------------------------------ internals

    def _err(self, code: ErrorCode, message: str, retryable: bool = False) -> CommitResult:
        return CommitResult(False, self._rev, error=ErrorInfo(code, message, retryable))

    def _handle(self, p: dict[str, Any], kind: str) -> Handle:
        try:
            h = Handle.parse(p["handle"])
        except HandleError as e:
            raise _Fail(ErrorCode.UNKNOWN_HANDLE, f"{kind}: {e}") from None
        if h.kind not in ("sel", "obj"):
            raise _Fail(ErrorCode.PRECONDITION_FAILED, f"{kind}: {h} is not a saved selection (sel:n/obj:n); "
                                                        "previews and candidates must be saved first")
        if h not in (self._sel if h.kind == "sel" else self._obj):
            raise _Fail(ErrorCode.UNKNOWN_HANDLE, f"{kind}: unknown handle {h}")
        return h

    def _get(self, h: Handle) -> Selection:
        return self._sel[h] if h.kind == "sel" else self._obj[h]

    def _ids(self, p: dict[str, Any], kind: str) -> np.ndarray:
        raw = p["ids"]
        if not isinstance(raw, (list, tuple, np.ndarray)):
            raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: ids must be a list of point IDs")
        arr = np.asarray(raw)
        if arr.size == 0:
            raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: ids must be non-empty")
        if arr.ndim != 1 or not (np.issubdtype(arr.dtype, np.integer)
                                 or (arr.dtype == object and all(type(x) is int for x in arr))):
            raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: ids must be integers")
        arr = np.unique(arr.astype(np.int64))
        if arr[0] < 0 or arr[-1] >= self._scene.n_points:
            raise _Fail(ErrorCode.INVALID_ARGS, f"{kind}: ids must be in [0, {self._scene.n_points})")
        return arr

    # each _plan_* validates and computes the new values without mutating; returns a dict consumed by _apply

    def _plan_selection_create(self, cmd: Command) -> dict[str, Any]:
        p, k = cmd.payload, cmd.kind
        if not isinstance(p, dict) or p.get("kind") not in ("sel", "obj"):
            raise _Fail(ErrorCode.INVALID_ARGS, f"{k}: kind must be 'sel' or 'obj'")
        if p["kind"] == "sel":
            _keys(p, ("kind", "ids", "name", "provenance"), (), k)
        else:
            _keys(p, ("kind", "ids", "name", "provenance", "label", "confidence"), ("evidence",), k)
        common = dict(ids=self._ids(p, k), name=_str(p, "name", k), provenance=_provenance(p, k),
                      rev_created=self._rev)
        h = Handle(p["kind"], self._next[p["kind"]])
        if h.kind == "obj":
            new: Selection = ObjectHypothesis(**common, label=_str(p, "label", k), confidence=_confidence(p, k),
                                              evidence=_evidence(p, k))
        else:
            new = Selection(**common)
        inv = ("selection.delete", {"handle": str(h)})
        return {"put": {h: new}, "created": [h], "inverse": inv}

    def _plan_selection_delete(self, cmd: Command) -> dict[str, Any]:
        _keys(cmd.payload, ("handle",), (), cmd.kind)
        h = self._handle(cmd.payload, cmd.kind)
        return {"put": {h: None}, "created": [], "inverse": None}

    def _plan_selection_rename(self, cmd: Command) -> dict[str, Any]:
        p, k = cmd.payload, cmd.kind
        _keys(p, ("handle", "name"), (), k)
        h = self._handle(p, k)
        old = self._get(h)
        name = _str(p, "name", k)
        new = _replace(old, name=name)
        return {"put": {h: new}, "created": [], "inverse": ("selection.rename", {"handle": str(h), "name": old.name})}

    def _plan_object_label(self, cmd: Command) -> dict[str, Any]:
        p, k = cmd.payload, cmd.kind
        _keys(p, ("handle", "label", "confidence"), ("evidence", "name", "provenance"), k)
        h = self._handle(p, k)
        old = self._get(h)
        label, conf, ev = _str(p, "label", k), _confidence(p, k), _evidence(p, k)
        name = _str(p, "name", k) if "name" in p else old.name
        if h.kind == "obj":
            assert isinstance(old, ObjectHypothesis)
            prov = _provenance(p, k) if "provenance" in p else old.provenance
            new = ObjectHypothesis(ids=old.ids, name=name, provenance=prov, rev_created=old.rev_created,
                                   label=label, confidence=conf, evidence=ev)
            inv_payload: dict[str, Any] = {"handle": str(h), "label": old.label, "confidence": old.confidence,
                                           "evidence": [str(e) for e in old.evidence]}
            if "name" in p:
                inv_payload["name"] = old.name
            if "provenance" in p:
                inv_payload["provenance"] = old.provenance.to_dict()
            return {"put": {h: new}, "created": [], "inverse": ("object.label", inv_payload)}
        prov = (_provenance(p, k) if "provenance" in p
                else Provenance(tool="object.label", args={"source": str(h)}))
        oh = Handle("obj", self._next["obj"])
        new = ObjectHypothesis(ids=old.ids, name=name, provenance=prov, rev_created=self._rev, label=label,
                               confidence=conf, evidence=ev)
        return {"put": {oh: new}, "created": [oh], "inverse": ("selection.delete", {"handle": str(oh)})}

    def _plan_points_transform(self, cmd: Command) -> dict[str, Any]:
        p, k = cmd.payload, cmd.kind
        _keys(p, ("handle",), ("translate", "rotate_z_deg", "pivot", "frame"), k)
        h = self._handle(p, k)
        ids = self._active_members(h, k)
        t = _vec3(p, "translate", k) if "translate" in p else np.zeros(3)
        theta = p.get("rotate_z_deg", 0.0)
        if not is_number(theta) or not math.isfinite(float(theta)):
            raise _Fail(ErrorCode.INVALID_ARGS, f"{k}: rotate_z_deg must be a finite number")
        theta = float(theta)
        frame = p.get("frame", "world")
        if frame != "world":
            if (isinstance(frame, dict) and set(frame) == {"ego"} and isinstance(frame["ego"], dict)
                    and set(frame["ego"]) == {"position", "yaw_deg"}):
                yaw = frame["ego"]["yaw_deg"]
                _vec3(frame["ego"], "position", k)
                if not is_number(yaw) or not math.isfinite(float(yaw)):
                    raise _Fail(ErrorCode.INVALID_ARGS, f"{k}: ego yaw_deg must be a finite number")
                t = _rot_z(float(yaw)) @ t
            else:
                raise _Fail(ErrorCode.INVALID_ARGS, f"{k}: frame must be 'world' or an ego frame; the tool layer "
                                                    "converts camera frames to world")
        old_xyz = self._xyz[ids]
        pivot = _vec3(p, "pivot", k) if "pivot" in p else old_xyz.mean(axis=0)
        if theta % 360.0 == 0.0:
            new_pts = old_xyz + t
            R = None
        else:
            R = _rot_z(theta)
            new_pts = (old_xyz - pivot) @ R.T + pivot + t
        if not np.all(np.isfinite(new_pts)):
            raise _Fail(ErrorCode.INVALID_ARGS, f"{k}: transform produced non-finite positions")
        xyz = self._xyz.copy()
        xyz[ids] = new_pts
        normals = self._normals
        old_n = None
        if normals is not None:
            old_n = normals[ids]
            if R is not None:
                normals = normals.copy()
                normals[ids] = (old_n.astype(np.float64) @ R.T).astype(np.float32)
                normals = readonly(normals)
        xyz = readonly(xyz)
        inv = ("points.transform", {"handle": str(h), "translate": (-t).tolist(), "rotate_z_deg": -theta,
                                    "pivot": (pivot + t).tolist(), "frame": "world"})
        undo = UndoRecord(k, cmd.command_id, ids=ids, xyz=old_xyz, normals=old_n,
                          active=self._active[ids].copy(), fingerprint=self._fp)
        return {"xyz": xyz, "normals": normals, "active": self._active, "ids": ids, "undo": undo,
                "created": [], "inverse": inv}

    def _plan_points_delete(self, cmd: Command) -> dict[str, Any]:
        p, k = cmd.payload, cmd.kind
        _keys(p, ("handle",), (), k)
        h = self._handle(p, k)
        ids = self._active_members(h, k)
        active = self._active.copy()
        active[ids] = False
        undo = UndoRecord(k, cmd.command_id, ids=ids, xyz=self._xyz[ids], normals=None,
                          active=self._active[ids].copy(), fingerprint=self._fp)
        return {"xyz": self._xyz, "normals": self._normals, "active": readonly(active), "ids": ids, "undo": undo,
                "created": [], "inverse": None}

    def _plan_undo(self, cmd: Command) -> dict[str, Any]:
        _keys(cmd.payload, (), (), cmd.kind)
        if not self._undo:
            raise _Fail(ErrorCode.PRECONDITION_FAILED, "undo: nothing to undo")
        rec = self._undo[-1]
        if rec.kind in MEMBERSHIP_KINDS:
            return {"undo_of": rec, "put": dict(rec.put), "created": [], "inverse": None}
        ids = rec.ids
        xyz = self._xyz.copy()
        xyz[ids] = rec.xyz
        normals = self._normals
        if rec.normals is not None and normals is not None:
            normals = normals.copy()
            normals[ids] = rec.normals
            normals = readonly(normals)
        active = self._active.copy()
        active[ids] = rec.active
        return {"undo_of": rec, "xyz": readonly(xyz), "normals": normals, "active": readonly(active), "ids": ids,
                "fingerprint": rec.fingerprint, "created": [], "inverse": None}

    def _active_members(self, h: Handle, kind: str) -> np.ndarray:
        ids = self._get(h).ids
        ids = ids[self._active[ids]]
        if ids.size == 0:
            raise _Fail(ErrorCode.PRECONDITION_FAILED, f"{kind}: {h} has no active points")
        return ids

    def _affected(self, ids: np.ndarray) -> list[Handle]:
        mask = np.zeros(self._scene.n_points, dtype=bool)
        mask[ids] = True
        out = [h for table in (self._sel, self._obj) for h, s in table.items() if mask[s.ids].any()]
        return sorted(out)

    def _apply(self, cmd: Command, plan: dict[str, Any]) -> CommitResult:
        """Mutate state from a validated plan. Nothing here can fail on valid plans."""
        undo_of: UndoRecord | None = plan.get("undo_of")
        domain = undo_of.kind if undo_of is not None else cmd.kind
        affected: list[Handle] = []
        if domain in MEMBERSHIP_KINDS:
            put: dict[Handle, Selection | None] = plan["put"]
            before = {h: (self._sel if h.kind == "sel" else self._obj).get(h) for h in put}
            for h, v in put.items():
                table = self._sel if h.kind == "sel" else self._obj
                if v is None:
                    table.pop(h, None)
                else:
                    table[h] = seal(v)  # type: ignore[assignment]
            for h in plan["created"]:
                self._next[h.kind] = max(self._next[h.kind], h.n + 1)  # never reissued, even after undo
            self._mrev += 1
            if undo_of is None:
                self._push(UndoRecord(cmd.kind, cmd.command_id, put=before))
        else:
            self._xyz, self._normals, self._active = plan["xyz"], plan["normals"], plan["active"]
            self._fp = plan["fingerprint"] if undo_of is not None else compute_fingerprint(self._xyz, self._active)
            self._rev += 1
            affected = self._affected(plan["ids"])
            if undo_of is None:
                self._push(plan["undo"])
        if undo_of is not None:
            self._undo.pop()
        inverse = None
        if plan.get("inverse") is not None:
            ikind, ipayload = plan["inverse"]
            inverse = Command.create(f"{cmd.command_id}:inverse", ikind, ipayload, self._rev)
        result = CommitResult(True, self._rev, inverse=inverse, created=list(plan["created"]),
                              affected_selections=affected)
        self._view = None
        self._history.append(CommitRecord(len(self._history) + 1, cmd, result, self._rev, self._mrev, self._fp))
        return result

    def _push(self, rec: UndoRecord) -> None:
        self._undo.append(rec)
        if len(self._undo) > self.UNDO_BOUND:
            del self._undo[0]


def seal(sel: Selection) -> Selection:
    """Make ``sel.ids`` a view of a read-only base, so callers cannot re-enable writing (returns ``sel``)."""
    ids = sel.ids
    if ids.base is None:
        object.__setattr__(sel, "ids", readonly(ids))
    return sel


def _replace(sel: Selection, **changes: Any) -> Selection:
    """Copy of a Selection/ObjectHypothesis with some fields changed."""
    d = dict(ids=sel.ids, name=sel.name, provenance=sel.provenance, rev_created=sel.rev_created)
    if isinstance(sel, ObjectHypothesis):
        d.update(label=sel.label, confidence=sel.confidence, evidence=sel.evidence)
    d.update(changes)
    return type(sel)(**d)
