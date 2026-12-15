"""Mask3D instance masks for pcs: discovery, cache, worker runner and the ``pch-mask3d/1`` reader.

Runs in the pcs env and never imports torch. Mask3D itself runs in a separate conda env (default
``pcharness-mask3d``, built by point-cloud-harness's Mask3D setup) through pcs's own standalone worker
``point_cloud_skill/segment/mask3d_worker.py`` (a subprocess), and its output is cached per checkpoint and plain-scene
geometry fingerprint::

    <cache root>/<checkpoint_id>/<geometry_fingerprint>.npz      # cache root default: ./.pcs_runs/cache/mask3d

```python
from point_cloud_skill.segment import mask3d
mask3d.status()                                      # what pcs check prints: env, source, checkpoint, GPU, why
ok, why = mask3d.available()                         # can masks be computed here (env, source, checkpoint)?
path = mask3d.ensure_masks(store, "scannet200_val")  # cache hit, or run the worker (GPU) and cache the result
ms = mask3d.load_masks(path)                         # validated MaskSet; ms.mask(k) -> canonical point IDs
p = mask3d.lookup(store, "scannet200_val")           # cache only: Path or None (never runs anything)
```

Discovery (all read when called, never at import):

- ``PCS_MASK3D_HOME``: the point-cloud-harness checkout where the Mask3D setup was done. The Mask3D source is
  ``<home>/third_party/Mask3D`` and the checkpoints are in ``<home>/outputs/models/mask3d``; ``PCS_MASK3D_ROOT`` and
  ``PCS_MASK3D_CKPT_DIR`` override those two paths one by one.
- ``PCS_MASK3D_ENV_NAME``: the conda env (default ``pcharness-mask3d``).
- ``PCS_MASK3D_CACHE``: the cache root; otherwise ``<runs dir>/cache/mask3d`` as the host passes it
  (:func:`cache_root`), default ``./.pcs_runs/cache/mask3d`` in the current directory.
- ``PCS_MASK3D_GPU``: the ``CUDA_VISIBLE_DEVICES`` value given to the worker (default ``0``).

Every scene uses the ``scannet200_val`` checkpoint (:data:`DEFAULT_CHECKPOINT`), whatever its dataset.

- The key is the fingerprint of the **plain loaded scene** (identity transform, every point active, rev 0):
  :func:`plain_fingerprint`. Point IDs are unchanged by a rigid transform, so the masks apply as they are.
- ``indices`` are canonical point IDs of that loaded scene: the worker returns row indices into the points it was
  given, and the runner gives it the scene's points in canonical-ID order, so the two coincide.
- The inputs are positions and colours only.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from point_cloud_skill.segment import mask3d_worker as _worker

FORMAT = _worker.FORMAT
MASK3D_COMMIT = _worker.MASK3D_COMMIT
#: Checkpoint registry shared with the worker (id -> file, label space, default ``score_min``, ...).
CHECKPOINTS: dict[str, dict[str, Any]] = _worker.CHECKPOINTS
WORKER = Path(_worker.__file__).resolve()
#: The conda env of the Mask3D setup (``PCS_MASK3D_ENV_NAME`` overrides it; :func:`configured_env_name`).
ENV_NAME = "pcharness-mask3d"
#: The checkpoint every scene uses.
DEFAULT_CHECKPOINT = "scannet200_val"
#: Where the host keeps the shared cache, relative to its runs folder.
CACHE_SUBDIR = Path("cache") / "mask3d"
#: The runs folder used when the host names none (relative to the current directory).
DEFAULT_RUNS_DIR = Path(".pcs_runs")
#: What every "unavailable" message points the user at.
CHECK_HINT = "run `pcs check` to see what is missing"
DEFAULT_TIMEOUT_S = 1800.0
META_KEYS = ("format", "checkpoint_id", "mask3d_commit", "config", "scene_id", "n_points", "geometry_fingerprint",
             "label_names", "score_min", "created", "runtime_s")


def _env_path(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else None


def home() -> Path | None:
    """The Mask3D setup's checkout (``$PCS_MASK3D_HOME``), or None when it is not set."""
    return _env_path("PCS_MASK3D_HOME")


def configured_env_name() -> str:
    """The conda env name: ``$PCS_MASK3D_ENV_NAME`` or :data:`ENV_NAME`."""
    return os.environ.get("PCS_MASK3D_ENV_NAME") or ENV_NAME


def mask3d_root() -> Path | None:
    """Mask3D source checkout: ``$PCS_MASK3D_ROOT``, else ``<home>/third_party/Mask3D``, else None."""
    p = _env_path("PCS_MASK3D_ROOT")
    if p is not None:
        return p
    h = home()
    return None if h is None else h / "third_party" / "Mask3D"


def checkpoint_dir() -> Path | None:
    """Directory of the checkpoint files: ``$PCS_MASK3D_CKPT_DIR``, else ``<home>/outputs/models/mask3d``, else
    None."""
    p = _env_path("PCS_MASK3D_CKPT_DIR")
    if p is not None:
        return p
    h = home()
    return None if h is None else h / "outputs" / "models" / "mask3d"


def cache_root(runs_dir: str | os.PathLike | None = None) -> Path:
    """The mask cache root (absolute): ``$PCS_MASK3D_CACHE``, else ``<runs_dir>/cache/mask3d``, else
    ``./.pcs_runs/cache/mask3d`` in the current directory. Functions that take ``cache`` use an explicit value as
    is and this default otherwise."""
    p = _env_path("PCS_MASK3D_CACHE")
    if p is None:
        p = Path(runs_dir if runs_dir is not None else DEFAULT_RUNS_DIR) / CACHE_SUBDIR
    return p if p.is_absolute() else Path.cwd() / p


def configured_gpu() -> str:
    """The ``CUDA_VISIBLE_DEVICES`` value for the worker: ``$PCS_MASK3D_GPU`` or ``"0"``."""
    return os.environ.get("PCS_MASK3D_GPU") or "0"


class Mask3DError(RuntimeError):
    """A Mask3D request failed. ``code``: ``UNAVAILABLE`` (setup not found: env, source or checkpoint missing, or an
    unknown checkpoint), ``TIMEOUT``, ``WORKER_FAILED`` (non-zero exit; ``stderr`` holds
    its tail) or ``INVALID_OUTPUT`` (a mask file failed validation, is missing, or does not fit the scene; also
    raised for a corrupt cache entry, which is never silently recomputed)."""

    def __init__(self, code: str, message: str, stderr: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.stderr = stderr


# ---------------------------------------------------------------------------------------------------- policy

#: Checkpoint choice: one checkpoint for every scene (ScanNet scans, S3DIS and Structured3D rooms, your own PLY
#: files). The only name is :data:`DEFAULT_CHECKPOINT`; any other string passed as a policy is an explicit
#: checkpoint id.
POLICIES = (DEFAULT_CHECKPOINT,)
DEFAULT_POLICY = DEFAULT_CHECKPOINT


def checkpoint_for(scene: Any = None, policy: str | None = None) -> str:
    """The checkpoint id a scene uses: :data:`DEFAULT_CHECKPOINT` for every scene, or ``policy`` when it names a
    checkpoint explicitly (any valid cache directory name, so fixtures may use their own ids). ``scene`` is accepted
    for call compatibility and does not change the choice. Raises ValueError for an id that cannot be a cache
    directory name."""
    ck = policy or DEFAULT_CHECKPOINT
    cache_path(ck, "x")  # validates the id (no "/", no leading dot)
    return ck


# ---------------------------------------------------------------------------------------------------- mask file


@dataclass(frozen=True, eq=False)
class MaskSet:
    """A validated ``pch-mask3d/1`` file. Arrays are read-only.

    - ``indptr``: int64[K+1] CSR row pointers, one row per mask, rows sorted by score (descending).
    - ``indices``: int64[nnz] canonical point IDs of the plain loaded scene, sorted and unique within a row.
    - ``scores``: float32[K] mask confidence in [0, 1] (Mask3D class probability x mean mask probability).
    - ``labels``: int32[K] index into ``meta["label_names"]`` (the checkpoint's predicted class: model output, not GT).
    - ``meta``: the JSON header (keys :data:`META_KEYS`).
    - ``path``: the file it was read from (None for in-memory sets, :func:`from_arrays`).
    """

    indptr: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def n_masks(self) -> int:
        """Number of masks ``K``."""
        return int(len(self.scores))

    @property
    def n_points(self) -> int:
        """Point count of the scene the masks belong to."""
        return int(self.meta["n_points"])

    @property
    def checkpoint_id(self) -> str:
        return str(self.meta["checkpoint_id"])

    @property
    def geometry_fingerprint(self) -> str:
        return str(self.meta["geometry_fingerprint"])

    @property
    def label_names(self) -> list[str]:
        return list(self.meta["label_names"])

    @property
    def score_min(self) -> float:
        """The worker's score threshold: every stored mask has ``score >= score_min``."""
        return float(self.meta["score_min"])

    def mask(self, k: int) -> np.ndarray:
        """Point IDs of mask ``k`` (0-based row; sorted int64, read-only view)."""
        if not 0 <= k < self.n_masks:
            raise IndexError(f"mask {k} out of range 0..{self.n_masks - 1}")
        return self.indices[self.indptr[k]:self.indptr[k + 1]]

    def label_name(self, k: int) -> str:
        """Predicted class name of mask ``k`` (a model prediction; the proposal layer decides whether the
        agent may see it)."""
        return self.label_names[int(self.labels[k])]

    def above(self, score_min: float) -> list[int]:
        """Rows with ``score >= score_min``, in stored (score-descending) order."""
        return [k for k in range(self.n_masks) if float(self.scores[k]) >= score_min]

    def digest(self) -> str:
        """sha256 over the memberships, scores and labels (content identity; proposal-set cache keys and
        ``run.json`` ``config.mask3d.content_sha256``)."""
        import hashlib

        h = hashlib.sha256()
        for a, dt in ((self.indptr, "<i8"), (self.indices, "<i8"), (self.scores, "<f4"), (self.labels, "<i4")):
            h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
            h.update(b"|")
        return h.hexdigest()


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


def validate(indptr: np.ndarray, indices: np.ndarray, scores: np.ndarray, labels: np.ndarray, meta: dict[str, Any],
             *, n_points: int | None = None, geometry_fingerprint: str | None = None,
             checkpoint_id: str | None = None) -> None:
    """Raise :class:`Mask3DError` (``INVALID_OUTPUT``) unless the arrays and meta form a valid ``pch-mask3d/1``
    file: shapes and dtypes, ``indptr`` starting at 0, non-decreasing and ending at ``nnz``, IDs in
    ``[0, n_points)`` and unique-sorted within each row, finite scores sorted descending, labels indexing
    ``label_names``, the meta keys, and (when given) the expected point count, fingerprint and checkpoint."""
    def bad(msg: str) -> Mask3DError:
        return Mask3DError("INVALID_OUTPUT", msg)

    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise bad(f"meta.format must be {FORMAT!r}, got {meta.get('format') if isinstance(meta, dict) else meta!r}")
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise bad(f"meta is missing {missing}")
    for name, a, kind in (("indptr", indptr, "i"), ("indices", indices, "i"), ("scores", scores, "f"),
                          ("labels", labels, "i")):
        if a.ndim != 1 or a.dtype.kind != kind:
            raise bad(f"{name} must be a 1-D {'integer' if kind == 'i' else 'float'} array, got {a.dtype} {a.shape}")
    k = len(scores)
    if len(indptr) != k + 1 or len(labels) != k:
        raise bad(f"shape mismatch: indptr {indptr.shape}, scores {scores.shape}, labels {labels.shape}")
    if indptr[0] != 0 or indptr[-1] != len(indices) or np.any(np.diff(indptr) < 0):
        raise bad("indptr must start at 0, be non-decreasing and end at len(indices)")
    npts = int(meta["n_points"])
    if n_points is not None and npts != int(n_points):
        raise bad(f"n_points {npts} != scene's {n_points}")
    if len(indices) and (indices.min() < 0 or indices.max() >= npts):
        raise bad(f"point IDs out of range [0, {npts})")
    if len(indices) > 1:
        step = np.diff(indices)
        row_start = np.zeros(len(indices), bool)
        row_start[indptr[1:-1][indptr[1:-1] < len(indices)]] = True
        if np.any((step <= 0) & ~row_start[1:]):
            raise bad("point IDs must be sorted and unique within each mask")
    if not np.all(np.isfinite(scores)) or np.any(np.diff(scores) > 0):
        raise bad("scores must be finite and sorted in descending order")
    names = meta["label_names"]
    if len(labels) and (labels.min() < 0 or labels.max() >= len(names)):
        raise bad("labels must index meta.label_names")
    if geometry_fingerprint is not None and meta["geometry_fingerprint"] != geometry_fingerprint:
        raise bad(f"geometry_fingerprint {str(meta['geometry_fingerprint'])[:12]}... does not match the scene's "
                  f"{geometry_fingerprint[:12]}...")
    if checkpoint_id is not None and meta["checkpoint_id"] != checkpoint_id:
        raise bad(f"checkpoint_id {meta['checkpoint_id']!r} != requested {checkpoint_id!r}")


ARRAY_KEYS = ("indptr", "indices", "scores", "labels", "__meta__")


def from_arrays(arrays: Any, *, n_points: int | None = None, geometry_fingerprint: str | None = None,
                checkpoint_id: str | None = None, path: str | os.PathLike | None = None) -> MaskSet:
    """A validated :class:`MaskSet` from the five arrays of the shared interface (a mapping, e.g. an open ``npz``).
    Raises :class:`Mask3DError` (``INVALID_OUTPUT``): missing arrays, a ``__meta__`` that is not a JSON object
    string, or anything :func:`validate` rejects."""
    missing = [k for k in ARRAY_KEYS if k not in arrays]
    if missing:
        raise Mask3DError("INVALID_OUTPUT", f"mask file {path or '(in memory)'} is missing arrays {missing}")
    a = {k: np.asarray(arrays[k]) for k in ARRAY_KEYS}
    try:
        meta = json.loads(str(a["__meta__"]))
    except (TypeError, ValueError) as e:
        raise Mask3DError("INVALID_OUTPUT", f"mask file {path or '(in memory)'}: __meta__ is not JSON ({e})") from None
    validate(a["indptr"], a["indices"], a["scores"], a["labels"], meta, n_points=n_points,
             geometry_fingerprint=geometry_fingerprint, checkpoint_id=checkpoint_id)
    return MaskSet(indptr=_ro(a["indptr"].astype(np.int64)), indices=_ro(a["indices"].astype(np.int64)),
                   scores=_ro(a["scores"].astype(np.float32)), labels=_ro(a["labels"].astype(np.int32)),
                   meta=meta, path=None if path is None else Path(path))


def load_masks(path: str | os.PathLike, *, n_points: int | None = None, geometry_fingerprint: str | None = None,
               checkpoint_id: str | None = None) -> MaskSet:
    """Read and :func:`validate` a ``pch-mask3d/1`` file (``allow_pickle=False``; :func:`from_arrays`). Raises
    :class:`Mask3DError` (``INVALID_OUTPUT``) for a missing, unreadable or invalid file. This is the one reader of
    mask files in pcs (the ``mask3d`` proposal scale uses it)."""
    if not Path(path).is_file():
        raise Mask3DError("INVALID_OUTPUT", f"no mask file {path}")
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in ARRAY_KEYS if k in z.files}
    except (OSError, ValueError, zipfile.BadZipFile) as e:  # corrupt zip, pickled object arrays, ...
        raise Mask3DError("INVALID_OUTPUT", f"cannot read mask file {path}: {e}") from None
    return from_arrays(arrays, n_points=n_points, geometry_fingerprint=geometry_fingerprint,
                       checkpoint_id=checkpoint_id, path=path)


def write_masks(path: str | os.PathLike, masks: Sequence[np.ndarray], scores: Sequence[float],
                labels: Sequence[int], meta: dict[str, Any]) -> Path:
    """Write a ``pch-mask3d/1`` file atomically from per-mask point-ID arrays (for fixtures, fakes and tools).
    Masks are reordered by score (descending, stable), IDs sorted and de-duplicated; ``meta`` must hold every key of
    :data:`META_KEYS` (``format`` is filled in). The result is validated before it is written."""
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    rows = [np.unique(np.asarray(masks[i], np.int64)) for i in order]
    lens = np.array([len(r) for r in rows], np.int64)
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    indices = np.concatenate(rows).astype(np.int64) if rows else np.zeros(0, np.int64)
    sc = np.array([scores[i] for i in order], np.float32)
    lb = np.array([labels[i] for i in order], np.int32)
    meta = {**meta, "format": FORMAT}
    validate(indptr, indices, sc, lb, meta)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, indptr=indptr, indices=indices, scores=sc, labels=lb,
                     __meta__=np.array(json.dumps(meta, sort_keys=True)))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


# ---------------------------------------------------------------------------------------------------- cache


def _scene_of(scene_or_store: Any) -> Any:
    """The ``LoadedScene`` of a ``SceneStore`` (``.scene``), or the argument itself."""
    return scene_or_store.scene if hasattr(scene_or_store, "scene") and hasattr(scene_or_store, "commit") \
        else scene_or_store


def plain_fingerprint(scene_or_store: Any) -> str:
    """``geometry_fingerprint`` of the scene as loaded (every point active), the cache key. For a ``SceneStore`` this
    is its scene's rev-0 value, whatever edits were committed since."""
    from point_cloud_skill.scene.store import compute_fingerprint

    sc = _scene_of(scene_or_store)
    return compute_fingerprint(np.asarray(sc.xyz), np.ones(len(sc.xyz), dtype=bool))


def cache_path(checkpoint_id: str, geometry_fingerprint: str, root: str | os.PathLike | None = None) -> Path:
    """``<root>/<checkpoint_id>/<geometry_fingerprint>.npz`` (root defaults to :func:`cache_root`)."""
    if not checkpoint_id or "/" in checkpoint_id or checkpoint_id.startswith("."):
        raise ValueError(f"bad checkpoint id {checkpoint_id!r}")
    return Path(root or cache_root()) / checkpoint_id / f"{geometry_fingerprint}.npz"


def lookup(scene_or_fp: Any, checkpoint_id: str, root: str | os.PathLike | None = None) -> Path | None:
    """Cache-only lookup: the mask file for a scene (``LoadedScene``/``SceneStore``) or a fingerprint string, or None.
    Never starts the worker; works without the Mask3D env (e.g. on a machine with packed masks only)."""
    fp = scene_or_fp if isinstance(scene_or_fp, str) else plain_fingerprint(scene_or_fp)
    p = cache_path(checkpoint_id, fp, root)
    return p if p.is_file() else None


# ---------------------------------------------------------------------------------------------------- env


def env_python(env_name: str | None = None) -> Path | None:
    """The ``python`` of conda env ``env_name`` (default :func:`configured_env_name`), found under the conda base of
    ``$CONDA_EXE``, ``$CONDA_PREFIX`` or ``conda`` on PATH; None if absent. No subprocess."""
    name = env_name or configured_env_name()
    bases = []
    for var in ("CONDA_EXE", "_CONDA_EXE"):
        if os.environ.get(var):
            bases.append(Path(os.environ[var]).resolve().parents[1])
    if os.environ.get("CONDA_PREFIX"):
        pre = Path(os.environ["CONDA_PREFIX"])
        bases.append(pre.parents[1] if pre.parent.name == "envs" else pre)
    exe = shutil.which("conda")
    if exe:
        bases.append(Path(exe).resolve().parents[1])
    for b in dict.fromkeys(bases):
        py = b / "envs" / name / "bin" / "python"
        if py.is_file():
            return py
    return None


def _setup_problem(checkpoint_id: str, name: str | None) -> tuple[str | None, dict[str, Any]]:
    """``(first problem or None, details)`` of the file-level checks (checkpoint id, env, source, checkpoint file)."""
    env = name or configured_env_name()
    py = env_python(env)
    root, ckdir = mask3d_root(), checkpoint_dir()
    ck = CHECKPOINTS.get(checkpoint_id)
    ckpt = None if ck is None or ckdir is None else ckdir / ck["file"]
    src_ok = root is not None and (root / "models" / "mask3d.py").is_file()
    details: dict[str, Any] = {
        "home": None if home() is None else str(home()),
        "env": {"name": env, "found": py is not None, "python": None if py is None else str(py)},
        "source": {"path": None if root is None else str(root), "found": src_ok},
        "checkpoint": {"id": checkpoint_id, "path": None if ckpt is None else str(ckpt),
                       "found": ckpt is not None and ckpt.is_file()},
    }
    problem = None
    if ck is None:
        problem = f"unknown Mask3D checkpoint {checkpoint_id!r} (known: {', '.join(sorted(CHECKPOINTS))})"
    elif root is None or ckdir is None:
        problem = ("PCS_MASK3D_HOME is not set (it names the point-cloud-harness checkout where the Mask3D setup was "
                   "done)")
    elif py is None:
        problem = f"conda env {env!r} not found (build it with point-cloud-harness's Mask3D setup, envs/mask3d)"
    elif not src_ok:
        problem = f"Mask3D source missing at {root} (point-cloud-harness envs/mask3d/fetch.sh)"
    elif not details["checkpoint"]["found"]:
        problem = f"checkpoint {checkpoint_id!r} missing at {ckpt} (point-cloud-harness envs/mask3d/fetch.sh)"
    return problem, details


def available(checkpoint_id: str = DEFAULT_CHECKPOINT, env_name: str | None = None) -> tuple[bool, str]:
    """Can :func:`ensure_masks` compute new masks here? ``(True, "ok")`` or ``(False, reason)`` when the checkpoint
    id is unknown, ``PCS_MASK3D_HOME`` is not set, or the conda env, the Mask3D source or the checkpoint file is
    missing. Cheap (file checks only); says nothing about the GPU (see :func:`status`) or cached files (see
    :func:`lookup`)."""
    problem, _ = _setup_problem(checkpoint_id, env_name)
    return (False, problem) if problem else (True, "ok")


def gpu_status(timeout_s: float = 10.0) -> dict[str, Any]:
    """Whether an NVIDIA GPU is visible: ``{"found": bool, "detail": str, "cuda_visible_devices": str}``. Asks
    ``nvidia-smi -L`` when it is on the PATH (local, at most ``timeout_s``), else looks for ``/proc/driver/nvidia``."""
    out: dict[str, Any] = {"found": False, "detail": "", "cuda_visible_devices": configured_gpu()}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=timeout_s)
            gpus = [ln.strip().split(" (UUID:")[0] for ln in r.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if r.returncode == 0 and gpus:
                out.update(found=True, detail="; ".join(gpus))
                return out
            out["detail"] = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() \
                else f"nvidia-smi exited with {r.returncode}"
            return out
        except (OSError, subprocess.SubprocessError) as e:
            out["detail"] = f"nvidia-smi failed: {e}"
            return out
    gpus_dir = Path("/proc/driver/nvidia/gpus")
    if gpus_dir.is_dir() and any(gpus_dir.iterdir()):
        out.update(found=True, detail=f"{len(list(gpus_dir.iterdir()))} NVIDIA GPU(s) in /proc/driver/nvidia")
    else:
        out["detail"] = "no NVIDIA GPU found (no nvidia-smi on the PATH, no /proc/driver/nvidia/gpus)"
    return out


def status(checkpoint_id: str = DEFAULT_CHECKPOINT, *, runs_dir: str | os.PathLike | None = None,
           check_gpu: bool = True) -> dict[str, Any]:
    """The Mask3D setup as ``pcs check`` reports it. Never raises; runs no Mask3D code. Keys:

    - ``available`` (bool): masks can be computed (setup complete and, when checked, a GPU found);
    - ``reason`` (str): ``"ok"`` or the first problem, in words, with what to do;
    - ``home`` (str|None): ``$PCS_MASK3D_HOME``;
    - ``env``: ``{"name", "found", "python"}``; ``source``: ``{"path", "found"}``;
      ``checkpoint``: ``{"id", "path", "found"}``;
    - ``gpu``: ``{"found", "detail", "cuda_visible_devices"}`` (``found`` None when ``check_gpu`` is false);
    - ``cache_root`` (str): where masks are cached (:func:`cache_root` of ``runs_dir``)."""
    problem, details = _setup_problem(checkpoint_id, None)
    g = gpu_status() if check_gpu else {"found": None, "detail": "not checked",
                                        "cuda_visible_devices": configured_gpu()}
    if problem is None and check_gpu and not g["found"]:
        problem = f"no NVIDIA GPU found ({g['detail']}); Mask3D needs one"
    return {"available": problem is None, "reason": problem or "ok", **details, "gpu": g,
            "cache_root": str(cache_root(runs_dir))}


# ---------------------------------------------------------------------------------------------------- runner


def _run(cmd: list[str], env: dict[str, str], timeout_s: float, cwd: Path) -> tuple[int, str, str]:
    """Run ``cmd`` in its own process group; on timeout kill the whole group (``conda run`` spawns a child)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise Mask3DError("TIMEOUT", f"Mask3D worker exceeded {timeout_s:.0f} s", stderr=(err or "")[-4000:]) from None
    return proc.returncode, out or "", err or ""


def ensure_masks(scene_or_store: Any, checkpoint_id: str, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                 score_min: float | None = None, max_masks: int = 100, min_voxels: int | None = None,
                 nms_iou: float | None = None, cache: str | os.PathLike | None = None,
                 python_cmd: Sequence[str] | None = None, worker: str | os.PathLike | None = None,
                 env_name: str | None = None, gpu: str | None = None) -> Path:
    """Path of the cached ``pch-mask3d/1`` file for the plain scene of ``scene_or_store`` (a ``SceneStore`` or a
    ``LoadedScene``), computing it on a miss.

    - Hit: ``<cache>/<checkpoint_id>/<fingerprint>.npz`` exists; it is validated against the scene (point count,
      fingerprint, checkpoint) and returned. A corrupt entry raises ``INVALID_OUTPUT`` (delete it to recompute).
    - Miss: checks :func:`available` (``UNAVAILABLE`` otherwise), writes the scene's points (canonical-ID order,
      xyz float32 in metres in the scene's frame, rgb uint8 or mid-grey when the scene has no colour) to a fresh
      system temp dir, runs ``conda run -n <env> python -I mask3d_worker.py ...`` (or ``python_cmd + [worker]``, for
      tests) with ``CUDA_VISIBLE_DEVICES=gpu`` (default :func:`configured_gpu`), the discovered source and
      checkpoint paths (``PCS_MASK3D_ROOT``, ``PCS_MASK3D_CKPT_DIR``) and ``timeout_s``, validates the result and
      moves it into the cache atomically. The temp dir is removed afterwards. A file lock serialises concurrent
      computations of the same entry. Errors: ``TIMEOUT``, ``WORKER_FAILED`` (with the stderr tail),
      ``INVALID_OUTPUT``.

    ``score_min``, ``min_voxels``, ``nms_iou`` (default: the checkpoint's, see :data:`CHECKPOINTS`) and
    ``max_masks`` are passed to the worker; a cached entry is reused whatever values produced it (its ``meta`` and
    ``meta["config"]`` record them), so use a separate ``cache`` root for non-default settings. ``cache``: the cache
    root (default :func:`cache_root`).
    """
    from filelock import FileLock

    sc = _scene_of(scene_or_store)
    fp = plain_fingerprint(sc)
    n = len(sc.xyz)
    path = cache_path(checkpoint_id, fp, cache)
    if path.is_file():
        load_masks(path, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
        return path
    custom = python_cmd is not None
    if not custom:
        ok, why = available(checkpoint_id, env_name)
        if not ok:
            raise Mask3DError("UNAVAILABLE", why)
    elif checkpoint_id not in CHECKPOINTS:
        raise Mask3DError("UNAVAILABLE", f"unknown Mask3D checkpoint {checkpoint_id!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.is_file():  # computed by another process while we waited
            load_masks(path, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
            return path
        tmp = Path(tempfile.mkdtemp(prefix="pcs_mask3d_"))
        try:
            rgb = sc.rgb if getattr(sc, "rgb", None) is not None else np.full((n, 3), 128, np.uint8)
            inp, out = tmp / "scene.npz", tmp / "masks.npz"
            np.savez(inp, xyz=np.asarray(sc.xyz, np.float32), rgb=np.asarray(rgb, np.uint8),
                     scene_id=np.array(str(getattr(sc, "scene_id", ""))), geometry_fingerprint=np.array(fp))
            if custom:
                prefix = list(python_cmd)
            else:  # `conda run` as specified; the env's python directly when no conda executable is on hand
                conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
                prefix = ([conda, "run", "-n", env_name or configured_env_name(), "python", "-I"] if conda
                          else [str(env_python(env_name)), "-I"])
            cmd = prefix + [str(worker or WORKER), "--in", str(inp), "--out", str(out), "--checkpoint", checkpoint_id,
                            "--max-masks", str(int(max_masks))]
            if score_min is not None:
                cmd += ["--score-min", repr(float(score_min))]
            if min_voxels is not None:
                cmd += ["--min-voxels", str(int(min_voxels))]
            if nms_iou is not None:
                cmd += ["--nms-iou", repr(float(nms_iou))]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu if gpu is not None else configured_gpu()
            for var, val in (("PCS_MASK3D_ROOT", mask3d_root()), ("PCS_MASK3D_CKPT_DIR", checkpoint_dir())):
                if val is not None:
                    env[var] = str(val)
            env.setdefault("OMP_NUM_THREADS", "8")
            env["PYTHONDONTWRITEBYTECODE"] = "1"  # never write into the Mask3D checkout (no __pycache__)
            t0 = time.time()
            code, _, err = _run(cmd, env, timeout_s, cwd=tmp)
            if code != 0:
                tail = err[-4000:]
                raise Mask3DError("WORKER_FAILED", f"Mask3D worker exited with {code} after {time.time() - t0:.0f} s: "
                                  f"{tail.strip().splitlines()[-1] if tail.strip() else 'no stderr'}", stderr=tail)
            if not out.is_file():
                raise Mask3DError("INVALID_OUTPUT", "Mask3D worker exited 0 but wrote no output file", stderr=err[-4000:])
            load_masks(out, n_points=n, geometry_fingerprint=fp, checkpoint_id=checkpoint_id)
            fd, staged = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=path.parent)
            os.close(fd)
            try:
                shutil.copyfile(out, staged)
                os.replace(staged, path)
            except BaseException:
                if os.path.exists(staged):
                    os.unlink(staged)
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return path


__all__ = ["CHECKPOINTS", "CHECK_HINT", "DEFAULT_CHECKPOINT", "DEFAULT_POLICY", "ENV_NAME", "FORMAT", "MASK3D_COMMIT",
           "META_KEYS", "POLICIES", "Mask3DError", "MaskSet", "available", "cache_path", "cache_root",
           "checkpoint_dir", "checkpoint_for", "configured_env_name", "configured_gpu", "ensure_masks", "env_python",
           "from_arrays", "gpu_status", "home", "load_masks", "lookup", "mask3d_root", "plain_fingerprint", "status",
           "validate", "write_masks"]
