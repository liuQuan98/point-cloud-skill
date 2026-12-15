#!/usr/bin/env python
"""Standalone Mask3D instance-mask worker. Runs **inside the ``pcharness-mask3d`` conda env**.

It imports nothing from ``point_cloud_skill`` (the pcs env has no torch). The pcs-side runner
``point_cloud_skill/segment/mask3d.py`` calls it through ``conda run -n pcharness-mask3d python <this file> ...``::

    python point_cloud_skill/segment/mask3d_worker.py --in scene.npz --out masks.npz --checkpoint scannet200_val \
        [--score-min S] [--min-voxels V] [--nms-iou T] [--max-masks 100] [--max-voxels 400000] [--device cuda]

Input ``scene.npz``: ``xyz`` float32[N,3] (metres, the scene's own frame, +Z up), ``rgb`` uint8[N,3]; optionally
``scene_id`` and ``geometry_fingerprint`` (0-d str), which are copied into the output meta unchanged (the worker
cannot recompute the pcs fingerprint, which hashes float64 positions).

Output: the ``pch-mask3d/1`` file, written atomically. ``indices`` are **row indices into the input points**; the caller
maps them to canonical point IDs (identical for a plain loaded scene). Rows are distinct masks sorted by score
(descending), each a sorted, non-empty set of rows.

Preprocessing, reproducing Mask3D's validation path at commit ``MASK3D_COMMIT`` (``datasets/semseg.py``,
``datasets/utils.py::voxelize``, ``trainer/trainer.py::eval_step``/``eval_instance_step``):

- colour: ``(rgb/255 - mean) / std`` (albumentations ``Normalize``), with the statistics the checkpoint was trained
  with: ScanNet train statistics for the ScanNet checkpoints; for ``s3dis_areaK`` the leave-area-K-out statistics
  over Mask3D's per-room averages (recomputed by ``envs/mask3d/s3dis_color_stats.py``, since the preprocessed yaml
  files are not distributed);
- coordinates are used as given (no centring, no axis change: Mask3D's validation path does not centre either, and
  both datasets are +Z up in metres). Position encodings are normalised by the scene's min/max and the DBSCAN step
  uses distances only, so a translation does not matter; ScanNet checkpoints were trained with random rotations
  about Z, so the axis-aligned ScanNet frame is fine;
- voxelization: ``floor(xyz / 0.02)`` and ``MinkowskiEngine.utils.sparse_quantize`` (one representative point per
  voxel); backbone input = normalised colour of the representative, ``raw_coordinates`` = its xyz;
- **no mesh segments**: the model runs at voxel level (``train_on_segments=false``, ``eval_on_segments=false``).
  The ScanNet checkpoints were trained with ScanNet mesh segments, but runtime proposals may use raw xyz/rgb only
  (project rule), so segment pooling is off. The S3DIS checkpoints never used segments;
- post-processing as ``eval_instance_step`` with ``use_dbscan=true``: every query mask (logit > 0) is split into
  DBSCAN clusters (``min_samples=1``, which is exactly connected components at distance ``eps``; computed here on an
  ``eps/10`` thinning grid through Delaunay edges, within ``eps/10*sqrt(3)`` of sklearn's result, instead of
  sklearn's O(n * neighbours) memory); class scores ``softmax[..., :-1]``; top-k over (piece, class) pairs;
  score = class probability x mean sigmoid over the piece; then **one row per distinct piece** (Mask3D repeats a mask
  once per class in its top-k; we keep its best class);
- post-filter (ours; Mask3D's raw output is dominated by fragments and near-duplicates, which would flood the
  agent's candidate list): ``score >= --score-min``, at least ``--min-voxels`` 2 cm voxels, greedy mask NMS at IoU
  ``--nms-iou`` (:func:`postfilter`), then the ``--max-masks`` best. Defaults per checkpoint (``CHECKPOINTS``).

Label spaces (``labels`` index into ``meta.label_names``): ScanNet200's 200 names (model class 0 -> "chair",
class c -> list index c+2; "wall" and "floor" are never predicted, they were filtered out in training), ScanNet's 20
benchmark names (class c -> index c+2, so never "wall"/"floor"), S3DIS's 13 names (class c -> index c).

GPU memory: scenes with more than ``--max-voxels`` voxels are cut into XY tiles (median splits, ``--tile-overlap``
metres of overlap); a CUDA OOM halves the budget and retiles (down to 15k voxels). Masks from neighbouring tiles
are merged when they agree on the overlap (IoU >= 0.5 inside it). Exit codes: 0 ok, 2 bad input or arguments,
3 inference failed.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# This file sits next to point_cloud_skill/segment/types.py, which would shadow the stdlib ``types`` module if the script's
# directory stayed on sys.path (the runner also starts it with ``python -I``).
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _HERE]

import argparse  # noqa: E402
import datetime as _dt
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

FORMAT = "pch-mask3d/1"
MASK3D_COMMIT = "11bd5ff94477ff7194e9a7c52e9fae54d73ac3b5"
#: The Mask3D setup (a point-cloud-harness checkout): ``$PCS_MASK3D_HOME``; the runner also passes the two paths
#: below explicitly (``PCS_MASK3D_ROOT``, ``PCS_MASK3D_CKPT_DIR``).
HOME = Path(os.environ.get("PCS_MASK3D_HOME") or Path(__file__).resolve().parents[2]).expanduser()
MASK3D_ROOT = Path(os.environ.get("PCS_MASK3D_ROOT") or HOME / "third_party" / "Mask3D")
CKPT_DIR = Path(os.environ.get("PCS_MASK3D_CKPT_DIR") or HOME / "outputs" / "models" / "mask3d")
VOXEL_SIZE = 0.02

# ScanNet train colour statistics (Mask3D processed color_mean_std.yaml; also hard-coded in the authors' demo).
_SCANNET_COLOR = ((0.47793125906962, 0.4303257521323044, 0.3749598901421883),
                  (0.2834475483823543, 0.27566157565723015, 0.27018971370874995))
# Leave-area-K-out S3DIS colour statistics (envs/mask3d/s3dis_color_stats.py over the 272 rooms).
_S3DIS_COLOR = {
    1: ((0.5289513603, 0.5109329467, 0.4553731884), (0.1861168279, 0.1882649953, 0.1989513661)),
    2: ((0.5311375904, 0.5141095241, 0.4620752305), (0.1850286629, 0.1869929670, 0.1990136855)),
    3: ((0.5272349049, 0.5105641321, 0.4585592344), (0.1867750412, 0.1884520861, 0.1997864098)),
    4: ((0.5322956933, 0.5155678925, 0.4631307597), (0.1854108081, 0.1868320285, 0.1990908948)),
    5: ((0.5246608610, 0.5081169696, 0.4514815962), (0.1930547026, 0.1928459843, 0.1995967368)),
    6: ((0.5285738626, 0.5113377367, 0.4578191601), (0.1852409018, 0.1873283960, 0.1980211223)),
}
S3DIS_CLASSES = ("ceiling", "floor", "wall", "beam", "column", "window", "door", "table", "chair", "sofa", "bookcase",
                 "board", "clutter")

#: Checkpoint registry. ``num_queries``/``topk``/``dbscan_eps`` are the authors' test settings
#: (scripts/<dataset>/*.sh). ``score_min``, ``min_voxels`` and ``nms_iou`` are our post-filter defaults, chosen on dev
#: data only (S3DIS dev rooms with held-out-area checkpoints; ScanNet dev = train scenes) by
#: point-cloud-harness's ``eval.mask3d_quality`` sweep: see envs/mask3d/README.md, "Post-filter defaults".
CHECKPOINTS: dict[str, dict] = {
    "scannet200_val": {"file": "scannet200_val.ckpt", "label_space": "scannet200", "num_targets": 201,
                       "num_labels": 200, "num_queries": 150, "topk": 750, "dbscan_eps": 0.95,
                       "color": _SCANNET_COLOR, "score_min": 0.1, "min_voxels": 100, "nms_iou": 0.75},
    "scannet_val": {"file": "scannet_val.ckpt", "label_space": "scannet20", "num_targets": 19, "num_labels": 20,
                    "num_queries": 150, "topk": 500, "dbscan_eps": 0.95, "color": _SCANNET_COLOR,
                    "score_min": 0.1, "min_voxels": 100, "nms_iou": 0.75},
}
for _k in range(1, 7):
    CHECKPOINTS[f"s3dis_area{_k}"] = {"file": f"s3dis_area{_k}.ckpt", "label_space": "s3dis", "num_targets": 14,
                                      "num_labels": 13, "num_queries": 100, "topk": -1, "dbscan_eps": 0.6,
                                      "color": _S3DIS_COLOR[_k], "score_min": 0.3, "min_voxels": 100,
                                      "nms_iou": 0.75}


class WorkerError(Exception):
    """Bad input or arguments (exit code 2)."""


def log(msg: str) -> None:
    print(f"[mask3d_worker] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------- labels


def label_space(name: str) -> tuple[list[str], "callable"]:
    """``(label_names, map_class)``: ``map_class(c)`` gives the index into ``label_names`` of model class ``c``, or
    -1 for a class the checkpoint was never trained on."""
    if name == "s3dis":
        return list(S3DIS_CLASSES), (lambda c: c if 0 <= c < 13 else -1)
    sys.path.insert(0, str(MASK3D_ROOT))
    from datasets.scannet200.scannet200_constants import CLASS_LABELS_20, CLASS_LABELS_200  # noqa: E402
    if name == "scannet200":
        names = list(CLASS_LABELS_200)
        return names, (lambda c: 1 if c == 0 else (c + 2 if c + 2 < len(names) else -1))
    if name == "scannet20":
        names = list(CLASS_LABELS_20)
        return names, (lambda c: c + 2 if c + 2 < len(names) else -1)
    raise WorkerError(f"unknown label space {name!r}")


# ---------------------------------------------------------------------------------------------------- clustering


def components(xyz: np.ndarray, eps: float) -> np.ndarray:
    """Connected components of the graph "distance <= eps" over ``xyz`` (float[n,3], metres): the clusters of
    sklearn ``DBSCAN(eps, min_samples=1)``. Points are thinned to one representative per ``eps/10`` cell (points in a
    cell are within ``eps`` of each other, so they share a component), then the components of the representatives
    come from the Delaunay edges no longer than ``eps`` (the Euclidean minimum spanning tree is a subgraph of the
    Delaunay graph). Returns int64[n] component ids 0..k-1."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import Delaunay, QhullError, cKDTree

    n = len(xyz)
    if n <= 1:
        return np.zeros(n, np.int64)
    cell = np.floor(xyz / (eps / 10.0)).astype(np.int64)
    _, rep_idx, inv = np.unique(cell, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    rep = xyz[rep_idx].astype(np.float64)
    m = len(rep)
    if m == 1:
        return np.zeros(n, np.int64)
    edges = None
    if m >= 5:
        try:
            tri = Delaunay(rep, qhull_options="QJ Qbb Qc")  # QJ: joggle, robust to flat or co-spherical input
            s = tri.simplices
            e = np.concatenate([s[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
            edges = np.unique(np.sort(e, axis=1), axis=0)
            edges = edges[(edges >= 0).all(1) & (edges < m).all(1)]
        except (QhullError, ValueError):
            edges = None
    if edges is None:
        edges = cKDTree(rep).query_pairs(eps, output_type="ndarray")
    if len(edges):
        d = np.linalg.norm(rep[edges[:, 0]] - rep[edges[:, 1]], axis=1)
        edges = edges[d <= eps]
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(m, m))
    _, lab = connected_components(g, directed=False)
    return lab[inv].astype(np.int64)


# ---------------------------------------------------------------------------------------------------- model


def build_model(ck: dict, device: str):
    """Mask3D with the authors' model config (conf/model/mask3d.yaml) and the checkpoint's weights (strict)."""
    import hydra
    import torch
    from omegaconf import OmegaConf

    sys.path.insert(0, str(MASK3D_ROOT))
    cfg = OmegaConf.create({"general": {"num_targets": ck["num_targets"], "train_on_segments": False},
                            "data": {"in_channels": 3, "num_labels": ck["num_labels"], "voxel_size": VOXEL_SIZE}})
    cfg.model = OmegaConf.load(MASK3D_ROOT / "conf" / "model" / "mask3d.yaml")
    cfg.model.num_queries = ck["num_queries"]
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)  # hydra 1.0 semantics: Mask3D builds its backbone
    path = CKPT_DIR / ck["file"]
    if not path.is_file():
        raise WorkerError(f"checkpoint file missing: {path}")
    sd = torch.load(path, map_location="cpu")["state_dict"]
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def infer_block(model, xyz_v: np.ndarray, feat_v: np.ndarray, ck: dict, n_classes: int, device: str):
    """One forward pass over voxels ``xyz_v`` (float32[V,3] representative positions) with colour features
    ``feat_v`` (float32[V,3]). Returns ``(logits float32[V,Q], probs float32[Q,C])`` on the CPU."""
    import MinkowskiEngine as ME
    import torch

    coords = np.floor(xyz_v / VOXEL_SIZE).astype(np.int32)
    c, f = ME.utils.sparse_collate(coords=[torch.from_numpy(coords)], feats=[torch.from_numpy(feat_v)])
    x = ME.SparseTensor(coordinates=c, features=f.float(), device=device)
    raw = torch.from_numpy(xyz_v).float().to(device)
    with torch.no_grad():
        out = model(x, point2segment=None, raw_coordinates=raw, is_eval=True)
    probs = torch.softmax(out["pred_logits"][0].float(), dim=-1)[:, :-1][:, :n_classes]
    logits = out["pred_masks"][0].float()
    res = logits.cpu().numpy(), probs.cpu().numpy()
    del out, x, raw, logits, probs
    return res


def pieces_from_block(logits: np.ndarray, probs: np.ndarray, xyz_v: np.ndarray, ck: dict, class_ok: np.ndarray,
                      score_min: float) -> list[tuple[np.ndarray, float, int]]:
    """Mask3D post-processing for one block: DBSCAN split, top-k over (piece, class), mask scores, one entry per
    distinct piece. Returns ``[(voxel_idx int64 sorted, score, model_class)]``. Queries whose best class
    probability is below ``score_min`` are skipped (no piece of theirs can reach it: score <= probability)."""
    probs = probs * class_ok[None, :]
    best_p = probs.max(1)
    pieces = []  # (voxel idx, query)
    for q in range(logits.shape[1]):
        if best_p[q] < score_min:
            continue
        idx = np.flatnonzero(logits[:, q] > 0)
        if idx.size == 0:
            continue
        lab = components(xyz_v[idx], ck["dbscan_eps"])
        order = np.argsort(lab, kind="stable")
        bounds = np.flatnonzero(np.diff(lab[order])) + 1
        for grp in np.split(order, bounds):
            pieces.append((np.sort(idx[grp]), q))
    if not pieces:
        return []
    n_cls = probs.shape[1]
    pair_scores = np.stack([probs[q] for _, q in pieces]).reshape(-1)  # piece-major, like Mask3D's flatten
    k = ck["topk"] if ck["topk"] != -1 else len(pieces)
    k = min(k, pair_scores.size)
    top = np.argsort(-pair_scores, kind="stable")[:k]
    out: dict[int, tuple[float, int]] = {}
    for t in top:
        pi, cls = divmod(int(t), n_cls)
        if pair_scores[t] <= 0:
            continue
        idx, q = pieces[pi]
        heat = 1.0 / (1.0 + np.exp(-logits[idx, q].astype(np.float64)))
        score = float(pair_scores[t]) * float(heat.mean())
        if pi not in out or score > out[pi][0]:
            out[pi] = (score, cls)
    return [(pieces[pi][0], s, c) for pi, (s, c) in out.items()]


def split_tiles(xyz_v: np.ndarray, max_voxels: int, overlap: float) -> list[np.ndarray]:
    """Voxel index sets of XY tiles holding at most ``max_voxels`` voxels each (recursive median splits along the
    longer horizontal extent, ``overlap`` metres shared between the two halves). One tile if the scene fits."""
    out = []
    stack = [np.arange(len(xyz_v))]
    while stack:
        idx = stack.pop()
        if len(idx) <= max_voxels:
            out.append(idx)
            continue
        p = xyz_v[idx]
        ext = p[:, :2].max(0) - p[:, :2].min(0)
        ax = int(np.argmax(ext))
        if ext[ax] <= 2 * overlap + 0.5:  # cannot split further horizontally
            out.append(idx)
            continue
        med = float(np.median(p[:, ax]))
        lo, hi = idx[p[:, ax] < med + overlap / 2], idx[p[:, ax] >= med - overlap / 2]
        if len(lo) == len(idx) or len(hi) == len(idx):
            out.append(idx)
            continue
        stack += [hi, lo]
    return sorted(out, key=lambda a: int(a[0]) if len(a) else -1)


def merge_tiles(tiles: list[np.ndarray], per_tile: list[list[tuple[np.ndarray, float, int]]], n_vox: int):
    """Merge masks of different tiles that agree on the tiles' overlap: IoU >= 0.5 inside the overlap region and
    at least 10 shared voxels. Merged mask = union, score and class of the best member."""
    flat = [(t, idx, s, c) for t, lst in enumerate(per_tile) for idx, s, c in lst]
    if len(tiles) == 1:
        return [(idx, s, c) for _, idx, s, c in flat]
    from scipy.sparse import csr_matrix

    parent = list(range(len(flat)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def restricted(ids: list[int], inz: np.ndarray):
        cols = [flat[i][1][inz[flat[i][1]]] for i in ids]
        lens = np.array([len(c) for c in cols], np.int64)
        ptr = np.concatenate([[0], np.cumsum(lens)])
        cat = np.concatenate(cols) if cols else np.zeros(0, np.int64)
        return csr_matrix((np.ones(len(cat), np.float32), cat, ptr), shape=(len(ids), n_vox)), lens

    by_tile: dict[int, list[int]] = {}
    for i, f in enumerate(flat):
        by_tile.setdefault(f[0], []).append(i)
    for ta in range(len(tiles)):
        for tb in range(ta + 1, len(tiles)):
            if ta not in by_tile or tb not in by_tile:
                continue
            zone = np.intersect1d(tiles[ta], tiles[tb], assume_unique=True)
            if zone.size == 0:
                continue
            inz = np.zeros(n_vox, bool)
            inz[zone] = True
            ma, la = restricted(by_tile[ta], inz)
            mb, lb = restricted(by_tile[tb], inz)
            inter = (ma @ mb.T).toarray()
            union = la[:, None] + lb[None, :] - inter
            ok = (inter >= 10) & (inter >= 0.5 * np.maximum(union, 1))
            for a, b in zip(*np.nonzero(ok)):
                parent[find(by_tile[ta][a])] = find(by_tile[tb][b])
    groups: dict[int, list[int]] = {}
    for i in range(len(flat)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for mem in groups.values():
        best = max(mem, key=lambda i: flat[i][2])
        idx = np.unique(np.concatenate([flat[i][1] for i in mem]))
        out.append((idx, flat[best][2], flat[best][3]))
    return out


def voxel_count(xyz: np.ndarray, ids: np.ndarray) -> int:
    """Number of distinct 2 cm voxels (``floor(xyz / 0.02)``) occupied by the points ``ids``."""
    if len(ids) == 0:
        return 0
    return int(len(np.unique(np.floor(xyz[ids] / VOXEL_SIZE).astype(np.int64), axis=0)))


def postfilter(masks: list[np.ndarray], scores: np.ndarray, sizes: np.ndarray, n_points: int, min_voxels: int = 0,
               nms_iou: float = 1.0) -> list[int]:
    """Indices of the masks to keep, in descending score order (stable): masks smaller than ``min_voxels`` (``sizes``
    = 2 cm voxel counts) are dropped, then greedy mask NMS drops every mask whose IoU with an already kept one is
    ``>= nms_iou`` (``nms_iou >= 1`` disables it). This is the optional overlap filter that Mask3D's evaluation code
    offers (``general.filter_out_instances``) in its plain-IoU form. Numpy/scipy only, so the harness-side quality
    check can call it without torch."""
    from scipy.sparse import csr_matrix

    order = [int(i) for i in np.argsort(-np.asarray(scores, np.float64), kind="stable") if sizes[i] >= min_voxels]
    if nms_iou >= 1.0 or len(order) < 2:
        return order
    rows = [np.asarray(masks[i], np.int64) for i in order]
    lens = np.array([len(r) for r in rows], np.int64)
    m = csr_matrix((np.ones(int(lens.sum()), np.float32), np.concatenate(rows),
                    np.concatenate([[0], np.cumsum(lens)])), shape=(len(rows), n_points))
    inter = (m @ m.T).toarray()
    union = lens[:, None] + lens[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    keep: list[int] = []
    for r in range(len(order)):
        if not keep or iou[r, keep].max() < nms_iou:
            keep.append(r)
    return [order[r] for r in keep]


# ---------------------------------------------------------------------------------------------------- main


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_input(path: Path) -> tuple[np.ndarray, np.ndarray, str, str]:
    """``(xyz float32[N,3], rgb uint8[N,3], scene_id, geometry_fingerprint)`` from the input npz."""
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise WorkerError(f"cannot read input {path}: {e}") from None
    if "xyz" not in z.files or "rgb" not in z.files:
        raise WorkerError("input npz needs arrays 'xyz' and 'rgb'")
    xyz, rgb = np.asarray(z["xyz"]), np.asarray(z["rgb"])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        raise WorkerError(f"bad input shapes: xyz {xyz.shape} {xyz.dtype}, rgb {rgb.shape} {rgb.dtype}")
    if len(xyz) == 0 or not np.all(np.isfinite(xyz)):
        raise WorkerError("xyz must be non-empty and finite")
    sid = str(z["scene_id"]) if "scene_id" in z.files else ""
    fp = str(z["geometry_fingerprint"]) if "geometry_fingerprint" in z.files else ""
    return xyz.astype(np.float32), rgb, sid, fp


def run(args: argparse.Namespace) -> dict:
    """Inference for one scene; writes ``args.out`` and returns its meta."""
    import torch

    t0 = time.time()
    if args.checkpoint not in CHECKPOINTS:
        raise WorkerError(f"unknown checkpoint {args.checkpoint!r}; known: {sorted(CHECKPOINTS)}")
    ck = CHECKPOINTS[args.checkpoint]
    score_min = ck["score_min"] if args.score_min is None else float(args.score_min)
    xyz, rgb, scene_id, fp = read_input(Path(args.inp))
    n = len(xyz)
    names, map_class = label_space(ck["label_space"])
    n_classes = ck["num_targets"] - 1
    class_ok = np.array([map_class(c) >= 0 for c in range(n_classes)], np.float32)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else None
    if device is None:
        raise WorkerError("CUDA is not available (set --device cpu to force a very slow CPU run)")
    import MinkowskiEngine as ME

    mean, std = (np.asarray(v, np.float32) for v in ck["color"])
    color = ((rgb.astype(np.float32) / 255.0) - mean) / std
    coords = np.floor(xyz / VOXEL_SIZE).astype(np.int32)
    _, _, uniq, inv = ME.utils.sparse_quantize(coordinates=torch.from_numpy(coords), features=torch.from_numpy(color),
                                               return_index=True, return_inverse=True)
    uniq, inv = np.asarray(uniq, np.int64), np.asarray(inv, np.int64)
    xyz_v, feat_v = xyz[uniq], color[uniq]
    n_vox = len(uniq)
    log(f"{n} points -> {n_vox} voxels; checkpoint {args.checkpoint}")
    model = build_model(ck, device)
    t_model = time.time()

    budget = int(args.max_voxels)
    while True:
        tiles = split_tiles(xyz_v, budget, args.tile_overlap)
        try:
            per_tile = []
            for ti, idx in enumerate(tiles):
                if len(idx) < 2:
                    per_tile.append([])
                    continue
                logits, probs = infer_block(model, xyz_v[idx], feat_v[idx], ck, n_classes, device)
                pcs = pieces_from_block(logits, probs, xyz_v[idx], ck, class_ok, score_min)
                per_tile.append([(idx[v], s, c) for v, s, c in pcs])
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            break
        except torch.cuda.OutOfMemoryError:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            if budget <= 15000:
                raise
            budget = max(15000, budget // 2)
            log(f"CUDA out of memory; retrying with tiles of <= {budget} voxels")
    t_inf = time.time()
    masks = merge_tiles(tiles, per_tile, n_vox)

    min_voxels = ck["min_voxels"] if args.min_voxels is None else int(args.min_voxels)
    nms_iou = ck["nms_iou"] if args.nms_iou is None else float(args.nms_iou)
    rows = []
    for vidx, s, c in masks:
        if s < score_min:
            continue
        member = np.zeros(n_vox, bool)
        member[vidx] = True
        pts = np.flatnonzero(member[inv])
        if pts.size == 0:
            continue
        rows.append((s, map_class(int(c)), pts, len(vidx)))  # len(vidx): 2 cm voxels of the mask
    keep = postfilter([r[2] for r in rows], np.array([r[0] for r in rows]), np.array([r[3] for r in rows]), n,
                      min_voxels, nms_iou)
    rows = [rows[i] for i in keep][: args.max_masks]  # postfilter returns descending score order (stable)
    lens = np.array([len(r[2]) for r in rows], np.int64)
    indptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    indices = (np.concatenate([r[2] for r in rows]) if rows else np.zeros(0)).astype(np.int64)
    scores = np.array([r[0] for r in rows], np.float32)
    labels = np.array([r[1] for r in rows], np.int32)
    gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    meta = {
        "format": FORMAT, "checkpoint_id": args.checkpoint, "mask3d_commit": MASK3D_COMMIT,
        "config": {
            "label_space": ck["label_space"], "voxel_size_m": VOXEL_SIZE, "num_queries": ck["num_queries"],
            "topk_per_image": ck["topk"], "dbscan_eps_m": ck["dbscan_eps"], "dbscan_min_points": 1,
            "segments": "none (voxel level; train_on_segments=false, eval_on_segments=false)",
            "color_mean": [float(v) for v in mean], "color_std": [float(v) for v in std],
            "dedupe": "one row per distinct piece (best class)", "min_voxels": int(min_voxels),
            "nms_iou": float(nms_iou),
            "max_masks": int(args.max_masks), "n_voxels": int(n_vox), "n_tiles": len(tiles),
            "max_voxels_per_tile": int(budget), "tile_overlap_m": float(args.tile_overlap),
            "checkpoint_file": ck["file"], "checkpoint_sha256": sha256_file(CKPT_DIR / ck["file"]),
            "seed": int(args.seed), "device": gpu, "torch": torch.__version__,
            "minkowskiengine": ME.__version__,
            "timing_s": {"load": round(t_model - t0, 3), "inference": round(t_inf - t_model, 3)},
        },
        "scene_id": scene_id, "n_points": int(n), "geometry_fingerprint": fp, "label_names": names,
        "score_min": float(score_min),
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_s": round(time.time() - t0, 3),
    }
    buf = io.BytesIO()
    np.savez(buf, indptr=indptr, indices=indices, scores=scores, labels=labels,
             __meta__=np.array(json.dumps(meta, sort_keys=True)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(buf.getvalue())
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.startswith("cuda") else 0.0
    log(f"{len(rows)} masks (score >= {score_min}); {len(tiles)} tile(s); peak GPU {peak:.2f} GiB; "
        f"{meta['runtime_s']:.1f} s")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="inp", required=True, help="input scene .npz (xyz float32[N,3], rgb uint8[N,3])")
    p.add_argument("--out", required=True, help="output pch-mask3d/1 .npz")
    p.add_argument("--checkpoint", required=True, help=f"checkpoint id: {', '.join(sorted(CHECKPOINTS))}")
    p.add_argument("--score-min", type=float, default=None, help="drop masks below this score (default per checkpoint)")
    p.add_argument("--max-masks", type=int, default=100, help="keep at most this many masks (default 100)")
    p.add_argument("--min-voxels", type=int, default=None,
                   help="drop masks covering fewer 2 cm voxels (default per checkpoint)")
    p.add_argument("--nms-iou", type=float, default=None,
                   help="mask NMS: drop a mask with IoU >= this vs a better one; >= 1 disables (default per checkpoint)")
    p.add_argument("--max-voxels", type=int, default=400000, help="voxels per forward pass before tiling")
    p.add_argument("--tile-overlap", type=float, default=1.0, help="tile overlap in metres (default 1.0)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        run(args)
        return 0
    except WorkerError as e:
        log(f"error: {e}")
        return 2
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        log(f"inference failed: {type(e).__name__}: {e}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
