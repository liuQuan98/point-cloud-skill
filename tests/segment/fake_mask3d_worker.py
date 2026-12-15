"""Fake Mask3D worker for the runner tests (same CLI as point_cloud_skill/segment/mask3d_worker.py; numpy only, no GPU).

Masks: the input points split into 4 slabs along x (one mask each, scores 0.9, 0.7, 0.5, 0.3). The behaviour is
chosen with ``$FAKE_MASK3D_MODE``:

``ok`` (default), ``bad_shape`` (indptr one entry short), ``out_of_range`` (a point ID == N), ``bad_fp`` (wrong
fingerprint in meta), ``unsorted`` (scores ascending), ``no_output`` (exit 0 without writing), ``fail`` (exit 3 with
a message on stderr), ``sleep`` (sleep 60 s, for the timeout test).

Every invocation appends one line to ``$FAKE_MASK3D_CALLS`` when that variable is set.
"""

import argparse
import json
import os
import sys
import time

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--score-min", type=float, default=0.1)
    p.add_argument("--max-masks", type=int, default=100)
    p.add_argument("--min-voxels", type=int, default=0)
    p.add_argument("--nms-iou", type=float, default=1.0)
    a = p.parse_args()
    if os.environ.get("FAKE_MASK3D_ARGS"):
        with open(os.environ["FAKE_MASK3D_ARGS"], "w") as f:
            f.write(" ".join(sys.argv[1:]))
    if os.environ.get("FAKE_MASK3D_ENV_OUT"):
        with open(os.environ["FAKE_MASK3D_ENV_OUT"], "w") as f:
            for k in ("PCS_MASK3D_ROOT", "PCS_MASK3D_CKPT_DIR", "CUDA_VISIBLE_DEVICES"):
                f.write(f"{k}={os.environ.get(k, '')}\n")
    mode = os.environ.get("FAKE_MASK3D_MODE", "ok")
    if os.environ.get("FAKE_MASK3D_CALLS"):
        with open(os.environ["FAKE_MASK3D_CALLS"], "a") as f:
            f.write(mode + "\n")
    if mode == "sleep":
        time.sleep(60)
    if mode == "fail":
        print("RuntimeError: CUDA error: out of memory (fake)", file=sys.stderr)
        return 3
    if mode == "no_output":
        return 0
    z = np.load(a.inp, allow_pickle=False)
    xyz = z["xyz"]
    n = len(xyz)
    edges = np.quantile(xyz[:, 0], [0.25, 0.5, 0.75])
    slab = np.searchsorted(edges, xyz[:, 0])
    rows = [np.flatnonzero(slab == k).astype(np.int64) for k in range(4)]
    scores = np.array([0.9, 0.7, 0.5, 0.3], np.float32)
    keep = [k for k in range(4) if scores[k] >= a.score_min][: a.max_masks]
    rows, scores = [rows[k] for k in keep], scores[keep]
    labels = np.arange(len(rows), dtype=np.int32)
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    indices = np.concatenate(rows).astype(np.int64)
    fp = str(z["geometry_fingerprint"])
    if mode == "bad_shape":
        indptr = indptr[:-1]
    elif mode == "out_of_range":
        indices[-1] = n
    elif mode == "bad_fp":
        fp = "0" * 64
    elif mode == "unsorted":
        scores = scores[::-1].copy()
    meta = {"format": "pch-mask3d/1", "checkpoint_id": a.checkpoint, "mask3d_commit": "fake", "config": {"fake": True},
            "scene_id": str(z["scene_id"]), "n_points": n, "geometry_fingerprint": fp,
            "label_names": ["slab_a", "slab_b", "slab_c", "slab_d"], "score_min": a.score_min,
            "created": "2026-11-13T00:00:00Z", "runtime_s": 0.0}
    np.savez(a.out, indptr=indptr, indices=indices, scores=scores, labels=labels,
             __meta__=np.array(json.dumps(meta)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
