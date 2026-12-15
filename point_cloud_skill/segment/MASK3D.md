# Mask3D proposals in pcs

Companion to [TUNING.md](TUNING.md), which covers the label-free proposals (`planes`, `fine`, `coarse`,
`components`). This file covers the learned proposal scale `candidate.propose scale:"mask3d"`.

## What Mask3D is

Mask3D (Schult et al., ICRA 2023; code MIT, commit `11bd5ff`) is a 3D instance-segmentation network: a sparse
convolutional backbone and a transformer decoder whose queries each predict one instance mask and a class. **It is
supervised**: its checkpoints were trained on the ground-truth instance and semantic labels of their training scans,
so its masks carry knowledge of what counts as an object in those datasets.

At run time it reads only point positions and colours (`xyz`, `rgb`). It runs in its own conda env (default
`pcharness-mask3d`) through pcs's own worker `point_cloud_skill/segment/mask3d_worker.py`, which imports nothing from
pcs. Its masks are cached per checkpoint and plain-scene fingerprint.

## Setup and discovery

pcs does not build the Mask3D environment. It uses the setup made with point-cloud-harness (`envs/mask3d/build.sh`
for the conda env, `envs/mask3d/fetch.sh` for the Mask3D source and the checkpoints; Linux and an NVIDIA GPU).

| variable | meaning | default |
|---|---|---|
| `PCS_MASK3D_HOME` | the point-cloud-harness checkout where the setup was done | not set: Mask3D unavailable |
| `PCS_MASK3D_ROOT` | the Mask3D source | `<home>/third_party/Mask3D` |
| `PCS_MASK3D_CKPT_DIR` | the checkpoint files | `<home>/outputs/models/mask3d` |
| `PCS_MASK3D_ENV_NAME` | the conda env | `pcharness-mask3d` |
| `PCS_MASK3D_CACHE` | the mask cache root | `<runs folder>/cache/mask3d`, i.e. `./.pcs_runs/cache/mask3d` |
| `PCS_MASK3D_GPU` | `CUDA_VISIBLE_DEVICES` for the worker | `0` |

`point_cloud_skill.segment.mask3d.status()` reports the env, the source, the checkpoint, the GPU and the first
problem in words; `pcs check` prints it.

## Checkpoint

Every scene uses `scannet200_val` (trained on the ScanNet v2 train split with ScanNet200 labels, selected on ScanNet
val): ScanNet scans, S3DIS and Structured3D rooms and your own PLY files alike. On scenes unlike ScanNet (other
sensors, outdoor scans, other object vocabularies) its masks are weaker; they are candidates to inspect, never
verified objects.

## What the agent sees

Masks with score `>= score_min` (the checkpoint's post-filter default), numbered by score, with their score and the
predicted class name (`labels` mode, the default of `auto_source`). Scores and class names are model predictions,
not ground truth; the tool's result text says so.

## When masks are computed

The first `candidate.propose scale:"mask3d"` of a session looks the masks up in the cache and, on a miss, runs the
worker (a few seconds per ScanNet scene on a recent GPU, plus the `conda run` start-up) and caches the result. Later
calls, and rebuilds of the session, read the cache. Without the setup, or when the worker fails, the action answers
`PRECONDITION_FAILED` with the reason and a pointer to `pcs check`; every other scale works.

## No mesh segments

The ScanNet checkpoints were trained with segment pooling over ScanNet's mesh over-segmentation. pcs runs them at
voxel level (2 cm) without mesh segments, because segments are a dataset product that a user's own point cloud does
not have. This costs some quality: on 10 ScanNet val scenes, 80% of the confident masks made with segments were
reproduced at IoU >= 0.5, and 76% of the ground-truth objects were recalled at IoU >= 0.5 (85% with segments).
