# Segment tuning: which data and which ground truth shaped `point_cloud_skill/segment`

**Runtime inputs.** At run time the proposal code reads only the scene's point positions (`xyz`) and colours (`rgb`).
Normals and CIELAB are computed from these. It takes no segmentation maps, instance or semantic labels, dataset
over-segmentations (such as ScanNet `segs.json`) or annotations. Nothing in this package imports an evaluator
or reads GT.

**Offline tuning.** Some default parameters were chosen by comparing proposals against ground-truth instance
labels. That happened offline, in a tuning script on the evaluator side that is not part of this repository. Only
numeric defaults in `params.py` came out of it. The table below lists each stage.

| Stage (version) | Parameters affected | Data used | GT used | Effect on defaults |
|---|---|---|---|---|
| Stage 1 and follow-up (1.0 → 1.1.0) | planes, fine patches, coarse merges; `link_knn`, `link_max_m`, `fine_mix_de` | Synthetic fixtures (`point_cloud_skill/scene/fixtures.py`: a stand-in scene and `table_chairs`). office_19 only for runtime and structure checks (run time, patch and plane counts) | Fixture object layout (point-ID ranges by construction), not dataset labels | Defaults set; a regression test needs chair IoU ≥ 0.8 on the fixture |
| Stage 2 (stays 1.1.0) | sweep over merge and colour thresholds | S3DIS **dev** split (Areas 1–4 and 6), 10 rooms (seed 0), with replication on seed 1 | S3DIS instance labels (Pointcept `instance`/`segment`) | **None changed**: the best variant did not replicate |
| Plane parts (1.2.0) | `part_*` (plane parts) | S3DIS **dev** split: 24 rooms tuned (seed 0) and 24 rooms for validation (seed 1) | S3DIS instance labels; classes board, door and window shown in detail, all classes checked for regressions | `part_*` defaults chosen |
| Plane parts, round 2 (1.3.0) | `part_object_max_side_m`, `part_object_max_area_m2` | Same 48 S3DIS dev rooms | Same | Size gate for parts entering `fine`/`coarse` |

**Never used for tuning:**
- S3DIS Area 5. This is the held-out split, and the tuning script refused it.
- ScanNet, Structured3D, and the SQA3D/ScanRefer/Nr3D/Sr3D annotations.

**Calibration scene disclosure.** S3DIS `Area_5/office_19` is the calibration scene, excluded from evaluation. We
measured its whiteboard against GT to diagnose why the board was not a candidate: offset from the wall about 1.6 cm,
colour nearly the same as the wall. Those measurements served as the problem statement, so they shaped the design of
plane parts, though no parameter was fitted to office_19. Later office_19 numbers (board IoU 0.89) are sanity checks
only.

**Consequence for evaluation.** The proposal defaults have seen S3DIS dev-area labels. Results on S3DIS Area 5 are
held-out with respect to scenes but not with respect to dataset style. ScanNet results are held-out on both. Report
this whenever S3DIS numbers are compared with other methods.
