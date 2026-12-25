# SLAM_Registration_NDT

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `state_spatial.sensor_alignment_fusion` |
| Learning paradigm (method) | non_learning |
| Role | non-learning baseline (counted apart from the models, decision 41) |
| weights_origin | not_applicable (non-learning) |
| evidence_level | not_applicable |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | non-learning algorithm |
| Data | KITTI tracking velodyne scan pairs with OXTS ground truth |
| Verdict | **pass** - less than half the error of no registration |
| Metric | median relative translation error (lower is better) = **0.0279** (reference: chance / trivial baseline = 1.0) |
| Compute | CPU, seed 777 |
| Seed repeats (778-781) | 4/4 pass |


## Notes

Normal Distributions Transform (Biber & Strasser 2003; 3D point-to-distribution form of Magnusson 2009): own numpy implementation, voxels 4 / 2 / 1 m coarse to fine, nearest-voxel score, Gauss-Newton with the NDT score as weight; 60 scan pairs, 0.88 within 20 %, median rotation error 0.04 deg, motion 1.7 m median, sequence IMU-velodyne calibration; 36 s CPU; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/nb_state.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/nb_state.py --model ndt
python - <<'EOF'
import json; print(json.load(open("runs/nbs_ndt/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
