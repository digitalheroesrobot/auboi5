# Trajectory NPZ dataset v1

Each saved ATX inspection or ATXX/F6 station archive contains one variable-length
simulation example. Original keys, embedded exports, clocks and JSON remain in
place. Only the new keys start with `ml_`. Internal solver caches are unchanged.
Existing inspection readers accept older files. Older files do not acquire
training labels until exported again. No pickle, model or GPU is required.

## Loading an example

Run with `aubo-painting-robot` on PYTHONPATH and NumPy and SciPy installed.

```python
from core.trajectory_dataset import training_pair, load_example

inputs, targets, meta = training_pair(filename, joints=True)
positions_mm = targets["ml_product_mm"]
split_key = meta["ml_mesh_id"].item()
```

Use `joints=False` for Cartesian training. The joint mode requires a checked
six-column sequence and joint names. Use `load_example(filename, include_failed=True)`
to inspect rejected paths or missing trajectories. Keep those records separate
for failure classification. Validation describes simulation only. The learned
output must pass the ordinary feasibility, collision and timing checks before use.

## Inputs available before planning

| Keys | Meaning |
|---|---|
| vertices_mm, faces | Product-local CAD vertices and triangle indices, shared with the original archive |
| product, ml_robot_base | Initial product-to-world and robot-to-world 4×4 transforms with translations in metres |
| ml_face_label, ml_face_method | Per-triangle CAD label and requested method. Zero method means unselected |
| ml_targets | Rows of method ID and selected surface ID. The row order does not specify execution order |
| ml_entry_view, ml_entry_known | One row per target. Product-local camera position in mm, direction vector, entrance pick in mm and parallel projection flag. Mask unknown components |
| ml_conditions, ml_condition_known, ml_condition_names | Conveyor, requested and maximum speeds in mm/s, workspace X limits in m, standoff in mm, cone angle in degrees, overlap in percent and spacing in mm. Unknown entries use zero with a false mask |
| ml_profile_json | Additional sprayer settings. Parse explicitly when combining different tool profiles |

## Sequence targets

All sequence arrays share the same first dimension N. Preserve the original
nonuniform intervals. No padding, interpolation or normalization occurs at save time.

| Keys | Meaning |
|---|---|
| ml_time_s, ml_dt_s, ml_origin_x_mm | Source clock, duration to next sample (last zero), and product origin along world X |
| ml_product_mm, ml_product_quat_xyzw | TCP in the moving product frame. Unit quaternions have sign continuity |
| ml_world_mm, ml_world_quat_xyzw | Corresponding world TCP coordinates for verification |
| ml_method, ml_phase | Method IDs 1 flange, 2 hole, 3 large opening, 4 Side and 0 transfer. Phases are numbered from 1 in chronological order |
| ml_spray_on, ml_interval_spray_on | Source sample state and command for the following interval. AT4 paint samples belong to the ON group. The last sample of each phase has no ON interval to the next phase |
| ml_joints_rad, ml_joint_names | N×6 positions in recorded joint order, or an empty array when joints are unavailable |
| ml_joint_velocity_rad_s, ml_joint_acceleration_rad_s2 | AT5 only. Exact schedule derivatives |
| ml_motion_validated | Source motion checks passed. An opening with unverified coverage can still pass motion checks and remains excluded from default training |
| ml_validated, ml_joint_validated, ml_reason | Demonstration eligibility, joint eligibility and rejection detail |
| ml_stages, ml_side_coverage_percent | ATX stages 6-1 through 6-9 with -1 unknown, 0 failed and 1 passed. Side area percentage when available |

ATX uses the final resampled AT4 display with joints from the matching export
clock when available. Original inspection knots stay in trajectory_json for
ATXX revalidation. The inspection fallback is identified by ml_sample_source.
ATXX uses final AT5 samples including all transfers, or AT4 for a single method.
Legacy top-level station arrays remain paint-only. For F6 with multiple AT4 groups,
split at phase changes. There are no validated intermediate transfer samples.

## Dataset preparation

Group examples by ml_mesh_id before train/validation/test splitting. It hashes
ordered geometry only. Group remeshed variants by part family separately.
Check ml_robot, ml_robot_model, ml_workplace, joint order and tool profile when
mixing robots. Use ml_source and ml_sample_source for provenance. Separate repeated
exports and near-duplicate paths before fitting. Fit normalization on training
examples only. Keep independent masks for sequence padding and spray state.
For geometry-to-trajectory prediction, use only the input dictionary and selected
pre-planning metadata. Achieved coverage, actual timing and execution order
are outputs. Do not feed them back as input conditions.
