# F6 Big Hole Cavity Contour

Look into the opening and select only the planar face surrounding the opening. If it borders several openings, click the face near the desired inner edge in the 3D view. A list selection alone cannot distinguish several openings. In Standard Waypoints or automatic ATX, choose **F6 · Big Hole · Cavity Contour**. The entrance must be convex and planar within 2 mm. For other selections use **Surface Offset** explicitly.

For a selected entrance face, F6 uses the rim alone for blind and through openings. It skips interior segmentation, bottom depth, incidence and coating coverage. Manual interior selections retain their separate checks.

F6 fits an oriented box to the mouth and centers one rounded rectangle on it. The nozzle exit stays 20 mm inside the fitted entrance plane even on a sloping floor. The nominal side inset is 30 mm. The usual 20–40 mm corner radius decreases automatically on narrow entrances to preserve straight sections and the 30 mm inset. Straight spans shrink together when needed to maintain the inset at rounded edges. When the 30 mm inset cannot fit, the entrance-only preview uses 75% of the available center clearance. This reduced inset never enters motion planning. The inspection displays the fitted entrance dimensions, inset and radius.

The clock uses exact line and arc lengths. A 10° outward tilt turns smoothly at corners while the roll reference stays fixed. The whole loop is spray-on. No floor projection or supplemental passes are performed.

## ATX entrance simulation

Standard Waypoints previews the entrance orbit. ATX checks paired CAD edges and full gun clearance for both blind and through openings. Unpaired edges permit simulation against the supplied triangles with a warning. After full simulation checks and re-import, RViz export remains available as F_big_hole_RViz_only.csv with the mesh warning in the joint JSON. Missing geometry cannot be checked. Hardware execution is not approved. Reduced insets remain preview-only. The floor remains part of the collision geometry.

For this motion-only orbit the existing F6 Hole replay path checks nearest CAD distance (20 mm minimum), the expanded gun, continuous IK, conveyor timing, dynamics, moving-scene collision and AT4 re-import. The controller is not commanded. Spray distance and coating coverage are unverified. Standard Waypoints retains the entrance preview.

After an ATX pass the save dialog offers F_big_hole_AT4.csv, its .csv.joints.json companion and the _analysis.csv report for RViz simulation. Cancelling leaves manual export available.

## Optional Surface Offset

Select the faces to coat. Separate selections are accepted for preview. The generator never adds throat or exterior faces.

Each connected, similarly oriented part of a selected surface gets a local contour approximately 30 mm inside its edges. This is a sampled 3D chord distance. Smoothing and projection introduce small differences around corners. Wide interiors get parallel fill passes spaced from the configured footprint and overlap. Narrow areas use section centerlines where possible. Cyan shows targets, gold shows nozzle guides and violet identifies centerline guides. The configured spray distance is measured from target to nozzle independently of the boundary inset.

All selected triangles remain coverage targets, including any without direct guides. A preview can show multiple local guides even when continuous spray cannot cross a gap. A failed connection, incomplete coverage or missing F6 validation blocks approval. Saved inspections include selected triangle labels and profile information.

## Historical connected-cavity implementation

The following notes describe the earlier standalone analyzer, retained for compatibility. Neither UI strategy automatically retries with the historical generator.

In Standard Waypoints or automatic ATX selection, select all approved inner wall and bottom patches of one blind pocket. Look into the entrance and choose **F6 · Big Hole**. The entrance perimeter is derived from the wall boundary. Do not include the surrounding outer flange. Existing Hole remains available for conventional bores. This is a simulation workflow.

## Implementation and files

Inspected the changed files below and the existing core modules hole_auto, side_scope, standard_special_patterns, standard_waypoints, fast_paint_coverage, side_motion, aubo_atx and trajectory_4, plus Trajectory_Search, AT4_Planner and associated hole, flange, F motion and replay tests.

Changed files under aubo-painting-robot include

- app/main_window.py and ui/standard_waypoints_dialog.py — analyse_cavity and worker dispatch from both selection interfaces.
- core/big_hole.py — unit, inspect, sections, guide, projected_curve, verify_coverage and analyse. No new robot model or IK solver.
- core/flange_auto.py — extend guide_curve, schedules and _inspect for the cavity input. Preserve requested duration during roll and conveyor offset search. The shared internal flange_standoff_mm field enables the existing tight distance checks without supplying bolt exemptions.
- core/side_validation.py — check selected first-hit normals and interpolate tool collision checks for cavity paths.
- core/side_replay.py — repeat sampled coverage on the reimported AT4 path before releasing the export.
- ui/side_scope.py — inspection, missed locations, regional counts and export through FlangeScope.

Also added reachability/test_big_hole.py and this report.

## Geometry and validation

The classifier welds coincident vertices, checks edge winding and connectivity, fits the entrance plane, and evaluates depth, radial variation, normal changes, bottom orientation and aperture clearance relative to the gun and standoff. The entrance camera determines inward direction. One closed mouth is required. The region labels are inferred within the selected faces. Unselected adjacent faces remain obstacles.

A perimeter pass is inset onto the wall. Section chains follow local fractions of depth to the floor seam. Open sections remain separate patches connected by projected spray-on transitions. A trimmed alternating raster follows the bottom triangles. Near the seam the local wall and floor normals steer the gun together. The offset TCP interpolant is projected again by first-hit rays. Guide, _chains, VTKSurface, _triangle_samples and cone_mask are shared with the existing pipeline.

Pitch uses the configured cone width and overlap with slope adjustments. Area-weighted triangle witnesses need a visible cone hit within 60 degrees. Separate visits and incidence-weighted travel are diagnostic proxies. The exposure guard uses ceil(1 / (1 - overlap)) + 2 footprint widths. This heuristic is uncalibrated. It cannot predict electrostatic deposition, measured film thickness or guarantee continuous surface coverage. Rim and junction reports are overlapping sample subsets. Inspect missed locations in product mm or save the NPZ.

One continuous spray-on group uses the existing F6 ranked IK, spline_bounds, clearance, gun_test, validate, conveyor, run_scan, prepare, run_at4 and load_track checks. F6 uses the automatic ATX selection and shared search, without a separate stationary X scan. Search is bounded. The CSV, joints JSON and analysis CSV writers are unchanged. No approach or transfer certification or hardware authorization is provided.

## Verification

Python compileall passed. unittest ran test_big_hole, test_aubo_workplace, test_f_motion, test_f_replay, test_f_search, test_flange_auto, test_hole_auto, test_trajectory_search, test_at3_batch, test_at4_batch, test_at4_planner and test_standard_special_patterns. 121 passed, one skipped because AUBO_TEST_MODEL_DIR was unavailable.

Seven generated meshes exercised segmentation and continuous guide generation. With a synthetic profile, real VTK geometry and the model-validation and motion handoff mocked, the round, rounded rectangular, asymmetric, curved floor, variable depth and compound transition fixtures covered every sampled target and cleared the geometric guards. The deep curved-wall fixture with a raised floor failed incidence at the seam on all three attempts. It produced no export. Occlusion, gun contact and spray gaps were also tested.

A separate synthetic six-axis path exercised continuous IK, the F6 AT4 handoff, rejection on simulated collision and scheduling on a clear simulated scene. The regression suite includes CSV and joints JSON round-trip tests. The full cavity route has not passed a live robot-model ATX through AT4 run here. No live ROS, MoveIt, GPU, RViz, ARCS or physical robot verification. The screenshot contains no scaled CAD mesh. Multi-opening interiors, undercuts, very sharp corners, incorrect selections, insufficient clearance and infeasible timing may block generation. Validate on installed equipment in simulation before any execution assessment.

## Ported interiors and separated selections

Big Hole now also inspects ported cavities. Aim the camera into the main entrance. Select inner walls and any floor, leaving the external flange face out if it is a separate painting operation. When selected regions are separated by an enclosed band of approved CAD triangles, the dialog highlights the proposed gap surfaces in orange. Review and explicitly select them before export. The connector never fills holes in the collision mesh. Unapproved, ambiguous or unrelated regions remain blocked.

On pump_A.STL with an approximate patch selection and synthetic spray profile, the initial disconnected selection reached geometry inspection. The lip obstructed some rays and the resulting candidates did not pass incidence checks. This is a diagnostic improvement, not a validated pump trajectory.
