# AUBO i5 painting robot workspace

A six-axis industrial painting application with a planning-only MoveIt simulation,
configurable sprayer TCP, CAD-based waypoint generation, and the ATX–AT5
validation and trajectory export workflow for three logical AUBO stations.

## Layout

- `src/aubo_ros2_driver/`: pinned official AuboRobot driver/description submodule.
- `src/auboi5_painting_moveit/`: isolated MoveIt simulation and shared TCP model.
- `aubo-painting-robot/`: painting application, AUBO GUI and TCP/robot preview.
- `reachability/`: numerical planners and isolated six-axis analysis workers.
- `scripts/build.sh`: build only the AUBO description and planning simulation.

## 1. Prerequisites

**No AUBO hardware SDK is needed for ATX–AT5 or RViz in this workspace.**
The pinned [official AUBO ROS 2 driver](https://github.com/AuboRobot/aubo_ros2_driver)
contains a nested robot description submodule used by our simulation.
The driver itself downloads/links the AUBO SDK when built; it is intentionally
not built or launched here. Do not connect a physical controller for these
offline checks. The standard i5 model is a proxy, not a verified i5FB model.

Ubuntu 22.04 and ROS 2 Humble with the official ROS apt repository configured.
If ROS itself is missing, follow the [ROS 2 Humble Ubuntu installation
guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
first. Install the remaining prerequisites if not already present:

```bash
sudo apt update
sudo apt install git python3-venv python3-pip python3-rosdep python3-colcon-common-extensions python3-numpy python3-scipy \
  ros-humble-moveit ros-humble-joint-state-publisher ros-humble-robot-state-publisher ros-humble-rviz2
```

Initialize rosdep once (skip init if already initialized):

```bash
sudo rosdep init
rosdep update
```

## 2. Clone or update

New workspace:

```bash
git clone --recurse-submodules https://github.com/digitalheroesrobot/auboi5.git ~/aubo_ros_ws
cd ~/aubo_ros_ws
```

Existing workspace:

```bash
cd ~/aubo_ros_ws
git pull --ff-only origin main
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

If submodule initialization reports that `src/aubo_ros2_driver` already exists
and is not empty, **back up** the old unmanaged directory, then retry:

```bash
cd ~/aubo_ros_ws
mv src/aubo_ros2_driver ~/aubo_ros2_driver_backup_$(date +%Y%m%d_%H%M%S)
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

Keep the backup until you have verified any previous local driver changes.
Do not delete uncommitted work or force-reset your workspace.

## 3. Build the hardware-free simulation

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/aubo_ros2_driver/aubo_description src/auboi5_painting_moveit \
    --ignore-src -r -y --rosdistro humble
# Prepare description assets and build ONLY the description and simulation.
bash scripts/build.sh
source install/setup.bash
```

The build script consistently uses an isolated symlink install and refreshes the
CMake cache. If a previous copy-mode build left an ament Python staging
directory, the script moves only the generated `auboi5_painting_moveit`
build/install directories to a local `.aubo-build-backup.*` folder before
rebuilding. No source files, TCP settings or trajectory files are removed.
Close the application and stop the dedicated simulation before rebuilding.

## 4. Launch MoveIt with the sprayer

Opening the AUBO painting application automatically starts a background
supervisor on localhost domain 85. It gracefully stops an older, recognized
same-user AUBO painting simulation launch on that domain, waits for an
empty ROS graph, starts a fresh headless planning-only MoveIt, then performs
the smoke test (including the live joint-limit profile). No separate START
click is needed. Analysis workers discover that simulation and do not start
detached copies. The GUI **START / CHECK** button is available for retry.

When the application closes, it first cancels active analysis and allows
scene restoration, then stops the MoveIt launch that its supervisor owns.
The supervisor also watches for its GUI parent exiting unexpectedly.
A second GUI cannot take over the first GUI's managed session. Other ROS
domains and unrelated processes are never signaled. An unknown or incomplete
graph is not reused or overwritten; if a launch cannot be identified or
does not stop gracefully, close it in its original terminal and retry.

Its startup log is `~/.cache/auboi5/simulation/moveit.log`. If startup fails,
inspect that log and verify that the workspace was built and sourced. If an older launch reports duplicate `move_group` nodes, rebuild
`auboi5_painting_moveit` after pulling updates and restart only that dedicated
simulation; the MoveIt executable supplies its own node name. Automatic startup
uses the launch file in the current source checkout, not a potentially stale
installed copy. The launch log prints its path and SHA256 prefix. To diagnose
a conflicting graph, in a sourced shell run:

```bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
ps -C move_group -o pid,ppid,args
ros2 pkg prefix auboi5_painting_moveit
```

If ATX reports **Live AUBO joint-limit profile differs**, discovery succeeded
but the running planner does not match the approved configuration. Check the
live parameters and identify the dedicated launch process:

```bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 param get /move_group robot_description_planning.joint_limits.shoulder_joint.max_velocity
ros2 param get /move_group robot_description_planning.joint_limits.shoulder_joint.max_acceleration
ps -eo pid,ppid,args | grep '[p]ainting_simulation.launch.py'
```

For the pinned standard i5 proxy the expected values are 2.518508 rad/s and
3.0555 rad/s². Close the GUI, rebuild if needed, source the workspace in a fresh terminal
and run the GUI again. It replaces a recognized older dedicated launch.
Do not terminate unrelated ROS processes. The new
launch logs its joint-limit profile; ATX reports the exact mismatched
parameters rather than accepting a stale or unverified planning envelope.

One /move_group is required. The distinctly named MoveIt helper is expected;
do not relax duplicate-node or controller checks. For
manual RViz startup, stop any existing instance first, then run:

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch "$PWD/src/auboi5_painting_moveit/launch/painting_simulation.launch.py"
```

The default tool is attached to the flange by a fixed joint. MoveIt uses
`sprayer_tcp`, the nozzle exit, as the chain tip. The six actuated joints
remain unchanged. TCP local +Z is the spray direction. The configuration
also includes a provisional cylindrical collision envelope. To launch the
bare arm for comparison use `with_sprayer:=false`; headless is `rviz:=false`.

In a second terminal run the planning-only smoke test:

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1 \
  ros2 run auboi5_painting_moveit check_simulation.py --require-sprayer
```

It checks that the configured TCP is present, checks state validity, FK, IK,
and requests an OMPL plan. It never sends a motion action. A fail is a blocker
for the next integration milestone. The isolated launch uses localhost-only
ROS domain 85, no physical SDK, hardware driver, controllers or trajectory
execution. Choose an unused domain; localhost isolation is not a security
boundary.

## 5. Install and run the painting application

Use a separate GUI virtual environment (no ROS imports in the GUI process).
Install only once, or update whenever requirements change:

```bash
cd ~/aubo_ros_ws/aubo-painting-robot
/usr/bin/python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt
bash run.sh
```

If the dependencies are already installed in another Python environment,
`bash run.sh` will detect it; optionally set
`AUBO_APP_PYTHON=/path/to/python`. If Qt reports missing xcb libraries,
install the required system libraries for your desktop (for example
`sudo apt install libxcb-cursor0 libgl1 libegl1`).

The application opens the existing product, surface, manual waypoint and
geometric spray preview workflow. Click **AUBO ROBOT / SPRAYER TCP** in the
left settings panel. The dialog displays the six-axis robot and tool, and,
when a CAD product and unit are loaded, the product in the selected station
base frame. The three station labels are logical installation locations,
not three independently running MoveIt sessions.

- Edit six flange-to-nozzle XYZ/RPY values and the body envelope dimensions.
- Edit the preview joint angles and click **UPDATE 3D PREVIEW**. This is
  visualization, not motion planning or execution.
- Click **SAVE TCP CONFIGURATION**.
- Close and reopen the GUI to restart MoveIt with the same settings.
- On the simulation stage, **START / CHECK** discovers or starts the dedicated simulation and runs the read-only AUBO smoke test on
  domain 85; it does not start the original seven-axis analysis.
- Run **ANALYSE TRAJECTORY X** using the original manual or automatic
  painting workflow. ATX discovers or starts the dedicated simulation.
  The six-axis ATX worker uses clean ROS system Python, the live AUBO
  sprayer TCP, collision scene and the existing numerical pose search.
- ATX uses one isolated simulation session, serializes scene ownership,
  and preserves the selected X window, conveyor timing and side-surface
  optimizer. Saved AUBO ATX JSON is bound to the exact robot and TCP model;
  Catalogues from other robot models cannot be reused. Restart MoveIt after TCP edits.
- ATX is pose feasibility only, not continuous motion certification.
  The configurable optional CUDA backend is enabled for six-axis AUBO
  numerical proposals across ATX–AT5, with automatic CPU fallback and
  unchanged exact CPU and live MoveIt certification. See
  [GPU acceleration](reachability/GPU_ACCELERATION.md).
- The shared bounded FP64 batch engine computes FK and Jacobians for all
  original joint witnesses across ATX, AT2, AT4 and AT5. The verified
  coaxial six-axis model also uses analytical axial IK before iterative
  ATX search; rejected or unsupported branches retain numerical fallback.
  CUDA is used for qualified numerical proposals, not live collision
  admission. CPU certification batches evaluate the same rotation-vector
  chain as scalar FK; all source rows, collision samples, derivative hulls,
  tolerances, and fixed conveyor clocks remain mandatory. No GPU is needed
  to benefit from vectorization. Whole-stage runtime is still dependent on
  live MoveIt service latency and CAD checks.
- Apply the selected ATX groups and finish the spray path. Run **ANALYSE TRAJECTORY 2** for the fixed-X preflight, or **ANALYSE TRAJECTORY 3** to search candidate X stations. Then run **ANALYSE TRAJECTORY 4** for moving-conveyor painting validation and the matched compensated CSV/joint JSON.
- **OPTIMIZE SIDE SURFACE** (AUBO i5) now runs a robot-first optimizer:
  global candidate stroke order, analytical IK branch seeds, cubic joint
  B-spline control points, and alternative fixed-window arrival clocks.
  It jointly proposes nozzle position, spray direction, standoff and smooth
  full-stroke motion. Physical surface rows and all original CAD targets
  remain mandatory; synthetic gap rows retain their original provenance.
  Qualified CuPy accelerates batched FP64 FK/Jacobians for each full-path
  solve; the sparse trust-region optimizer runs on CPU. Automatic CPU
  fallback uses the same arithmetic. No cuRobo/PyTorch installation is required.
  Candidate dynamic hulls, actual CAD ray/tilt/standoff/visibility/gun and
  segment checks, original target coverage, exact selected X window and
  speed cap, and independent dense numerical painting checks are mandatory.
  Added CAD guide samples preserve every original row and source ID.
  A validated numerical proposal stores a non-uniform per-row arrival
  clock and non-executable IK hints; Finish re-audits CAD, and AT2 rechecks
  hint FK/limits and every live MoveIt collision at its actual conveyor X.
  AT4 independently repeats exact continuous dynamics, paint geometry,
  speed, corridor and moving collision validation; AT5 remains mandatory.
  The side-only CAD-in-the-loop optimizer uses actual per-row surface
  normals for clearance/incidence proposal costs, then projects rejected
  source or guide poses onto nearby real CAD-checked poses and reoptimizes
  the whole joint spline with these guards. The original target identities,
  coverage and exact validation gates are not relaxed. The earlier
  fixed-baseline numerical optimizer remains an independent fallback.
  If the full retained route fails numerical screening, a bounded strip
  partition search tries contiguous lower-coverage routes in the SAME
  selected window. Only a CAD-checked, independently numerical-passing
  subset can be offered for explicit partial-route approval. All omitted
  original sparse targets (including unresolved reachability) remain as
  recovery references; no claim of completed surface coverage is made.
  AT2–AT5 still validate the selected subset; unresolved routes stay preview-only.
  Pending original target IDs are also carried in the AT4/AT5 joint JSON
  and reported during analysis, independently of the unchanged CSV motion
  schema. The original ATX catalogue contains full recovery coordinates.
  A numerical pass is never a live RViz/MoveIt, paint-deposition or hardware
  certificate. The optimizer is bounded (short candidate screens, up to 65 s
  for numerical refinement, up to 90 s additional subset recovery, plus
  CAD/route searches). Use the
  existing compute setting or `AUBO_COMPUTE_BACKEND=cpu` to force CPU.
  For an authorized local AT4 failure archive, run
  `python reachability/ATX_Robot_First_Benchmark.py PATH_TO_ARCHIVE.zip --current-i5-profile`.
  Add `--ray-normal-hypothesis` to exercise the new manifold costs using
  archived nozzle axes as hypothetical normals (not measured CAD normals).
  The diagnostic reports numerical hypotheses only (archives contain no CAD
  mesh); it does not export motion files or certify a physical ray.
- On baseline-first moving side strokes, AT4 tries a global acceleration-aware
  phase clock for the verified six-axis coaxial AUBO model before the generic
  adaptive clock search. Each new arrival requires fresh exact moving IK.
  Frozen-path timing estimates are proposals only, not feasibility bounds.
  If the fixed window is too demanding, AT4 still rejects instead of exporting
  a partial or dynamically invalid job. Revise conveyor speed or regenerate
  the side route and rerun ATX/AT2/AT4; no limits or windows are silently changed.

- Generated side spray-on gap connectors can now redistribute their orientation
  along the actual projected TCP arc with a smooth endpoint phase. This is
  done only during ATX route generation; all picked CAD rows, source IDs,
  positions and the selected window remain unchanged. Every modified connector
  is CAD-checked again or the original is retained. Regenerate the side route
  (ATX/Finish) before AT2 and AT4 to use this improvement.
- AT4 also attempts sparse joint-and-arrival-clock co-optimization inside
  the existing pose/aim acceptance envelope. It does not rewrite the source
  witnesses or raise live joint limits; the original dense polynomial,
  geometry, speed and MoveIt collision validation is still mandatory.
  The method is inspired by [reachability-based time parameterization](https://doi.org/10.1109/TRO.2018.2819195)
  and [joint/time minimum-jerk optimization](https://doi.org/10.1016/j.robot.2025.105049),
  not an implementation of those papers or a guaranteed feasible solver.
- Use **MERGE AT4 CSV** (optional) and **ANALYSE SPRAY-OFF TRANSFERS** (AT5) with matching AT4 pairs for the selected station. AT5 preserves the painting clock and validates inter-group spray-off motion; it exports a matched complete CSV and joint JSON.
- AUBO 1, 2 and 3 share the same dedicated simulation, using each configured station transform. Analyses are serialized; simultaneous robot motion is not validated.

### AUBO workplace installation and collision boundaries

On the first AUBO application start after this update, the inherited
OpenArmX installation **rotations only** are migrated to an upright
conveyor-facing AUBO pose: Robot 1 yaw 0°, Robots 2 and 3 yaw 180°
(for the configured stations on opposite sides of World Y=0). At zero
joints the AUBO nozzle points along local −Y. All configured XYZ positions
and the CAD world pose are retained. The migration is saved once; later
operator changes in Robot Settings are respected. These are proposed
simulation orientations; confirm the physical flange/base installation.

The workcell uses a side wall at World Y=+0.750 m, X=0–5.100 m,
Z=0–2.200 m, and a ceiling whose lower face is World Z=2.200 m.
Both fixed boundaries are included as solid forbidden exterior volumes in
each station's verified MoveIt scene, transformed from world to the
station's base. The ceiling collision slab extends beyond each robot's
reach. RViz displays translucent boundary panels so the product and arms
remain visible; the ceiling visual width is representative because the
actual room width was not supplied. No negative-Y wall is assumed.

ATX (including provisional hole candidates, which still defer CAD
collision validation), AT2/AT3, AT4, AT5 and the RViz MoveGroup initial
approach all use these fixed collision objects in addition to the
existing CAD/self-collision checks. ATX also screens the full-link wall
geometry when selecting numerical/analytical IK branches and when generating
moving side splines and ranked dense CAD guides. These upstream sampled
screens do not replace the independent AT2–AT5 checks. The objects are verified after
placement and removed during exclusive scene cleanup. A separate RViz
guard checks full link collision geometry at every displayed pose and
blocks replay before publishing a pose that violates either boundary.
Old ATX catalogues and AT4 CSV/joint JSON pairs without matching
installation/workplace signatures are rejected. Regenerate from ATX
with the new station orientations. Changing Robot Settings invalidates
the old analysis and closes the replay session.

The original Robot 1 base center is only 95 mm from the side-wall plane.
**OPTIMIZE CELL INSTALLATION** proposes new upright XYZ/yaw poses for all
three stations without changing the product or conveyor. It uses the installed
collision geometry, CAD surface witnesses and axial IK. The first grid searches
X ±0.50 m, Y ±0.20 m, Z ±0.15 m and inward yaw ±30°; if unresolved,
the second grid expands to ±0.75 m, ±0.35 m, ±0.30 m and ±60°.
A spatial triangle index and triangle/box narrow phase avoid treating empty
CAD bounding-box space as solid; closed-mesh interiors are also rejected.
The search checks parked inter-arm envelopes and prioritizes Robot 1
nominal wall clearance. Every chosen station must have at least one
individually reachable CAD witness. If unresolved, the error reports per-robot
parked, IK, wall and CAD rejection counts. Review the proposal before applying; the search is not
a global optimum or a complete painting-plan certificate. Confirm actual
mounting constraints and regenerate ATX–AT5. All station signatures now include
the entire three-robot installation: moving any base invalidates prior results.

Each independent ATX–AT5 planning scene also contains conservative full-link
collision boxes of the other two robots in their initial hold. This does not
prove simultaneous trajectories safe. Combined replay checks the synchronized
clock separately, including held arms, against the product, walls, self
collision and each other. Conservative envelopes can reject otherwise feasible
poses. All checks are planning-only and sampled, not a real-cell safety system.

### Three-robot AT4/AT5 CSV replay in RViz

Select the central **AUBO i5 – RViz Replay** tab or click
**3-ROBOT RVIZ SIMULATION**. The original **CAD / 3D Viewer** tab remains
available. The embedded RViz replay builds its arm description from the pinned
`aubo_description/urdf/aubo_i5.urdf` and matching `aubo_i5.srdf`
files in the AuboRobot vendor submodule. It does not use the ARCS description
or the optional uploaded Xacro as its base robot. The replay appends the
new `sprayer_tcp` link using the supplied STL from the
`auboi5_painting_moveit` ROS package and publishes the prefixed robot
descriptions on the three station topics. Startup logs print the exact
manufacturer URDF and sprayer mesh paths.

The replay tab embeds a dedicated native ROS 2 Humble RViz RenderPanel (the same Qt5 host / direct X11 child-window approach used by OpenArmX Control Station)
on localhost-only domain **86**,
separate from the app-owned MoveIt planning domain 85. It starts three
independently namespaced robot_state_publisher nodes, each with the actual
verified six-axis vendor URDF and configured sprayer TCP. Their prefixed
TF link trees share the same `world` frame and Robot Settings station
poses. A single labeled RGB XYZ triad marks the fixed world origin (0, 0, 0); no robot-local coordinate axes are displayed. The loaded CAD product is published as an RViz mesh marker.

The desktop must support X11/XWayland (Qt xcb) and have `xprop`,
`xwininfo`, and `xdotool` available. On Ubuntu, install the native host build dependencies once:

```bash
sudo apt install x11-utils xdotool build-essential cmake qtbase5-dev ros-humble-rviz-common ros-humble-rviz-rendering ros-humble-rviz-default-plugins
```

The first replay launch builds the Qt5 RenderPanel into a source-versioned user cache; subsequent launches reuse it. The host never launches the standalone RViz application and initializes its RenderPanel only after its direct viewport parent and visible dimensions have been verified. The app defaults to xcb
on Linux when DISPLAY is available; native Wayland embedding is not
supported. The actual RViz process PID and native parent are verified.
If embedding fails, the owned replay is stopped instead of substituting
a fake viewer or silently opening an external window.

1. The loading bar reports model checks, isolated ROS discovery, native renderer startup,
   TF verification and all three RViz model subscriptions. CSV selection can be queued
   during startup; only a verified live session imports and plays the files. Startup
   and runtime errors retain the actual failure message, with a full log at
   `~/.cache/auboi5/simulation/replay.log`. The native renderer and TF discovery
   start in parallel; an earlier replay must leave the isolated graph before starting.
   Verified readiness is repeated in replay-state messages, and native logs use a
   separate stream so no lost startup notification can strand the progress bar.
2. Select **Load CSV** for ROBOT1, ROBOT2 or ROBOT3. Keep its original
   `<filename>.csv.joints.json` alongside it. One, two or three stations
   may be loaded. The diagnostic analysis CSV is not the replay CSV.
3. Set the conveyor speed used for AT4 in Robot Settings before opening.
   Import checks time, World X, six joint values, URDF/TCP signature and
   FK against the CSV; station mismatches are rejected.
4. Press **Play/Pause**, **Stop** (hold the current time), **Reset**
   (return to the start), or drag the time slider while watching embedded
   RViz. Clear individual tracks or **Clear all** without closing the scene. The three `/robotN/joint_states` topics drive the actual
   robot_state_publisher transforms. Live TCP checks compose the actual
   complete same-timestamp ROS TF chain (no TF-buffer interpolation); a
   genuine disagreement stops playback with position/orientation residuals.
   Absolute conveyor World X aligns
   different CSV start times; the CAD product moves on this shared clock.
   Loading CSVs leaves the robot at its current simulated pose (initial on fresh startup).
   Loading a CSV automatically prepares initial MoveGroup joint approaches
   in the background, with the product held at the configured conveyor X
   (or earliest recorded X if needed to avoid skipping paint). These new
   approaches are retimed and collision checked against CAD, walls and held
   peer arms; the already exported AT4/AT5 painting path is not rechecked.
   Adding or clearing a CSV supersedes a stale preparation. **Play** is
   enabled when the prepared approaches are ready and immediately animates
   them, without making any planning requests. Then the conveyor moves at
   the original speed; each robot starts painting at its recorded X.
   Exact spray-window boundaries are displayed even if rendering is late.
   Reset restores the nominal pose and reuses matching cached approaches
   (or prepares new ones if inputs changed). Reset before replaying a
   finished run; pause/resume and seeking remain available.
   **Validate & Play** is an optional separate action retaining the original
   combined sampled collision preflight and serial MoveGroup approaches in
   isolated domain 85, including scene-bound AT4 witness reuse. The conveyor
   is held at the common earliest CSV X until the approaches finish.
   The checked mode still blocks on collisions or unplanned AT4 transfer gaps.
   AT5 uses its exported quintic Q/V/A in both modes.
   Colored 1 mm paths show all validated CSV poses in station-to-world coordinates.
   Spaced yellow native 3D arrows show the actual +Z nozzle direction at representative
   CSV positions without hiding or decimating the underlying path. Green actual TCP lines come only from verified, exact live TF
   samples during playback. Lines do not bridge gaps, seeks or missing samples.
   Reset explicitly restores the initial simulation pose; new CSV selection and Clear
   do not teleport the robots. All remove the previous trace; nominal poses
   and waiting/transfer holds are not recorded as painting motion.
5. The HUD robot rows distinguish painting, waiting and AT5 transfers.
   The RViz scene contains no robot status text overlays, only the world XYZ
   labels. During AT4 gaps the direct preview holds the previous endpoint
   with spray off, then displays the next group; this is an unplanned display
   jump, not a transfer motion. The optional combined preflight rejects
   such a discontinuity. No fictitious transfer is generated. Switching back to CAD preserves the replay session and
   loaded files. **Close simulation** shuts down the owned RViz and its
   three robot state publishers; **Start simulation** reopens it with
   the current CAD and station settings. Closing the app shuts down both
   its replay and its separate app-owned MoveIt simulation.

To inspect the live ROS graph from another terminal while replay is open:

```bash
source /opt/ros/humble/setup.bash
source ~/aubo_ros_ws/install/setup.bash
export ROS_DOMAIN_ID=86 ROS_LOCALHOST_ONLY=1
ros2 node list
ros2 topic echo /robot1/joint_states --once
ros2 topic echo /robot2/joint_states --once
ros2 topic echo /robot3/joint_states --once
ros2 run tf2_ros tf2_echo world robot1_sprayer_tcp
```

RViz displays actual ROS joint states and URDF transforms, not physics or a
new collision certificate. No physical driver or trajectory action is started.
AT4 alone does not certify approaches, stops, transfers or synchronized
inter-robot collisions. AT5 is required for actual transfer motion. Replay
accepts AT4 and AT5 pairs. Normal Play uses separately checked initial
approaches, then visualizes the CSV without a new combined painting-path
check; the optional Validate & Play retains the sampled preflight. Neither playback
mode is continuous collision detection or a hardware execution certificate.

The TCP configuration is shared using
`~/.config/digitalheroesrobot/auboi5/sprayer_tcp.json` (or the corresponding
`XDG_CONFIG_HOME` path). The GUI writes this file atomically; if missing,
both programs use the same simulated starting values:

| Setting | Starting value |
|---|---|
| Flange to nozzle outlet XYZ | +200, 0, +150 mm |
| Flange to nozzle outlet RPY | 0, 90, 0 degrees |
| Supplied STL envelope | 54 × 48 × 310 mm |
| Mounting collar diameter | 48 mm |
| Conservative cell-guard padding | 2 mm |

The default transform follows the uploaded Xacro mounting geometry: the
mounting collar plane is 150 mm from the wrist flange, the nozzle axis is
rotated 90° about flange-local Y, and the outlet is 200 mm along that axis.
The mesh is attached to the fixed `sprayer_tcp` link with its outlet at the
TCP origin. The STL is used for both visual and collision geometry at a
0.001 scale (the source coordinates are millimetres). The supplied DAE has
inconsistent unit metadata and is not used.

A saved file containing only the previous untouched generic defaults
(0,0,220 mm; 0,0,0°; 220 × 45 mm) is migrated to this new starting transform.
Other saved, operator-calibrated TCP settings are preserved. Sprayer standoff
remains the independent nozzle-to-surface setting in the existing painting
profile. Do not substitute standoff for flange-to-nozzle offset.

For a separate launch configuration, use `tcp_config:=/absolute/path.json`
and pass the same file to the smoke check with `--tcp-config`. The GUI uses
the default shared user file.

## 6. Model and analysis limitations

The pinned upstream description provides **aubo_i5**, not an explicitly
identified or verified **i5FB** model. Both default previews use the standard
i5 as a proxy. For a verified static manufacturer URDF/SRDF (bare flange
model), install the relevant mesh packages and launch:

```bash
ros2 launch auboi5_painting_moveit painting_simulation.launch.py \
  urdf_path:=/absolute/path/to/verified_i5fb.urdf \
  srdf_path:=/absolute/path/to/verified_i5fb.srdf
```

The GUI preview currently uses the standard pinned model; custom-model GUI
integration will require an explicit matching model adapter.
The standard i5 simulation uses 97% of the lower URDF/vendor MoveIt velocity
limit and 97% of the vendor MoveIt acceleration settings. The pinned vendor
source is [joint_limits.yaml](https://github.com/AuboRobot/aubo_ros2_driver/blob/af101dad9c83f5883f205ae451b07039d38d5bd0/aubo_moveit_config/config/joint_limits.yaml).
The URDF supplies 2.5964 rad/s for J1–J3 and 3.1105 rad/s for J4–J6; the
effective simulation caps are 2.518508 and 3.017185 rad/s. The acceleration
settings are 3.0555 and 3.104 rad/s², respectively. These are vendor planning
configuration values, not certified hardware or i5FB acceleration ratings.
Unknown custom models keep the conservative 0.5 rad/s and 0.5 rad/s² caps.
The AUBO app initializes its motion scales to 1.0 once; the live limits
already include the margin. Future user-selected lower scales are respected.
Restart MoveIt after rebuilding; the live model, TCP and limit profile must
match before analysis. Numerical near-duplicate paint knots are removed
only when position, full orientation and joint displacement agree to very
tight tolerances; all original source pose checks and painting timing remain.
Six-axis continuity searches additionally consider axial null-space and
singularity-aware seed ranking; AT4's diverse recovery includes a predictive
joint continuation candidate. None of these hypotheses bypass validation.

Run the AUBO GUI via `bash run.sh` or `python -m app.main` from the application directory. AT2–AT5 and matched six-joint CSV/JSON export use the AUBO six-axis adapter. Standard reachability-driven waypoint generation and legacy executable plan export remain deliberately gated. All AUBO dynamics checks use the live configured simulation limits, not historical seven-axis hypothetical acceleration envelopes. Other robot-model
ATX JSON is rejected; new AUBO ATX JSON is supported. Custom i5FB models
are not yet supported by the GUI ATX adapter. Unvalidated geometric route CSVs may still
be saved; they are not execution files. Neither the model preview nor a
successful smoke test certifies coating or physical robot motion.

## 7. Application folder migration

The application folder is now `aubo-painting-robot`. After pulling, create a
fresh virtual environment in that directory (Python virtual environments are
not reliably relocatable). Existing local virtual environments, results and
custom settings in a retired directory are not deleted by this update.
Keep a backup and copy only the user data you need. Review the station and
conveyor settings in the new AUBO-specific application settings before ATX.
Diagnostic archives are now written under `~/.cache/auboi5/`.

## 8. Tests

```bash
cd ~/aubo_ros_ws/src/auboi5_painting_moveit
PYTHONPATH=. python3 -m unittest discover -s test -v
cd ~/aubo_ros_ws/aubo-painting-robot
venv/bin/python -m unittest discover -s tests -p "test_aubo*.py" -v
cd ~/aubo_ros_ws/reachability
PYTHONPATH=../src/auboi5_painting_moveit:../aubo-painting-robot python3 -m unittest test_aubo_atx test_aubo_motion test_side_cycle -v
```

For tests against the pinned vendor model, set `AUBO_TEST_MODEL_DIR` to a
directory containing copies of `aubo_i5.urdf` as `model.urdf` and
`aubo_i5.srdf` as `model.srdf`. All tests are offline; verify the actual
MoveIt services and desktop rendering on the ROS machine before proceeding.


bash aubo-painting-robot/run.sh --setup-gpu
