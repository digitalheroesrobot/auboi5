# AUBO i5 painting robot workspace

This repository ports the existing OpenArmX painting application to a six-axis
AUBO robot in stages. The first milestone is an isolated ROS 2 Humble / MoveIt 2
planning simulation; the existing painting application is preserved, not yet
adapted to the AUBO kinematic chain.

## Layout

- `src/aubo_ros2_driver/` — pinned upstream AuboRobot driver submodule (including its description submodule).
- `src/auboi5_painting_moveit/` — dedicated hardware-free planning simulation.
- `openarmx-painting-robot/` — unchanged painting application.
- `reachability/` — unchanged ATX, AT2, AT3, AT4 and AT5 analysis code.
- `scripts/` — unchanged legacy scripts.
- `docs/openarmx-legacy-setup.md` — original OpenArmX setup instructions, retained for reference.

## Model status

The pinned upstream description contains a standard **aubo_i5**, not an explicitly
identified **i5FB** model. The default simulation uses the standard i5 as a proxy;
it does not establish the i5FB's dimensions, collision geometry, joint limits or
spray TCP calibration. The simulation supports a verified static six-revolute-joint
URDF and matching SRDF via `urdf_path` and `srdf_path`. Install the associated mesh
packages before launching. Do not substitute an unverified model for production.

The launch uses localhost-only ROS domain 85, joint-state and robot-state
publishers, KDL kinematics, OMPL RRTConnect, and optional RViz. No AUBO hardware
driver, SDK, ros2_control, configured controllers or trajectory execution is
started. Use an unoccupied simulation domain; this setting is not a security
boundary. The simulated velocity and acceleration caps are conservative test
values, not manufacturer specifications.

## Install and launch (Ubuntu 22.04 / ROS 2 Humble)

With ROS 2 Humble, colcon, rosdep and MoveIt available, clone recursively:

```bash
git clone --recurse-submodules https://github.com/digitalheroesrobot/auboi5.git ~/auboi5_ws
cd ~/auboi5_ws
source /opt/ros/humble/setup.bash
rosdep update
rosdep install --from-paths src/aubo_ros2_driver/aubo_description src/auboi5_painting_moveit --ignore-src -r -y --rosdistro humble
# Upstream helper prepares description assets, including broken legacy mesh symlinks.
python3 src/aubo_ros2_driver/scripts/prepare_description.py
# Build ONLY the robot description and offline simulation, not the hardware drivers.
colcon build --base-paths src/aubo_ros2_driver/aubo_description src/auboi5_painting_moveit --cmake-args -DBUILD_TESTING=OFF
source install/setup.bash
ros2 launch auboi5_painting_moveit painting_simulation.launch.py
```

For an existing checkout, run `git pull --ff-only origin main` followed by
`git submodule sync --recursive` and `git submodule update --init --recursive`
instead of cloning. Initialize rosdep first if necessary.

In a second terminal:

```bash
cd ~/auboi5_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1 ros2 run auboi5_painting_moveit check_simulation.py
```

The checker requests state validity, forward/inverse kinematics and a small
collision-aware motion plan using the service interface only. It never executes
the trajectory. A failed check is a blocker for the next milestone.

For an exact model supplied by the manufacturer:

```bash
ros2 launch auboi5_painting_moveit painting_simulation.launch.py \
  urdf_path:=/absolute/path/to/verified_i5fb.urdf \
  srdf_path:=/absolute/path/to/verified_i5fb.srdf
```

Use `rviz:=false` for headless planning.

## Tests and next milestone

Run the standalone model/configuration tests (no ROS required):

```bash
cd src/auboi5_painting_moveit
AUBO_TEST_MODEL_DIR=/absolute/path/to/vendor/test/model/files PYTHONPATH=. python3 -m unittest discover -s test -v
```

The optional vendor fixture directory contains `model.urdf` and `model.srdf`
copied from the pinned standard i5 description. Without that environment
variable the synthetic model tests still run.

The preserved OpenArmX GUI and ATX–AT5 should not be used for AUBO planning until
the six-axis robot adapter, base frames, spray TCP, joint limits, and collision
scene have been integrated and independently regression-tested. This initial
simulation is not controller-ready and does not certify coating or any physical
robot motion.
