# AUBO i5 painting system development environment setup

This guide targets Ubuntu 22.04 LTS Desktop (Jammy, amd64), Bash, Python 3.10 and ROS 2 Humble. It uses `~/aubo_ros_ws` as the workspace. If you choose another directory, replace the path consistently in every command.

**For a new installation, follow sections 1–6 in order.** Verify basic operation on the CPU before installing any optional components in section 7. Section 8 covers development and regression tests. Section 9 covers updates and troubleshooting.

| Component | Environment | Purpose |
|---|---|---|
| System Python | `/usr/bin/python3` 3.10 with Ubuntu apt packages | ROS, MoveIt, analysis and colcon |
| GUI Python | `aubo-painting-robot/venv/bin/python` | PySide6, CAD import, surface selection and 3D visualization |
| C++ tools | GCC/G++, CMake, ament and Qt5 | Embedded RViz and the optional collision checking plugin |
| GPU tools | Separate CuPy environment | Optional acceleration for numerical calculations |

This repository supports **planning and simulation without connected hardware**. The default model is the standard i5. Validate the physical i5-FB separately. This setup requires no ARCS, AUBO SDK, pyaubo-sdk, Docker or controller connection. Do not build the full driver or run hardware control nodes for this setup.

## 1. Install Ubuntu and Python

Check the distribution and CPU architecture in a terminal. Do not run the Jammy installation commands unchanged on Ubuntu 24.04 or with a different ROS distribution.

```bash
cat /etc/os-release
dpkg --print-architecture
locale charmap
```

Install Python and the basic development tools. For ROS installation and builds, open a fresh terminal with Conda and any virtual environments deactivated.

```bash
sudo apt update
sudo apt install -y locales software-properties-common ca-certificates curl git
sudo add-apt-repository -y universe
sudo apt update
sudo apt install -y build-essential cmake pkg-config \
  python3 python3-dev python3-pip python3-venv \
  python3-numpy python3-scipy python3-yaml
/usr/bin/python3 --version
/usr/bin/python3 -m pip --version
/usr/bin/python3 -c 'import numpy, scipy, yaml; print(numpy.__version__, scipy.__version__)'
git --version
cmake --version
g++ --version
```

If `locale charmap` reports UTF-8, keep your language settings. Use the following commands only for an ASCII environment.

```bash
sudo locale-gen en_US.UTF-8
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
locale charmap
```

Use the default Python 3.10 on Ubuntu 22.04. Do not change the `/usr/bin/python3` symlink or overwrite system NumPy or SciPy with `sudo pip`. Install GUI libraries in the virtual environment in section 5.

## 2. Install ROS 2 Humble, MoveIt 2 and graphics tools

### 2.1 Configure the ROS package repository

If `apt-cache policy ros-humble-desktop` already shows a candidate version, continue to section 2.2. On a new PC, follow the [official ROS 2 Humble installation guide](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) to configure the ROS apt repository. The commands below run only on Jammy and download the official package into a temporary directory.

```bash
(
  set -eu
  . /etc/os-release
  test "$VERSION_CODENAME" = jammy
  work=$(mktemp -d)
  release=https://github.com/ros-infrastructure/ros-apt-source/releases
  tag=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$release/latest")
  version=${tag##*/}
  test -n "$version"
  package="ros2-apt-source_${version}.jammy_all.deb"
  curl -fL "$release/download/$version/$package" -o "$work/$package"
  sudo dpkg -i "$work/$package"
)
sudo apt update
apt-cache policy ros-humble-desktop
```

On a fresh Ubuntu installation, review the changes proposed by `sudo apt upgrade` and apply system updates before installing ROS. Reboot before continuing if the kernel or graphics driver changes.

### 2.2 Install ROS and C++ development dependencies

```bash
sudo apt install -y ros-humble-desktop ros-dev-tools \
  python3-rosdep python3-colcon-common-extensions \
  ros-humble-moveit ros-humble-moveit-planners-ompl \
  ros-humble-joint-state-publisher ros-humble-robot-state-publisher \
  ros-humble-controller-manager-msgs ros-humble-tf2-ros \
  ros-humble-rviz2 ros-humble-rviz-common ros-humble-rviz-rendering \
  ros-humble-rviz-default-plugins qtbase5-dev
sudo apt install -y x11-utils xdotool mesa-utils libgl1 libegl1 libgl1-mesa-dri \
  libxkbcommon-x11-0 libxcb-cursor0 libxcb-xinerama0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-randr0 libxcb-xkb1
```

The GUI uses PySide6 with Qt6. Embedded RViz runs in a separate Qt5 process and also requires `qtbase5-dev`. Check X11 or XWayland and OpenGL from a graphical desktop session.

```bash
echo "$XDG_SESSION_TYPE $DISPLAY"
command -v xprop xwininfo xdotool
glxinfo -B
source /opt/ros/humble/setup.bash
echo "$ROS_DISTRO"
ros2 pkg prefix moveit_ros_move_group
/usr/bin/python3 -c 'import rclpy, moveit_msgs, controller_manager_msgs, tf2_msgs, yaml'
```

Confirm that `ROS_DISTRO` is `humble`. If `DISPLAY` is empty in an SSH session, run the GUI tests from a graphical session.

### 2.3 Initialize rosdep

```bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
```

Initialize rosdep once per PC. Run `rosdep update` as a regular user.

## 3. Download the source code and AUBO models

Use these commands for a new workspace. For an existing workspace, follow the update procedure in section 9.

```bash
git clone --branch main --recurse-submodules \
  https://github.com/digitalheroesrobot/auboi5.git "$HOME/aubo_ros_ws"
cd ~/aubo_ros_ws
git submodule status --recursive
git rev-parse HEAD
ls src/aubo_ros2_driver/scripts/prepare_description.py
ls src/aubo_ros2_driver/aubo_description/urdf/aubo_i5.{urdf,srdf}
ls src/auboi5_painting_moveit/meshes/spray_nozzle/spray.STL
```

`aubo_description` is a nested submodule of `aubo_ros2_driver`. A leading `-` means the submodule needs initialization. A leading `+` means the checked-out revision differs from the pinned commit. Review local changes before using these commands to check out the pinned revisions.

```bash
cd ~/aubo_ros_ws
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

## 4. Build the MoveIt simulation environment

Open a fresh terminal and check that `command -v python3` returns `/usr/bin/python3` before building. Wait for each command to succeed before continuing.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
command -v python3
rosdep install --from-paths src/aubo_ros2_driver/aubo_description \
  src/auboi5_painting_moveit src/auboi5_rviz_renderpanel_host \
  --ignore-src --rosdistro humble -y
bash scripts/build.sh
source install/setup.bash
ros2 pkg prefix aubo_description
ros2 pkg prefix auboi5_painting_moveit
ros2 pkg executables auboi5_painting_moveit
/usr/bin/python3 -c 'from auboi5_painting_moveit import model, tcp; print("AUBO model OK")'
```

`scripts/build.sh` prepares the model resources and builds only `aubo_description` and `auboi5_painting_moveit` using an isolated symlink install. Look for `AUBO painting simulation build completed.` Running `colcon build` from the root without selecting packages may also build hardware drivers. Do not mix this layout with `--merge-install`.

## 5. Set up the GUI Python virtual environment

Open a fresh terminal without sourcing ROS. Use the explicit Python executable path below to keep the GUI dependencies separate from ROS without activating the virtual environment.

```bash
cd ~/aubo_ros_ws/aubo-painting-robot
/usr/bin/python3 -m venv venv
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m pip check
venv/bin/python - <<'PY'
import sys
from importlib.metadata import version
import numpy, scipy, trimesh, pyvista, pyvistaqt, PySide6, OCP, vtkmodules
print(sys.executable, sys.version)
for name in ("numpy", "scipy", "trimesh", "pyvista", "pyvistaqt", "PySide6", "cadquery-ocp", "vtk"):
    print(name, version(name))
PY
```

| Package | Purpose |
|---|---|
| NumPy, SciPy | Coordinate transformations, interpolation and numerical calculations |
| Trimesh | Triangle meshes for products and tools |
| PyVista, VTK, PyVistaQt | 3D rendering and surface selection |
| PySide6 | Qt6 user interface |
| cadquery-ocp | STEP B-Rep import through Open CASCADE. The Python import name is `OCP`. |

`requirements.txt` does not pin package versions. After verifying the installation, record the versions to reproduce it on a PC with the same Ubuntu and Python versions.

```bash
cd ~/aubo_ros_ws/aubo-painting-robot
mkdir -p ~/.local/share/auboi5
venv/bin/python -m pip freeze > ~/.local/share/auboi5/gui-packages.txt
```

On another PC, create a fresh virtual environment, copy the package list and run `venv/bin/python -m pip install -r ~/.local/share/auboi5/gui-packages.txt`. Do not copy the virtual environment directory.

## 6. Launch and verify the installation

### 6.1 Start the application

Open a fresh terminal on the graphical desktop. Use the CPU for the first test.

```bash
cd ~/aubo_ros_ws
AUBO_APP_PYTHON="$PWD/aubo-painting-robot/venv/bin/python" \
  AUBO_COMPUTE_BACKEND=cpu bash aubo-painting-robot/run.sh
```

For routine use, run `cd ~/aubo_ros_ws && bash aubo-painting-robot/run.sh`. Check the path after `[PAINTING APP] Python:` in the startup log. The launcher uses the Python executable you specify. Otherwise, it checks dependencies in the active virtual environment, the application's `venv`, `.venv` and system Python, in that order. The entry point is `app.aubo_main`.

The GUI sources ROS and the workspace in a separate process and starts MoveIt on local domain 85. Do not start another MoveIt instance on that domain. If startup fails, check the log below before retrying with **START / CHECK**.

```bash
tail -n 100 ~/.cache/auboi5/simulation/moveit.log
```

### 6.2 Check ROS while the application is running

Leave the GUI open and use a **second terminal**. Load the following environment in each new terminal used for ROS commands.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
ros2 run auboi5_painting_moveit check_simulation.py --require-sprayer
```

Confirm that exactly one `/move_group` node is running and that the sprayer TCP, joint limits, current state, FK, IK and OMPL path checks all report `PASS`. This check stops at path planning.

To diagnose MoveIt without the GUI, first close the GUI and stop its dedicated simulation. Run the following commands in the first terminal and repeat the checks above in the second terminal. Press Ctrl+C in the first terminal when finished.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 launch "$PWD/src/auboi5_painting_moveit/launch/painting_simulation.launch.py" \
  domain_id:=85 with_sprayer:=true rviz:=false
```

### 6.3 Check CAD import and the three-robot display

1. Open `aubo-painting-robot/models/valvemodel_204.STEP` in the application. Use STEP AP214 for products. The application uses STL for sprayer and collision meshes.
2. Verify the product dimensions and units, then run geometry analysis. Test rotation, zoom, surface highlighting and changes to the painting method in the 3D view.
3. Confirm that YZ is the default CAD plane on the surface assignment page. Select individual side surfaces on both sides. Check that each flange front, hole and large opening stays entirely assigned to one robot.
4. Check the sprayer TCP, product pose, mounting positions of Robots 1–3, conveyor direction and speed against your workcell settings. Verify these settings on each new PC because they may not transfer automatically.
5. Open the three-robot replay view and check the models and TF frames. Replay uses domain 86, separate from planning on domain 85. On first launch, embedded RViz builds its Qt5 host under `~/.cache/auboi5/rviz-renderpanel/`. This requires the C++, Qt5 and X11 tools from section 2.2.

While replay is running, use another terminal to check the first TCP transform. Press Ctrl+C when finished.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=86 ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
ros2 run tf2_ros tf2_echo world robot1_sprayer_tcp
```

## 7. Install optional components

### 7.1 MoveIt batch collision checking plugin

The default build script omits `auboi5_collision_batch`. The application uses sequential checks when the plugin is unavailable. To enable batch checks, close the GUI and its dedicated MoveIt instance. Open a fresh terminal in the workspace where the base build succeeded.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src/auboi5_collision_batch --ignore-src --rosdistro humble -y
colcon build --symlink-install --base-paths src/auboi5_collision_batch \
  --packages-select auboi5_collision_batch --cmake-args -DBUILD_TESTING=OFF
source install/setup.bash
ros2 pkg prefix auboi5_collision_batch
ros2 interface show auboi5_collision_batch/srv/CheckBatch
```

Restart the GUI. In the terminal from section 6.2, run `ros2 service list -t | grep CheckBatch` to verify that the service is running. A successful interface query alone confirms only that the interface is installed.

### 7.2 NVIDIA GPU and CUDA calculations

Skip this section if you have no NVIDIA GPU. If `nvidia-smi` already works, keep the current driver. Otherwise, install the recommended NVIDIA driver under **Software & Updates → Additional Drivers** in Ubuntu and reboot. Close the GUI before running these commands.

```bash
cd ~/aubo_ros_ws
nvidia-smi
/usr/bin/python3 reachability/Setup_CUDA.py --diagnose
bash aubo-painting-robot/run.sh --setup-gpu
bash aubo-painting-robot/run.sh --check-gpu
AUBO_COMPUTE_BACKEND=gpu bash aubo-painting-robot/run.sh
```

The project utility checks the driver and Python environment and creates a separate environment under `~/.local/share/auboi5/ros-gpu/` if needed. The utility installs NumPy 1.26.4, SciPy 1.14.1 and CuPy 13.6.0 for that environment only. Do not force those versions into system Python or the GUI environment. Older drivers may require compatible CUDA Toolkit libraries.

`AUBO_COMPUTE_BACKEND` accepts `auto`, `cpu` and `gpu`. Check the computation log for the actual backend. The application may fall back to the CPU if GPU checks fail, even when you request the GPU. MoveIt runs on the CPU. If the driver works but the CuPy environment is damaged, run the following command.

```bash
cd ~/aubo_ros_ws
bash aubo-painting-robot/run.sh --repair-gpu
bash aubo-painting-robot/run.sh --check-gpu
```

See the [GPU acceleration guide](reachability/GPU_ACCELERATION.md) for detailed diagnostics.

### 7.3 Standalone CSV conversion and the D1 workflow

Only standalone use of `reachability/make_tcp_frame_csv.py` requires pandas. The script specifies input and output filenames. Check the working directory and output location before running it.

```bash
cd ~/aubo_ros_ws
aubo-painting-robot/venv/bin/python -m pip install pandas
aubo-painting-robot/venv/bin/python -c 'import pandas; print(pandas.__version__)'
```

**Known source dependency** — Part of the D1 workflow in `core/side_conveyor_sync.py` imports `identity`, `read` and `priority` from `Vertical_Workspace`. The repository does not include that module. Obtain the original module compatible with this project before using this workflow. Do not install an unrelated package with a similar name.

## 8. Run developer tests

Close the GUI and open a separate terminal. Copy the URDF and SRDF from the pinned submodule into a temporary directory for the model tests.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export AUBO_TEST_MODEL_DIR="$(mktemp -d)"
cp src/aubo_ros2_driver/aubo_description/urdf/aubo_i5.urdf "$AUBO_TEST_MODEL_DIR/model.urdf"
cp src/aubo_ros2_driver/aubo_description/urdf/aubo_i5.srdf "$AUBO_TEST_MODEL_DIR/model.srdf"
/usr/bin/python3 -m unittest discover -s src/auboi5_painting_moveit/test -v
/usr/bin/python3 -m unittest discover -s scripts -p 'test_build.py' -v
```

Run GUI, geometry and assignment tests with the GUI virtual environment. Set `QT_QPA_PLATFORM=offscreen` only in this test terminal.

```bash
cd ~/aubo_ros_ws
export PYTHONPATH="$PWD/aubo-painting-robot:$PWD/reachability:$PWD/src/auboi5_painting_moveit"
export QT_QPA_PLATFORM=offscreen
PY="$PWD/aubo-painting-robot/venv/bin/python"
"$PY" -m unittest discover -s aubo-painting-robot/tests -p 'test_*plane*.py' -v
"$PY" -m unittest test_robot_assignments -v
"$PY" -m unittest discover -s reachability -p 'test_atxx*.py' -v
```

Check for `OK` in each test suite. Exclude `skipped` tests from the pass count. Verify headless tests, actual X11 rendering and MoveIt services separately.

## 9. Update and troubleshoot

### Update an existing development PC

Close the application and its dedicated simulation. Check the current branch and save any local changes first. The following procedure assumes a clean working tree on `main`.

```bash
cd ~/aubo_ros_ws
git status --short --branch
git switch main
git pull --ff-only origin main
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

If dependencies changed, repeat the rosdep and build steps in section 4 and the requirements installation and verification in section 5. Reuse the existing virtual environment if it works. If you use the collision checking plugin and its source changed, repeat section 7.1. Verify the installation in a fresh terminal using section 6.

| Symptom | Checks and corrective action |
|---|---|
| ROS package unavailable | Run `cat /etc/os-release` and `apt-cache policy ros-humble-desktop` to verify Jammy and the ROS repository. |
| `No module named rclpy` | In a fresh terminal, source ROS and then the workspace. Test with `/usr/bin/python3`. |
| Missing `OCP`, `PySide6` or `pyvistaqt` | Repeat `pip check` and the import tests with the virtual environment from section 5. Check `AUBO_APP_PYTHON`. |
| xcb or OpenGL initialization fails | Check `echo "$DISPLAY"`, `glxinfo -B` and the packages in section 2.2. Run `QT_DEBUG_PLUGINS=1 bash aubo-painting-robot/run.sh` to identify missing libraries. |
| Missing model or sprayer mesh | Check the nested submodules in section 3 and the STL paths. Repeat section 4 with the pinned revisions. |
| colcon reports a merged install | Prepare a separate isolated workspace. Preserve existing sources, settings and results. |
| Duplicate move_group or inconsistent joint limits | Check nodes and logs on domain 85. Stop the dedicated launch from its original terminal and rebuild. |
| Blank embedded RViz display | Check X11 or XWayland, Qt5 development packages, xprop, xwininfo, xdotool and domain 86. |
| NVIDIA driver/library version mismatch | Compare the kernel module and user-space library versions. After a driver update, reboot and verify that `nvidia-smi` works before proceeding. |

The default TCP settings file is `~/.config/digitalheroesrobot/auboi5/sprayer_tcp.json`. If you set `XDG_CONFIG_HOME`, look under that directory instead. Before moving to another PC, back up the original product files, user settings, the application's `results/` directory and saved trajectory folders separately.

### Installation checklist

- [ ] System Python imports ROS messages and numerical packages.
- [ ] GUI dependency checks pass and the application loads a STEP AP214 product.
- [ ] MoveIt checks for the TCP, current state, FK, IK and OMPL pass on domain 85.
- [ ] Verify the three-robot view and TF on domain 86, the batch checking service and GPU calculations as applicable.
- [ ] Record the commit, submodule revisions, Python version and installed packages.

For additional information, see the [project README](README.md), [CAD application guide](aubo-painting-robot/README.md), [default build script](scripts/build.sh), [launcher](aubo-painting-robot/run.sh) and [ROS repository package](https://github.com/ros-infrastructure/ros-apt-source).
