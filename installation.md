# AUBO i5 도장 시스템 개발환경 설치

대상은 Ubuntu 22.04 LTS Desktop (Jammy, amd64), Bash, Python 3.10, ROS 2 Humble이다. 작업 경로는 `~/aubo_ros_ws`로 통일한다. 다른 경로를 사용할 때는 모든 명령에서 같은 경로로 바꾼다.

**처음 설치할 때는 1~6절을 순서대로 진행한다.** CPU로 기본 동작을 확인한 후 7절에서 필요한 확장 기능을 설치한다. 8절은 개발·회귀시험, 9절은 업데이트와 문제 해결에 사용한다.

| 구성 | 실행 환경 | 용도 |
|---|---|---|
| 시스템 Python | `/usr/bin/python3` 3.10, Ubuntu apt 패키지 | ROS, MoveIt, 분석 작업, colcon |
| GUI Python | `aubo-painting-robot/venv/bin/python` | PySide6, CAD 불러오기, 도장면 선택, 3D 시각화 |
| C++ 환경 | GCC/G++, CMake, ament, Qt5 | RViz 내장 화면 및 선택적 충돌검사 플러그인 |
| GPU 환경 | 별도 관리되는 CuPy 환경 | 선택적 수치 계산 가속 |

이 저장소의 기본 목표는 **하드웨어가 연결되지 않은 계획 및 모의시험**이다. 기본 모델은 표준 i5이며 i5-FB 실기 검증을 대신하지 않는다. ARCS, AUBO SDK, pyaubo-sdk, Docker, 실제 제어기 접속은 이 설치에 필요하지 않다. 전체 드라이버를 빌드하거나 실기 제어 노드를 실행하지 않는다.

## 1. Ubuntu와 Python 설치

터미널에서 배포판과 CPU 구조를 확인한다. Ubuntu 24.04나 다른 ROS 배포판에서는 아래 Jammy 설치 명령을 그대로 실행하지 않는다.

```bash
cat /etc/os-release
dpkg --print-architecture
locale charmap
```

기본 도구와 Python을 설치한다. ROS 설치와 빌드에는 Conda나 기존 가상환경이 활성화되지 않은 새 터미널을 사용한다.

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

`locale charmap`이 UTF-8이면 언어 설정을 유지한다. ASCII 환경에서만 다음과 같이 UTF-8 로케일을 준비한다.

```bash
sudo locale-gen en_US.UTF-8
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8
locale charmap
```

Ubuntu 22.04 기본 Python 3.10을 사용한다. `/usr/bin/python3` 심볼릭 링크를 바꾸거나 `sudo pip`로 시스템 NumPy·SciPy를 덮어쓰지 않는다. GUI용 라이브러리는 5절의 가상환경에 설치한다.

## 2. ROS 2 Humble, MoveIt 2 및 그래픽 도구

### 2.1 ROS 패키지 저장소 등록

`apt-cache policy ros-humble-desktop`에 설치 후보 버전이 이미 표시되면 2.2절로 이동한다. 새 PC에서는 [ROS 2 Humble 공식 설치 안내](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)에 따라 ROS apt 소스를 등록한다. 다음 명령은 Jammy에서만 실행되며 임시 디렉터리에 공식 패키지를 내려받는다.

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

새로 설치한 Ubuntu라면 ROS 설치 전에 `sudo apt upgrade`의 변경 목록을 검토하고 시스템 업데이트를 적용한다. 커널이나 그래픽 드라이버가 교체되면 재부팅 후 계속한다.

### 2.2 ROS 및 C++ 개발 의존성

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

GUI는 Qt6 기반 PySide6를 사용한다. 내장 RViz는 별도 Qt5 프로세스이므로 `qtbase5-dev`도 필요하다. 그래픽 데스크톱에서 X11 또는 XWayland와 OpenGL을 확인한다.

```bash
echo "$XDG_SESSION_TYPE $DISPLAY"
command -v xprop xwininfo xdotool
glxinfo -B
source /opt/ros/humble/setup.bash
echo "$ROS_DISTRO"
ros2 pkg prefix moveit_ros_move_group
/usr/bin/python3 -c 'import rclpy, moveit_msgs, controller_manager_msgs, tf2_msgs, yaml'
```

`ROS_DISTRO`가 `humble`이어야 한다. DISPLAY가 비어 있는 SSH 세션에서는 GUI 시험을 그래픽 세션으로 옮긴다.

### 2.3 rosdep 초기화

```bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
```

초기화는 PC에서 한 번만 한다. `rosdep update`는 일반 사용자로 실행한다.

## 3. 소스와 AUBO 모델 받기

신규 작업공간에서 실행한다. 기존 작업공간은 9절의 업데이트 절차를 사용한다.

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

`aubo_description`은 `aubo_ros2_driver` 안의 하위 모듈이다. 상태 앞에 `-`가 있으면 초기화가 필요하고 `+`가 있으면 지정된 커밋과 다르다. 로컬 변경을 확인한 뒤 다음 명령으로 저장소가 지정한 버전을 맞춘다.

```bash
cd ~/aubo_ros_ws
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

## 4. MoveIt 모의환경 빌드

새 터미널에서 아래 명령을 실행한다. 빌드 전에 `command -v python3`가 `/usr/bin/python3`인지 확인한다. 각 명령이 성공한 뒤 다음 명령으로 진행한다.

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

`scripts/build.sh`가 모델 리소스를 준비하고 `aubo_description`과 `auboi5_painting_moveit`만 isolated symlink 방식으로 빌드한다. 성공하면 `AUBO painting simulation build completed.`가 출력된다. 루트에서 대상 지정 없이 `colcon build`를 실행하면 하드웨어 드라이버까지 포함될 수 있다. `--merge-install`과 혼용하지 않는다.

## 5. GUI용 Python 가상환경

ROS 환경을 불러오지 않은 새 터미널에서 실행한다. 가상환경을 활성화하지 않고 실행 파일 경로를 명시하므로 ROS용 Python과 섞이지 않는다.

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

| 패키지 | 사용 위치 |
|---|---|
| NumPy, SciPy | 좌표 변환, 보간, 수치 계산 |
| Trimesh | 제품 및 공구 삼각형 메시 |
| PyVista, VTK, PyVistaQt | 3D 렌더링과 면 선택 |
| PySide6 | Qt6 사용자 화면 |
| cadquery-ocp | Open CASCADE 기반 STEP B-Rep 판독. import 이름은 `OCP` |

`requirements.txt`는 버전을 고정하지 않는다. 설치가 검증된 PC에서 아래처럼 버전을 기록해 두면 동일한 Ubuntu·Python 환경에서 재현하기 쉽다.

```bash
cd ~/aubo_ros_ws/aubo-painting-robot
mkdir -p ~/.local/share/auboi5
venv/bin/python -m pip freeze > ~/.local/share/auboi5/gui-packages.txt
```

다른 PC에서는 가상환경을 새로 만들고 기록 파일을 복사한 뒤 `venv/bin/python -m pip install -r ~/.local/share/auboi5/gui-packages.txt`로 복원한다. 가상환경 디렉터리를 통째로 이동하지 않는다.

## 6. 첫 실행과 설치 확인

### 6.1 기본 실행

그래픽 데스크톱의 새 터미널에서 실행한다. 첫 시험은 CPU로 진행한다.

```bash
cd ~/aubo_ros_ws
AUBO_APP_PYTHON="$PWD/aubo-painting-robot/venv/bin/python" \
  AUBO_COMPUTE_BACKEND=cpu bash aubo-painting-robot/run.sh
```

일상 실행은 `cd ~/aubo_ros_ws && bash aubo-painting-robot/run.sh`로 충분하다. 시작 로그의 `[PAINTING APP] Python:` 뒤 경로를 확인한다. 실행 스크립트는 명시한 Python이 있으면 그것을 사용한다. 지정하지 않으면 활성 가상환경, 앱의 `venv`, `.venv`, 시스템 Python 순서로 의존성을 검사한다. 실제 진입점은 `app.aubo_main`이다.

GUI가 별도 프로세스에서 ROS와 작업공간 환경을 불러온 뒤 로컬 도메인 85에서 MoveIt을 시작한다. 같은 도메인에 수동 MoveIt을 중복 실행하지 않는다. 시작에 실패하면 **START / CHECK**로 재시도하기 전에 아래 로그를 확인한다.

```bash
tail -n 100 ~/.cache/auboi5/simulation/moveit.log
```

### 6.2 실행 중 ROS 확인

GUI를 열어 둔 상태에서 **두 번째 터미널**을 사용한다. ROS 관련 명령을 새 터미널에서 실행할 때마다 아래 환경을 다시 불러온다.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
ros2 run auboi5_painting_moveit check_simulation.py --require-sprayer
```

`/move_group`이 한 개이고 분사기 TCP, 관절 제한, 현재 상태, FK·IK, OMPL 경로 검사가 모두 `PASS`인지 확인한다. 이 검사는 경로 계획까지만 수행한다.

GUI 없이 MoveIt을 진단하려면 GUI와 기존 전용 모의환경을 먼저 종료한다. 첫 터미널에서 다음 명령을 실행하고, 두 번째 터미널에서 위 검사를 반복한다. 진단을 마치면 첫 터미널에서 Ctrl+C로 종료한다.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1
ros2 launch "$PWD/src/auboi5_painting_moveit/launch/painting_simulation.launch.py" \
  domain_id:=85 with_sprayer:=true rviz:=false
```

### 6.3 CAD 및 3대 로보트 화면 확인

1. 앱에서 `aubo-painting-robot/models/valvemodel_204.STEP`를 연다. 제품 입력은 STEP AP214 형식을 사용한다. STL은 분사기와 충돌 메시 등에 사용한다.
2. 제품 치수와 단위를 확인하고 형상 분석을 실행한다. 3D 화면 회전·확대, 면 강조 표시, 도장방법 변경을 확인한다.
3. 면 할당 화면의 CAD 기준 기본 평면이 YZ인지 확인한다. 옆면은 양쪽에서 개별 선택하고, 플랜지 앞면·구멍·큰 열림은 한 로보트에 전체가 할당되는지 확인한다.
4. 분사기 TCP와 제품 자세, Robot 1~3의 설치위치, 컨베이어 방향·속도를 작업 조건에 맞게 확인한다. 새 PC에서 이전 PC의 설정이 자동 복원된다고 가정하지 않는다.
5. 3대 재현 화면을 열고 모델과 TF를 확인한다. 재현용 도메인은 86이며 계획용 85와 분리된다. 내장 RViz는 첫 실행 때 Qt5 호스트를 `~/.cache/auboi5/rviz-renderpanel/` 아래에 자동 빌드한다. 이때 2.2절의 C++·Qt5·X11 도구가 필요하다.

재현 화면이 실행 중일 때 별도 터미널에서 다음 명령으로 첫 번째 TCP 변환을 확인한다. 확인 후 Ctrl+C로 종료한다.

```bash
cd ~/aubo_ros_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=86 ROS_LOCALHOST_ONLY=1
ros2 node list --no-daemon
ros2 run tf2_ros tf2_echo world robot1_sprayer_tcp
```

## 7. 선택 기능 설치

### 7.1 MoveIt 일괄 충돌검사 플러그인

기본 빌드 스크립트는 `auboi5_collision_batch`를 포함하지 않는다. 플러그인이 없으면 기존 직렬 검사를 사용한다. 일괄 검사를 사용하려면 GUI와 전용 MoveIt을 종료하고, 기본 빌드가 완료된 작업공간의 새 터미널에서 다음을 실행한다.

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

GUI를 다시 시작한다. 6.2절 터미널에서 `ros2 service list -t | grep CheckBatch`로 실행 중인 서비스까지 확인한다. 인터페이스 조회만 성공하면 설치는 확인되지만 서비스 시작 여부는 아직 확인되지 않은 상태다.

### 7.2 NVIDIA GPU와 CUDA 수치 계산

GPU가 없으면 생략한다. Ubuntu의 **소프트웨어 및 업데이트 → 추가 드라이버**에서 해당 GPU용 권장 NVIDIA 드라이버를 설치하고 재부팅한다. 이미 `nvidia-smi`가 정상이면 기존 드라이버를 유지한다. GUI를 종료한 상태에서 실행한다.

```bash
cd ~/aubo_ros_ws
nvidia-smi
/usr/bin/python3 reachability/Setup_CUDA.py --diagnose
bash aubo-painting-robot/run.sh --setup-gpu
bash aubo-painting-robot/run.sh --check-gpu
AUBO_COMPUTE_BACKEND=gpu bash aubo-painting-robot/run.sh
```

프로젝트 도구가 드라이버와 Python 환경을 검사하고 필요할 때 `~/.local/share/auboi5/ros-gpu/` 아래에 별도 환경을 만든다. 도구가 설치하는 NumPy 1.26.4, SciPy 1.14.1 및 CuPy 13.6.0은 이 환경용이다. 시스템 Python이나 GUI에 같은 버전을 강제로 설치하지 않는다. 구형 드라이버는 호환 CUDA Toolkit 라이브러리가 따로 필요할 수 있다.

`AUBO_COMPUTE_BACKEND`는 `auto`, `cpu`, `gpu`를 지원한다. GPU를 요청해도 검사에 실패하면 CPU로 전환될 수 있으므로 계산 로그의 실제 백엔드를 확인한다. MoveIt 자체는 CPU에서 실행된다. 드라이버가 정상인데 CuPy 환경만 손상되었다면 다음 명령을 사용한다.

```bash
cd ~/aubo_ros_ws
bash aubo-painting-robot/run.sh --repair-gpu
bash aubo-painting-robot/run.sh --check-gpu
```

자세한 진단은 [GPU 가속 문서](reachability/GPU_ACCELERATION.md)를 참조한다.

### 7.3 독립 CSV 변환 및 D1 경로

`reachability/make_tcp_frame_csv.py`를 개별 실행할 때만 pandas가 추가로 필요하다. 이 스크립트에는 입력·출력 파일명이 지정되어 있으므로 실행 전에 작업 디렉터리와 저장 대상을 확인한다.

```bash
cd ~/aubo_ros_ws
aubo-painting-robot/venv/bin/python -m pip install pandas
aubo-painting-robot/venv/bin/python -c 'import pandas; print(pandas.__version__)'
```

**확인된 소스 제한** — `core/side_conveyor_sync.py`의 D1 처리 일부가 `Vertical_Workspace`에서 `identity`, `read`, `priority`를 가져온다. 현재 저장소에는 해당 모듈이 없다. 이 경로를 사용하려면 프로젝트와 맞는 원본 모듈이 필요하다. 이름이 비슷한 외부 패키지를 임의로 설치하지 않는다.

## 8. 개발자 시험

GUI를 종료한 뒤 별도 터미널에서 진행한다. 모델 시험용 임시 폴더에 고정된 서브모듈의 URDF와 SRDF를 복사한다.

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

GUI·기하·할당 시험은 GUI 가상환경으로 실행한다. `QT_QPA_PLATFORM=offscreen`은 이 시험 터미널에서만 사용한다.

```bash
cd ~/aubo_ros_ws
export PYTHONPATH="$PWD/aubo-painting-robot:$PWD/reachability:$PWD/src/auboi5_painting_moveit"
export QT_QPA_PLATFORM=offscreen
PY="$PWD/aubo-painting-robot/venv/bin/python"
"$PY" -m unittest discover -s aubo-painting-robot/tests -p 'test_*plane*.py' -v
"$PY" -m unittest test_robot_assignments -v
"$PY" -m unittest discover -s reachability -p 'test_atxx*.py' -v
```

각 묶음에서 `OK`를 확인한다. `skipped` 항목은 성공으로 계산하지 않는다. 화면 없는 시험과 실제 X11 렌더링, MoveIt 서비스 검사는 별도로 확인한다.

## 9. 업데이트와 문제 해결

### 기존 개발 PC 업데이트

앱과 전용 모의환경을 종료하고 현재 브랜치와 로컬 변경을 확인한다. 수정 중인 파일은 먼저 보존한다. 다음 절차는 깨끗한 main 작업 트리 기준이다.

```bash
cd ~/aubo_ros_ws
git status --short --branch
git switch main
git pull --ff-only origin main
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

의존성이 변경되면 4절의 rosdep과 빌드, 5절의 requirements 설치 및 검사를 반복한다. 기존 venv는 정상이라면 재사용한다. 충돌검사 플러그인을 사용하고 해당 소스가 변경되면 7.1절도 반복한다. 새 터미널에서 6절로 확인한다.

| 증상 | 확인 및 조치 |
|---|---|
| ROS 패키지를 찾지 못함 | `cat /etc/os-release`, `apt-cache policy ros-humble-desktop`으로 Jammy와 ROS 저장소를 확인한다. |
| `No module named rclpy` | 새 터미널에서 ROS와 작업공간을 순서대로 source한 뒤 `/usr/bin/python3`로 검사한다. |
| `OCP`, `PySide6`, `pyvistaqt` 누락 | 5절의 venv Python으로 `pip check`와 import 시험을 반복하고 `AUBO_APP_PYTHON`을 확인한다. |
| xcb 또는 OpenGL 초기화 실패 | `echo "$DISPLAY"`, `glxinfo -B`, 2.2절 패키지를 확인한다. `QT_DEBUG_PLUGINS=1 bash aubo-painting-robot/run.sh`로 누락된 라이브러리를 찾는다. |
| 모델 또는 분사기 메시 누락 | 3절의 재귀 서브모듈과 STL 경로를 확인한다. 고정된 리비전으로 4절을 다시 빌드한다. |
| colcon이 merged install을 보고함 | 별도 isolated 작업공간을 준비한다. 기존 소스, 설정, 결과 파일을 지우지 않는다. |
| 중복 move_group 또는 관절 제한 불일치 | 도메인 85에서 노드와 로그를 확인한다. 기존 전용 launch를 실행한 터미널에서 종료하고 다시 빌드한다. |
| RViz 내장 화면이 비어 있음 | X11·XWayland와 Qt5 개발 패키지, xprop·xwininfo·xdotool, 도메인 86을 확인한다. |
| NVIDIA driver/library version mismatch | 커널 모듈과 사용자 라이브러리 버전을 확인한다. 드라이버 갱신 직후라면 재부팅 후 `nvidia-smi`를 먼저 복구한다. |

기본 TCP 설정은 `~/.config/digitalheroesrobot/auboi5/sprayer_tcp.json`에 저장된다. `XDG_CONFIG_HOME`을 지정했다면 해당 경로 아래를 확인한다. PC 이전 전에는 제품 원본, 사용자 설정, 앱의 `results/`와 궤적 저장 폴더를 별도로 백업한다.

### 설치 완료 판단

- [ ] 시스템 Python에서 ROS 메시지와 수치 계산 패키지를 불러온다.
- [ ] GUI 가상환경의 의존성 검사와 STEP AP214 제품 불러오기가 성공한다.
- [ ] 도메인 85의 MoveIt 검사에서 TCP·상태·FK·IK·OMPL이 통과한다.
- [ ] 필요한 경우 도메인 86의 3대 화면과 TF, 일괄검사 서비스, GPU 계산을 각각 확인한다.
- [ ] 사용한 커밋, 서브모듈 리비전, Python 버전과 패키지 목록을 기록한다.

관련 자료는 [프로젝트 README](README.md), [CAD 앱 안내](aubo-painting-robot/README.md), [기본 빌드](scripts/build.sh), [실행 스크립트](aubo-painting-robot/run.sh), [ROS 저장소 패키지](https://github.com/ros-infrastructure/ros-apt-source)에서 확인할 수 있다.
