#!/usr/bin/env bash
set -eo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
python3 src/aubo_ros2_driver/scripts/prepare_description.py
colcon build --base-paths src/aubo_ros2_driver/aubo_description src/auboi5_painting_moveit --cmake-args -DBUILD_TESTING=OFF
echo "AUBO painting simulation build completed."
