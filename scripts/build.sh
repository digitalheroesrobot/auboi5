#!/usr/bin/env bash
set -eo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
python3 src/aubo_ros2_driver/scripts/prepare_description.py

# Use one build mode consistently. ament_cmake_python cannot replace the
# copied package directory left by a non-symlink build with a symlink.
# Preserve only the affected generated artifacts outside build/install.
if [[ -f install/.colcon_install_layout && $(<install/.colcon_install_layout) != isolated ]]; then
    echo "This script expects an isolated colcon install, not a merged install." >&2
    echo "Use a fresh isolated workspace or back up the merged build/install directories first." >&2
    exit 1
fi
pkg=auboi5_painting_moveit
staging="build/$pkg/ament_cmake_python/$pkg/$pkg"
cache="build/$pkg/CMakeCache.txt"
if [[ -d "$staging" && ! -L "$staging" ]] ||
   { [[ -f "$cache" ]] && grep -Eq '^AMENT_CMAKE_SYMLINK_INSTALL:[^=]+=(OFF|FALSE|0)$' "$cache"; }; then
    backup=$(mktemp -d "$PWD/.aubo-build-backup.XXXXXXXX")
    if [[ -e "build/$pkg" || -L "build/$pkg" ]]; then
        mv -- "build/$pkg" "$backup/build-$pkg"
    fi
    if [[ -e "install/$pkg" || -L "install/$pkg" ]]; then
        mv -- "install/$pkg" "$backup/install-$pkg"
    fi
    echo "Previous $pkg generated files saved to $backup"
fi
colcon build --symlink-install --cmake-clean-cache \
    --base-paths src/aubo_ros2_driver/aubo_description src/auboi5_painting_moveit \
    --cmake-args -DBUILD_TESTING=OFF
echo "AUBO painting simulation build completed."
