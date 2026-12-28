"""Offline planning services only: no physical driver, SDK, ros2_control or motion actions."""
from pathlib import Path
import hashlib
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from auboi5_painting_moveit.model import prepare_model, planning_parameters
from auboi5_painting_moveit.tcp import attach_tcp, load_tcp, config_path


def setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)
    domain = int(arg("domain_id"))
    if not 0 <= domain <= 101 or domain in (25, 26, 80):
        raise ValueError("Choose an unused simulation ROS domain.")
    urdf_path, srdf_path = arg("urdf_path"), arg("srdf_path")
    if bool(urdf_path) != bool(srdf_path):
        raise ValueError("Supply both a verified URDF and its matching SRDF.")
    proxy = not urdf_path
    if proxy:
        share = Path(get_package_share_directory("aubo_description"))
        urdf_path, srdf_path = share/"urdf/aubo_i5.urdf", share/"urdf/aubo_i5.srdf"
    def mesh_exists(uri):
        package, rel = uri[len("package://"):].split("/", 1)
        path = Path(get_package_share_directory(package))/rel
        return path.is_file() and path.stat().st_size > 0
    model = prepare_model(Path(urdf_path).read_text(), Path(srdf_path).read_text(), mesh_exists=mesh_exists)
    if arg("with_sprayer").lower() == "true":
        tcp_path = arg("tcp_config") or None
        tool_urdf, tool_srdf = attach_tcp(model, load_tcp(tcp_path))
        model = prepare_model(tool_urdf, tool_srdf, mesh_exists=mesh_exists)
    params = planning_parameters(model)
    # Optional native capability. Existing Python-only installations stay serial.
    if domain == 85:
        try:
            get_package_share_directory("auboi5_collision_batch")
        except PackageNotFoundError:
            pass
        else:
            params["capabilities"] = "auboi5/CollisionBatch"
    common = {"robot_description": model["urdf"], "use_sim_time": False}
    jsp = Node(package="joint_state_publisher", executable="joint_state_publisher",
        name="auboi5_sim_joint_state_publisher", output="screen",
        parameters=[common, {"rate": 20, "zeros": model["initial"]}])
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher",
        name="auboi5_sim_robot_state_publisher", output="screen", parameters=[common])
    # Humble move_group already creates its primary node as "move_group".
    # A launch-wide __node remap also renames its internal helper/logger nodes,
    # creating duplicate graph identities that our strict ATX check rejects.
    move = Node(package="moveit_ros_move_group", executable="move_group",
        output="screen", parameters=[params],
        # Scope this rule only to the Humble controller-manager helper; no
        # global __node:=move_group remap is permitted.
        arguments=["--ros-args", "-r", "moveit_simple_controller_manager:__node:=auboi5_sim_moveit_helper"])
    nodes = [jsp, rsp, move]
    actions = [LogInfo(msg=f"AUBO launch source: {Path(__file__).resolve()} | SHA256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}"),
               SetEnvironmentVariable("ROS_DOMAIN_ID", str(domain)),
               SetEnvironmentVariable("ROS_LOCALHOST_ONLY", "1"),
               LogInfo(msg=("STANDARD i5 PROXY — not a verified i5FB model" if proxy else
                            "User-supplied static model — not certified for hardware execution")
                           + f" | {model['name']} | {model['group']} | six joints | planning only"),
               LogInfo(msg=f"Model root={model['root']}, base={model['base']}, tip={model['tip']}; domain={domain}")]
    actions.append(LogInfo(msg=f"Joint-limit profile: {model['limit_profile']} | " +
        "; ".join(f"{j}: v={model['limits'][j]['max_velocity']:.7g} rad/s, "
                  f"a={model['limits'][j]['max_acceleration']:.7g} rad/s²" for j in model["joints"])))
    for node in nodes:
        actions.append(RegisterEventHandler(OnProcessExit(target_action=node,
            on_exit=[EmitEvent(event=Shutdown(reason="Required AUBO simulation node exited"))])))
    if arg("with_sprayer").lower() == "true":
        actions.append(LogInfo(msg=f"Simulation-only sprayer TCP: {arg('tcp_config') or config_path()} (defaults if absent); +Z spray axis. Restart after changes."))
    actions.extend(nodes)
    if arg("rviz").lower() == "true":
        config = Path(get_package_share_directory("auboi5_painting_moveit"))/"config/robot.rviz"
        # The standard model has world as root; custom models may not.
        actions.append(Node(package="rviz2", executable="rviz2", name="auboi5_sim_rviz",
            output="screen", arguments=["-d", str(config), "-f", model["root"]],
            parameters=[common]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("domain_id", default_value="85",
            description="Use an unused localhost-only DDS domain."),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("urdf_path", default_value="", description="Optional verified static i5FB URDF."),
        DeclareLaunchArgument("srdf_path", default_value="", description="Optional matching i5FB SRDF."),
        DeclareLaunchArgument("with_sprayer", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("tcp_config", default_value="", description="Optional shared TCP JSON; default user config."),
        OpaqueFunction(function=setup)])
