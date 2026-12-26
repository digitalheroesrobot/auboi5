"""Validate a static six-axis URDF/SRDF model, without ROS or hardware imports."""
import math
import xml.etree.ElementTree as ET


# Pinned vendor aubo_ros2_driver af101dad9c83f5883f205ae451b07039d38d5bd0
# aubo_moveit_config/config/joint_limits.yaml. These are planning values,
# not a certified i5FB payload-dependent hardware acceleration envelope.
I5_VENDOR_DYNAMICS = {j: (3.15, 3.15) for j in
                      ("shoulder_joint", "upperArm_joint", "foreArm_joint")}
I5_VENDOR_DYNAMICS.update({j: (3.2, 3.2) for j in
                           ("wrist1_joint", "wrist2_joint", "wrist3_joint")})
I5_SIM_MARGIN = .97


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_model(urdf, srdf, *, mesh_exists=None):
    robot = ET.fromstring(urdf)
    semantic = ET.fromstring(srdf)
    _check(robot.tag == "robot" and semantic.tag == "robot"
           and robot.get("name") and robot.get("name") == semantic.get("name"),
           "URDF and SRDF robot names must match.")
    # Do not accept control plugins, transmissions or a live hardware model.
    forbidden = {"ros2_control", "hardware", "transmission", "gazebo", "plugin"}
    _check(not any(e.tag.rsplit("}", 1)[-1] in forbidden for e in robot.iter()),
           "Use a static planning-only URDF without control plugins.")
    links = {link.get("name") for link in robot.findall("link")}
    _check(None not in links and len(links) == len(robot.findall("link")),
           "Invalid or duplicate link names.")
    joints = robot.findall("joint")
    _check(len({j.get("name") for j in joints}) == len(joints)
           and all(j.get("name") for j in joints), "Invalid or duplicate joint names.")
    child_map = {}
    actuated = {}
    for joint in joints:
        parent, child = joint.find("parent"), joint.find("child")
        _check(parent is not None and child is not None, "Joint requires parent and child links.")
        p, c = parent.get("link"), child.get("link")
        _check(p in links and c in links and c not in child_map and p != c, "Invalid joint tree.")
        child_map[c] = (p, joint)
        kind = joint.get("type")
        _check(kind in {"fixed", "revolute"}, "Expected a fixed-base revolute six-axis model.")
        if kind == "revolute":
            limit = joint.find("limit")
            _check(limit is not None and joint.find("mimic") is None, "Joint requires independent limits.")
            values = [float(limit.get(k, "nan")) for k in ("lower", "upper", "velocity")]
            lower, upper, velocity = values
            _check(all(math.isfinite(x) for x in values) and lower < upper and velocity > 0,
                   "Invalid finite position or velocity limits.")
            actuated[joint.get("name")] = (lower, upper, velocity)
    roots = links-set(child_map)
    _check(len(roots) == 1 and len(actuated) == 6, "Expected one root and six actuated joints.")
    root = next(iter(roots))
    for link in links:
        seen = set()
        while link != root:
            _check(link in child_map and link not in seen, "Disconnected or cyclic URDF tree.")
            seen.add(link)
            link = child_map[link][0]
    groups = [g for g in semantic.findall("group") if g.find("chain") is not None]
    _check(len(groups) == 1, "Expected one SRDF arm chain.")
    group = groups[0]
    chain = group.find("chain")
    base, tip = chain.get("base_link"), chain.get("tip_link")
    _check(base in links and tip in links and group.get("name"), "Invalid SRDF chain.")
    ordered = []
    link = tip
    while link != base:
        _check(link in child_map, "SRDF chain is not connected.")
        link, joint = child_map[link]
        if joint.get("type") == "revolute":
            ordered.append(joint.get("name"))
    ordered.reverse()
    _check(set(ordered) == set(actuated), "SRDF chain must contain all six independent joints.")
    # Aubo's URDF already contains world->base_link, while its SRDF also
    # declares a FixedBase virtual joint. Normalize to the actual URDF root
    # so MoveIt doesn't attach a second parent. Never alter collision geometry.
    for joint in semantic.findall("virtual_joint"):
        _check(joint.get("type") == "fixed", "Only fixed-base SRDF models are supported.")
        child = joint.get("child_link")
        if child != root:
            _check(child == base and child in child_map and child_map[child][0] == root
                   and child_map[child][1].get("type") == "fixed"
                   and joint.get("parent_frame") == root, "Inconsistent fixed virtual joint.")
        semantic.remove(joint)
    for pair in semantic.findall("disable_collisions"):
        _check(pair.get("link1") in links and pair.get("link2") in links, "Unknown collision link.")
    # Require real collision shapes on every moving link, and verify meshes
    # resolve before launching. Never approximate missing FB collision meshes.
    for joint in joints:
        if joint.get("type") == "revolute":
            child = joint.find("child").get("link")
            node = next(e for e in robot.findall("link") if e.get("name") == child)
            _check(any(c.find("geometry") is not None and len(c.find("geometry"))
                       for c in node.findall("collision")), f"Missing collision geometry: {child}")
    for mesh in robot.iter("mesh"):
        uri = mesh.get("filename", "")
        _check(uri.startswith("package://") and len(uri.split("/", 3)) == 4,
               "Meshes must use resolvable package:// URIs.")
        if mesh_exists is not None:
            _check(mesh_exists(uri), f"Missing robot mesh: {uri}")
    # Only the named standard i5 proxy receives the checked vendor profile.
    # Unknown/custom robot models retain the conservative fallback; never
    # infer hardware limits from joint names alone or widen URDF velocity.
    vendor_profile = robot.get("name") == "aubo_i5" and set(ordered) == set(I5_VENDOR_DYNAMICS)
    if vendor_profile:
        limits = {j: {"has_velocity_limits": True,
                      "max_velocity": I5_SIM_MARGIN*min(actuated[j][2], I5_VENDOR_DYNAMICS[j][0]),
                      "has_acceleration_limits": True,
                      "max_acceleration": I5_SIM_MARGIN*I5_VENDOR_DYNAMICS[j][1]}
                  for j in ordered}
    else:
        limits = {j: {"has_velocity_limits": True, "max_velocity": min(actuated[j][2], 0.5),
                      "has_acceleration_limits": True, "max_acceleration": 0.5}
                  for j in ordered}
    # JSP default: zero if inside limits, otherwise the interval midpoint.
    initial = {j: 0.0 if actuated[j][0] <= 0. <= actuated[j][1]
               else (actuated[j][0]+actuated[j][1])/2 for j in ordered}
    return {"urdf": ET.tostring(robot, encoding="unicode"),
            "srdf": ET.tostring(semantic, encoding="unicode"),
            "name": robot.get("name"), "root": root, "base": base, "tip": tip,
            "group": group.get("name"), "joints": ordered, "limits": limits,
            "initial": initial, "limit_profile": "vendor_i5_97" if vendor_profile else "conservative_custom"}


def planning_parameters(model):
    group = model["group"]
    return {
        "robot_description": model["urdf"],
        "robot_description_semantic": model["srdf"],
        "robot_description_kinematics": {group: {
            "kinematics_solver": "kdl_kinematics_plugin/KDLKinematicsPlugin",
            "kinematics_solver_search_resolution": 0.005,
            "kinematics_solver_timeout": 0.1}},
        "robot_description_planning": {"joint_limits": model["limits"],
            "default_velocity_scaling_factor": 1.0 if model.get("limit_profile")=="vendor_i5_97" else 0.2,
            "default_acceleration_scaling_factor": 1.0 if model.get("limit_profile")=="vendor_i5_97" else 0.2},
        "planning_pipelines": ["ompl"],
        "default_planning_pipeline": "ompl",
        "ompl": {"planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": "default_planner_request_adapters/AddTimeOptimalParameterization "
                "default_planner_request_adapters/ResolveConstraintFrames "
                "default_planner_request_adapters/FixWorkspaceBounds "
                "default_planner_request_adapters/FixStartStateBounds "
                "default_planner_request_adapters/FixStartStateCollision "
                "default_planner_request_adapters/FixStartStatePathConstraints",
            "start_state_max_bounds_error": 0.01,
            "planner_configs": {"RRTConnect": {"type": "geometric::RRTConnect", "range": 0.0}},
            group: {"planner_configs": ["RRTConnect"], "default_planner_config": "RRTConnect"}},
        # Humble's execution manager requires a plugin even when execution
        # is disabled. The simple manager has no configured controller names.
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_manage_controllers": False,
        "allow_trajectory_execution": False,
        "disable_capabilities": "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction",
        "publish_planning_scene": True, "publish_geometry_updates": True,
        "publish_state_updates": True, "publish_transforms_updates": True,
        "publish_robot_description_semantic": True,
        "use_sim_time": False,
    }


def expected_limit_parameters(model):
    return [(f"robot_description_planning.joint_limits.{j}.{key}",value)
            for j in model["joints"] for key,value in model["limits"][j].items()]


def verify_limit_profile(expected_limits, live):
    """Reject stale or malformed live dynamics, reporting the actual mismatch."""
    if len(live) != len(expected_limits):
        raise RuntimeError(
            f"Live AUBO joint-limit profile incomplete: {len(live)}/{len(expected_limits)} "
            "parameters returned. Restart the dedicated simulation.")
    mismatches=[]
    for v,(name,expected) in zip(live,expected_limits):
        if isinstance(expected,bool):
            valid=v.type==1 and v.bool_value==expected
            actual=v.bool_value if v.type==1 else None
        else:
            # ROS parameters can represent an exact numeric value as either
            # an integer or a double. Neither changes the approved limit.
            actual=(v.double_value if v.type==3 else
                    v.integer_value if v.type==2 else None)
            valid=actual is not None and math.isclose(actual,expected,rel_tol=0,abs_tol=1e-9)
        if not valid:
            actual_text=repr(actual) if actual is not None else f"<missing or invalid ROS type {v.type}>"
            mismatches.append(f"{name}: live {actual_text}, expected {expected!r}")
    if mismatches:
        raise RuntimeError(
            "Live AUBO joint-limit profile differs from current configuration. "
            "Restart the dedicated simulation (ROS domain 85). "
            + "; ".join(mismatches))
