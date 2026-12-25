#!/usr/bin/env python3
"""Verify local AUBO simulation services; never publish commands or send actions."""
import argparse
import math
import os
import sys
import time
import copy

from auboi5_painting_moveit.model import prepare_model, expected_limit_parameters, verify_limit_profile
from auboi5_painting_moveit.tcp import assert_tcp_matches, load_tcp


def run(args):
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from moveit_msgs.msg import PlanningSceneComponents, Constraints, JointConstraint
    from moveit_msgs.srv import (GetPlanningScene, GetStateValidity, GetPositionFK,
                                GetPositionIK, GetMotionPlan)
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("ROS_DOMAIN_ID") != str(args.domain_id):
        raise RuntimeError("Set ROS_LOCALHOST_ONLY=1 and ROS_DOMAIN_ID to the simulation domain.")
    rclpy.init(args=[])
    node = rclpy.create_node("auboi5_simulation_check")
    deadline = time.monotonic()+args.timeout

    def call(service, cls, req):
        client = node.create_client(cls, service)
        try:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not client.wait_for_service(timeout_sec=remaining):
                raise RuntimeError("Service unavailable: "+service)
            future = client.call_async(req)
            rclpy.spin_until_future_complete(node, future, timeout_sec=max(0., deadline-time.monotonic()))
            if not future.done() or future.result() is None:
                raise RuntimeError("Service timed out: "+service)
            return future.result()
        finally:
            node.destroy_client(client)

    def check(ok, message):
        if not ok:
            raise RuntimeError(message)

    try:
        req = GetParameters.Request()
        req.names = ["allow_trajectory_execution", "disable_capabilities", "robot_description",
                     "robot_description_semantic"]
        values = call("/move_group/get_parameters", GetParameters, req).values
        check(len(values)==4 and values[0].type==ParameterType.PARAMETER_BOOL
              and not values[0].bool_value
              and "MoveGroupExecuteTrajectoryAction" in values[1].string_value
              and "MoveGroupMoveAction" in values[1].string_value,
              "Refusing to check a MoveIt node without the expected planning-only parameters.")
        model = prepare_model(values[2].string_value, values[3].string_value)
        if args.require_sprayer:
            assert_tcp_matches(model, load_tcp(args.tcp_config or None))
            print("PASS: configured nozzle-exit TCP and collision envelope", flush=True)
        expected=expected_limit_parameters(model)
        req=GetParameters.Request()
        req.names=[key for key,_ in expected]
        verify_limit_profile(expected,call("/move_group/get_parameters",GetParameters,req).values)
        print("PASS: live joint-limit profile:",model["limit_profile"],flush=True)
        group, joints = model["group"], model["joints"]
        scene = GetPlanningScene.Request()
        scene.components.components = PlanningSceneComponents.ROBOT_STATE
        state = call("/get_planning_scene", GetPlanningScene, scene).scene.robot_state
        joint_state = state.joint_state
        check(set(joints)<=set(joint_state.name) and len(joint_state.name)==len(joint_state.position),
              "MoveIt has not received a complete six-axis joint state.")
        current = dict(zip(joint_state.name, joint_state.position))
        check(all(math.isfinite(current[j]) for j in joints), "Invalid joint state.")

        def valid(s):
            q = GetStateValidity.Request()
            q.group_name, q.robot_state = group, s
            return call("/check_state_validity", GetStateValidity, q).valid
        check(valid(state), "Initial simulated robot state is in collision or violates constraints.")
        print("PASS: current state validity; six joints:", ", ".join(joints), flush=True)

        # Search a few nearby states without publishing or changing the scene.
        # A joint-constrained goal gives an unambiguous smoke test of OMPL.
        goal = None
        for j in joints:
            for step in (0.10, -0.10):
                trial = copy.deepcopy(state)
                positions = list(trial.joint_state.position)
                positions[trial.joint_state.name.index(j)] += step
                trial.joint_state.position = positions
                if valid(trial):
                    goal = trial
                    break
            if goal is not None:
                break
        check(goal is not None, "No nearby collision-free test state.")
        fk = GetPositionFK.Request()
        fk.header.frame_id = model["root"]
        fk.fk_link_names = [model["tip"]]
        fk.robot_state = goal
        pose = call("/compute_fk", GetPositionFK, fk)
        check(pose.error_code.val==1 and len(pose.pose_stamped)==1, "FK failed.")
        ik = GetPositionIK.Request()
        ik.ik_request.group_name = group
        ik.ik_request.ik_link_name = model["tip"]
        ik.ik_request.robot_state = goal
        ik.ik_request.pose_stamped = pose.pose_stamped[0]
        ik.ik_request.avoid_collisions = True
        ik.ik_request.timeout.sec = 1
        solved = call("/compute_ik", GetPositionIK, ik)
        check(solved.error_code.val==1 and valid(solved.solution), "Collision-checked IK failed.")
        print("PASS: FK and collision-checked IK", flush=True)

        req = GetMotionPlan.Request()
        request = req.motion_plan_request
        request.group_name, request.start_state = group, state
        request.pipeline_id = "ompl"
        request.planner_id = "RRTConnect"
        request.num_planning_attempts = 2
        request.allowed_planning_time = 3.0
        request.max_velocity_scaling_factor = 0.2
        request.max_acceleration_scaling_factor = 0.2
        target = dict(zip(goal.joint_state.name, goal.joint_state.position))
        constraints = Constraints()
        for j in joints:
            c = JointConstraint()
            c.joint_name, c.position, c.weight = j, target[j], 1.0
            c.tolerance_above = c.tolerance_below = 0.001
            constraints.joint_constraints.append(c)
        request.goal_constraints = [constraints]
        result = call("/plan_kinematic_path", GetMotionPlan, req).motion_plan_response
        traj = result.trajectory.joint_trajectory
        check(result.error_code.val==1 and set(traj.joint_names)==set(joints) and len(traj.points)>=2
              and all(len(p.positions)==6 and all(math.isfinite(x) for x in p.positions) for p in traj.points),
              "OMPL planning service failed or returned an invalid trajectory.")
        print(f"PASS: OMPL planning-only trajectory ({len(traj.points)} samples). No execution.", flush=True)
        print("Simulation smoke test only; no FB model, coating, dynamic or production certification.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain-id", type=int, default=85)
    p.add_argument("--timeout", type=float, default=45.0)
    p.add_argument("--require-sprayer", action="store_true")
    p.add_argument("--tcp-config", default="")
    args = p.parse_args()
    if not 0<=args.domain_id<=101 or args.domain_id in (25,26,80) or not math.isfinite(args.timeout) or args.timeout<=0:
        p.error("Choose a dedicated simulation domain and positive timeout.")
    try:
        run(args)
    except Exception as exc:
        print(f"[AUBO CHECK FAILED] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
