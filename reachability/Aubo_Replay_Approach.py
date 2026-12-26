#!/usr/bin/env python3
"""Plan initial replay approaches on existing domain-85 MoveGroup, never execute."""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import uuid
import numpy as np

WORKSPACE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(WORKSPACE/"aubo-painting-robot"),str(WORKSPACE/"src/auboi5_painting_moveit")]
from core.aubo_replay import STATIONS
from core.aubo_replay_approach import approach_path,smooth_approach,collision_samples
from core.aubo_rviz import base_matrix
from core.aubo_preview import joint_bounds
from Aubo_ATX import Scene
from ATX_Pose_Feasibility import collision_requests

def run(root):
    if os.environ.get("ROS_DOMAIN_ID")!="85" or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Approach requires isolated planning domain 85")
    os.environ["AUBO_MANAGED_SIMULATION"]="1"
    import rclpy
    from moveit_msgs.srv import GetMotionPlan
    from moveit_msgs.msg import Constraints,JointConstraint
    directory=Path(root)
    settings=json.loads((directory/"settings.json").read_text())
    request=json.loads((directory/"approach-request.json").read_text())
    cancelled=False
    def cancel(*_):
        nonlocal cancelled
        cancelled=True
    def stop():
        if cancelled or (directory/"approach-stop").exists():raise RuntimeError("MoveGroup approach cancelled")
    lockpath=Path(tempfile.gettempdir())/f"auboi5-atx-{os.getuid()}-85.lock"
    with lockpath.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another AUBO analysis owns the planning scene; retry Play when finished.")
        rclpy.init(args=[])
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,cancel)
        node=rclpy.create_node("auboi5_replay_approach_"+uuid.uuid4().hex[:8])
        scene=None
        try:
            product=settings.get("product_matrix")
            v=f=None
            if product is not None:
                with np.load(directory/"product.npz",allow_pickle=False) as mesh:v,f=mesh["vertices"],mesh["faces"]
            scene=Scene(node,v,f,settings["model_sha256"],stop=stop,allow_empty_product=product is None)
            model=scene.model
            motion=node.create_client(GetMotionPlan,"/plan_kinematic_path")
            plans={}
            for s in STATIONS:
                if s not in request["goals"]:continue
                stop()
                start=np.asarray(request["starts"][s],float);goal=np.asarray(request["goals"][s],float)
                if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():raise ValueError("Invalid approach joints")
                scene.configure_workplace(s,base_matrix(settings["robots"][s]))
                if product is not None:
                    transform=np.asarray(product,float).copy();transform[0,3]=float(request["origin"])
                    scene.place(np.linalg.inv(base_matrix(settings["robots"][s]))@transform)
                scene.verify()
                if not scene.valid(start) or not scene.valid(goal):
                    raise RuntimeError(f"{s}: initial or first CSV pose is in collision at the stationary conveyor position")
                if np.max(np.abs(start-goal))<=1e-10:
                    plans[s]={"times":[0.],"joints":[goal.tolist()]};continue
                query=GetMotionPlan.Request();mpr=query.motion_plan_request
                mpr.group_name=model["group"]
                mpr.start_state=scene.request(start).robot_state
                mpr.start_state.joint_state.velocity=[];mpr.start_state.joint_state.effort=[]
                mpr.num_planning_attempts=2;mpr.allowed_planning_time=3.
                mpr.max_velocity_scaling_factor=.99;mpr.max_acceleration_scaling_factor=.99
                goal_constraints=Constraints()
                for name,value in zip(model["joints"],goal):
                    c=JointConstraint();c.joint_name=name;c.position=float(value)
                    c.tolerance_above=c.tolerance_below=1e-5;c.weight=1.
                    goal_constraints.joint_constraints.append(c)
                mpr.goal_constraints=[goal_constraints]
                answer=scene.call(motion,query).motion_plan_response
                scene.verify()
                if answer.error_code.val!=1:raise RuntimeError(f"{s}: MoveGroup approach failed ({answer.error_code.val})")
                jt=answer.trajectory.joint_trajectory
                if len(jt.joint_names)!=6 or set(jt.joint_names)!=set(model["joints"]) or not jt.points:
                    raise RuntimeError(f"{s}: invalid MoveGroup approach trajectory")
                indices=[list(jt.joint_names).index(j) for j in model["joints"]]
                if any(len(p.positions)!=6 for p in jt.points):raise RuntimeError("MoveGroup joint count mismatch")
                nodes=np.asarray([[p.positions[i] for i in indices] for p in jt.points],float)
                limits=[model["limits"][j] for j in model["joints"]]
                bounds=np.asarray(joint_bounds(model))
                candidates=[]
                # Native MoveGroup derivatives preserve its continuous motion;
                # chord-length spline is another candidate, not a bypass.
                if all(len(p.velocities)==6 for p in jt.points):
                    times=[p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in jt.points]
                    velocities=[[p.velocities[i] for i in indices] for p in jt.points]
                    try:candidates.append(("native timing",smooth_approach(nodes,start,goal,limits,bounds,times=times,velocities=velocities)))
                    except ValueError as exc:print(f"[RVIZ APPROACH] {s}: native timing rejected: {exc}",flush=True)
                try:candidates.append(("continuous spline",smooth_approach(nodes,start,goal,limits,bounds)))
                except ValueError as exc:print(f"[RVIZ APPROACH] {s}: smooth timing rejected: {exc}",flush=True)
                candidates.append(("stop-to-stop fallback",approach_path(nodes,start,goal,limits)))
                # Shortest dynamically bounded candidate first; every candidate
                # still requires the original dense MoveIt collision validation.
                for name,plan in sorted(candidates,key=lambda item:item[1]["times"][-1]):
                    stop()
                    try:samples=collision_samples(plan)
                    except ValueError:continue
                    if np.any(samples<bounds[:,0]-1e-9) or np.any(samples>bounds[:,1]+1e-9):continue
                    if not all(collision_requests(node,scene,scene.valid_client,scene.request,samples,stop)):
                        scene.verify()
                        print(f"[RVIZ APPROACH] {s}: {name} collision rejected",flush=True)
                        continue
                    scene.verify();stop()
                    plans[s]=plan
                    print(f"[RVIZ APPROACH] {s}: {name}, {plan['times'][-1]:.3f}s, {len(samples)} collision checks passed",flush=True)
                    break
                else:raise RuntimeError(f"{s}: no dynamically bounded MoveGroup approach passed all collision checks")
            stop()
        finally:
            try:
                if scene is not None:scene.restore()
            finally:
                node.destroy_node()
                if rclpy.ok():rclpy.shutdown()
        (directory/"approach-result.json").write_text(json.dumps(plans,allow_nan=False))

if __name__=="__main__":
    root=Path(sys.argv[1])
    try:run(root)
    except Exception as exc:
        (root/"approach-error.txt").write_text(str(exc))
        print(f"[RVIZ APPROACH] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
