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
from core.aubo_replay import STATIONS,load_track,clock
from core.aubo_replay_approach import approach_path,smooth_approach,collision_samples
from core.aubo_rviz import base_matrix
from core.aubo_preview import joint_bounds,load_model
from core.aubo_cell_collision import CellGuard,synchronized_samples,track_digest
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
            if product is None:raise RuntimeError("Select the actual CAD product before combined collision preflight")
            v=f=None
            if product is not None:
                with np.load(directory/"product.npz",allow_pickle=False) as mesh:v,f=mesh["vertices"],mesh["faces"]
            scene=Scene(node,v,f,settings["model_sha256"],stop=stop,allow_empty_product=product is None)
            model=scene.model
            motion=node.create_client(GetMotionPlan,"/plan_kinematic_path")
            plans={}
            bases={s:base_matrix(settings["robots"][s]) for s in STATIONS}
            offline,mesh_path=load_model(WORKSPACE)
            from auboi5_painting_moveit.tcp import model_identity
            if model_identity(offline)!=settings["model_sha256"]:raise RuntimeError("Collision geometry model mismatch")
            guard=CellGuard(offline,mesh_path);scene.cell_guard=guard
            held={s:np.asarray(request["starts"][s],float) for s in STATIONS}
            tracks={}
            def progress(message):
                tmp=directory/"approach-progress.tmp";tmp.write_text(message);tmp.replace(directory/"approach-progress.txt")
                print("[RVIZ CELL] "+message,flush=True)
            for s,item in request["tracks"].items():
                t=load_track(item["path"],s,offline,settings["workspace_conveyor_speed_mm_s"],bases[s],bases)
                if track_digest(t)!=item["digest"]:raise RuntimeError("CSV/joint JSON changed after loading")
                tracks[s]=t
            if not np.allclose(clock(tracks.values()),[request["origin"],request["duration"],request["speed"]],atol=1e-9,rtol=0):raise RuntimeError("Combined conveyor clock mismatch")
            def place(s,x):
                transform=np.asarray(product,float).copy();transform[0,3]=float(x)
                scene.place(np.linalg.inv(bases[s])@transform)
            # Each parked arm is checked against the product, walls, self
            # and the other two arms before any initial movement.
            progress("Checking all initial robot poses against CAD and cell")
            conflict=guard.conflict(bases,held)
            if conflict:raise RuntimeError(conflict)
            for s in STATIONS:
                stop();scene.configure_workplace(s,bases[s],bases=bases,held=held)
                place(s,request["origin"])
                if not scene.valid(held[s]):raise RuntimeError(f"{s}: initial pose intersects CAD, self, wall or another held arm")
            # Build and check the common sampled clock before starting motion.
            goals={s:np.asarray(request["goals"].get(s,held[s]),float) for s in STATIONS}
            samples=[]
            progress("Screening synchronized robot–robot and wall collision envelopes")
            for i,(t,qs) in enumerate(synchronized_samples(tracks,goals,request["origin"],request["duration"],request["speed"])):
                stop()
                conflict=guard.conflict(bases,qs)
                if conflict:raise RuntimeError(f"Combined schedule conflict at {t:.3f}s, World X={request['origin']+t*request['speed']:.6f}m: {conflict}")
                samples.append((t,qs))
                if i%500==0:progress(f"Combined robot–robot checks: {i+1} samples")
            # Exact MoveIt CAD/self/wall checks against every common clock
            # sample. Dynamic peers were checked independently above; parked
            # boxes must not be reused for the moving phase.
            for s in STATIONS:
                scene.configure_workplace(s,bases[s],bases=bases,include_peers=False)
                for i,(t,qs) in enumerate(samples):
                    stop();place(s,request["origin"]+t*request["speed"])
                    if not scene.valid(qs[s]):
                        raise RuntimeError(f"{s}: CAD/self/wall collision at common t={t:.3f}s, World X={request['origin']+t*request['speed']:.6f}m")
                    if i%25==0:progress(f"{s}: CAD/self/wall checks {i+1}/{len(samples)}")
                scene.verify()
            certified_times=[t for t,_ in samples]
            progress("Combined painting clock passed; planning serial initial approaches")
            for s in STATIONS:
                if s not in request["goals"]:continue
                stop()
                start=np.asarray(request["starts"][s],float);goal=np.asarray(request["goals"][s],float)
                if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():raise ValueError("Invalid approach joints")
                scene.configure_workplace(s,bases[s],bases=bases,held=held)
                place(s,request["origin"])
                scene.verify()
                if not scene.valid(start) or not scene.valid(goal):
                    raise RuntimeError(f"{s}: initial or first CSV pose is in collision at the stationary conveyor position")
                if np.max(np.abs(start-goal))<=1e-10:
                    plans[s]={"times":[0.],"joints":[goal.tolist()]};held[s]=goal;continue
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
                    if any(guard.conflict(bases,{**held,s:q}) for q in samples):continue
                    if not all(collision_requests(node,scene,scene.valid_client,scene.request,samples,stop)):
                        scene.verify()
                        print(f"[RVIZ APPROACH] {s}: {name} collision rejected",flush=True)
                        continue
                    scene.verify();stop()
                    plans[s]=plan
                    held[s]=goal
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
        (directory/"approach-result.json").write_text(json.dumps(dict(plans=plans,combined_sampled_collision_passed=True,sample_times=certified_times),allow_nan=False))

if __name__=="__main__":
    root=Path(sys.argv[1])
    try:run(root)
    except Exception as exc:
        (root/"approach-error.txt").write_text(str(exc))
        print(f"[RVIZ APPROACH] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
