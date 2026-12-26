#!/usr/bin/env python3
"""Plan initial replay approaches on existing domain-85 MoveGroup, never execute."""
from itertools import permutations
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
from core.aubo_replay import STATIONS,load_track,clock,preview_clock
from core.aubo_replay_approach import (approach_path,smooth_approach,collision_samples,
    MOVEGROUP_TRIALS,restore_movegroup_path)
from core.aubo_rviz import base_matrix
from core.aubo_preview import joint_bounds,load_model
from core.aubo_cell_collision import CellGuard,synchronized_samples,track_digest
from core.aubo_replay_screen import ReplayScreen,scene_digest,known_witnesses,exact_witness
from core.aubo_workplace import signature
from Aubo_ATX import Scene
from ATX_Pose_Feasibility import collision_requests

class ApproachUnavailable(RuntimeError):
    """One valid scene but an infeasible candidate order."""


class ApproachPathUnavailable(ApproachUnavailable):
    """A different MoveGroup path may still work in the same valid scene."""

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
    scope=request.get("scope","combined")
    if scope not in ("approach_only","combined"):raise ValueError("Unknown replay planning scope")
    combined=scope=="combined"
    cancelled=False
    def cancel(*_):
        nonlocal cancelled
        cancelled=True
    def stop():
        if cancelled or (directory/"approach-stop").exists():raise RuntimeError("MoveGroup approach cancelled")
    lockpath=Path(tempfile.gettempdir())/f"auboi5-atx-{os.getuid()}-85.lock"
    with lockpath.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another AUBO analysis owns the planning scene; retry approach preparation when finished.")
        rclpy.init(args=[])
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,cancel)
        node=rclpy.create_node("auboi5_replay_approach_"+uuid.uuid4().hex[:8])
        scene=None
        try:
            stop()
            product=settings.get("product_matrix")
            if product is None:raise RuntimeError("Select the actual CAD product before MoveGroup approach planning")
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
                stop()
                t=load_track(item["path"],s,offline,settings["workspace_conveyor_speed_mm_s"],bases[s],bases,product=product)
                if track_digest(t)!=item["digest"]:raise RuntimeError("CSV/joint JSON changed after loading")
                tracks[s]=t
            expected_clock=clock(tracks.values()) if combined else preview_clock(tracks.values(),float(np.asarray(product)[0,3]))
            if not np.allclose(expected_clock,[request["origin"],request["duration"],request["speed"]],atol=1e-9,rtol=0):raise RuntimeError("Replay conveyor clock mismatch")
            if set(request["starts"])!=set(STATIONS) or set(request["goals"])!=set(tracks):
                raise ValueError("Incomplete initial approach input")
            for s,t in tracks.items():
                if not np.array_equal(np.asarray(request["goals"][s],float),t.groups[0].joints[0]):
                    raise ValueError(f"{s}: first waypoint changed after loading")
            def place(s,x):
                transform=np.asarray(product,float).copy();transform[0,3]=float(x)
                target=np.linalg.inv(bases[s])@transform
                if scene.target is not None and np.array_equal(scene.target,target):
                    scene.verify()
                else:
                    scene.place(target)
            def pose_failure(q):
                response=scene.call(scene.valid_client,scene.request(q))
                scene.verify()
                if response.valid:return None
                contacts=[]
                for c in getattr(response,"contacts",[]):
                    pair=f"{c.contact_body_1} ↔ {c.contact_body_2}"
                    if pair not in contacts:contacts.append(pair)
                return ", ".join(contacts[:6]) or "MoveIt did not return contact names"
            # Each parked arm is checked against the product, walls, self
            # and the other two arms before any initial movement.
            progress("Checking all initial robot poses against CAD and cell")
            conflict=guard.conflict(bases,held)
            if conflict:raise RuntimeError(conflict)
            for s in STATIONS:
                stop();scene.configure_workplace(s,bases[s],bases=bases,held=held)
                place(s,request["origin"])
                reason=pose_failure(held[s])
                if reason:
                    raise RuntimeError(f"{s}: configured initial pose is invalid at World X={request['origin']:.6f} m: {reason}. "
                        "Reset and verify the physical home pose/installation; no approach can start from a collision.")
            certified_times=None
            if combined:
                # Build and check the common sampled clock before starting motion.
                goals={s:np.asarray(request["goals"].get(s,held[s]),float) for s in STATIONS}
                samples=[]
                screen=ReplayScreen(guard,v,f,product,bases,scene.background)
                try:
                    known={s:known_witnesses(scene_digest(v,f,product,offline,mesh_path,scene.background,
                               signature(s,bases[s],bases))) for s in STATIONS}
                except (OSError,ValueError,TypeError) as exc:
                    progress(f"Optional AT4 witness cache unavailable; using local/live checks: {exc}")
                    known={s:set() for s in STATIONS}
                pending={s:[] for s in STATIONS}; reused=proven=0
                progress("Checking shared conveyor clock and robot separation locally")
                for i,(t,qs) in enumerate(synchronized_samples(tracks,goals,request["origin"],request["duration"],request["speed"])):
                    stop()
                    conflict=guard.conflict(bases,qs)
                    if conflict:raise RuntimeError(f"Combined schedule conflict at {t:.3f}s, World X={request['origin']+t*request['speed']:.6f}m: {conflict}")
                    samples.append((t,qs))
                    x=request["origin"]+t*request["speed"]
                    for s in STATIONS:
                        if exact_witness(tracks.get(s),x,qs[s],known[s]):reused+=1
                        elif screen.clear(s,bases[s],qs[s],x):proven+=1
                        else:pending[s].append((t,qs[s]))
                    if i%500==0:progress(f"Local synchronized check: {i+1} samples")
                # Already validated exact knots and proven disjoint envelopes
                # need no duplicate live service call. Only ambiguous or new
                # states are escalated. Unloaded/held robots are included.
                progress(f"Reused {reused} AT4 states; {proven} locally clear; {sum(map(len,pending.values()))} unresolved states")
                for s in STATIONS:
                    if not pending[s]:continue
                    scene.configure_workplace(s,bases[s],bases=bases,include_peers=False)
                    for i,(t,q) in enumerate(pending[s]):
                        stop();place(s,request["origin"]+t*request["speed"])
                        if not scene.valid(q):
                            raise RuntimeError(f"{s}: unresolved CAD/self/wall collision at common t={t:.3f}s, World X={request['origin']+t*request['speed']:.6f}m")
                        if i%25==0:progress(f"{s}: checking only unresolved states {i+1}/{len(pending[s])}")
                    scene.verify()
                scene.verify()
                certified_times=[t for t,_ in samples]
                progress("Combined painting clock passed; planning serial initial approaches")
            else:
                progress("Preparing MoveGroup approaches only · existing AT4/AT5 painting data reused")
            def plan_one(s,held,plans):
                stop()
                progress(f"{s}: planning initial MoveGroup approach")
                start=np.asarray(request["starts"][s],float);goal=np.asarray(request["goals"][s],float)
                if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():raise ValueError("Invalid approach joints")
                scene.configure_workplace(s,bases[s],bases=bases,held=held)
                place(s,request["origin"])
                scene.verify()
                for label,q in (("initial",start),("first CSV",goal)):
                    reason=pose_failure(q)
                    if reason:
                        raise ApproachUnavailable(f"{s}: {label} pose is invalid at the stationary conveyor position: {reason}")
                if np.max(np.abs(start-goal))<=1e-10:
                    plans[s]={"times":[0.],"joints":[goal.tolist()]};held[s]=goal;return
                limits=[model["limits"][j] for j in model["joints"]]
                bounds=np.asarray(joint_bounds(model))
                failures=[]
                for label,reverse,tolerance,explicit,attempts,seconds in MOVEGROUP_TRIALS:
                    stop()
                    progress(f"{s}: MoveGroup {label}")
                    query=GetMotionPlan.Request();mpr=query.motion_plan_request
                    mpr.group_name=model["group"]
                    if explicit:
                        mpr.pipeline_id="ompl";mpr.planner_id="RRTConnect"
                    query_start,query_goal=(goal,start) if reverse else (start,goal)
                    mpr.start_state=scene.request(query_start).robot_state
                    mpr.start_state.joint_state.velocity=[];mpr.start_state.joint_state.effort=[]
                    mpr.num_planning_attempts=attempts;mpr.allowed_planning_time=seconds
                    mpr.max_velocity_scaling_factor=.99;mpr.max_acceleration_scaling_factor=.99
                    goal_constraints=Constraints()
                    for name,value in zip(model["joints"],query_goal):
                        c=JointConstraint();c.joint_name=name;c.position=float(value)
                        c.tolerance_above=c.tolerance_below=tolerance;c.weight=1.
                        goal_constraints.joint_constraints.append(c)
                    mpr.goal_constraints=[goal_constraints]
                    answer=scene.call(motion,query).motion_plan_response
                    scene.verify();stop()
                    if answer.error_code.val!=1:
                        detail=getattr(answer.error_code,"message","")
                        reason=f"{label}: MoveGroup code {answer.error_code.val}"
                        if detail:reason+=f" ({detail})"
                        failures.append(reason);print(f"[RVIZ APPROACH] {s}: {reason}",flush=True)
                        continue
                    jt=answer.trajectory.joint_trajectory
                    if len(jt.joint_names)!=6 or set(jt.joint_names)!=set(model["joints"]) or not jt.points:
                        raise RuntimeError(f"{s}: invalid MoveGroup approach trajectory")
                    indices=[list(jt.joint_names).index(j) for j in model["joints"]]
                    if any(len(p.positions)!=6 for p in jt.points):raise RuntimeError("MoveGroup joint count mismatch")
                    raw=np.asarray([[p.positions[i] for i in indices] for p in jt.points],float)
                    try:
                        nodes,native=restore_movegroup_path(raw,start,goal,reverse,tolerance)
                    except ValueError as exc:
                        failures.append(f"{label}: {exc}");continue
                    if np.any(nodes<bounds[:,0]-1e-9) or np.any(nodes>bounds[:,1]+1e-9):
                        failures.append(f"{label}: joint path outside verified limits");continue
                    candidates=[]
                    # Reversed or extended paths are retimed from scratch.
                    # Every candidate, including the exact endpoint join,
                    # must pass the same dense collision validation as before.
                    if native and all(len(p.velocities)==6 for p in jt.points):
                        times=[p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in jt.points]
                        velocities=[[p.velocities[i] for i in indices] for p in jt.points]
                        try:candidates.append(("native timing",smooth_approach(nodes,start,goal,limits,bounds,times=times,velocities=velocities)))
                        except ValueError as exc:print(f"[RVIZ APPROACH] {s}: native timing rejected: {exc}",flush=True)
                    try:candidates.append(("continuous spline",smooth_approach(nodes,start,goal,limits,bounds)))
                    except ValueError as exc:print(f"[RVIZ APPROACH] {s}: smooth timing rejected: {exc}",flush=True)
                    candidates.append(("stop-to-stop fallback",approach_path(nodes,start,goal,limits)))
                    for name,plan in sorted(candidates,key=lambda item:item[1]["times"][-1]):
                        stop()
                        progress(f"{s}: checking initial approach ({label}, {name})")
                        try:samples=collision_samples(plan)
                        except ValueError:continue
                        if np.any(samples<bounds[:,0]-1e-9) or np.any(samples>bounds[:,1]+1e-9):continue
                        if any(guard.conflict(bases,{**held,s:q}) for q in samples):continue
                        if not all(collision_requests(node,scene,scene.valid_client,scene.request,samples,stop)):
                            scene.verify()
                            print(f"[RVIZ APPROACH] {s}: {label}: {name} collision rejected",flush=True)
                            continue
                        scene.verify();stop()
                        plans[s]=plan
                        held[s]=goal
                        print(f"[RVIZ APPROACH] {s}: {label}: {name}, {plan['times'][-1]:.3f}s, {len(samples)} collision checks passed",flush=True)
                        return
                    failures.append(f"{label}: no dynamically bounded path passed collision checks")
                raise ApproachPathUnavailable(f"{s}: all {len(MOVEGROUP_TRIALS)} MoveGroup searches rejected: "
                    +"; ".join(failures)+". See ~/.cache/auboi5/simulation/moveit.log for planner diagnostics.")
            # A serial path can be feasible in only one ordering. Each order
            # starts from the identical actual initial state and receives all
            # original live MoveGroup and dense collision checks.
            starts={s:np.asarray(request["starts"][s],float) for s in STATIONS}
            errors=[]
            order=None
            for trial in permutations(s for s in STATIONS if s in request["goals"]):
                stop()
                held={s:q.copy() for s,q in starts.items()}
                plans={}
                progress("Trying approach order: "+" → ".join(trial))
                try:
                    for s in trial:
                        plan_one(s,held,plans)
                    order=trial
                    break
                except ApproachUnavailable as exc:
                    stop()
                    errors.append(" → ".join(trial)+": "+str(exc))
                    progress(errors[-1])
            if order is None:
                raise RuntimeError("No collision-checked serial MoveGroup approach: "+"; ".join(errors))
            stop()
        finally:
            try:
                if scene is not None:scene.restore()
            finally:
                node.destroy_node()
                if rclpy.ok():rclpy.shutdown()
        stop()
        (directory/"approach-result.json").write_text(json.dumps(dict(
            plans=plans,order=list(order),scope=scope,request_id=request.get("request_id"),approach_sampled_collision_passed=True,
            combined_sampled_collision_passed=combined,sample_times=certified_times),allow_nan=False))

if __name__=="__main__":
    root=Path(sys.argv[1])
    try:run(root)
    except Exception as exc:
        (root/"approach-error.txt").write_text(str(exc))
        print(f"[RVIZ APPROACH] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
