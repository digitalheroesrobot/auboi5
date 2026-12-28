"""Conveyor-aware side-only AT2 pose preflight. Never an execution plan.

Every original source row is solved at its scheduled product station and
checked against the live simulation scene. AT4 must independently certify
the continuous motion, dynamics, surface corridor and dense collisions.
"""
from Compute_Backend import batch_fk_cpu
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from Side_Surface_Recovery import exact_side_candidates
from Painting_Timing import PlanRejected
from Painting_Plan import model_signature

STATUS="MOVING_SIDE_POSE_PREFLIGHT"

def source_clock(poses,window,speed,*,rows=None,maximum_speed=.350):
    p=np.asarray(poses,float)
    if p.ndim!=2 or p.shape[1]!=7 or not 2<=len(p)<=2048 or not np.isfinite(p).all():
        raise PlanRejected("Invalid moving side source poses")
    ds=np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1)
    if (not np.isfinite([window,speed]).all() or min(window,speed)<=0
            or np.any(ds<=1e-8) or not np.isclose(ds.sum()/window,speed,rtol=1e-6,atol=1e-8)):
        raise PlanRejected("Moving side source length does not match immutable ATX timing")
    if rows is not None and any("_atx_side_robot_first" in r or "_atx_side_conveyor_clock" in r or "_atx_side_source_time_s" in r or "_atx_side_robot_first_seed_rad" in r for r in rows):
        if len(rows)!=len(p) or not (all(r.get("_atx_side_robot_first") is True for r in rows) or all(r.get("_atx_side_conveyor_clock") is True for r in rows)):
            raise PlanRejected("Incomplete robot-first side clock provenance")
        try:
            t=np.asarray([r["_atx_side_source_time_s"] for r in rows],float)
        except (KeyError,TypeError,ValueError) as exc:
            raise PlanRejected("Invalid robot-first side clock") from exc
        cap=min(.350,float(maximum_speed))
        if (t.shape!=(len(p),) or not np.isfinite(t).all() or t[0]!=0. or
                abs(t[-1]-window)>1e-8 or np.any(np.diff(t)<=0.) or
                not 0.<cap<=.350 or np.any(ds/np.diff(t)>cap+1e-8)):
            raise PlanRejected("Robot-first side arrivals violate selected window or TCP speed cap")
        return t
    return np.r_[0.,np.cumsum(ds)]/ds.sum()*window

def eligible(rows):
    return (4<=len(rows)<=2048 and rows[0].get("_atx_side_source_group") is not None
        and all(r.get("_atx_side_source_group")==rows[0]["_atx_side_source_group"]
                and r.get("_atx_side_baseline_first") is True
                and r.get("_atx_calculated_speed") is True
                and r.get("spray_on",True) and int(r.get("_repeat_count",1))==1
                and not r.get("_hole_route") and r.get("surface_point_source") in
                ("PICKED_SURFACE","SIDE_SPRAY_ON_CONNECTOR","VISIBLE_SIDE_SURFACE")
                for r in rows)
        and len({(r.get("group_id"),r.get("stroke_id")) for r in rows})==1)

def solve_moving(model,poses,clock,axis,conveyor,initial,velocity,acceleration,
                 roll,stop,valid,*,budget=None,start_x=None,preferred=None):
    poses=np.asarray(poses,float);clock=np.asarray(clock,float)
    moving=poses.copy();moving[:,:3]+=clock[:,None]*conveyor*np.asarray(axis)
    targets=[SimpleNamespace(row_index=i+1,**dict(zip("x y z qx qy qz qw".split(),p)))
             for i,p in enumerate(moving)]
    # Predictor speed is a numerical search heuristic only. Source clock
    # remains in product coordinates; no timing is changed by the IK search.
    world_length=np.linalg.norm(np.diff(moving[:,:3],axis=0),axis=1).sum()
    search_speed=max(world_length/clock[-1],1e-6)
    six_axis=len(initial)==6
    if budget is None:
        budget=max(65.,min(210.,len(targets)*.50)) if six_axis else 65.
    diagnostics={}
    branches=0
    best_checked=0
    rejected=[]
    # Check each complete path immediately. Large strokes must not exhaust
    # the IK budget generating unused candidates before MoveIt is consulted.
    def candidates():
        # ATX robot-first joint values are only a seed. Recheck every pose,
        # limit, continuity and permitted roll before the unchanged live
        # collision/state-validity loop; fall back to regular IK if rejected.
        if preferred is not None and six_axis:
            try:q=np.asarray(preferred,float)
            except (ValueError,TypeError):q=np.empty((0,6))
            if (q.shape==(len(moving),6) and np.isfinite(q).all()
                    and np.all(q>=model.lower) and np.all(q<=model.upper)
                    and np.max(np.abs(np.diff(q,axis=0)))<=.26+1e-9):
                path=[]
                from Waypoint_Alternatives import axial_roll_deg
                rotations=Rotation.from_quat(moving[:,3:]).as_matrix()
                points,actual_rotations,*_=batch_fk_cpu(model,q,stop)
                for j,p,r,actual,orientation in zip(q,moving[:,:3],rotations,points,actual_rotations):
                    stop()
                    ep=float(np.linalg.norm(actual-p));ea=float(np.linalg.norm(orientation[:,2]-r[:,2]))
                    roll_error=float(axial_roll_deg(r,orientation))
                    if ep>1e-5 or ea>1e-4 or abs(roll_error)>roll+1e-6:break
                    path.append((j,roll_error,ep,ea))
                if len(path)==len(moving):yield path
        # The verified coaxial AUBO chain admits a finite geometric branch
        # enumeration. Test those exact candidates before generic numerical IK.
        if six_axis:
            from Trajectory_Search import proposals
            for branch in proposals(model,moving[:,:3],Rotation.from_quat(moving[:,3:]).as_matrix(),
                                    clock,(velocity,acceleration),stop):
                if np.max(abs(np.diff(branch,axis=0)))<=.26+1e-9:
                    yield [(j,0.,0.,0.) for j in branch]
            from Aubo_Axial_Analytic import candidates as analytic
            yield from analytic(model,moving,clock,initial,velocity,.26,roll,stop,
                                diagnostics=diagnostics)
        yield from exact_side_candidates(model,targets,None,initial,velocity,acceleration,
            search_speed,roll,.26,stop,budget=budget,source_times=clock,
            seed_count=20 if six_axis else 6,max_paths=8 if six_axis else 4,
            diagnostics=diagnostics,pause_budget_on_yield=True,continuity_recovery=six_axis)
    for path in candidates():
        stop()
        branches+=1
        q=np.asarray([s[0] for s in path])
        checked=0
        for i,(t,j) in enumerate(zip(clock,q)):
            stop()
            try:
                if not valid(i,float(t),j):
                    raise PlanRejected("MoveIt collision/state validity rejected")
            except PlanRejected as exc:
                where=f"row {i+1}/{len(targets)}, t={t:.3f}s"
                if start_x is not None:
                    where+=f", World X={start_x+t*conveyor:.6f}m"
                rejected.append(f"branch {branches}: {where}: {exc}")
                break
            checked+=1
        best_checked=max(best_checked,checked)
        if checked==len(targets):
            return q
    reason=(f"Moving side preflight failed: {branches} complete IK branches, "
            f"best numerical continuation {diagnostics.get('best_knots',0)}/{len(targets)} knots, "
            f"best collision-checked prefix {best_checked}/{len(targets)}; "
            f"{diagnostics.get('starts',0)} seed attempts")
    if six_axis:
        reason+=f"; analytic continuation {diagnostics.get('analytic_knots',0)}/{len(targets)}, analytic branches {diagnostics.get('analytic_branches',0)}"
        reason+=f"; forward/reverse partials {diagnostics.get('best_forward',0)}/{diagnostics.get('best_reverse',0)}, local recoveries {diagnostics.get('local_recoveries',0)}, joined branches {diagnostics.get('joined_branches',0)}"
    if diagnostics.get("best_failure_row"):
        row=diagnostics["best_failure_row"]
        reason+=f"; longest continuation blocked at row {row}/{len(targets)} ({diagnostics['best_failure_direction']})"
        if start_x is not None:reason+=f", World X={start_x+clock[row-1]*conveyor:.6f}m"
    if diagnostics.get("budget_exhausted"):reason+="; numerical search budget exhausted"
    if diagnostics.get("rejections"):
        reason+="; IK rejection counts: "+", ".join(f"{k}={v}" for k,v in diagnostics["rejections"].items())
        reason+=f"; last numerical rejection row {diagnostics.get('last_row')}"
    if rejected:
        reason+="; "+" | ".join(rejected)
    raise PlanRejected(reason+"; original rows retained, no job exported")


def preflight(session,request,stop=lambda:None):
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    from moveit_msgs.srv import GetStateValidity
    from Reachability_Search import LEFT_JOINTS,TCP_LINK,GROUP_NAME,set_left_positions,ANALYSIS_ROBOT
    from Axial_IK import AxialIK
    from Painting_Limits import LIMIT_KEYS,resolve_joint_limits
    from AT4_Planner import atx_timing,side_corridor,check_side_corridor,surface_check
    rows=request["rows"];settings=request["settings"];x=float(request["x"])
    if not eligible(rows) or request["robot"]!=ANALYSIS_ROBOT:
        raise PlanRejected("Moving side AT2 requires one explicit exterior continuous baseline group")
    transform=np.asarray(request["transform"],float)
    axis=np.asarray(settings["axis"],float)
    timing=atx_timing(rows,x,settings)
    if not np.isclose(timing["window"],timing["nominal"],atol=1e-8,rtol=0):
        raise PlanRejected("Moving side AT2 requires the complete selected window")
    expected=session.base.copy();expected[:3,3]+=axis*(x-settings["current_x"])
    if not np.allclose(transform,expected,atol=1e-8,rtol=0):
        raise PlanRejected("Moving side transform mismatch")
    rot=transform[:3,:3]
    local=np.asarray([r["nozzle_point_product"] for r in rows],float)*settings["scale"]
    rotations=rot@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()
    poses=np.c_[local@rot.T+transform[:3,3],Rotation.from_matrix(rotations).as_quat()]
    clock=source_clock(poses,timing["window"],timing["speed"],rows=rows,maximum_speed=settings["paint_speed"])
    corridor=side_corridor(rows,transform,x,axis)
    description=session.read_description("move_group")
    model=AxialIK(description,session.frame,TCP_LINK,LEFT_JOINTS)
    signature=model_signature(model)
    params=session.node.create_client(GetParameters,session.namespace+"/move_group/get_parameters")
    validity=session.node.create_client(GetStateValidity,session.namespace+"/check_state_validity")
    try:
        req=GetParameters.Request();req.names=[f"robot_description_planning.joint_limits.{j}.{k}" for j in LEFT_JOINTS for k in LIMIT_KEYS]
        v,a,_,_=resolve_joint_limits(model,session.call(params,req).values,ParameterType,1.,1.)
        section=dict(poses=poses,internal_bore=False)
        footprint_mesh=None
        if any("_electrostatic_footprint" in r for r in rows):
            from Electrostatic_Pose import FootprintMesh
            footprint_mesh=FootprintMesh(session.vertices,session.faces)
        check=surface_check(section,rows,transform,settings["scale"],settings["nominal_mm"],
                            request["tilt"],model,stop,footprint_mesh=footprint_mesh)
        session.place(transform)
        def valid(i,t,q):
            stop()
            p,r,*_=model.fk(q)
            relative=p-axis*settings["conveyor"]*t
            # Check the original surface witnesses before asking MoveIt.
            check(min(i,len(rows)-2),float(i==len(rows)-1),q,relative,r)
            check_side_corridor(p,axis,corridor)
            placed=transform.copy();placed[:3,3]+=axis*settings["conveyor"]*t
            session.place(placed)
            query=GetStateValidity.Request();query.group_name="" if getattr(session,"model",{}).get("tip")=="sprayer_tcp" else GROUP_NAME
            query.robot_state=set_left_positions(session.original.robot_state,q.tolist())
            good=session.call(validity,query).valid
            session.verify()
            return bool(good)
        try:
            q=solve_moving(model,poses,clock,axis,settings["conveyor"],session.arm,v,a,
                           request["roll"],stop,valid,start_x=x,
                           preferred=[r.get("_atx_side_robot_first_seed_rad") for r in rows]
                           if all(r.get("_atx_side_robot_first") is True or
                                  (r.get("_atx_side_conveyor_clock") is True and
                                   "_atx_side_robot_first_seed_rad" in r) for r in rows) else None)
        except PlanRejected as exc:
            # Exact model, timing and targets make the failed numerical IK
            # case reproducible without copying the CAD or starting ROS.
            from AT2_Side_Diagnostics import save_failure
            try:
                capture=save_failure(request,description,session.frame,TCP_LINK,
                    LEFT_JOINTS,signature,poses,clock,session.arm,v,a,str(exc))
            except (OSError,ValueError,TypeError) as error:
                raise PlanRejected(f"{exc}; AT2 diagnostic save failed: {error}") from exc
            raise PlanRejected(f"{exc}; AT2 diagnostic saved to {capture}") from exc
        # Keep original TCP and spray axis. Use actual free axial rolls as
        # AT4's warm-start orientation, not a fabricated stationary solution.
        poses[:,3:]=Rotation.from_matrix(batch_fk_cpu(model,q,stop)[1]).as_quat()
        session.place(transform);session.verify()
        return dict(status=STATUS,robot=ANALYSIS_ROBOT,frame=session.frame,joint_names=list(LEFT_JOINTS),
             model_signature=signature,world_x_m=x,at2_speed_range_mm_s=[timing["speed"]*1000]*2,
             atx_target_speed_mm_s=timing["speed"]*1000,
             sections=[dict(section=1,source_rows=list(range(1,len(rows)+1)),poses=poses.tolist(),
                internal_bore=False,painting_speed_mm_s=timing["speed"]*1000,
                moving_source_times_s=clock.tolist(),moving_seed_rad=q.tolist(),
                timing=dict(duration_s=timing["window"],profile=STATUS))])
    finally:
        session.node.destroy_client(params);session.node.destroy_client(validity)
        # Parent scene is returned to the selected station even after rejection.
        session.place(transform)
