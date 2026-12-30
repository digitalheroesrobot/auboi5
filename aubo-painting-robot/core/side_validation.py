"""Moving-side AT2 spline preflight and AT3 simulation scene checks for F."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from hashlib import sha256

from core import compute_backend
from Aubo_Full_Pose import join

MIN_MM=20.
JUMP=np.deg2rad(15.)


def clearance(path,frame,surface,stop):
    low,high=80.,150.
    openings=()
    if "flange_standoff_mm" in path:
        nominal=float(path["flange_standoff_mm"])
        if not np.isfinite(nominal) or nominal<50:
            raise ValueError("Circular flange requires a finite standoff of at least 50 mm")
        low,high=nominal-.25,nominal+.25
        openings=getattr(surface,"flange_openings",())
        from core.flange_openings import opening_depth
    local=(path["display_mm"]-1000*frame[:3,3])@frame[:3,:3]
    if path.get("hole_guide"):
        # The near-axial gun can point through an open bore. Check the
        # expanded solid assembly via gun_test, not a side-surface ray.
        nearest=np.empty(len(local))
        for i,p in enumerate(local):
            if i%64==0:stop()
            nearest[i]=surface.closest_point(p)[2]
        if not len(local) or not np.isfinite(nearest).all():
            raise ValueError("Invalid Hole CAD distance")
        too_close=nearest<MIN_MM if getattr(surface,"open_orbit",False) else nearest<=0
        path.update(nearest_cad_mm=nearest,too_close=too_close,too_far=np.zeros(len(local),bool),
                    bad_spray=np.zeros(len(local),bool),status="HOLE_GEOMETRY")
        path["met"]=bool(path["met"] and not too_close.any())
        return
    d=np.empty(len(local))
    ray=np.full(len(local),np.nan)
    crossed=np.zeros(len(local),bool)
    axes=None
    if "world_quat_xyzw" in path:
        axes=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]@frame[:3,:3]
    for i,p in enumerate(local):
        if i%64==0:stop()
        d[i]=surface.closest_point(p)[2]
        if axes is not None:
            hit=surface.first_hit(p,p+(high+.001)*axes[i])
            if hit is not None:
                normals=getattr(surface,"cavity_normals",None)
                if normals is not None and -axes[i]@normals[hit[1]]<.5:
                    continue
                ray[i]=np.linalg.norm(hit[0]-p)
            elif openings:
                depth=opening_depth(openings,p,axes[i],low,high)
                if depth is not None:
                    crossed[i]=True
                    ray[i]=depth
    if openings:
        path["opening_crossing"]=crossed
    path.update(spray_mm=ray,bad_spray=~np.isfinite(ray)|(ray<low-1e-7)|(ray>high+1e-7))
    if not len(d) or not np.isfinite(d).all():raise ValueError("Invalid CAD clearance")
    path.update(nearest_cad_mm=d,too_close=d<MIN_MM-1e-7,too_far=(d>high+1e-7)&~crossed,coverage_met=path["met"])
    path["met"]=bool(path["coverage_met"] and not path["bad_spray"].any() and not path["too_close"].any() and not path["too_far"].any())
    path["status"]=("PROXIMITY_REJECTED" if path["too_close"].any() else
                    "OUT_OF_RANGE" if path["too_far"].any() or path["bad_spray"].any() else
                    "PENDING_VALIDATION" if path["met"] else "BELOW_TARGET")


def gun_test(path,frame,surface,stop):
    local=(path["display_mm"]-1000*frame[:3,3])@frame[:3,:3]
    axes=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]@frame[:3,:3]
    blocked=np.zeros(len(local),bool)
    for i,(point,axis) in enumerate(zip(local,axes)):
        if i%32==0:stop()
        blocked[i]=surface.collides(point,axis)
        if i and (path.get("hole_guide") or hasattr(surface,"cavity_normals")) and not blocked[i]:
            from core.standard_special_patterns import HOLE_COLLISION_STEP_MM,HOLE_COLLISION_ANGLE_DEG
            angle=np.degrees(np.arccos(np.clip(axis@axes[i-1],-1.,1.)))
            steps=int(np.ceil(max(np.linalg.norm(point-local[i-1])/HOLE_COLLISION_STEP_MM,
                                  angle/HOLE_COLLISION_ANGLE_DEG)))
            for k in range(1,steps):
                stop()
                u=k/steps
                direction=axes[i-1]*(1-u)+axis*u
                if np.linalg.norm(direction)<1e-9 or surface.collides(
                        local[i-1]*(1-u)+point*u,direction/np.linalg.norm(direction)):
                    blocked[i]=True
                    break
    return blocked


def kinematics(path,base,model,stop,progress):
    from Aubo_Full_Pose import search
    if path.get("_atxx_metrics") is not None:
        path["_atxx_metrics"]["ik"]+=1
    positions=(path["world_mm"]/1000-base[:3,3])@base[:3,:3]
    rotations=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    if "time_s" in path and "joint_limits" in path:
        from Trajectory_Search import ranked
        routes=[q for q,_ in ranked(model,positions,rotations,path["time_s"],path["joint_limits"],stop)]
        if routes:
            hint=path.get("_atxx_hint")
            if hint is not None:
                routes.sort(key=lambda q: np.linalg.norm(q[[0,-1]]-hint[[0,-1]]))
            if "roll_family" in path:
                from core.side_roll_search import families
                routes.sort(key=lambda q: families(model,q[:1],stop)[0]!=path["roll_family"])
            return dict(ik_counts=np.full(len(positions),len(routes)),first_break=None,
                        jump_limit_deg=15.,continuous=True,joints_rad=routes[0],alternatives=routes[1:],
                        peak_step_deg=float(np.rad2deg(np.max(abs(np.diff(routes[0],axis=0))))))
    return search(model,positions,rotations,stop,progress,diagnostics=True)


def scene_check(scene,robot,frame,request,stop):
    """Run inside the locked simulation worker with the verified live model."""
    q=np.asarray(request["joints_rad"],float)
    x=np.asarray(request["origin_x_mm"],float)
    if (not len(q) or q.shape!=(len(x),6) or x.ndim!=1 or
            not np.isfinite(q).all() or not np.isfinite(x).all() or np.any(np.diff(x)<=0)):
        raise ValueError("Invalid F6 collision samples")
    import os
    from Aubo_Batch import SIZE,check_path
    early=request.get("early_reject") is True and os.environ.get("AUBO_AT3_COMPARE")!="1"
    order=np.arange(len(q))
    if early and len(q)>SIZE:
        # Include both ends and distribute the first batch across the entire clock.
        probe=np.linspace(0,len(q)-1,SIZE,dtype=int)
        rest=np.ones(len(q),bool)
        rest[probe]=False
        order=np.r_[probe,order[rest]]
    check=check_path if getattr(scene,"f_batch",None) is not None else _serial
    result=check(scene,robot,frame,q[order],x[order],stop,early=early)
    result["blocked"]=sorted(int(order[i]) for i in result["blocked"])
    if early and result["blocked"]:
        stop()
        i=result["blocked"][0]
        cause="wall"
        if scene.waypoint_wall_clear(q[i]):
            pose=frame.copy()
            pose[0,3]=x[i]/1000.
            scene.place(np.linalg.inv(robot)@pose)
            cause=getattr(scene,"collision_cause",lambda _: "unknown")(q[i])
        scene.verify()
        result.update(cause=cause,early_reject=result["checked"]<len(q))
        print(f"[F AT3] Rejected · {cause} · sample {i+1} · checked {result['checked']}/{len(q)}",flush=True)
    return result


def _serial(scene,robot,frame,q,x,stop,*,early):
    inv=np.linalg.inv(robot)
    blocked=[]
    for i,(angles,origin) in enumerate(zip(q,x)):
        stop()
        pose=frame.copy()
        pose[0,3]=origin/1000.
        scene.place(inv@pose)
        if not scene.waypoint_wall_clear(angles) or not scene.valid(angles):blocked.append(i)
        if early and blocked:break
        if (i+1)%100==0 or i+1==len(x):print(f"[F AT3 · 6-2] MoveIt {i+1}/{len(x)}",flush=True)
    scene.verify()
    return dict(executable=False,joint_names=scene.model["joints"],blocked=blocked,checked=i+1)


def saved_solution(raw,path,base,model,stop):
    """A saved joint vector is a candidate only after full pose agreement at every knot."""
    from Compute_Backend import batch_poses_cpu
    from core.side_motion import RESERVE_RAD
    q=np.asarray(raw)
    n=len(path["time_s"])
    if q.shape!=(n,6) or n<2 or q.dtype.kind not in "fiu":
        raise ValueError("expected six numeric joints at each knot")
    q=q.astype(float,copy=False)
    if (not np.isfinite(q).all() or np.any(q<model.lower+RESERVE_RAD)
            or np.any(q>model.upper-RESERVE_RAD)):
        raise ValueError("non-finite joints or insufficient joint reserve")
    peak=float(np.max(np.abs(np.diff(q,axis=0))))
    if peak>JUMP:
        raise ValueError(f"joint step {np.rad2deg(peak):.3f} deg")
    points,frames=batch_poses_cpu(model,q,stop)
    xyz=(np.asarray(path["world_mm"])/1000-base[:3,3])@base[:3,:3]
    target=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    error=np.linalg.norm(points-xyz,axis=1)
    rotation=np.linalg.norm(frames-target,axis=(1,2))
    if (not np.isfinite(error).all() or not np.isfinite(rotation).all()
            or error.max()>1e-6 or rotation.max()>1.5e-6):
        raise ValueError(f"FK mismatch · max {1000*error.max():.5f} mm · rotation matrix error {rotation.max():.3g}")
    return dict(saved_side_joints=True,continuous=True,first_break=None,
                ik_counts=np.ones(n,int),jump_limit_deg=15.,joints_rad=q,
                peak_step_deg=float(np.rad2deg(peak)))


def _validate(path,frame,base,surface,profile,vertices,faces,name,event,stop,progress,*,motion,solution=None,gun_contacts=None):
    from core.aubo_preview import load_model
    from core.aubo_atx import run_scan,validate_profile
    from Axial_IK import AxialIK
    from core.side_motion import conveyor,bounds,midpoints
    stages={f"6-{i}":None for i in range(1,10)}
    spray=np.asarray(path["spray_on"])
    stages["6-8"]=bool(spray.dtype==bool and spray.shape==np.shape(path["time_s"]) and spray.all())
    stages["6-1"]=bool(not path["bad_spray"].any() and not path["too_close"].any() and not path["too_far"].any())
    out=dict(executable=False,passed=False,stages=stages,scene="BLOCKED_NO_CONTINUOUS_IK",
             at2_passed=False,at3_samples=0)
    if gun_contacts is None:
        progress("[F 6-2] Checking gun against full moving CAD")
        gun_contacts=gun_test(path,frame,surface,stop)
    out["gun_collision"]=gun_contacts
    workspace=Path(__file__).resolve().parents[2]
    source="Optimized Side" if path.get("auto_side") else "Saved Side"
    try:
        stages["6-7"]=False
        out["conveyor_mm_s"]=conveyor(path,frame,motion)
        stages["6-7"]=True
        if not stages["6-8"]:
            out["scene"]="BLOCKED_BY_SPRAY_GAP"
            return out
        if not path["met"] or out["gun_collision"].any():
            out["scene"]="BLOCKED_BY_CAD"
            stages["6-2"]=False if out["gun_collision"].any() else None
            return out
        spec,_=load_model(workspace)
        model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
        from D1_Vertical import limits
        request=dict(path,joint_limits=limits(spec)) if path.get("rescheduled") else path
        if hasattr(event,"atxx_metrics"):
            request=dict(request,_atxx_metrics=event.atxx_metrics)
        if solution is not None and "_side_joints" in solution:
            generated=solution.get("generated")
            if generated:
                source="Optimized ATX"
            try:
                solution=saved_solution(solution["_side_joints"],path,base,model,stop)
                if generated:
                    solution["optimized_atx_joints"]=solution.pop("saved_side_joints")
            except (ValueError,TypeError,OverflowError) as exc:
                stop()
                progress(f"[F6] {source} joints rejected · {exc} · solving IK")
                solution=None
                if "_atxx_hint" in path and path.get("_atxx_failed"):
                    from core.atxx_saved import repair_joints
                    request["_atxx_metrics"]["ik"]+=1
                    solution=repair_joints(path["_atxx_hint"],path,base,model,stop)
                    if solution:
                        progress("[ATXX] Repaired local IK · validating complete spline and scene")
            else:
                progress(f"[F6] {source} FK passed at {len(path['time_s'])} knots · checking AT2–AT4")
        if solution is not None and "_failed_side" in solution:
            failed=solution["_failed_side"]
            solution=kinematics(request,base,model,stop,progress)
            if solution["continuous"]:
                routes=[solution["joints_rad"],*solution.get("alternatives",[])]
                routes=[q for q in routes if not np.allclose(q,failed["joints_rad"],rtol=0,atol=1e-10)]
                if not routes:
                    progress("[F6] No distinct IK branch on the saved clock")
                    return dict(failed,_no_alternative=True)
                solution=dict(solution,joints_rad=routes[0],alternatives=routes[1:],
                              peak_step_deg=float(np.rad2deg(np.max(abs(np.diff(routes[0],axis=0))))))
        out.update(solution if solution is not None else kinematics(request,base,model,stop,progress))
        stages["6-3"]=bool(np.all(out["ik_counts"]>0))
        stages["6-4"]=bool(out["continuous"] and out["peak_step_deg"]<=15.+1e-8)
        if not out["continuous"]:
            out["scene"]="INCOMPLETE_IK" if not stages["6-3"] else "BLOCKED_NO_CONTINUOUS_IK"
            return out
        poses=out["joints_rad"]
        origins=path["origin_x_mm"]
        if out["continuous"]:
            progress("[F AT2 · 6-5/6/7] Bounding joint spline on the configured conveyor clock")
            choices=[poses,*out.pop("alternatives",[])]
            pending=[]
            unique=set()
            for q in choices:
                stop()
                spline,report=bounds(path["time_s"],q,model,spec)
                if report["position_ok"] and report["dynamics_ok"]:
                    # Constant 2π offsets have identical geometry. Only merge
                    # them after checking each physical joint representation.
                    key=np.round(np.r_[np.sin(q[0]),np.cos(q[0])],9)
                    token=(tuple(key),sha256(np.round(np.diff(q,axis=0),9).tobytes()).digest())
                    if token not in unique:
                        unique.add(token)
                        pending.append(q)
            poses=pending.pop(0) if pending else poses
            out.update(joints_rad=poses,_pending=pending,
                       peak_step_deg=float(np.rad2deg(np.max(abs(np.diff(poses,axis=0))))))
            spline,report=bounds(path["time_s"],poses,model,spec)
            out.update(report)
            stages["6-5"]=report["position_ok"]
            stages["6-6"]=report["dynamics_ok"]
            if not all(stages[k] for k in ("6-5","6-6")):
                out["scene"]="BLOCKED_BY_SPLINE"
                return out
            mid=midpoints(path,spline,model,base,frame,stop)
            if "flange_standoff_mm" in path:
                mid["flange_standoff_mm"]=path["flange_standoff_mm"]
            if path.get("hole_guide"):mid["hole_guide"]=True
            clearance(mid,frame,surface,stop)
            stages["6-1"]=stages["6-1"] and mid["met"]
            out["bad_distance_intervals"]=np.flatnonzero(mid["bad_spray"]|mid["too_close"]|mid["too_far"])
            out["gun_intervals"]=np.flatnonzero(gun_test(mid,frame,surface,stop))
            samples=np.empty((2*len(poses)-1,7))
            samples[::2]=np.c_[poses,origins]
            samples[1::2]=np.c_[mid["joints_rad"],mid["origin_x_mm"]]
            poses,origins=samples[:,:6],samples[:,6]
        out["at2_passed"]=all(stages[k] is True for k in ("6-1","6-3","6-4","6-5","6-6","6-7"))
        validate_profile(profile)
        if not out["at2_passed"] or len(out.get("gun_intervals",[])):
            out["scene"]="BLOCKED_BEFORE_AT3"
            if len(out.get("gun_intervals",[])):
                stages["6-2"]=False
            return out
        progress(f"[F AT2] PASS · {len(path['time_s'])} continuous joints on the selected conveyor clock")
        progress(f"[F AT3] Checking {len(poses)} moving-scene samples")
        from auboi5_painting_moveit.tcp import model_identity
        payload=dict(early_reject=True,joints_rad=poses.tolist(),origin_x_mm=origins.tolist())
        req=dict(product=frame.tolist(),robot=base.tolist(),robot_name=name,side_six=payload)
        result=run_scan(req,vertices,faces,workspace/"reachability",event,progress)
        checked=result["checked"]
        partial=result.get("early_reject",False)
        if (type(checked) is not int or not 0<checked<=len(poses)
                or (checked<len(poses)) != bool(partial)
                or (partial and not result["blocked"])
                or result["robot_model_sha256"]!=model_identity(spec)):
            raise RuntimeError("Incomplete or stale collision analysis")
        stop()
        out.update(robot_model_sha256=result["robot_model_sha256"],
                   workplace_sha256=result.get("workplace_sha256"))
        out.update(checked_samples=checked,total_samples=len(poses),
                   early_reject=partial,collision_cause=result.get("cause","unknown"))
        if result.get("proposal_only"):
            raise RuntimeError("Wrist probes cannot certify a continuous AT3 path")
        hits=result["blocked"]
        if not isinstance(hits,list) or any(type(i)!=int or not 0<=i<len(poses) for i in hits):
            raise ValueError("Invalid collision report")
        if hits:
            first=min(hits)
            progress(f"[F AT3] REJECT · {checked}/{len(poses)} checked, {len(hits)} blocked "
                     f"· sample {first+1}, X {origins[first]:.2f} mm · {out['collision_cause']} · AT4 skipped")
        out["robot_collision"]=[i//2 for i in hits if i%2==0] if out["continuous"] else hits
        out["robot_intervals"]=[i//2 for i in hits if i%2] if out["continuous"] else []
        stages["6-2"]=bool(out["continuous"] and not hits and not out["gun_collision"].any()
                           and not len(out["gun_intervals"]))
        out["scene"]="COLLISION" if result["blocked"] else "CLEAR_AT_SAMPLES"
        if not out["continuous"]:out["scene"]="INDEPENDENT_ONLY_"+out["scene"]
        if out["at2_passed"] and stages["6-2"]:
            out["at3_samples"]=len(poses)
            progress(f"[F AT3] PASS · {len(poses)} knots and midpoints clear")
        out["passed"]=bool(out["at3_samples"])
    except (ImportError,ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        stop()
        progress(f"[F6] Validation unavailable · {exc}")
        out.update(scene="UNAVAILABLE",error=str(exc))
    return out


def validate(path,frame,base,surface,profile,vertices,faces,name,event,stop,progress,*,motion,finalize=None):
    """Try each eligible IK branch through the requested final validation."""
    proposed=path.pop("_atx_joints",None)
    raw=path.pop("_side_joints",None)
    generated=raw is None and proposed is not None
    if generated:
        raw=proposed
    solution={"_side_joints":raw,"generated":generated} if raw is not None else None
    budget=8
    final_rejection=None
    # Only the identical TCP knots within this one call share the gun/CAD
    # query. Each branch still checks its own spline, midpoints and scene.
    gun_contacts=None
    history=[]
    for attempt in range(9):
        if attempt>=budget:
            break
        stop()
        out=_validate(path,frame,base,surface,profile,vertices,faces,name,event,stop,progress,
                      motion=motion,solution=solution,gun_contacts=gun_contacts)
        gun_contacts=out.get("gun_collision")
        if out.pop("_no_alternative",False):
            return out
        pending=out.pop("_pending",[])
        out["branches_checked"]=attempt+1
        history.append(dict(cause=out.get("collision_cause"),checked=out.get("checked_samples"),
                            total=out.get("total_samples"),branch=attempt+1,scene=out["scene"],at2=out["at2_passed"],
                            knots=len(out.get("robot_collision",[])),
                            intervals=len(out.get("robot_intervals",[]))))
        out["branch_history"]=history
        if out["passed"]:
            if finalize is None:
                return out
            try:
                out["_at4"]=finalize(out)
            except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
                stop()
                out.update(passed=False,replay_error=str(exc))
                out["stages"]["6-9"]=False
                history[-1]["at4_error"]=str(exc)
                final_rejection=out
                progress("[F AT4] REJECT · "+str(exc))
            else:
                stop()
                out["stages"]["6-9"]=True
                progress("[F AT4] PASS · replay verified")
                return out
        if ((out.get("saved_side_joints") or out.get("optimized_atx_joints")) and out["scene"]!="UNAVAILABLE"
                and not out["gun_collision"].any() and path["met"]):
            budget=9  # The saved trial must not consume a normal IK branch.
            history[-1]["optimized_atx_joints" if generated else "saved_side_joints"]=True
            reason=out.get("replay_error") or out.get("collision_cause") or out["scene"]
            source="Optimized Side" if path.get("auto_side") else "Saved Side"
            if generated:
                source="Optimized ATX"
            progress(f"[F6] {source} validation failed · {reason} · solving alternative IK")
            solution={"_failed_side":out}
            continue
        if (not pending or out["scene"]=="UNAVAILABLE"
                or out["gun_collision"].any() or not path["met"]):
            break
        if attempt+1<budget:
            progress(f"[F] Trying IK branch {attempt+2} on the same conveyor clock")
        prioritize(pending,out)
        solution=dict(continuous=True,first_break=None,ik_counts=out["ik_counts"],
                      joints_rad=pending[0],alternatives=pending[1:],peak_step_deg=out["peak_step_deg"])
    if final_rejection is not None:
        return dict(final_rejection,branches_checked=out["branches_checked"])
    return out


def prioritize(pending,out):
    """Try a different posture at the failed knot without dropping any branches."""
    cause=out.get("collision_cause")
    if len(pending)<2 or cause not in ("wall","peer","self","product"):
        return
    hits=list(out.get("robot_collision",[]))+list(out.get("robot_intervals",[]))
    if not hits:return
    i=min(hits)
    axes={"wall":[0,1],"peer":[0,1,2],"self":[2,3,4],"product":[3,4]}[cause]
    previous=out["joints_rad"][i,axes]
    pending.sort(key=lambda route:np.linalg.norm(np.sin((route[i,axes]-previous)/2)),reverse=True)
