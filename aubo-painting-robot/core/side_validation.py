"""F6-1 through 6-7. Diagnostic only, no command generation."""
from pathlib import Path
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

MIN_MM=20.
JUMP=np.deg2rad(15.)


def clearance(path,frame,surface,stop):
    local=(path["display_mm"]-1000*frame[:3,3])@frame[:3,:3]
    d=np.empty(len(local))
    ray=np.full(len(local),np.nan)
    axes=None
    if "world_quat_xyzw" in path:
        axes=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]@frame[:3,:3]
    for i,p in enumerate(local):
        if i%64==0:stop()
        d[i]=surface.closest_point(p)[2]
        if axes is not None:
            hit=surface.first_hit(p,p+150.001*axes[i])
            if hit is not None:ray[i]=np.linalg.norm(hit[0]-p)
    path.update(spray_mm=ray,bad_spray=~np.isfinite(ray)|(ray<80.-1e-7)|(ray>150.+1e-7))
    if not len(d) or not np.isfinite(d).all():raise ValueError("Invalid CAD clearance")
    path.update(nearest_cad_mm=d,too_close=d<MIN_MM-1e-7,too_far=d>150.+1e-7,coverage_met=path["met"])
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
    return blocked


def solutions(model,geometry,p,r,stop):
    from Aubo_Axial_Analytic import axial_branches,TURN
    from Compute_Backend import batch_fk_cpu
    seeds=axial_branches(model,p,r,geometry,0.)
    if not len(seeds):return np.empty((0,6))
    q=np.array(seeds)
    _,actual,*_=batch_fk_cpu(model,q,stop)
    delta=actual.transpose(0,2,1)@r
    q[:,5]=np.arctan2(delta[:,1,0],delta[:,0,0])
    xyz,actual,*_=batch_fk_cpu(model,q,stop)
    good=(np.linalg.norm(xyz-p,axis=1)<=1e-6)&(np.max(abs(actual-r),axis=(1,2))<=1e-6)
    rows=[]
    for seed in q[good]:
        lo=np.ceil((model.lower-seed)/TURN).astype(int)
        hi=np.floor((model.upper-seed)/TURN).astype(int)
        shifts=list(product(*(range(a,b+1) for a,b in zip(lo,hi))))
        if shifts:rows.append(seed+TURN*np.asarray(shifts))
    return np.vstack(rows) if rows else np.empty((0,6))


def join(prev,current):
    # Keep a predecessor for every reachable physical representation.
    # Never wrap a large physical joint move into a short angular difference.
    d,idx=cKDTree(prev).query(current,p=np.inf,distance_upper_bound=JUMP+1e-10)
    ok=np.isfinite(d)
    return current[ok],idx[ok]


def kinematics(path,base,model,stop,progress):
    from Aubo_Axial_Analytic import dimensions
    from core.side_tool import solver_frame,wrist_pose
    from Compute_Backend import batch_fk_cpu
    wrist,tool=solver_frame(model)
    geometry=dimensions(wrist)
    if geometry is None:raise ValueError("Unsupported axial model")
    positions=(path["world_mm"]/1000-base[:3,3])@base[:3,:3]
    rotations=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    counts=np.zeros(len(positions),int)
    independent=[]
    history=[]
    failure=None
    for i,(p,r) in enumerate(zip(positions,rotations)):
        stop()
        if i%250==0:progress(f"[F 6-3/4] IK {i}/{len(positions)}")
        wp,wr=wrist_pose(p,r,tool)
        q=solutions(wrist,geometry,wp,wr,stop)
        if tool is not None and len(q):
            xyz,actual,*_=batch_fk_cpu(model,q,stop)
            q=q[(np.linalg.norm(xyz-p,axis=1)<=1e-6)
                &(np.max(abs(actual-r),axis=(1,2))<=1e-6)]
        counts[i]=len(q)
        if len(q):
            independent.append(q[np.argmin(np.linalg.norm(q-model.center,axis=1))])
        if failure is not None:continue
        links=None
        if i and len(q):q,links=join(history[-1][0],q)
        if not len(q):
            failure=i
            continue
        history.append((q,links))
    out=dict(ik_counts=counts,first_break=failure,jump_limit_deg=15.,continuous=False)
    if failure is not None and len(independent)==len(positions):
        out["diagnostic_poses"]=np.asarray(independent)
    if failure is None and history:
        j=int(np.argmin(np.linalg.norm(history[-1][0]-model.center,axis=1)))
        route=[]
        for q,links in reversed(history):
            route.append(q[j])
            if links is not None:j=int(links[j])
        route=np.asarray(route[::-1])
        out.update(continuous=True,joints_rad=route,
                   peak_step_deg=float(np.rad2deg(np.max(abs(np.diff(route,axis=0)),initial=0.))))
    return out


def scene_check(scene,robot,frame,request,stop):
    """Run inside the locked simulation worker with the verified live model."""
    q=np.asarray(request["joints_rad"],float)
    x=np.asarray(request["origin_x_mm"],float)
    if (not len(q) or q.shape!=(len(x),6) or x.ndim!=1 or
            not np.isfinite(q).all() or not np.isfinite(x).all() or np.any(np.diff(x)<=0)):
        raise ValueError("Invalid F6 collision samples")
    inv=np.linalg.inv(robot)
    blocked=[]
    for i,(angles,origin) in enumerate(zip(q,x)):
        stop()
        pose=frame.copy()
        pose[0,3]=origin/1000.
        scene.place(inv@pose)
        if not scene.waypoint_wall_clear(angles) or not scene.valid(angles):blocked.append(i)
        if i%100==0:print(f"[F 6-2] MoveIt {i}/{len(x)}",flush=True)
    scene.verify()
    return dict(executable=False,joint_names=scene.model["joints"],blocked=blocked,checked=len(q))


def validate(path,frame,base,surface,profile,vertices,faces,name,event,stop,progress,*,motion):
    from core.aubo_preview import load_model
    from core.aubo_atx import run_scan,validate_profile
    from Axial_IK import AxialIK
    from core.side_motion import conveyor,bounds,midpoints
    stages={f"6-{i}":None for i in range(1,8)}
    stages["6-1"]=bool(not path["bad_spray"].any() and not path["too_close"].any() and not path["too_far"].any())
    out=dict(executable=False,passed=False,stages=stages,scene="BLOCKED_NO_CONTINUOUS_IK")
    progress("[F 6-2] Checking gun against full moving CAD")
    out["gun_collision"]=gun_test(path,frame,surface,stop)
    workspace=Path(__file__).resolve().parents[2]
    try:
        stages["6-7"]=False
        out["conveyor_mm_s"]=conveyor(path,frame,motion)
        stages["6-7"]=True
        spec,_=load_model(workspace)
        model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
        out.update(kinematics(path,base,model,stop,progress))
        stages["6-3"]=bool(np.all(out["ik_counts"]>0))
        stages["6-4"]=bool(out["continuous"] and out["peak_step_deg"]<=15.+1e-8)
        if not out["continuous"] and "diagnostic_poses" not in out:
            out["scene"]="INCOMPLETE_IK"
            return out
        poses=out["joints_rad"] if out["continuous"] else out["diagnostic_poses"]
        origins=path["origin_x_mm"]
        if out["continuous"]:
            progress("[F 6-5/6/7] Bounding joint spline on the configured conveyor clock")
            spline,report=bounds(path["time_s"],poses,model,spec)
            out.update(report)
            stages["6-5"]=report["position_ok"]
            stages["6-6"]=report["dynamics_ok"]
            mid=midpoints(path,spline,model,base,frame,stop)
            clearance(mid,frame,surface,stop)
            stages["6-1"]=stages["6-1"] and mid["met"]
            out["bad_distance_intervals"]=np.flatnonzero(mid["bad_spray"]|mid["too_close"]|mid["too_far"])
            out["gun_intervals"]=np.flatnonzero(gun_test(mid,frame,surface,stop))
            samples=np.empty((2*len(poses)-1,7))
            samples[::2]=np.c_[poses,origins]
            samples[1::2]=np.c_[mid["joints_rad"],mid["origin_x_mm"]]
            poses,origins=samples[:,:6],samples[:,6]
        validate_profile(profile)
        from auboi5_painting_moveit.tcp import model_identity
        payload=dict(joints_rad=poses.tolist(),origin_x_mm=origins.tolist())
        req=dict(product=frame.tolist(),robot=base.tolist(),robot_name=name,side_six=payload)
        result=run_scan(req,vertices,faces,workspace/"reachability",event,progress)
        if result["checked"]!=len(poses) or result["robot_model_sha256"]!=model_identity(spec):
            raise RuntimeError("Incomplete or stale collision analysis")
        stop()
        hits=result["blocked"]
        if not isinstance(hits,list) or any(type(i)!=int or not 0<=i<len(poses) for i in hits):
            raise ValueError("Invalid collision report")
        out["robot_collision"]=[i//2 for i in hits if i%2==0] if out["continuous"] else hits
        out["robot_intervals"]=[i//2 for i in hits if i%2] if out["continuous"] else []
        stages["6-2"]=bool(out["continuous"] and not hits and not out["gun_collision"].any()
                           and not len(out["gun_intervals"]))
        out["scene"]="COLLISION" if result["blocked"] else "CLEAR_AT_SAMPLES"
        if not out["continuous"]:out["scene"]="INDEPENDENT_ONLY_"+out["scene"]
        out["passed"]=bool(path["met"] and all(stages.values()))
    except (ImportError,ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        stop()
        out.update(scene="UNAVAILABLE",error=str(exc))
    return out
