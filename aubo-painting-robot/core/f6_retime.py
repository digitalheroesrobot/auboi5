"""Local time scaling of F6 simulation paths. No controller authorization."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation
from Trajectory_Search import ranked,spline_bounds,demand
from core.side_motion import RESERVE_RAD,conveyor


def interval_floor(path,speed,maximum):
    """Minimum seconds per interval for both product and world TCP chords."""
    delta=np.diff(path["display_mm"],axis=0)
    length=np.linalg.norm(delta,axis=1)
    if not 0<speed<maximum:raise ValueError("Invalid conveyor or speed cap")
    # |delta + [speed*dt,0,0]| <= maximum*dt
    a=maximum**2-speed**2
    b=delta[:,0]*speed
    return np.maximum(length/maximum,(b+np.sqrt(b*b+a*length**2))/a)


def scales(t,q,limits,floor):
    """Propagate acceleration headroom both ways along the reference spline."""
    dt=np.diff(t)
    spline=CubicSpline(t,q,bc_type="natural")
    v=np.abs(spline(t,1))/limits[0]
    acc=np.abs(spline(t,2))/limits[1]
    # u is squared clock rate. q''new = q''*u + q'*du/2.
    load=np.maximum(v.max(axis=1)**2,acc.max(axis=1))
    cap=np.minimum(9.,.95/np.maximum(load,1e-12))
    bound=(dt/np.maximum(floor,1e-12))**2
    cap[:-1]=np.minimum(cap[:-1],bound)
    cap[1:]=np.minimum(cap[1:],bound)
    u=np.maximum(cap,1.)
    dv=np.abs(spline(t,1))/limits[1]
    for indices,direction in ((range(len(dt)),1),(range(len(dt)-1,-1,-1),-1)):
        for i in indices:
            j,k=(i,i+1) if direction==1 else (i+1,i)
            if u[k]<=u[j]:continue
            margin=np.maximum(0.,.98-acc[j]*u[j])
            step=2*dt[i]*np.min(margin/np.maximum(dv[j],1e-9))
            u[k]=min(u[k],u[j]+step)
    rate=np.sqrt(np.minimum(u[:-1],u[1:]))
    radius=max(1,min(24,int(.035/np.median(dt))))
    rate=gaussian_filter1d(minimum_filter1d(rate,size=2*radius+1),radius)
    return np.minimum(1.,np.maximum(1/rate,floor/dt))


def retime(path,dt,speed,anchor):
    old=np.asarray(path["time_s"])
    elapsed=np.r_[0.,np.cumsum(dt)]
    start=old[0]+anchor*(old[-1]-old[0]-elapsed[-1])
    t=start+elapsed
    shift=(t-old)*speed
    world=path["world_mm"].copy()
    world[:,0]+=shift
    return dict(path,time_s=t,origin_x_mm=path["origin_x_mm"]+shift,world_mm=world,
                rescheduled=True,executable=False)


def proposals(path,report,frame,base,model,limits,motion,maximum,stop):
    speed=conveyor(path,frame,motion)
    old=path["time_s"]
    dt=np.diff(old)
    floor=interval_floor(path,speed,min(350.,maximum))
    if np.any(floor>dt+1e-8):return
    factors=scales(old,report["joints_rad"],limits,floor)
    target=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    accepted=[]
    from core.f6_envelope import balanced_shift
    anchors=[(.5,1.),(0.,.85),(1.,.85),(.5,.45),(.5,.16)]
    slack=speed*(dt@(1-factors))
    if slack>1.:
        first=retime(path,dt*factors,speed,0.)
        anchor=balanced_shift(first["world_mm"],base,model,0.,slack)/slack
        if abs(anchor-.5)*slack>1.:
            anchors.insert(1,(anchor,1.))
    for anchor,gain in anchors:
        trial=1-gain*(1-factors)
        for _ in range(4):
            stop()
            if dt@(1-trial)<.005*dt.sum():break
            candidate=retime(path,dt*trial,speed,anchor)
            t=candidate["time_s"]
            xyz=(candidate["world_mm"]/1000-base[:3,3])@base[:3,:3]
            repair=None
            for q,_ in ranked(model,xyz,target,t,limits,stop):
                _,check=spline_bounds(t,q,model,limits,RESERVE_RAD)
                if not check["position_ok"]:continue
                if check["dynamics_ok"]:
                    accepted.append(dict(candidate,_atx_joints=q))
                    break
                load=demand(t,q,limits)
                local=np.maximum(load[:-1],load[1:])
                penalty=gaussian_filter1d(maximum_filter1d(np.maximum(0,local*1.035-1),size=17),4)
                slower=np.minimum(1.,trial*(1+penalty))
                if repair is None or dt@slower<dt@repair:repair=slower
            else:
                trial=repair if repair is not None and np.any(repair>trial+1e-6) else (1+trial)/2
                continue
            break
    yield from sorted(accepted,key=lambda p:np.ptp(p["time_s"]))


def update_cycle(plan,old,new,q,original):
    """Map the stroke table for display; retain its geometric clock for seed replay."""
    from core.side_speed import travel
    schedule=[]
    for item in plan["schedule"]:
        a,b=np.interp([item["start_s"],item["end_s"]],old,new)
        gap=a-schedule[-1]["end_s"] if schedule else 0.
        stroke=dict(item,start_s=a,end_s=b,transfer_s=gap)
        if "section" in item:stroke["section"]=dict(item["section"],seconds=b-a)
        schedule.append(stroke)
    return dict(plan,schedule=schedule,seed_schedule=plan["schedule"],seconds=float(np.ptp(new)),
                baseline_seconds=plan.get("baseline_seconds",float(np.ptp(old))),
                baseline_wrist_deg=plan.get("baseline_wrist_deg",float(np.rad2deg(travel(original)))),
                wrist_travel_deg=float(np.rad2deg(travel(q))))


def optimize(result,frame,base,model,limits,motion,maximum,stop,progress,check):
    path,report=result["trajectory"],result["six"]
    if "at4" not in result or not report["passed"] or not np.all(path["spray_on"]):return
    old=path["time_s"]
    before=float(np.ptp(old))
    progress(f"[F6] Local speed search · verified baseline {before:.3f} s")
    try:
        for candidate in proposals(path,report,frame,base,model,limits,motion,maximum,stop):
            stop()
            seconds=float(np.ptp(candidate["time_s"]))
            if seconds>=before:continue
            progress(f"[F6] Checking faster clock · {seconds:.3f} s")
            fresh=check(candidate)
            stop()
            if not fresh or not fresh.get("passed") or not fresh["stages"].get("6-9") or "_at4" not in fresh:
                continue
            updates={}
            if "cycle" in result:
                updates["cycle"]=update_cycle(result["cycle"],old,candidate["time_s"],
                                               fresh["joints_rad"],report["joints_rad"])
                history=list(report.get("schedule_history",[]))
                index=history[-1]["schedule"]+1 if history else 1
                history.append(dict(schedule=index,seconds=seconds,order="local timing",
                    strokes=len(updates["cycle"]["schedule"]),roll=None,branch_retimed=True,
                    branches=fresh.get("branch_history",[]),passed=True))
                fresh["schedule_history"]=history
                updates["shown_schedule"]=index
            else:
                result["attempts"].append(dict(scene=fresh["scene"],branches=fresh.get("branch_history",[]),
                    start_s=float(candidate["time_s"][0]),end_s=float(candidate["time_s"][-1])))
            result.update(**updates,trajectory=candidate,six=fresh,at4=fresh.pop("_at4"),
                          timing_before_s=before,timing_after_s=seconds)
            progress(f"[F6] Verified faster clock {before:.3f} → {seconds:.3f} s")
            return
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,FloatingPointError) as exc:
        stop()
        progress(f"[F6] Timing refinement unavailable · {exc}")
    progress("[F6] Retaining the verified baseline")
