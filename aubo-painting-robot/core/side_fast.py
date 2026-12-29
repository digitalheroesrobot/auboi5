"""Bounded rigid adjustments for Side F6. Proposals always need AT2 through AT4."""
import numpy as np
from scipy.spatial.transform import Rotation


def offsets(plan,path,speed):
    t=np.asarray(path["time_s"])
    yield 0.
    if plan.get("relative_speed")!=0 or speed<=0 or "reference_s" not in plan:
        return
    lo,hi=plan["reference_s"]
    for dx in (-5.,5.,-20.,20.,-50.,50.):
        if lo<=t[0]+dx/speed and t[-1]+dx/speed<=hi:
            yield dx


def adjusted(plan,path,speed,dx,angle,label):
    dt=dx/speed if dx else 0.
    rows=[dict(r,start_s=r["start_s"]+dt,end_s=r["end_s"]+dt) for r in plan["schedule"]]
    rotation=Rotation.from_quat(path["world_quat_xyzw"])*Rotation.from_euler("z",angle,degrees=True)
    return (dict(plan,schedule=rows,contact_retry=True,order_change="Local X / axial roll",
                 local_roll_deg=angle,local_shift_mm=dx),
            dict(path,time_s=np.asarray(path["time_s"])+dt,world_mm=np.asarray(path["world_mm"])+[dx,0,0],
                 origin_x_mm=np.asarray(path["origin_x_mm"])+dx,world_quat_xyzw=rotation.as_quat(),
                 rescheduled=True,roll_search=True,roll_family=int(label)))


def shortlist(model,bounds,plan,path,speed,base,stop):
    from Trajectory_Search import branches,spline_bounds
    from core.side_motion import RESERVE_RAD
    from core.side_roll_search import families
    t=np.asarray(path["time_s"])
    frames=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    rows=[]
    for dx in offsets(plan,path,speed):
        xyz=((np.asarray(path["world_mm"])+[dx,0,0])/1000-base[:3,3])@base[:3,:3]
        for angle in ((-5,5,-15,15,-30,30,-60,60,-90,90,180) if not dx else (0,-10,10)):
            stop()
            target=frames@Rotation.from_euler("z",angle,degrees=True).as_matrix()
            for q in branches(model,xyz,target,stop):
                spline,check=spline_bounds(t,q,model,bounds,RESERVE_RAD)
                if not (check["position_ok"] and check["dynamics_ok"]):
                    continue
                peak=max(max(check["velocity_ratio"]),max(check["acceleration_ratio"]))
                travel=np.abs(np.diff(q[:,3:],axis=0)).sum()
                score=peak+.002*travel+.0002*abs(dx)+.0001*abs(angle)
                label=int(families(model,q[:1],stop)[0])
                rows.append((score,dx,angle,label,spline))
    # Keep different shoulder/elbow/wrist solutions in the probe batch.
    rows.sort(key=lambda row:row[0])
    counts={}
    chosen=[]
    for row in rows:
        label=row[3]
        if counts.get(label,0)<4:
            chosen.append(row)
            counts[label]=counts.get(label,0)+1
            if len(chosen)==16:
                break
    return chosen


def screen_rows(rows,path,report,screen):
    from core.side_roll_search import anchors
    t=np.asarray(path["time_s"])
    idx=anchors(path,report)
    times=np.unique(np.r_[t[idx],(t[idx]+t[np.minimum(idx+1,len(t)-1)])/2])
    x=np.interp(times,t,path["origin_x_mm"])
    positions=np.concatenate([x+row[1] for row in rows])
    states=np.vstack([row[4](times) for row in rows])
    order=np.argsort(positions,kind="stable")
    clear=np.empty(len(order),bool)
    clear[order]=screen(states[order],positions[order])
    return clear.reshape(len(rows),-1).all(axis=1)


def recover_local(plan,path,speed,report,frame,base,workspace,v,f,name,event,stop,progress):
    from core.aubo_preview import load_model
    from core.side_roll_search import make_screen
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    spec,_=load_model(workspace)
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    rows=shortlist(model,limits(spec),plan,path,speed,base,stop)
    progress(f"[F6 local] {len(rows)} spline candidates retained for screening")
    if not rows:
        return
    if report.get("workplace_sha256"):
        screen=make_screen(spec,report,frame,base,workspace,v,f,name,event,stop,progress)
        passed=screen_rows(rows,path,report,screen)
        rows=[r for r,ok in zip(rows,passed) if ok]
    seen=set()
    for _,dx,angle,label,_ in rows:
        if (dx,angle) in seen:
            continue
        seen.add((dx,angle))
        progress(f"[F6 local] X shift {dx:+.1f} mm · roll {angle:+}° · family {label} · checking AT2–AT4")
        yield adjusted(plan,path,speed,dx,angle,label)
        if len(seen)>=3:
            break
