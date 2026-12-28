"""Rebuild product-locked F schedules using the shared robot path solver."""
import numpy as np
from scipy.spatial.transform import Rotation

from core.side_trajectory import trajectory
from core.side_motion import RESERVE_RAD
from Trajectory_Search import ranked, aimed_frames, spline_bounds


def rebuild(plan, centre, factors):
    # Never change offsets, stroke extents, axes, traversal or spray state.
    durations = []
    for i,item in enumerate(plan["schedule"]):
        if i:
            durations.append(item["transfer_s"])
        durations.append(item["section"]["seconds"])
    durations = np.asarray(durations)*factors
    duration = float(durations.sum())
    lo, hi = plan["reference_s"]
    start = centre-duration/2
    if start<lo or start+duration>hi or np.any(durations<=0):
        return None
    items = []
    for i, original in enumerate(plan["schedule"]):
        gap = float(durations[2*i-1]) if i else 0.
        start += gap
        dt = float(durations[2*i])
        section = dict(original["section"], seconds=dt)
        items.append(dict(original, section=section, transfer_s=gap, start_s=start, end_s=start+dt))
        start += dt
    return dict(plan, schedule=items, seconds=duration, adaptive_links=True)


def recover(vertical, cycle, speed, frame, base, model, limits, stop, progress):
    """Only product-locked schedules preserve timed ray witnesses when stretched."""
    if (cycle.get("relative_speed")!=0 or not cycle.get("schedule") or speed<=0
            or any("section" not in item or "offset_x" not in item for item in cycle["schedule"])):
        return
    a,b = cycle["reference_s"]
    original = (cycle["schedule"][0]["start_s"]+cycle["schedule"][-1]["end_s"])/2
    centres = [original, (a+b)/2, (a+b)/2-.04*(b-a), (a+b)/2+.04*(b-a)]
    for centre in dict.fromkeys(centres):
        progress(f"[F] Searching conveyor passage centred at {centre:.3f} s")
        for angle in (180,160,200,140,220,120,240,100,260):
            plan = rebuild(cycle,centre,1.)
            for _ in range(5):
                stop()
                if plan is None:
                    break
                path = trajectory(vertical,plan,speed,frame,stop)
                t = path["time_s"]
                if len(t)>30000:
                    break
                xyz = (path["world_mm"]/1000-base[:3,3]) @ base[:3,:3]
                frames = base[:3,:3].T @ Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
                target = aimed_frames(model,xyz,frames,angle)
                times = np.array([(s["start_s"],s["end_s"]) for s in plan["schedule"]]).ravel()
                edges = np.searchsorted(t,times-1e-8)
                if np.any(np.diff(edges)<=0):
                    break
                best = None
                for q,stretch in ranked(model,xyz,target,t,limits,stop,edges=edges):
                    if best is None:
                        best = stretch
                    if max(stretch)>1:
                        continue
                    _,report = spline_bounds(t,q,model,limits,RESERVE_RAD)
                    if report["position_ok"] and report["dynamics_ok"]:
                        path["world_quat_xyzw"] = Rotation.from_matrix(base[:3,:3] @ target).as_quat()
                        path["rescheduled"] = True
                        plan["roll_offset_deg"] = angle
                        yield plan,path
                        best = None
                        break
                if best is None:
                    break
                plan = rebuild(plan,centre,np.maximum(1.,1.12*best))


def schedules(vertical, plans, speed, frame, base, workspace, stop, progress):
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    for plan in plans:
        yield plan, trajectory(vertical, plan, speed, frame, stop)
        if plan.get("relative_speed")!=0 or plan.get("percent",0)<90:
            continue
        spec,_ = load_model(workspace)
        model = AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
        yield from recover(vertical,plan,speed,frame,base,model,limits(spec),stop,progress)
