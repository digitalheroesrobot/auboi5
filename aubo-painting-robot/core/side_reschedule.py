"""Rebuild product-locked F schedules using the shared robot path solver."""
import numpy as np
from core.side_coverage import accepted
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


def _passes(vertical,cycle,speed):
    if (cycle.get("relative_speed")!=0 or not cycle.get("schedule") or speed<=0
            or any("section" not in item or "offset_x" not in item for item in cycle["schedule"])):
        return
    a,b = cycle["reference_s"]
    if "seconds" not in cycle:
        cycle=dict(cycle,seconds=cycle["schedule"][-1]["end_s"]-cycle["schedule"][0]["start_s"])
    original = (cycle["schedule"][0]["start_s"]+cycle["schedule"][-1]["end_s"])/2
    aligned=original
    centres = [original, (a+b)/2, (a+b)/2-.04*(b-a), (a+b)/2+.04*(b-a)]
    # Place the actual sweep envelope around a screened TCP X, including
    # the conveyor displacement accrued during each product-locked pass.
    if vertical.get("rows") and vertical.get("x") is not None:
        row=vertical["rows"][0]
        low=row["left"]-row["xmax"]
        offsets=[item["offset_x"]+speed*(item[key]-original)
                 for item in cycle["schedule"] for key in ("start_s","end_s")]
        half=cycle["seconds"]/2
        aligned=(vertical["x"]-low-(min(offsets)+max(offsets))/2)/speed
        aligned=float(np.clip(aligned,a+half,b-half))
        centres.insert(1,aligned)
    centres=tuple(dict.fromkeys(centres))
    # Move the whole product-locked clock without changing its spray witnesses.
    slack=(b-a-cycle["seconds"])/2
    wide=tuple((a+b)/2+k*slack for k in (-.45,.45,-.8,.8) if slack>0)
    yield cycle,centres,(180,160,200,140,220,120,240,100,260),5,1.12
    fine=(170,190,180,160,200,150,210,130,230,110,250)
    if wide:
        yield cycle,wide,(180,140,220,90,270,0),5,1.12
    yield cycle,centres,fine,12,1.025
    for alternative in _orders(cycle,vertical.get("max_speed",350.)-speed):
        yield alternative,centres,fine,12,1.025
        if wide:
            yield alternative,wide,(160,200,90,270),5,1.12
    # Last resort: explore the other half of the axial roll circle at
    # the envelope-aligned clock without changing the spray direction.
    yield cycle,(aligned,),(0,30,330,60,300,90,270),5,1.025


def recover(vertical, cycle, speed, frame, base, model, limits, stop, progress, meter=None):
    for option,centres,angles,attempts,padding in _passes(vertical,cycle,speed):
        stop()
        if attempts>5:
            progress("[F] Refining roll and timing · "+option.get("order_change","original strokes"))
        yield from _search(vertical,speed,frame,base,model,limits,stop,progress,
                           option,centres,angles,attempts,padding,meter=meter)


def _orders(cycle, cap):
    """Preserve all product-relative ray witnesses. Transfers earn no coverage."""
    items = cycle["schedule"]
    if cycle["relative_speed"] != 0 or len(items)<2 or cap<=0:
        return
    # Traversing the whole route backwards preserves each link duration.
    reverse = [dict(item, up=not item["up"],
                    transfer_s=items[i+1]["transfer_s"] if i+1<len(items) else 0.)
               for i,item in reversed(list(enumerate(items)))]
    yield dict(cycle, schedule=reverse, order_change="reverse")

    # Open the route at its longest transfer and connect the old endpoints.
    cut = max(range(1,len(items)),key=lambda i:items[i]["transfer_s"])
    def endpoint(item, start):
        row = item["section"]
        z = row["low" if item["up"] == start else "high"]
        return np.array([item["offset_x"],row["y"],z]), Rotation.from_quat(row["quat"])
    p,r = endpoint(items[-1],False)
    q,s = endpoint(items[0],True)
    gap = 1.875*max(np.linalg.norm(p-q)/min(250.,cap),(r.inv()*s).magnitude()/2.)
    if gap>0:
        shifted = items[cut:]+items[:cut]
        shifted[0] = dict(shifted[0],transfer_s=0.)
        shifted[len(items)-cut] = dict(items[0],transfer_s=gap)
        yield dict(cycle, schedule=shifted, order_change="rotate")


def _search(vertical, speed, frame, base, model, limits, stop, progress,
            cycle, centres, angles, attempts, padding, seed=None, meter=None, *, retain_joints=False, walls=None):
    for centre in dict.fromkeys(centres):
        progress(f"[F] Searching conveyor passage centred at {centre:.3f} s")
        initial=rebuild(cycle,centre,1.)
        initial_path=None
        for angle in (meter.rolls(angles) if meter else angles):
            if meter:
                meter.begin(f"centre {centre:.3f} s · roll {angle}°")
            plan = initial
            for _ in range(attempts):
                stop()
                if plan is None:
                    break
                if plan is initial:
                    if initial_path is None:
                        initial_path=trajectory(vertical,plan,speed,frame,stop)
                    path=dict(initial_path)
                    plan=dict(initial)
                else:
                    path=trajectory(vertical,plan,speed,frame,stop)
                t = path["time_s"]
                if len(t)>30000:
                    break
                xyz = (path["world_mm"]/1000-base[:3,3]) @ base[:3,:3]
                frames = base[:3,:3].T @ Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
                target = aimed_frames(model,xyz,frames,angle)
                if plan.get("local_roll_deg"):
                    from core.side_recovery import local_roll
                    target=local_roll(target,t,plan)
                times = np.array([(s["start_s"],s["end_s"]) for s in plan["schedule"]]).ravel()
                edges = np.searchsorted(t,times-1e-8)
                if np.any(np.diff(edges)<=0):
                    break
                best = None
                routes = list(ranked(model,xyz,target,t,limits,stop,edges=edges))
                if seed is not None:
                    # Ranking changes with the conveyor clock. Follow the nearest
                    # physical start configuration, never splice joint paths.
                    routes.sort(key=lambda pair: np.linalg.norm(pair[0][0]-seed))
                if walls is not None and any(max(load)<=1 for _,load in routes):
                    from core.side_wall import sampled_gap, wall_cost
                    viable=[]
                    delayed=[]
                    for q,stretch in routes:
                        if max(stretch)>1:
                            delayed.append((q,stretch))
                            continue
                        gap=sampled_gap(walls,q,stop,edges)
                        if gap>0:
                            viable.append((wall_cost(gap),q,stretch))
                    routes=[(q,stretch) for _,q,stretch in sorted(viable,key=lambda r:r[0])]+delayed
                for q,stretch in routes:
                    if best is None:
                        best = stretch
                        if seed is not None:
                            seed = q[0].copy()
                    if max(stretch)>1:
                        continue
                    _,report = spline_bounds(t,q,model,limits,RESERVE_RAD)
                    if report["position_ok"] and report["dynamics_ok"]:
                        path["world_quat_xyzw"] = Rotation.from_matrix(base[:3,:3] @ target).as_quat()
                        path["rescheduled"] = True
                        plan["roll_offset_deg"] = angle
                        path["_side_joints" if retain_joints else "_atx_joints"]=q
                        yield plan,path
                        # Reached only if the caller still needs a solution.
                        # Validation already tried all feasible branches at this
                        # clock. Give dynamically rejected families their own time.
                        if seed is None:
                            yield from _branch_clocks(vertical,speed,frame,base,model,
                                limits,stop,progress,plan,angle,routes,walls=walls)
                        best = None
                        break
                if best is None:
                    break
                plan = rebuild(plan,centre,np.maximum(1.,padding*best))


def _branch_clocks(vertical,speed,frame,base,model,limits,stop,progress,plan,angle,routes,walls=None):
    """Retry alternative IK branches without changing any product-relative stroke."""
    if plan["relative_speed"] != 0:
        return
    lo,hi = plan["reference_s"]
    centre = (lo+hi)/2
    seen = set()
    for q,stretch in routes:
        stop()
        if max(stretch)<=1:
            continue
        factors = np.maximum(1.,1.025*stretch)
        retry = rebuild(plan,centre,factors)
        if retry is None:
            retry = rebuild(plan,centre,np.maximum(1.,stretch))
        if retry is None:
            continue
        key = tuple((i["start_s"],i["end_s"]) for i in retry["schedule"])
        if key in seen:
            continue
        seen.add(key)
        progress("[F] Retiming alternative IK branch after unsuccessful validation")
        retry["branch_retimed"] = True
        yield from _search(vertical,speed,frame,base,model,limits,stop,progress,
                           retry,[centre],[angle],5,1.025,seed=q[0],walls=walls)


def trial_count(vertical,plans,speed):
    return len(plans)+sum(len(centres)*len(angles)
        for plan in plans if accepted(plan.get("percent",0))
        for _,centres,angles,_,_ in _passes(vertical,plan,speed))


def schedules(vertical, plans, speed, frame, base, workspace, stop, progress,meter=None,*,previous=None,previous_checked=False):
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    pending=[]
    for plan in plans:
        stop()
        saved=previous is not None and plan is previous[0]
        if not (saved and previous_checked):
            if meter:meter.begin("original schedule")
            if saved:
                yield previous
            else:
                yield plan,trajectory(vertical,plan,speed,frame,stop)
        if plan.get("relative_speed")==0 and accepted(plan.get("percent",0)):
            pending.append(list(_passes(vertical,plan,speed)))
    pending=[group for group in pending if group]
    if not pending:return
    spec,mesh_path=load_model(workspace)
    from core.side_wall import wall_screen
    walls=wall_screen(spec,mesh_path,base,progress)
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    bounds=limits(spec)
    # Interleave search passes so one short pattern cannot monopolize the search.
    while pending:
        for options in pending:
            stop()
            collision=meter and meter.cause in ("wall","self")
            index=0
            if collision:
                # Try changing the traversal before repeating the same posture family.
                index=next((i for i,opt in enumerate(options)
                            if opt[0].get("order_change") in ("reverse","rotate")),0)
            plan,centres,angles,attempts,padding=options.pop(index)
            if collision:
                centres=sorted(centres,key=lambda t:-abs(t-sum(plan["reference_s"])/2))
                angles=sorted(angles,key=lambda angle:-abs(angle-180))
            progress("[F] Retrying "+plan.get("order_change","original")+" strokes")
            yield from _search(vertical,speed,frame,base,model,bounds,stop,progress,
                               plan,centres,angles,attempts,padding,meter=meter,walls=walls)
        pending=[group for group in pending if group]

