"""ATXX-only reuse of independently solved F6 paths, scoped to one run."""
from functools import partial
from itertools import permutations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from core import atxx_saved, f6_station as station, integrated_f6 as checks
from core.side_motion import conveyor, RESERVE_RAD

SIDE = "visible_side"


def mean_speed(path):
    return float(np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1).sum()
                 / np.ptp(path["time_s"]))


def original(key, kind, bounds, root):
    """Solve once with ordinary F6 settings, retaining only source TCP knots."""
    from core.f6_cell import _worker
    ctx, robot, mask, work = station._inputs
    def capture(data):
        src = data["trajectory"]
        path = {k:np.asarray(src[k]) for k in ("time_s","origin_x_mm","world_mm",
                "world_quat_xyzw","display_mm","spray_on")}
        if (path["spray_on"].shape != path["time_s"].shape
                or path["spray_on"].dtype.kind != "b" or not path["spray_on"].all()):
            raise ValueError("Incomplete continuous F6 spray group")
        conveyor(path,ctx["product"],ctx["vertical_config"][0])
        np.savez(root/(kind+".seed.npz"),**path)
        return mean_speed(path)
    job = key,kind,bounds,mask,work[kind]
    filename = (ctx.get("atxx_files") or {}).get(kind)
    if filename:
        try:
            path = atxx_saved.read_path(filename,kind,ctx,mask,work[kind][0])
        except (KeyError,IndexError,TypeError,OSError,AttributeError) as exc:
            raise ValueError(f"Invalid {kind} inspection: {exc}") from exc
        # Keep the original validated geometry. The new clock will go through
        # the ordinary AT2–AT4 checks before it enters the candidate bank.
        capture(dict(trajectory=path))
        return None
    record,mean = _worker(partial(station._candidate,capture=capture),
                          dict(ctx,atxx_descending=False),robot,job,root)
    # Preserve the verified hole/side process clock. A flange that was sped
    # up by standalone F6 must be retimed before entering the schedule bank.
    requested = ctx["vertical_config"][1] if kind=="flange" else mean
    if not np.isclose(mean,requested,rtol=.001,atol=1e-5):
        return None
    return checks.candidate(key,kind,bounds,root,saved_mean=requested,record=record)


def source(root,kind):
    with np.load(root/(kind+".seed.npz"),allow_pickle=False) as z:
        return dict(z,met=True,rescheduled=True,executable=False)


def placements(widths,side,lo,hi,speed,vmax,move_side):
    """Back-pack both process orders, reserving time for a smooth transfer."""
    # Peak speed of a zero-endpoint quintic is 1.875 times average speed.
    # A half-turn estimate seeds the search, never certifies a transition.
    gap = speed*1.875*np.pi/min(vmax)
    anchors = [side]
    if move_side:
        room = hi-widths[SIDE]-side
        anchors += [side+min(room,gap*s) for s in (1.,2.,4.) if room>0]
    for anchor in dict.fromkeys(anchors):
        for between,last in ((1.55,1.), (1.,1.), (1.8,1.35), (.7,.7), (2.,1.), (.4,.4)):
            for order in permutations(k for k in widths if k!=SIDE):
                cursor = anchor-last*gap
                batch = {}
                for k in reversed(order):
                    start = cursor-widths[k]
                    if start<lo:
                        break
                    batch[k] = (start,cursor)
                    cursor = start-between*gap
                else:
                    if anchor!=side:
                        batch[SIDE] = (anchor,anchor+widths[SIDE])
                    yield batch


def batches(root,bank,fixed,lo,hi,speed,requested,vmax):
    yield dict.fromkeys(bank,(lo,hi))
    if not bank[SIDE]:
        return
    side = bank[SIDE][0]
    widths = {SIDE:side["end_mm"]-side["start_mm"]}
    for k in ("hole","flange"):
        if k not in bank:
            continue
        if not (root/(k+".seed.npz")).exists():
            return
        p = source(root,k)
        width = np.ptp(p["time_s"])*speed
        if k=="flange":
            width *= mean_speed(p)/requested
        widths[k] = width
    yield from placements(widths,side["start_mm"],max(0.,lo),hi,speed,vmax,SIDE not in fixed)


def around_opening(root, bank, lo, hi, speed, requested, vmax):
    """Keep the opening clock fixed. Probe both orders and both sides of it."""
    anchor = bank["large_opening"][0]
    widths = {}
    for kind in ("hole", "flange"):
        path = source(root, kind)
        width = np.ptp(path["time_s"]) * speed
        widths[kind] = width if kind == "hole" else width * mean_speed(path) / requested
    gap = speed * 1.875 * np.pi / min(vmax)
    for scale in (1., 1.5, .7, 2., .4):
        for order in permutations(widths):
            for split in (1, 2, 0):
                left, right = anchor["start_mm"], anchor["end_mm"]
                batch = {}
                for k in reversed(order[:split]):
                    end = left - gap * scale
                    left = end - widths[k]
                    batch[k] = (left, end)
                for k in order[split:]:
                    start = right + gap * scale
                    right = start + widths[k]
                    batch[k] = (start, right)
                if left >= lo and right <= hi:
                    yield batch


def preflight(src,bounds,frame,base,motion,model,limits,stop,*,redistribute):
    """Recompute world poses and six-axis IK on each proposed clock."""
    from Trajectory_Search import ranked, spline_bounds, demand
    start,end = bounds
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    dt = np.diff(src["time_s"])
    duration = (end-start)/speed
    dt = dt*(duration/dt.sum())
    best = np.inf
    for iteration in range(41 if redistribute else 1):
        stop()
        x = start+speed*np.r_[0.,np.cumsum(dt)]
        x[-1] = end
        path = atxx_saved._replan_clock(src,x,frame,motion)
        t = path["time_s"]
        xyz = (path["world_mm"]/1000-base[:3,3])@base[:3,:3]
        rot = base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
        penalty = None
        for q,load in ranked(model,xyz,rot,t,limits,stop):
            stop()
            _,report = spline_bounds(t,q,model,limits,RESERVE_RAD)
            if not report["position_ok"]:
                continue
            if report["dynamics_ok"]:
                return path,iteration
            peak = max(max(report["velocity_ratio"]),np.sqrt(max(report["acceleration_ratio"])))
            best = min(best,peak)
            if penalty is None or peak<penalty[0]:
                penalty = peak,q
        if penalty is None or not redistribute:
            break
        local = demand(t,penalty[1],limits)
        # Include any inserted sub-samples in the corresponding source interval.
        knots = np.searchsorted(t,(x-1000*motion["workspace_x_min_m"])/speed-1e-10)
        loads = np.maximum.reduceat(np.maximum(local[:-1],local[1:]),knots[:-1])
        factor = gaussian_filter1d(maximum_filter1d(np.maximum(loads/.98,1.),5),2.)
        if np.ptp(factor)<1e-10:
            break
        dt *= factor**.7
        dt *= duration/dt.sum()
    if not np.isfinite(best):
        raise ValueError("No continuous analytic IK within joint reserves")
    raise ValueError(f"Fixed-duration preflight failed · best time stretch {best:.4f}")


def relocated(key,kind,bounds,root):
    from core.f6_cell import _event, _messages
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    ctx,robot,_,_ = station._inputs
    motion,requested,_ = ctx["vertical_config"]
    def stop():
        if _event.is_set():
            raise RuntimeError("ATXX cancelled")
    station._progress_event(_messages.put,kind,"candidate_start",
        f"ATXX {key} · IK and dynamics at X {bounds[0]:.2f} mm",group_status="running",candidate=key)
    spec,_ = load_model(checks.ROOT)
    model = AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    src = source(root,kind)
    path,it = preflight(src,bounds,ctx["product"],ctx["bases"][robot],motion,model,
                        limits(spec),stop,redistribute=kind=="hole")
    stop()
    mean = requested if kind=="flange" else mean_speed(src)
    if not np.isclose(mean_speed(path),mean,rtol=.001,atol=1e-5):
        raise ValueError("Resampling changed product-relative speed")
    full = (1000*motion["workspace_x_min_m"],1000*motion["workspace_x_max_m"])
    _messages.put(f"ATXX {key} · {it} clock refinements · {mean:.3f} mm/s · validating AT2–AT4")
    _event.atxx_path = path
    try:
        item = checks.candidate(key,kind,full,root,saved_mean=mean)
    finally:
        del _event.atxx_path
    if not np.allclose([item["start_mm"],item["end_mm"]],bounds,rtol=0,atol=1e-5):
        raise ValueError("AT4 changed the proposed interval")
    return dict(item,window_mm=bounds,clock_refinements=it)
