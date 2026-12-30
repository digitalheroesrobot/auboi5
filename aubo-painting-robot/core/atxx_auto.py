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
    solve = checks.opening_candidate if kind == "large_opening" else station._candidate
    record,mean = _worker(partial(solve,capture=capture),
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


def pack(widths, preferred, lo, hi, speed, vmax, *, fixed=()):
    """Rank complete, nonoverlapping clocks by displacement from the F6 paths.

    For a given order, subtract cumulative widths and gaps. The remaining
    offsets must be nondecreasing. Pool adjacent violations to minimize
    squared displacement, then clip to the shared workspace interval.
    """
    kinds = tuple(k for k in ("hole", "flange", "large_opening", SIDE) if k in widths)
    if not kinds or len(kinds)!=len(widths) or any(
            not np.isfinite([widths[k],preferred[k]]).all() or widths[k]<=0 for k in kinds):
        raise ValueError("Invalid ATXX source clock or method")
    room = hi - lo - sum(widths.values())
    if room < 0 or (len(kinds) > 1 and room <= 0):
        return
    gap = speed * 1.875 * np.pi / min(vmax)
    orders = [order for order in permutations(kinds) if SIDE not in widths or order[-1] == SIDE]
    seen = set()
    for scale in (1., .6, 1.6, .3, 2.5):
        spacing = min(gap*scale, room/max(1,len(kinds)-1) * .95)
        proposals = []
        for order in orders:
            offsets = []
            cursor = 0.
            for k in order:
                offsets.append(cursor)
                cursor += widths[k]+spacing
            upper = hi - (cursor-spacing)
            # An inspected candidate without a seed cannot move. Split the
            # isotonic fit at every such anchor instead of shifting it and
            # discarding the whole proposal afterwards.
            anchors = [(i,preferred[k]-offsets[i]) for i,k in enumerate(order) if k in fixed]
            bounds = [(-1,lo), *anchors, (len(order),upper)]
            if any(a>b for (_,a),(_,b) in zip(bounds,bounds[1:])):
                continue
            fit = []
            for (start,lower),(end,limit) in zip(bounds,bounds[1:]):
                blocks = []
                for i in range(start+1,end):
                    blocks.append((preferred[order[i]]-offsets[i], 1))
                    while len(blocks)>1 and blocks[-2][0] > blocks[-1][0]:
                        b,n = blocks.pop()
                        a,m = blocks.pop()
                        blocks.append(((a*m+b*n)/(m+n), m+n))
                fit.extend(min(limit,max(lower,x)) for x,n in blocks for _ in range(n))
                if end<len(order):
                    fit.append(limit)
            # Shift a free sequence as a unit to probe other IK branches.
            shifts = [0.]
            if not anchors:
                shifts += [preferred[k]-offsets[i]-fit[i] for i,k in enumerate(order)]
                shifts += [gap*scale, -gap*scale]
            for delta in shifts:
                delta = max(lo-fit[0], min(upper-fit[-1], delta))
                starts = {k: fit[i]+offsets[i]+delta for i,k in enumerate(order)}
                token = tuple(round(starts[k],5) for k in kinds)
                if token in seen:
                    continue
                seen.add(token)
                cost = sum((starts[k]-preferred[k])**2 for k in kinds)
                proposals.append((cost, {k:(x,min(hi,x+widths[k])) for k,x in starts.items()}))
        for _,proposal in sorted(proposals,key=lambda pair:pair[0]):
            yield proposal


def mixed_batches(root, bank, lo, hi, speed, requested, vmax):
    """Read each source clock once. Only request new group positions."""
    widths, preferred, movable = {}, {}, set()
    for kind, candidates in bank.items():
        filename = root/(kind+".seed.npz")
        if filename.exists():
            movable.add(kind)
            with np.load(filename,allow_pickle=False) as z:
                duration = float(np.ptp(z["time_s"]))
                if kind == "flange":
                    duration = float(np.linalg.norm(np.diff(z["display_mm"],axis=0),axis=1).sum())/requested
                widths[kind] = duration*speed
                preferred[kind] = float(z["origin_x_mm"][0]) if "origin_x_mm" in z else lo
                if kind == SIDE and candidates:
                    preferred[kind] = candidates[0]["start_mm"]
        elif candidates:
            # A validated candidate without a seed can only be reused in place.
            c = candidates[0]
            widths[kind] = c["end_mm"]-c["start_mm"]
            preferred[kind] = c["start_mm"]
        else:
            return
    for proposal in pack(widths,preferred,lo,hi,speed,vmax, fixed=widths.keys()-movable):
        batch = {}
        for k,(a,b) in proposal.items():
            if any(abs(c["start_mm"]-a)<1e-5 and abs(c["end_mm"]-b)<1e-5 for c in bank[k]):
                continue
            if k not in movable:
                break
            batch[k] = (a,b)
        else:
            if batch:
                yield batch


def preflight(src,bounds,frame,base,motion,model,limits,stop,*,redistribute):
    """Recompute world poses and six-axis IK on each proposed clock."""
    from Trajectory_Search import ranked, spline_bounds, demand
    from core.f6_envelope import burden, priority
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
        penalty = winner = None
        for q,load in ranked(model,xyz,rot,t,limits,stop):
            stop()
            _,report = spline_bounds(t,q,model,limits,RESERVE_RAD)
            if not report["position_ok"]:
                continue
            if report["dynamics_ok"]:
                score = priority(report,q)
                if winner is None or score < winner[0]:
                    winner = score,q
                continue
            peak = burden(report)
            best = min(best,peak)
            if penalty is None or peak<penalty[0]:
                penalty = peak,q
        if winner is not None:
            path["_atx_joints"] = winner[1]
            return path,iteration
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
    # Each process pool belongs to one ATXX run. Seed files are immutable
    # after the initial parallel wave. Never cache IK or validation results.
    if not hasattr(_event, "atxx_sources"):
        _event.atxx_sources = {}
    if kind not in _event.atxx_sources:
        _event.atxx_sources[kind] = source(root,kind)
    src = _event.atxx_sources[kind]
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
