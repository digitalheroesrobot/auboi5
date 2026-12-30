"""ATXX-only reuse of independently solved F6 paths, scoped to one run."""
from functools import partial, wraps
import json
from itertools import permutations, product

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from core import atxx_saved, f6_station as station, integrated_f6 as checks
from core.side_motion import conveyor, RESERVE_RAD

SIDE = "visible_side"


def mean_speed(path):
    return float(np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1).sum()
                 / np.ptp(path["time_s"]))


def measured(fn):
    @wraps(fn)
    def run(key,kind,bounds,root):
        from core.f6_cell import _event
        counts=dict(ik=0,f6=0)
        _event.atxx_metrics=counts
        try:
            item=fn(key,kind,bounds,root)
            if item is not None:
                item.update(operations=dict(counts))
            return item
        finally:
            (root/(key+".counts")).write_text(json.dumps(counts))
            del _event.atxx_metrics
    return run


@measured
def original(key, kind, bounds, root):
    """Solve once and keep the original TCP samples and joint hints."""
    from core.f6_cell import _worker
    ctx, robot, mask, work = station._inputs
    def capture(data):
        src = data["trajectory"]
        path = {k:np.asarray(src[k]) for k in ("time_s","origin_x_mm","world_mm",
                "world_quat_xyzw","display_mm","spray_on")}
        if (path["spray_on"].shape != path["time_s"].shape
                or path["spray_on"].dtype.kind != "b" or not path["spray_on"].all()):
            raise ValueError("Incomplete continuous F6 spray group")
        motion=ctx["vertical_config"][0]
        path["time_s"]=path["time_s"]-path["time_s"][0]+(
            path["origin_x_mm"][0]-1000*motion["workspace_x_min_m"])/motion["workspace_conveyor_speed_mm_s"]
        conveyor(path,ctx["product"],motion)
        q=(data.get("six") or {}).get("joints_rad")
        if q is not None:
            path["_side_joints"]=np.asarray(q,float)
        np.savez(root/(kind+".seed.npz"),**path)
        return mean_speed(path)
    job = key,kind,bounds,mask,work[kind]
    filename = (ctx.get("atxx_files") or {}).get(kind)
    if filename and not ctx.get("atxx_robot"):
        try:
            path = atxx_saved.read_path(filename,kind,ctx,mask,work[kind][0])
        except (KeyError,IndexError,TypeError,OSError,AttributeError) as exc:
            raise ValueError(f"Invalid {kind} inspection: {exc}") from exc
        # Keep the original validated geometry. The new clock will go through
        # the ordinary AT2–AT4 checks before it enters the candidate bank.
        capture(dict(trajectory=path))
        return None
    solve = checks.opening_candidate if kind == "large_opening" else station._candidate
    from core.f6_cell import _event
    _event.atxx_metrics["f6"]+=1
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
    kinds = tuple(k for k in ("hole", "flange", "large_opening", "rear_flange", SIDE) if k in widths)
    if not kinds or len(kinds)!=len(widths) or any(
            not np.isfinite([widths[k],preferred[k]]).all() or widths[k]<=0 for k in kinds):
        raise ValueError("Invalid ATXX source clock or method")
    room = hi - lo - sum(widths.values())
    if room < 0 or (len(kinds) > 1 and room <= 0):
        return
    gap = speed * 1.875 * np.pi / min(vmax)
    orders = list(permutations(kinds))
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


def gap_repairs(bank, widths, preferred, movable, lo, hi, speed, vmax):
    """Insert one missing group around compatible saved intervals.

    Use a small sample for proposing new positions only. The final schedule
    search compares every validated candidate, including older alternatives.
    """
    margin = speed * 1.875 * np.pi / min(vmax)
    for k in bank:
        if k not in movable or len(bank)<2:
            continue
        others = [rows for name,rows in bank.items() if name!=k]
        # Bound this heuristic to four choices per neighbour (at most 4**3).
        choices = [rows if len(rows)<=4 else [rows[0], *rows[-3:]] for rows in others]
        best = {}
        for group in product(*choices):
            rows = sorted(group,key=lambda c:c["start_mm"])
            if rows[0]["start_mm"]<lo or rows[-1]["end_mm"]>hi:
                continue
            if any(a["end_mm"]>=b["start_mm"] for a,b in zip(rows,rows[1:])):
                continue
            for i in range(len(rows)+1):
                left = rows[i-1]["end_mm"] if i else lo
                right = rows[i]["start_mm"] if i<len(rows) else hi
                room = right-left-widths[k]
                if room<=0:
                    continue
                # Adjacent saved groups still require a feasible transfer.
                if any(np.any(abs(a["q"][-1]-b["q"][0])*speed >
                              (b["start_mm"]-a["end_mm"]+1e-9*speed)*vmax)
                       for j,(a,b) in enumerate(zip(rows,rows[1:]),1) if j!=i):
                    continue
                gap = min(margin, .95*room/(2 if 0<i<len(rows) else 1))
                x = min(right-widths[k]-(gap if i<len(rows) else 0.),
                        max(left+(gap if i else 0.),preferred[k]))
                parts = [(c["method"],(c["start_mm"],c["end_mm"])) for c in rows]
                parts.insert(i,(k,(x,min(hi,x+widths[k]))))
                order = tuple(name for name,_ in parts)
                score = (-gap,abs(x-preferred[k]))
                if order not in best or score<best[order][0]:
                    best[order] = score,dict(parts)
        for _,proposal in best.values():
            yield k,proposal


def mixed_batches(root, bank, lo, hi, speed, requested, vmax, *, locked=()):
    """Read each source clock once. Only request new group positions."""
    widths, preferred, movable = {}, {}, set()
    for kind, candidates in bank.items():
        filename = root/(kind+".seed.npz")
        if filename.exists() and kind not in locked:
            movable.add(kind)
            with np.load(filename,allow_pickle=False) as z:
                duration = float(np.ptp(z["time_s"]))
                if kind == "flange" and "source_file" not in z:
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
    if not movable:
        return
    fixed = widths.keys()-movable
    proposals = list(pack(widths,preferred,lo,hi,speed,vmax,fixed=fixed))
    # Include placements around an existing validated interval. A rigid
    # translation of the whole sequence cannot always keep this interval.
    for k in bank:
        if k not in movable or not bank[k] or len(bank)<2:
            continue
        anchor = bank[k][0]
        span = anchor["end_mm"]-anchor["start_mm"]
        anchored = pack({**widths,k:span},{**preferred,k:anchor["start_mm"]},
                        lo,hi,speed,vmax,fixed=fixed|{k})
        # One additional placement per order and anchor. Keep all of the
        # unanchored search as fallback, including alternative transfer gaps.
        orders = set()
        for proposal in anchored:
            order = tuple(proposal)
            if order not in orders:
                proposals.append(proposal)
                orders.add(order)
    def repairs():
        return gap_repairs(bank,widths,preferred,movable,lo,hi,speed,vmax)
    yield from reuse_batches(proposals,bank,movable,preferred,repairs)


def reuse_batches(proposals, bank, movable, preferred, repairs=tuple):
    """Re-rank pending windows as each wave adds validated group positions."""
    def token(k,bounds):
        return k,round(float(bounds[0]),5),round(float(bounds[1]),5)

    pending = []
    def add(proposal):
        order = tuple(proposal)
        distance = sum((a-preferred[k])**2 for k,(a,b) in proposal.items())
        pending.append((order,distance,[(token(k,bounds),bounds) for k,bounds in proposal.items()]))
    for proposal in proposals:
        add(proposal)
    attempted = set()
    visits = {}
    repaired = set()
    sizes = None
    while True:
        current = tuple(map(len,bank.values()))
        if sizes!=current:
            sizes=current
            for kind,proposal in repairs():
                slot = kind,tuple(proposal)
                if slot not in repaired:
                    repaired.add(slot)
                    add(proposal)
        known = {token(k,(c["start_mm"],c["end_mm"])) for k,rows in bank.items() for c in rows}
        cost = {k:1./len(rows) if rows else 0. for k,rows in bank.items()}
        best = None
        remaining = []
        for order,distance,items in pending:
            missing = [(key,bounds) for key,bounds in items if key not in known]
            # A rejected window cannot complete this proposal. Still allow
            # its other positions to participate in different combinations.
            fresh = [(key,bounds) for key,bounds in missing if key not in attempted]
            if not fresh or any(key[0] not in movable for key,_ in missing):
                continue
            remaining.append((order,distance,items))
            # Try different orders before repeatedly shifting the same sequence.
            # Prefer retaining a scarce Side pass when counts are otherwise tied.
            moves_side = bool(bank.get(SIDE)) and any(key[0]==SIDE for key,_ in fresh)
            rank = (len(fresh)!=len(missing), visits.get(order,0), len(fresh),
                    sum(cost[key[0]] for key,_ in fresh), moves_side, distance)
            if best is None or rank < best[0]:
                best = rank,order,fresh
        if best is None:
            return
        _,order,fresh = best
        visits[order] = visits.get(order,0)+1
        attempted.update(key for key,_ in fresh)
        pending = remaining
        yield {key[0]:bounds for key,bounds in fresh}


def preflight(src,bounds,frame,base,motion,model,limits,stop,*,redistribute, refinements=40, speed_cap=None):
    """Recompute world poses and six-axis IK on each proposed clock."""
    from Trajectory_Search import ranked, spline_bounds, demand
    from core.f6_envelope import burden, priority
    start,end = bounds
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    dt = np.diff(src["time_s"])
    duration = (end-start)/speed
    dt = dt*(duration/dt.sum())
    best = np.inf
    for iteration in range(1+refinements if redistribute else 1):
        stop()
        x = start+speed*np.r_[0.,np.cumsum(dt)]
        x[-1] = end
        path = atxx_saved._replan_clock(src,x,frame,motion)
        path.pop("_side_joints",None)
        if src.get("_atxx_metrics") is not None:
            src["_atxx_metrics"]["ik"]+=1
        t = path["time_s"]
        if iteration and speed_cap is not None:
            local_speed = np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1)/np.diff(t)
            if np.any(local_speed > speed_cap+1e-6):
                break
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
                if "_side_joints" in src:
                    score=(score,float(np.linalg.norm(q[[0,-1]]-np.asarray(src["_side_joints"])[[0,-1]])))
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
        if speed_cap is None:
            dt *= duration/dt.sum()
        else:
            # Reserve travel time for each original segment, then distribute
            # only the spare time. Never extend the group or shift a neighbour.
            floor = np.linalg.norm(np.diff(src["display_mm"],axis=0),axis=1)/speed_cap
            spare = duration-floor.sum()
            if spare<=0:
                break
            dt = floor+dt*(spare/dt.sum())
    if not np.isfinite(best):
        raise ValueError("No continuous analytic IK within joint reserves")
    raise ValueError(f"Fixed-duration preflight failed · best time stretch {best:.4f}")


@measured
def relocated(key,kind,bounds,root):
    from core.f6_cell import _event, _messages
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    ctx,robot,_,_ = station._inputs
    motion,requested,maximum = ctx["vertical_config"]
    def stop():
        if _event.is_set():
            raise RuntimeError("ATXX cancelled")
    station._progress_event(_messages.put,kind,"candidate_start",
        f"ATXX {key} · IK and dynamics at X {bounds[0]:.2f} mm",group_status="running",candidate=key)
    spec,_ = load_model(checks.ROOT)
    model = AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    # Each worker keeps one source per revision within this pool.
    if not hasattr(_event, "atxx_sources"):
        _event.atxx_sources = {}
    stamp=(kind,(root/(kind+".seed.npz")).stat().st_mtime_ns)
    if stamp not in _event.atxx_sources:
        _event.atxx_sources[stamp] = source(root,kind)
    src = dict(_event.atxx_sources[stamp],_atxx_metrics=_event.atxx_metrics)
    path,it = preflight(src,bounds,ctx["product"],ctx["bases"][robot],motion,model,
                        limits(spec),stop,redistribute=kind in ("hole",SIDE),
                        refinements=4 if kind==SIDE else 40,
                        speed_cap=maximum if kind==SIDE else None)
    stop()
    mean = requested if kind=="flange" and "source_file" not in src else mean_speed(src)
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


def intervals(lo,hi,occupied,margin):
    """Usable X windows after reserving transfers on both sides of anchors."""
    cursor=lo
    for start,end in sorted(occupied):
        if start-margin>cursor:
            yield cursor,min(hi,start-margin)
        cursor=max(cursor,end+margin)
    if cursor<hi:
        yield cursor,hi


def nearby(bounds,gaps):
    start,end=bounds
    width=end-start
    seen={start}
    for delta in (10.,25.,50.,100.):
        for x in (start-delta,start+delta):
            if any(a<=x and x+width<=b for a,b in gaps):
                seen.add(x)
                yield x,x+width
    for a,b in sorted(gaps,key=lambda g: max(g[0]-start,end-g[1],0.)):
        if b-a>=width:
            for x in (min(max(start,a),b-width),a,b-width,(a+b-width)/2):
                if x not in seen:
                    seen.add(x)
                    yield x,min(b,x+width)


def anchor_windows(gaps,estimates):
    """Compare cheap estimated loads on either side before a fresh Side solve."""
    if not gaps:
        return
    a,b=max(gaps,key=lambda g:g[1]-g[0])
    # Put as much estimated work as possible into the other free windows.
    slack=[y-x for x,y in gaps if (x,y)!=(a,b)]
    pending=[]
    for width in sorted(estimates,reverse=True):
        fit=next((i for i,s in enumerate(slack) if width<=s),None)
        if fit is None:
            pending.append(width)
        else:
            slack[fit]-=width
    if pending and sum(pending)<.75*(b-a):
        left,right=0.,0.
        for width in pending:
            if left<right:
                left+=width
            else:
                right+=width
        yield a+left,b-right
    yield from sorted(gaps,key=lambda g:g[0]-g[1])


@measured
def imported(key,kind,bounds,root):
    from core.f6_cell import _event
    ctx,robot,_,_=station._inputs
    motion=ctx["vertical_config"][0]
    src=source(root,kind)
    from core.f6_cell import _messages
    station._progress_event(_messages.put,kind,"candidate_start",
        f"{kind} · checking saved TCP and joints at X {bounds[0]:.6f} mm",group_status="running",candidate=key)
    path={k:src[k] for k in ("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw",
                              "spray_on","met","rescheduled","executable")}
    if np.max(np.diff(path["time_s"]))>.010000001:
        path=atxx_saved._replan_clock(path,path["origin_x_mm"],ctx["product"],motion)
    conveyor(path,ctx["product"],motion)
    if "_side_joints" in src:
        path["_atxx_failed"]=not bool(src["source_passed"])
        path["_atxx_hint"]=src["_side_joints"]
        if len(path["time_s"])==len(src["_side_joints"]):
            path["_side_joints"]=src["_side_joints"]
    _event.atxx_path=path
    try:
        full=tuple(1000*motion["workspace_x_"+k+"_m"] for k in ("min","max"))
        try:
            item=checks.candidate(key,kind,full,root,saved_mean=mean_speed(src))
        except ValueError as exc:
            if "SPLINE" not in str(exc) or bool(src["source_passed"]):
                raise
            # Redistribute slack within the original interval before moving X.
            from core.aubo_preview import load_model
            from Axial_IK import AxialIK
            from D1_Vertical import limits
            spec,_=load_model(checks.ROOT)
            model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
            def stop():
                if _event.is_set():
                    raise RuntimeError("ATXX cancelled")
            _messages.put(f"{kind} · repairing joint timing within the saved window")
            revised,it=preflight(dict(src,_atxx_metrics=_event.atxx_metrics),bounds,ctx["product"],
                ctx["bases"][robot],motion,model,limits(spec),stop,redistribute=True,
                refinements=8,speed_cap=ctx["vertical_config"][2])
            _event.atxx_path=revised
            item=checks.candidate(key,kind,full,root,saved_mean=mean_speed(src))
            item["clock_refinements"]=it
    finally:
        del _event.atxx_path
    if not np.allclose([item["start_mm"],item["end_mm"]],bounds,atol=1e-5,rtol=0):
        raise ValueError("AT4 changed the saved interval")
    return dict(item,inspection=str(src["source_file"]))
