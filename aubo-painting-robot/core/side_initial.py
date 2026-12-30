"""Bounded, in-memory Side F6 ranking. Sparse IK never certifies a path."""
import numpy as np
from scipy.spatial.transform import Rotation

from core.f6_envelope import balanced_shift
from core.side_reschedule import _orders, rebuild
from core.side_trajectory import trajectory
from core.side_wall import sampled_gap, wall_cost
from core.side_order import optimized
from itertools import chain
from Trajectory_Search import aimed_frames, branches


def traversals(cycle, cap):
    """Keep every spray witness. Compare both directions at two seams."""
    yield dict(cycle, order_change="forward")
    for plan in _orders(cycle, cap):
        yield plan
        if plan["order_change"] == "rotate":
            reverse = next(_orders(plan, cap))
            yield dict(reverse, order_change="rotate reverse")


def placements(plan, path, speed, base, model, *, expand_if=None, preferred_x_mm=None):
    lo, hi = plan["reference_s"]
    t = path["time_s"]
    centre = (t[0]+t[-1])/2
    left, right = (lo-t[0])*speed, (hi-t[-1])*speed
    if left > right:
        return
    best = balanced_shift(path["world_mm"], base, model, left, right)
    # The two late proposals leave room for preceding groups in ATXX.
    seen = []
    shifts=[left+.94*(right-left), left+.73*(right-left), best]
    if preferred_x_mm is not None:
        dx=float(preferred_x_mm)-float(path["origin_x_mm"][0])
        if left<=dx<=right:
            shifts.insert(0,dx)
    def candidates():
        yield from shifts
        # Probe the full connected interval only if preferred clocks failed.
        if expand_if is not None and expand_if():
            for fraction in (.06,.27,.5,0.,1.):
                yield left+fraction*(right-left)
    for shift in candidates():
        if all(abs(shift-old) > .5 for old in seen):
            seen.append(shift)
            yield centre+shift/speed, shift


def score(q, t, limits, model):
    """Estimate clock stretch, wrist travel and proximity to joint limits."""
    dt = np.diff(t)
    delta = np.diff(q, axis=0)
    v = delta/dt[:, None]
    a = 2*np.diff(v, axis=0)/(dt[1:]+dt[:-1])[:, None]
    stretch = max(1., np.max(abs(v)/limits[0]),
                  np.sqrt(np.max(abs(a)/limits[1], initial=0.)))
    margin = min((q-model.lower).min(), (model.upper-q).min())
    wrist = np.sum(abs(delta[:, 3:])/limits[0][3:])
    return (t[-1]-t[0])*stretch + .1*wrist + .05/max(.01, margin)


def turn_path(vertical, plan, speed, frame, surface, stop):
    """Keep tangent blending only at transfers whose spray rays stay on CAD."""
    from core.side_validation import clearance
    path = trajectory(vertical, plan, speed, frame, stop)
    if surface is None:
        return plan, path
    clearance(path, frame, surface, stop)
    if path["met"]:
        return plan, path
    bad = path["too_close"] | path["too_far"] | path["bad_spray"]
    if np.any(bad & ~path["transfer"]):
        return None
    starts = [i["start_s"] for i in plan["schedule"]]
    links = np.unique(np.searchsorted(starts, path["time_s"][bad]-1e-9))
    plan = dict(plan, original_links=links.tolist())
    path = trajectory(vertical, plan, speed, frame, stop)
    clearance(path, frame, surface, stop)
    if path["met"]:
        return plan, path


def proposals(vertical, cycle, speed, frame, base, model, limits, stop, surface=None, *, walls=None, ranked=False):
    """Evaluate only sparse knots, then send a few distinct poses to dense IK."""
    lo, hi = cycle["reference_s"]
    choices = []
    cap = vertical["max_speed"]-speed
    orders = chain(traversals(cycle,cap), optimized(cycle,cap,limits,stop))
    visited = set()
    for order in orders:
        stop()
        token = tuple((i.get("row"),i["offset_x"],i["up"],i["transfer_s"],
                       i["section"]["low"],i["section"]["high"]) for i in order["schedule"])
        if token in visited:
            continue
        visited.add(token)
        plan = rebuild(dict(order, turn_strength=.2), (lo+hi)/2, 1.)
        if plan is None:
            continue
        # Link clearance is independent of placement and free axial roll.
        # Defer the mesh queries until a traversal has a continuous IK proposal.
        # The unblended clock is cheaper and used only to rank candidates.
        # Dense search compares both turn laws after CAD checks.
        path = trajectory(vertical, dict(plan,turn_strength=0.), speed, frame, stop)
        t = path["time_s"]
        edges = [item[k] for item in plan["schedule"] for k in ("start_s","end_s")]
        idx = np.unique(np.r_[np.arange(0,len(t),5), np.searchsorted(t, np.array(edges)-1e-8)])
        frames = base[:3,:3].T @ Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
        before=len(choices)
        preferred=1000.*frame[0,3]
        for centre,shift in placements(plan,path,speed,base,model,
                                       expand_if=lambda:len(choices)==before,
                                       preferred_x_mm=preferred):
            stop()
            xyz = ((path["world_mm"]+[shift,0,0])/1000-base[:3,3]) @ base[:3,:3]
            # Smooth on the actual clock before decimation, as in dense _search.
            axes = aimed_frames(model, xyz, frames, 0.)[idx]
            for roll in (200,180,220):
                stop()
                target = axes @ Rotation.from_euler("z",roll,degrees=True).as_matrix()
                best = None
                for q in branches(model, xyz[idx], target, stop):
                    cost = score(q, t[idx], limits, model)
                    if best is not None and cost >= best[0]:
                        continue
                    gap = sampled_gap(walls,q,stop,np.searchsorted(t[idx],np.array(edges)-1e-8))
                    if gap <= 0:
                        continue
                    cost += wall_cost(gap)
                    if best is None or cost < best[0]:
                        best = cost, q[0].copy()
                if best is not None:
                    choices.append((best[0], plan, centre, roll, best[1]))
    # Favor a different traversal or placement on the second dense probe.
    seen = set()
    checked = {}
    for cost, plan, centre, roll, seed in sorted(choices, key=lambda row: row[0]):
        key = (plan["order_change"], centre)
        if key in seen:
            continue
        if surface is not None:
            tag = plan["order_change"]
            if tag not in checked:
                pair = turn_path(vertical,plan,speed,frame,surface,stop)
                checked[tag] = pair[0] if pair is not None else None
            plan = checked[tag]
            if plan is None:
                continue
        seen.add(key)
        row = plan, centre, roll, seed
        yield (cost,row) if ranked else row
        if len(seen) == 3:
            break

