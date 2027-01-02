"""Last-resort Side proposals. Preserve product strokes and recheck AT2 through AT4."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from core.side_motion import RESERVE_RAD
from core.side_reschedule import rebuild
from core.side_roll_search import choose, complete_families, families, probes
from core.side_speed import knots, phase_load
from core.side_trajectory import trajectory
from Trajectory_Search import branches, spline_bounds


def placements(plan, vertical, base, speed):
    """Centre conveyor travel at the station, then explore nearby starting positions."""
    if (speed <= 0 or plan.get("relative_speed") != 0 or plan.get("turn_strength")
            or not 2 <= len(plan.get("schedule", ())) <= 50
            or any("section" not in s or "offset_x" not in s for s in plan["schedule"])):
        return
    edges = knots(plan)
    if not np.all(np.diff(edges) > 0):
        return
    duration = edges[-1] - edges[0]
    lo, hi = plan["reference_s"]
    origin = vertical["rows"][0]["left"] - vertical["rows"][0]["xmax"]
    first = 1000*base[0,3] - speed*duration/2
    seen = set()
    for step in (0, -2, 2, -4, 4):
        x = 25*(round(first/25) + step)
        start = float(np.clip((x-origin)/speed, lo, hi-duration))
        if start in seen:
            continue
        seen.add(start)
        trial = rebuild(plan, start + duration/2, 1.)
        if trial is not None:
            yield trial


def rolls(path, plan, model, base, walls, screen, stop):
    """Find a connected sequence of axial rolls in one shoulder/elbow/wrist family."""
    t = path["time_s"]
    idx = np.unique(np.r_[np.searchsorted(t, knots(plan)-1e-8),
                          np.linspace(0, len(t)-1, min(80, len(t)), dtype=int)])
    q, layer, spin = probes(model, path, base, idx, stop)
    if not len(q):
        return
    labels = families(model, q, stop)
    gap = np.concatenate([walls.margins(q[i:i+256], stop) for i in range(0, len(q), 256)])
    keep = gap > 0
    keep[keep] = complete_families(layer[keep], labels[keep], len(idx))
    ids = np.flatnonzero(keep)
    for batch in range(0, len(ids), 20000):
        stop()
        group = ids[batch:batch+20000]
        keep[group] = screen(q[group], path["origin_x_mm"][idx[layer[group]]])
    bins = np.rint(spin*12/np.pi).astype(int) % 24
    for label in np.unique(labels[keep]):
        ok = keep & (labels == label)
        safe = np.zeros((len(idx), 24), bool)
        safe[layer[ok], bins[ok]] = True
        if not safe.any(axis=1).all():
            continue
        # Prefer the interior of the free angular interval. Smoothing and
        # retiming can otherwise push a boundary solution back into contact.
        penalty = sum((~safe[layer, (bins+j)%24]) * (1. if abs(j)==1 else .3)
                      for j in (-2, -1, 1, 2))
        angles = choose(q, layer, spin, ok, t[idx], stop,
                        penalty=.6*penalty + .03/np.maximum(.01, gap))
        if angles is not None:
            phases = np.interp(t[idx], knots(plan), np.arange(len(knots(plan))))
            yield int(label), phases, angles


def smooth_roll(t, times, angles, width):
    grid = np.linspace(t[0], t[-1], len(t))
    profile = gaussian_filter1d(np.interp(grid, times, angles),
                                width/(grid[1]-grid[0]), mode="nearest")
    return np.interp(t, grid, profile)


def solve(plan, roll, label, ctx, *, repair=False):
    """Recompute the full moving IK after each change of phase durations."""
    vertical, speed, frame, base, model, limits, maximum, walls, stop = ctx
    for _ in range(7):
        stop()
        if plan is None or plan["seconds"] > 300:
            return
        path = trajectory(vertical, plan, speed, frame, stop)
        t = path["time_s"]
        if len(t) > 30000:
            return
        edges = knots(plan)
        spin = roll(t, edges)
        rot = Rotation.from_quat(path["world_quat_xyzw"])*Rotation.from_euler("z", spin[:,None])
        path["world_quat_xyzw"] = rot.as_quat()
        xyz = (path["world_mm"]/1000-base[:3,3]) @ base[:3,:3]
        target = base[:3,:3].T @ rot.as_matrix()
        q = next((row for row in branches(model, xyz, target, stop)
                  if families(model, row[:1], stop)[0] == label), None)
        if q is None:
            return
        load = phase_load(path, plan, q, limits, maximum)
        if load.max() <= 1:
            _, check = spline_bounds(t, q, model, limits, RESERVE_RAD)
            if check["position_ok"] and check["dynamics_ok"] and walls.margin(q[::16], stop)>0:
                path.update(rescheduled=True, roll_search=True, roll_family=label, _atx_joints=q)
                return dict(plan, order_change="Side roll corridor", contact_retry=True), path, spin
        if repair:
            # Hold the exit fixed when repairing an early contact.
            factors = np.where(load > .99, load*1.05, 1.)
            centre = t[-1] - np.diff(edges) @ factors / 2
        else:
            factors = np.clip(load*1.06, .83, 1.6)
            centre = (t[0]+t[-1])/2
        plan = rebuild(plan, centre, factors)


def screened(result, screen, ctx, *, remaining=2, previous=None):
    """Repair a blocked transfer with smooth axial rotation, keeping the spray axis."""
    plan, path, spin = result
    t = path["time_s"]
    def blocked(p):
        ids = np.unique(np.r_[np.arange(0, len(p["time_s"]), 6), len(p["time_s"])-1])
        return ids[~screen(p["_atx_joints"][ids], p["origin_x_mm"][ids])]
    collisions = blocked(path) if previous is None else previous
    if not len(collisions):
        yield plan, path
        return
    edges = knots(plan)
    phases = np.searchsorted(edges, t[collisions], side="right")-1
    phases = np.clip(phases, 0, len(edges)-2)
    phase = int(np.bincount(phases).argmax())
    centre = (edges[phase]+edges[phase+1])/2
    width = np.clip(.9*(edges[phase+1]-edges[phase]), 1.2, 3.)
    partial = None
    for angle in (-45, 45, -60, 60):
        def corrected(clock, new_edges):
            mapped = np.interp(clock, new_edges, edges)
            u = np.clip(1-abs(mapped-centre)/width, 0., 1.)
            delta = np.deg2rad(angle)*u**3*(10-15*u+6*u*u)
            return smooth_roll(clock, clock, np.interp(mapped, t, spin)+delta, .08)
        fixed = solve(plan, corrected, path["roll_family"], ctx, repair=True)
        if not fixed:
            continue
        hits = blocked(fixed[1])
        if not len(hits):
            yield fixed[:2]
            return
        # Continue from the best partial repair only if it clears the
        # targeted phase without introducing contact in any new phase.
        if remaining and len(hits) < len(collisions):
            other = np.searchsorted(knots(fixed[0]), fixed[1]["time_s"][hits], side="right")-1
            other = np.clip(other, 0, len(edges)-2)
            if (phase not in other and np.isin(other, phases).all()
                    and (partial is None or len(hits) < len(partial[1]))):
                partial = fixed, hits
    if partial:
        yield from screened(partial[0], screen, ctx, remaining=remaining-1, previous=partial[1])


def candidates(plan, ctx, screen, progress, *, centred_only=False):
    vertical, speed, frame, base, model, _, _, walls, stop = ctx
    for trial in placements(plan, vertical, base, speed):
        stop()
        path = trajectory(vertical, trial, speed, frame, stop)
        progress(f"[F6] Searching axial roll corridors at X {path['origin_x_mm'][0]:.1f} mm")
        for label, phases, angles in rolls(path, trial, model, base, walls, screen, stop):
            progress(f"[F6] Connected roll family {label} across {len(phases)} anchors")
            for width in (.25, .4):
                def profile(t, edges):
                    times = np.interp(phases, np.arange(len(edges)), edges)
                    return smooth_roll(t, times, angles, width)
                result = solve(trial, profile, label, ctx)
                if result:
                    yield from screened(result, screen, ctx)
        if centred_only:
            break


def recover(plan, vertical, speed, frame, base, workspace, vertices, faces,
            name, event, stop, progress, maximum):
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    from core.aubo_preview import load_model
    from core.aubo_workplace import saved_bases, signature
    from core.side_wall import WallScreen
    from core.side_roll_search import make_screen

    spec, mesh = load_model(workspace)
    model = AxialIK(spec["urdf"], spec["base"], spec["tip"], spec["joints"])
    ctx = (vertical, speed, frame, base, model, limits(spec), min(maximum, vertical["max_speed"], 350.),
           WallScreen(spec, mesh, base), stop)
    # An independent proposal generator. Sparse MoveIt probes can reject
    # an entire family even when the smoothed, retimed path would be clear.
    try:
        from core.side_mesh_probe import local_screen
        progress("[F6] Local STL search for a continuous roll sequence")
        local = local_screen(spec, mesh, ctx[-2], frame, vertices, faces, stop)
        for trial, path in candidates(plan, ctx, local, progress, centred_only=True):
            progress(f"[F6] Local STL candidate with {len(path['time_s'])} knots")
            yield dict(trial, order_change="Local STL roll corridor"), path
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        stop()
        progress(f"[F6] Local STL search unavailable · {exc}")
    progress("[F6] Searching roll alternatives with MoveIt")
    report = dict(workplace_sha256=signature(name, base, saved_bases(workspace)))
    screen = make_screen(spec, report, frame, base, workspace, vertices, faces, name, event, stop, progress)
    yield from candidates(plan, ctx, screen, progress)
    progress("[F6] Roll search exhausted")
