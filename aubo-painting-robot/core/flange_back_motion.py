"""Moving flange-back proposals. Full F6 validation remains mandatory."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from core.side_motion import RESERVE_RAD
from core.f6_retime import interval_floor
from Trajectory_Search import aimed_frames, demand, ranked, spline_bounds


def slow_intervals(t, load):
    """Spread a local acceleration peak over neighbouring travel intervals."""
    radius = max(2, min(60, round(.17/np.median(np.diff(t)))))
    excess = np.maximum(0., 1.10*load-1.)
    penalty = gaussian_filter1d(maximum_filter1d(excess, size=2*radius+1), radius/2)
    return np.diff(t)*(1+np.maximum(penalty[:-1], penalty[1:]))


def back_schedules(curve, product, base, config, model, limits, stop, progress, result):
    from core.flange_auto import OFFSETS, ROLLS, sample
    motion, requested, maximum = config
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    lo, hi = [1000*motion["workspace_x_"+k+"_m"] for k in ("min", "max")]
    maximum = min(float(maximum), 350.)
    if (not np.isfinite([speed, lo, hi, requested, maximum]).all() or
            not 0 < speed < maximum or requested <= 0 or hi <= lo):
        raise ValueError("Invalid flange-back speed or conveyor window")
    duration = curve[0]/min(requested, maximum, 175.)
    if duration*speed > hi-lo:
        raise ValueError("Flange-back guide exceeds the conveyor window")
    elapsed, display, frames = sample(curve, product, duration)
    origin = product[0, 3]*1000
    center = base[0, 3]*1000+origin-display[:, 0].mean()
    stats = result.setdefault("back_search", dict(trials=0, continuous=0, certified=0))
    for offset in OFFSETS:
        for reverse in (False, True):
            step = -1 if reverse else 1
            floor = interval_floor(dict(display_mm=display[::step]), speed, maximum)
            for roll in ROLLS:
                stop()
                stats["trials"] += 1
                if stats["trials"] % 20 == 1:
                    progress(f"[Flange back] X offset {offset:g} mm · both directions · "
                             f"{stats['continuous']} continuous IK trials")
                t = np.r_[0., np.cumsum(np.maximum(floor, np.diff(elapsed)))]
                xyz = display[::step]
                local = base[:3, :3].T@frames[::step]
                arc = np.linspace(0., curve[0], len(t))[::step]
                for iteration in range(9):
                    stop()
                    if t[-1]*speed > hi-lo or t[-1] > 299.99:
                        break
                    if np.diff(t).max() > .0100000001:
                        # Sample the original guide on the repaired clock, then
                        # solve again. Never interpolate a certificate.
                        clock = np.linspace(0., t[-1], int(np.ceil(t[-1]/.01))+1)
                        arc = CubicSpline(t, arc)(clock)
                        if np.any(step*np.diff(arc) <= 0):
                            break
                        t = clock
                        xyz = curve[1](arc)@product[:3, :3].T+product[:3, 3]*1000
                        local = base[:3, :3].T@product[:3, :3]@curve[2](arc).as_matrix()
                    start = np.clip(center+offset-speed*t[-1]/2, lo, hi-speed*t[-1])
                    x = start+speed*t
                    world = xyz.copy()
                    world[:, 0] += x-origin
                    pos = (world/1000-base[:3, 3])@base[:3, :3]
                    target = aimed_frames(model, pos, local, roll)
                    repair = None
                    for q, _ in ranked(model, pos, target, t, limits, stop):
                        _, report = spline_bounds(t, q, model, limits, RESERVE_RAD)
                        if not report["position_ok"]:
                            continue
                        if iteration == 0 and repair is None:
                            stats["continuous"] += 1
                        if report["dynamics_ok"]:
                            if np.any(interval_floor(dict(display_mm=xyz), speed, maximum) >
                                      np.diff(t)+1e-8):
                                break
                            stats["certified"] += 1
                            result["reverse_traversal"] = reverse
                            progress(f"[Flange back] {t[-1]:.2f} s · roll {roll}° · X {start:.1f} mm")
                            yield dict(time_s=(x-lo)/speed, origin_x_mm=x, display_mm=xyz,
                                       world_mm=world, world_quat_xyzw=Rotation.from_matrix(
                                           base[:3, :3]@target).as_quat(),
                                       spray_on=np.ones(len(x), bool), met=True,
                                       rescheduled=True, executable=False)
                            repair = None
                            break
                        dt = slow_intervals(t, demand(t, q, limits))
                        if repair is None or dt.sum() < repair.sum():
                            repair = dt
                    if repair is None:
                        break
                    # Transport moves during the extra time. Recompute every
                    # TCP, wrist orientation and joint solution on the new clock.
                    t = np.r_[0., np.cumsum(repair)]
