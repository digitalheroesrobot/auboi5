"""Conveyor-aware local timing for a fixed Large Opening guide. Proposals only."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from core.f6_envelope import priority
from core.side_motion import RESERVE_RAD
from Trajectory_Search import demand, ranked, spline_bounds


def slower_clock(elapsed, distance, load, nominal, window):
    """Spread a dynamic peak into its shoulders, then resample the exact guide."""
    dt = np.diff(elapsed)
    radius = max(2, int(.05/dt.mean()))
    peak = maximum_filter1d(np.maximum(1., 1.12*load), size=2*radius+1)
    stretch = gaussian_filter1d(peak, .55*radius)
    clock = np.r_[0., np.cumsum(dt*(stretch[:-1]+stretch[1:])/2)]
    duration = clock[-1]
    if not elapsed[-1] < duration <= window:
        return None
    # Bound the speed of the interpolated arc clock, including between knots.
    arc = CubicSpline(clock, distance)
    from scipy.interpolate import BPoly
    velocity = BPoly.from_power_basis(arc.derivative()).c
    if velocity.min() <= 0:
        return None
    duration *= max(1., velocity.max()/nominal)
    if duration > window:
        return None
    count = int(np.ceil(duration/min(.01, 2./nominal)))
    if count >= 30000:
        return None
    s = arc(np.linspace(0.,clock[-1],count+1))
    s[[0,-1]] = distance[[0,-1]]
    return np.linspace(0.,duration,count+1), s


def recover(curve, product, base, config, model, limits, stop, progress, meter,
            samples, starts, rolls):
    """Re-solve moving IK on each new clock. Never stretch a saved joint path."""
    motion, requested, maximum = config
    nominal = min(requested, maximum, 350.)
    speed = motion["workspace_conveyor_speed_mm_s"]
    lo, hi = (1000*motion["workspace_x_"+key+"_m"] for key in ("min","max"))
    window = min(299.99, (hi-lo)/speed)
    initial = np.linspace(0.,curve[0],len(samples[0]))
    if meter:
        meter.total += len(starts)*len(rolls)
    for start in starts:
        for roll in (meter.rolls(rolls) if meter else rolls):
            stop()
            if meter:
                meter.begin(f"Large Opening · adaptive timing · X {start:.1f} mm · roll {roll}°")
            spin = Rotation.from_euler("z",roll,degrees=True).as_matrix()
            elapsed, display, frames = samples
            distance = initial
            for iteration in range(6):
                stop()
                if iteration:
                    display = curve[1](distance)@product[:3,:3].T + 1000*product[:3,3]
                    frames = product[:3,:3]@curve[2](distance).as_matrix()
                # Keep the entrance anchored unless the retimed exit hits the window.
                x = min(start,hi-speed*elapsed[-1]) + speed*elapsed
                world = display.copy()
                world[:,0] += x-1000*product[0,3]
                points = (world/1000-base[:3,3])@base[:3,:3]
                target = base[:3,:3].T@frames@spin
                winner = repair = None
                for q,_ in ranked(model,points,target,elapsed,limits,stop):
                    _, report = spline_bounds(elapsed,q,model,limits,RESERVE_RAD)
                    if not report["position_ok"]:
                        continue
                    if report["dynamics_ok"]:
                        cost = priority(report,q)
                        if winner is None or cost < winner[0]:
                            winner = cost,q
                    elif winner is None:
                        clock = slower_clock(elapsed,distance,demand(elapsed,q,limits),nominal,window)
                        if clock is not None and (repair is None or clock[0][-1] < repair[0][-1]):
                            repair = clock
                if winner is not None:
                    progress(f"[Large Opening] Local timing · X {x[0]:.1f} mm · roll {roll}° · {elapsed[-1]:.3f} s")
                    yield dict(time_s=(x-lo)/speed,origin_x_mm=x,display_mm=display,world_mm=world,
                               world_quat_xyzw=Rotation.from_matrix(frames@spin).as_quat(),
                               spray_on=np.ones(len(x),bool),met=True,rescheduled=True,
                               executable=False,_atx_joints=winner[1])
                    break
                if repair is None:
                    break
                elapsed, distance = repair
