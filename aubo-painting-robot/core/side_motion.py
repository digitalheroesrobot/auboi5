"""F only. Validate the specified conveyor clock and exact natural cubic in joint space."""
import numpy as np

# Additional F planning reserve inside the URDF stops, separate from dynamic scaling.
RESERVE_RAD = np.deg2rad(1.0)


def conveyor(path, frame, motion):
    lo = 1000 * float(motion["workspace_x_min_m"])
    hi = 1000 * float(motion["workspace_x_max_m"])
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    t = np.asarray(path["time_s"], float)
    x = np.asarray(path["origin_x_mm"], float)
    world = np.asarray(path["world_mm"], float)
    display = np.asarray(path["display_mm"], float)
    quat = np.asarray(path["world_quat_xyzw"], float)
    if (not np.isfinite([lo, hi, speed]).all() or hi <= lo or speed <= 0 or
            t.ndim != 1 or t.size < 2 or x.shape != t.shape or
            world.shape != (t.size, 3) or display.shape != world.shape or
            quat.shape != (t.size, 4) or not np.isfinite(np.c_[t,x,world,display,quat]).all() or
            not np.allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-7)):
        raise ValueError("Invalid F conveyor settings or trajectory samples")
    dt = np.diff(t)
    if (t[0] < 0 or np.any(dt <= 0) or np.any(dt > .010000001) or
            np.any(np.diff(x) <= 0) or x[0] < lo-1e-7 or x[-1] > hi+1e-7 or
            not np.allclose(x, lo+speed*t, rtol=0, atol=1e-7)):
        raise ValueError("F time or product X disagrees with the configured conveyor")
    expected = world.copy()
    expected[:, 0] += 1000*frame[0, 3]-x
    if not np.allclose(expected, display, rtol=0, atol=1e-7):
        raise ValueError("F product-relative path disagrees with conveyor motion")
    return speed


def bounds(t, q, model, spec):
    from Trajectory_Search import spline_bounds
    from D1_Vertical import limits
    velocity, acceleration = limits(spec)
    lo, hi = np.asarray(model.lower), np.asarray(model.upper)
    if (q.shape != (len(t), 6) or lo.shape != (6,) or hi.shape != (6,) or
            not np.isfinite([lo,hi]).all() or np.any(hi <= lo)):
        raise ValueError("Invalid six-axis F joint data")
    return spline_bounds(t,q,model,(velocity,acceleration),RESERVE_RAD)


def midpoints(path, spline, model, base, frame, stop):
    from Compute_Backend import batch_fk_cpu
    from scipy.spatial.transform import Rotation
    t = path["time_s"]
    tm = t[:-1]+np.diff(t)/2
    x = path["origin_x_mm"]
    xm = x[:-1]+np.diff(x)/2
    q = spline(tm)
    p, r, *_ = batch_fk_cpu(model, q, stop)
    display = 1000*(p@base[:3,:3].T+base[:3,3])
    display[:,0] += 1000*frame[0,3]-xm
    return dict(display_mm=display, world_quat_xyzw=Rotation.from_matrix(base[:3,:3]@r).as_quat(),
                origin_x_mm=xm, joints_rad=q, met=True)
