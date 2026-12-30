"""Run-local conveyor placement and IK ranking. Neither is a certificate."""
import numpy as np


def balanced_shift(world_mm, base, model, low, high):
    """Minimize the farthest TCP distance to the shoulder over allowed X shifts.

    The largest squared distance is convex. Its active knot supplies a
    subgradient, including when several points tie. Use all timed TCP knots.
    """
    if low > high:
        raise ValueError("Empty conveyor shift interval")
    shoulder = base[:3, 3].copy()
    if getattr(model, "chain", None):
        shoulder = shoulder + base[:3, :3] @ model.chain[0][0]
    delta = np.asarray(world_mm) - shoulder * 1000
    if not np.isfinite(delta).all() or not np.isfinite([low, high]).all():
        raise ValueError("Non-finite conveyor envelope")
    x = delta[:, 0]
    radial2 = np.square(delta[:, 1:]).sum(axis=1)
    for _ in range(40):
        if high - low < 1e-5:
            break
        mid = (low + high) / 2
        active = np.argmax((x + mid)**2 + radial2)
        if x[active] + mid > 0:
            high = mid
        else:
            low = mid
    return float((low + high) / 2)


def burden(check):
    # A clock stretch scales velocity linearly and acceleration quadratically.
    return max(max(check["velocity_ratio"]), np.sqrt(max(check["acceleration_ratio"])))


def priority(check, q):
    """Prefer headroom, then joint reserve and shorter wrist travel."""
    return (burden(check), -min(check["margin_deg"]), np.abs(np.diff(q[:, 3:], axis=0)).sum())
