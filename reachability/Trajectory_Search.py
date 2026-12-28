"""Shared AUBO branch search for stationary and moving painting paths.

Proposals only. The caller must verify the actual spline, approach, CAD and
planning scene. Never infer free roll or a flexible clock from the pose data.
"""
import numpy as np
from scipy.interpolate import CubicSpline, BPoly
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from Aubo_Axial_Analytic import dimensions, TURN
from Compute_Backend import batch_poses_cpu


def branches(model, xyz, rotations, stop):
    """Track all eight analytic families in batches, including the fixed TCP."""
    from Aubo_Full_Pose import solver_frame, wrist_pose, JUMP
    wrist, tool = solver_frame(model)
    p, r = wrist_pose(xyz, rotations, tool)
    d1, d2, a2, a3, d4, d5, extension = dimensions(wrist)
    axis = r[:, :, 2]
    p5 = p - (d5 + extension)*axis
    radius = np.linalg.norm(p5[:, :2], axis=1)
    if np.any(radius < d2):
        return
    alpha = np.arctan2(p5[:, 1], p5[:, 0])
    theta = np.arcsin(d2/radius)
    for q1 in (alpha+theta, alpha+np.pi-theta):
        radial = np.c_[np.cos(q1), np.sin(q1), np.zeros_like(q1)]
        tangent = np.c_[np.sin(q1), -np.cos(q1), np.zeros_like(q1)]
        wrist_angle = np.arccos(np.clip(np.sum(axis*tangent, axis=1), -1, 1))
        if np.any(abs(np.sin(wrist_angle)) < 1e-9):
            continue
        for sign in (1, -1):
            stop()
            beta = np.arctan2(axis[:, 2]*sign, np.sum(axis*radial, axis=1)*sign)
            p4 = p5-d4*(-np.sin(beta)[:, None]*radial + np.cos(beta)[:, None]*[0, 0, 1])
            u = np.sum(p4*radial, axis=1)
            z = p4[:, 2]-d1
            cosine = (u*u+z*z-a2*a2-a3*a3)/(2*a2*a3)
            if np.max(abs(cosine)) > 1:
                continue
            for q3 in (np.arccos(cosine), -np.arccos(cosine)):
                q2 = np.arctan2(-u, z)-np.arctan2(-a3*np.sin(q3), a2+a3*np.cos(q3))
                q = np.c_[q1, q2, q3, beta-q2+q3, wrist_angle*sign, np.zeros_like(q1)]
                _, actual, *_ = batch_poses_cpu(wrist, q, stop)
                delta = actual.transpose(0, 2, 1) @ r
                q[:, 5] = np.arctan2(delta[:, 1, 0], delta[:, 0, 0])
                q = np.unwrap(q, axis=0)
                q += TURN*np.rint((model.center-(q.min(0)+q.max(0))/2)/TURN)
                if (not np.isfinite(q).all() or np.any(q < model.lower) or np.any(q > model.upper)
                        or np.max(abs(np.diff(q, axis=0))) > JUMP):
                    continue
                points, frames, *_ = batch_poses_cpu(model, q, stop)
                if (np.allclose(points, xyz, atol=1e-6, rtol=0)
                        and np.allclose(frames, rotations, atol=1e-6, rtol=0)):
                    yield q


def demand(clock, q, limits):
    """Time stretch estimates at each knot. Certification uses full intervals."""
    curve = CubicSpline(clock, q, bc_type="natural")
    return np.maximum(np.max(abs(curve(clock, 1))/limits[0], axis=1),
                      np.sqrt(np.max(abs(curve(clock, 2))/limits[1], axis=1)))


def ranked(model, xyz, rotations, clock, limits, stop, *, edges=None):
    """Rank complete solutions by estimated duration, preserving source order."""
    t = np.asarray(clock, float)
    if (t.ndim != 1 or len(t)<2 or np.shape(xyz)!=(len(t),3)
            or np.shape(rotations)!=(len(t),3,3) or not np.isfinite(t).all()
            or np.any(np.diff(t)<=0) or not np.isfinite(xyz).all()
            or not np.isfinite(rotations).all()):
        raise ValueError("Invalid painting pose sequence or source clock")
    edges = np.asarray([0,len(t)-1] if edges is None else edges)
    if edges[0]!=0 or edges[-1]!=len(t)-1 or np.any(np.diff(edges)<=0):
        raise ValueError("Incomplete painting phase boundaries")
    choices = []
    for q in branches(model, xyz, rotations, stop):
        load = demand(t, q, limits)
        stretch = np.array([np.max(load[i:k+1]) for i,k in zip(edges, edges[1:])])
        cost = np.diff(t[edges]) @ np.maximum(1., stretch)
        margin = np.minimum(q-model.lower, model.upper-q).min()
        choices.append((cost, -margin, q, stretch))
    for _, _, q, stretch in sorted(choices, key=lambda row:row[:2]):
        yield q, stretch


def aimed_frames(model, points, frames, offset_deg):
    """Free axial roll only. Orient the bent wrist towards the shoulder."""
    delta = points - model.chain[0][0]
    local = np.einsum('nji,nj->ni', frames, delta)
    angle = np.unwrap(np.arctan2(local[:,1],local[:,0]))
    roll = gaussian_filter1d(angle, 10) + np.deg2rad(offset_deg)
    return frames @ Rotation.from_rotvec(np.c_[np.zeros((len(roll),2)),roll]).as_matrix()


def spline_bounds(t, q, model, limits, reserve):
    """Conservative continuous position, speed and acceleration hulls."""
    curve = CubicSpline(t,q,bc_type="natural",extrapolate=False)
    hull, v, a = [BPoly.from_power_basis(curve.derivative(i)).c for i in range(3)]
    if not all(np.isfinite(x).all() for x in (hull,v,a)):
        raise ValueError("Non-finite painting spline")
    margin = np.minimum(hull-model.lower,model.upper-hull).min(axis=(0,1))
    vr = np.abs(v).max(axis=(0,1))/limits[0]
    ar = np.abs(a).max(axis=(0,1))/limits[1]
    return curve, dict(margin_deg=np.rad2deg(margin),reserve_deg=float(np.rad2deg(reserve)),
                       velocity_ratio=vr,acceleration_ratio=ar,
                       position_ok=bool(np.all(margin>=reserve)),
                       dynamics_ok=bool(np.all(vr<=1) and np.all(ar<=1)))


def proposals(model,positions,rotations,clock,limits,stop):
    """Rank by worst normalized knot demand. Never treats ranking as approval."""
    from Aubo_Full_Pose import search, solver_frame
    from Aubo_Axial_Analytic import NAMES
    if tuple(getattr(model,"names",()))!=NAMES or len(clock)<2:return
    try:solver_frame(model)
    except ValueError:return
    # Try whole analytic families first. Keep the row graph for alternative
    # physical windings and configurations close to branch mergers.
    seen=[]
    for q,_ in ranked(model,positions,rotations,clock,limits,stop):
        seen.append(q)
        yield q
    result=search(model,positions,rotations,stop,lambda _:None)
    if not result["continuous"]:return
    dt=np.diff(clock)[:,None]
    def score(q):
        v=np.diff(q,axis=0)/dt
        a=2*np.diff(v,axis=0)/(dt[1:]+dt[:-1])
        return max(np.max(abs(v)/limits[0]),np.sqrt(np.max(abs(a)/limits[1],initial=0.)))
    for q in sorted([result["joints_rad"],*result["alternatives"]],key=score):
        if not any(np.allclose(q,old,atol=1e-10,rtol=0) for old in seen):
            yield q


def verified(model, positions, rotations, clock, limits, stop, validate):
    """Only return results from the calling stage's complete validator.

    Rejection is represented by None. Failures of the scene, cancellation
    and unexpected exceptions must propagate, never count as a valid branch.
    """
    for q in proposals(model,positions,rotations,clock,limits,stop):
        stop()
        result = validate(q)
        stop()
        if result is not None:
            yield result
