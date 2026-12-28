"""Fixed-pose vertical passage, sampled planning checks only. Units m, rad, s."""
import numpy as np
from Aubo_Axial_Analytic import axial_branches, dimensions, track_branch, TURN
from Compute_Backend import batch_fk_cpu


def limits(spec):
    out = []
    for key in ("velocity", "acceleration"):
        rows = [spec["limits"][name] for name in spec["joints"]]
        values = np.array([r["max_"+key] for r in rows], float)
        if (values.shape != (6,) or not np.isfinite(values).all() or np.any(values <= 0)
                or not all(r["has_"+key+"_limits"] for r in rows)):
            raise ValueError("D1 requires six enabled joint "+key+" limits")
        out.append(values)
    return out


def demand(q, t, bounds):
    """Include mirrored end speeds at both zero-speed reversals."""
    dt = np.diff(t)[:, None]
    if len(q)<3 or not np.isfinite(q).all() or not np.isfinite(dt).all() or np.any(dt<=0):
        return np.inf
    dq = np.diff(q, axis=0)
    if np.max(abs(dq)) > .26:
        return np.inf
    v = dq/dt
    a = np.diff(np.vstack((-v[0],v,-v[-1])), axis=0)/np.vstack((dt[0],(dt[1:]+dt[:-1])/2,dt[-1]))
    return float(max(np.max(abs(v)/bounds[0]),np.max(abs(a)/bounds[1])))


def paths(model, positions, rotations, t, bounds, stop, diagnostics=None, *, center_roll=False):
    """Follow each shoulder/elbow/wrist branch through every original row."""
    if diagnostics is not None:
        diagnostics.setdefault("reason","unsupported model or orientation")
    geom = dimensions(model)
    if geom is None or len(t)<3 or not np.allclose(rotations, rotations[0], atol=1e-8,rtol=0):
        return []
    if diagnostics is not None and "best_ratio" not in diagnostics:
        diagnostics["reason"]="no continuous IK within joint bounds"
    found = []
    for seed in axial_branches(model,positions[0],rotations[0],geom,0.):
        stop()
        seed += TURN*np.rint((model.center-seed)/TURN)
        q = track_branch(model,positions,rotations,np.tile(seed,(len(t),1)),stop)
        if q is None:
            continue
        # Axial IK leaves wrist roll free. Restore the full fixed tool frame.
        _,r,*_ = batch_fk_cpu(model,q,stop)
        delta = r.transpose(0,2,1)@rotations
        q[:,5] += np.unwrap(np.arctan2(delta[:,1,0],delta[:,0,0]))
        q += TURN*np.rint((model.center-(q.min(0)+q.max(0))/2)/TURN)
        roll = 0.
        if center_roll:
            # Coaxial circular nozzle. A constant roll offset preserves the
            # entire wrist velocity history. Recheck the rotated frame by FK.
            roll = float(model.center[5]-(q[:,5].min()+q[:,5].max())/2)
            q[:,5] += roll
        margin = np.minimum(q-model.lower,model.upper-q).min()
        if margin < 1e-5 or np.min(abs(np.sin(q[:,[2,4]]))) < 1e-4:
            continue
        ratio = demand(q,t,bounds)
        if diagnostics is not None and ("best_ratio" not in diagnostics or ratio<diagnostics["best_ratio"]):
            diagnostics["best_ratio"]=ratio
            diagnostics["reason"]=("joint jump" if not np.isfinite(ratio) else
                                   f"joint speed/acceleration {ratio:.0%}" if ratio>1 else "FK mismatch")
        if not ratio <= 1.:
            continue
        p,r,*_ = batch_fk_cpu(model,q,stop)
        expected = rotations
        if center_roll:
            from scipy.spatial.transform import Rotation
            expected = rotations @ Rotation.from_rotvec([0.,0.,roll]).as_matrix()
        if (not np.allclose(p,positions,atol=1e-6,rtol=0)
                or not np.allclose(r,expected,atol=1e-6,rtol=0)):
            continue
        found.append((ratio,float(margin),q,roll) if center_roll else (ratio,float(margin),q))
    return sorted(found,key=lambda row:(row[0],-row[1]))


def check_scene(model, scene, positions, rotations, times, product, inv, starts, stop, checked, wall):
    """Try whole branches. Never splice independent collision-free rows."""
    for ratio,margin,q in paths(model,positions,rotations,times,limits(scene.model),stop):
        rows = []
        for j,values in enumerate(q):
            stop()
            row = checked(model,values,positions[j],rotations[j])
            if row is None or not wall(scene,values):
                break
            transform = product.copy()
            transform[0,3] = starts[j]
            if j and not getattr(scene,"place_verifies_previous",False):
                scene.verify()
            scene.place(inv@transform)
            if not scene.valid(values):
                break
            rows.append(dict(row,actual_world_x_m=float(starts[j]),d1_ratio=ratio,
                             d1_margin_rad=margin))
        scene.verify()
        if len(rows)==len(times):
            return rows
    return []
