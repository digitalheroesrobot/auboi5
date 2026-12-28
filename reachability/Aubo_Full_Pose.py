"""Full-pose AUBO candidates. Callers own scene and spline certification."""
from copy import copy
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

JUMP=np.deg2rad(15.)

def solver_frame(model):
    from Aubo_Axial_Analytic import dimensions
    if dimensions(model) is not None:
        return model, None
    if len(model.chain) != 7:
        raise ValueError("F requires six AUBO joints followed by a fixed nozzle")
    p, r, index, axis = model.chain[-1]
    if (index is not None or axis is not None or not np.isfinite(p).all()
            or not np.allclose(r.T@r, np.eye(3), atol=1e-10, rtol=0)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-10, rtol=0)):
        raise ValueError("Invalid fixed nozzle transform")
    wrist = copy(model)
    wrist.chain = list(model.chain[:-1])+[(np.zeros(3), np.eye(3), None, None)]
    if dimensions(wrist) is None:
        raise ValueError("Unsupported AUBO arm geometry")
    return wrist, (p, r)


def wrist_pose(position, rotation, tool):
    if tool is None:
        return position, rotation
    offset, mount = tool
    wrist = rotation @ mount.T
    return position-wrist@offset, wrist


def solutions(model,geometry,p,r,stop,*,expand=True):
    from Aubo_Axial_Analytic import axial_branches,TURN
    from Compute_Backend import batch_fk_cpu
    seeds=axial_branches(model,p,r,geometry,0.)
    if not len(seeds):return np.empty((0,6))
    q=np.array(seeds)
    _,actual,*_=batch_fk_cpu(model,q,stop)
    delta=actual.transpose(0,2,1)@r
    q[:,5]=np.arctan2(delta[:,1,0],delta[:,0,0])
    xyz,actual,*_=batch_fk_cpu(model,q,stop)
    good=(np.linalg.norm(xyz-p,axis=1)<=1e-6)&(np.max(abs(actual-r),axis=(1,2))<=1e-6)
    if not expand:return q[good]
    rows=[]
    for seed in q[good]:
        lo=np.ceil((model.lower-seed)/TURN).astype(int)
        hi=np.floor((model.upper-seed)/TURN).astype(int)
        shifts=list(product(*(range(a,b+1) for a,b in zip(lo,hi))))
        if shifts:rows.append(seed+TURN*np.asarray(shifts))
    return np.vstack(rows) if rows else np.empty((0,6))


def join(prev,current):
    # Keep a predecessor for every reachable physical representation.
    # Never wrap a large physical joint move into a short angular difference.
    d,idx=cKDTree(prev).query(current,p=np.inf,distance_upper_bound=JUMP+1e-10)
    ok=np.isfinite(d)
    return current[ok],idx[ok]



def search(model,positions,rotations,stop,progress,*,diagnostics=False):
    from Aubo_Axial_Analytic import dimensions
    from Compute_Backend import batch_fk_cpu
    wrist,tool=solver_frame(model)
    geometry=dimensions(wrist)
    if geometry is None:raise ValueError("Unsupported axial model")
    counts=np.zeros(len(positions),int)
    independent=[]
    history=[]
    failure=None
    for i,(p,r) in enumerate(zip(positions,rotations)):
        stop()
        if i%250==0:progress(f"[F 6-3/4] IK {i}/{len(positions)}")
        wp,wr=wrist_pose(p,r,tool)
        q=solutions(wrist,geometry,wp,wr,stop)
        if tool is not None and len(q):
            xyz,actual,*_=batch_fk_cpu(model,q,stop)
            q=q[(np.linalg.norm(xyz-p,axis=1)<=1e-6)
                &(np.max(abs(actual-r),axis=(1,2))<=1e-6)]
        counts[i]=len(q)
        if diagnostics and len(q):
            independent.append(q[np.argmin(np.linalg.norm(q-model.center,axis=1))])
        if failure is not None:continue
        links=None
        if i and len(q):q,links=join(history[-1][0],q)
        if not len(q):
            failure=i
            if not diagnostics:break
            continue
        history.append((q,links))
    out=dict(ik_counts=counts,first_break=failure,jump_limit_deg=15.,continuous=False)
    if failure is not None and len(independent)==len(positions):
        out["diagnostic_poses"]=np.asarray(independent)
    if failure is None and history:
        # Backtrack all reachable terminal representations together.
        indices=np.arange(len(history[-1][0]))
        routes=np.empty((len(indices),len(history),6))
        for i in reversed(range(len(history))):
            if i%128==0:stop()
            q,links=history[i]
            routes[:,i]=q[indices]
            if links is not None:indices=links[indices]
        margin=np.minimum(routes-model.lower,model.upper-routes).min(axis=(1,2))
        order=np.argsort(-margin,kind="stable")
        out.update(continuous=True,joints_rad=routes[order[0]],
                   alternatives=[routes[j] for j in order[1:]],
                   peak_step_deg=float(np.rad2deg(np.max(abs(np.diff(routes[order[0]],axis=0)),initial=0.))))
    return out


def proposals(model,positions,rotations,clock,limits,stop):
    """Rank by worst normalized knot demand. Never treats ranking as approval."""
    from Aubo_Axial_Analytic import NAMES
    if tuple(getattr(model,"names",()))!=NAMES or len(clock)<2:return
    try:solver_frame(model)
    except ValueError:return
    result=search(model,positions,rotations,stop,lambda _:None)
    if not result["continuous"]:return
    dt=np.diff(clock)[:,None]
    def score(q):
        v=np.diff(q,axis=0)/dt
        a=2*np.diff(v,axis=0)/(dt[1:]+dt[:-1])
        return max(np.max(abs(v)/limits[0]),np.sqrt(np.max(abs(a)/limits[1],initial=0.)))
    yield from sorted([result["joints_rad"],*result["alternatives"]],key=score)
