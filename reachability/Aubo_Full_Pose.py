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
    from Compute_Backend import batch_poses_cpu
    seeds=axial_branches(model,p,r,geometry,0.)
    if not len(seeds):return np.empty((0,6))
    q=np.array(seeds)
    _,actual,*_=batch_poses_cpu(model,q,stop)
    delta=actual.transpose(0,2,1)@r
    q[:,5]=np.arctan2(delta[:,1,0],delta[:,0,0])
    xyz,actual,*_=batch_poses_cpu(model,q,stop)
    good=(np.linalg.norm(xyz-p,axis=1)<=1e-6)&(np.max(abs(actual-r),axis=(1,2))<=1e-6)
    if not expand:return q[good]
    return _expanded(model,q[good])


def _expanded(model,seeds):
    from Aubo_Axial_Analytic import TURN
    rows=[]
    for seed in seeds:
        lo=np.ceil((model.lower-seed)/TURN).astype(int)
        hi=np.floor((model.upper-seed)/TURN).astype(int)
        shifts=list(product(*(range(a,b+1) for a,b in zip(lo,hi))))
        if shifts:rows.append(seed+TURN*np.asarray(shifts))
    return np.vstack(rows) if rows else np.empty((0,6))


def _layers(model,wrist,geometry,tool,positions,rotations,stop):
    """Batch expensive FK calls, keeping every branch, wrap and original check."""
    from Aubo_Axial_Analytic import _raw_branches
    from Compute_Backend import batch_poses_cpu
    for start in range(0,len(positions),32):
        stop()
        points=np.asarray(positions[start:start+32])
        frames=np.asarray(rotations[start:start+32])
        wp,wr=wrist_pose(points,frames,tool)
        raw=[_raw_branches(p,r,geometry,0.) for p,r in zip(wp,wr)]
        counts=[len(rows) for rows in raw]
        if not sum(counts):
            for _ in raw:yield np.empty((0,6))
            continue
        idx=np.repeat(np.arange(len(raw)),counts)
        q=np.vstack([rows for rows in raw if rows])
        xyz,actual,*_=batch_poses_cpu(wrist,q,stop)
        good=(np.linalg.norm(xyz-wp[idx],axis=1)<=1e-6)&(
              np.linalg.norm(actual[:,:,2]-wr[idx,:,2],axis=1)<=1e-5)
        keep=[]
        for lo,hi in zip(np.cumsum([0]+counts[:-1]),np.cumsum(counts)):
            seen=[]
            for j in range(lo,hi):
                if good[j] and not any(np.max(abs(q[j]-old))<1e-9 for old in seen):
                    seen.append(q[j])
                    keep.append(j)
        if not keep:
            for _ in raw:yield np.empty((0,6))
            continue
        q,idx=q[keep],idx[keep]
        delta=actual[keep].transpose(0,2,1)@wr[idx]
        q[:,5]=np.arctan2(delta[:,1,0],delta[:,0,0])
        xyz,actual,*_=batch_poses_cpu(wrist,q,stop)
        good=(np.linalg.norm(xyz-wp[idx],axis=1)<=1e-6)&(
              np.max(abs(actual-wr[idx]),axis=(1,2))<=1e-6)
        layers=[_expanded(wrist,q[good&(idx==j)]) for j in range(len(raw))]
        if tool is None:
            yield from layers
            continue
        # All physical representations still require FK with the installed gun.
        lengths=[len(layer) for layer in layers]
        if not sum(lengths):
            yield from layers
            continue
        xyz,actual,*_=batch_poses_cpu(model,np.vstack(layers),stop)
        offset=0
        for layer,p,r in zip(layers,points,frames):
            sl=slice(offset,offset+len(layer))
            yield layer[(np.linalg.norm(xyz[sl]-p,axis=1)<=1e-6)
                        &(np.max(abs(actual[sl]-r),axis=(1,2))<=1e-6)]
            offset+=len(layer)


def join(prev,current):
    # Keep a predecessor for every reachable physical representation.
    # Never wrap a large physical joint move into a short angular difference.
    d,idx=cKDTree(prev).query(current,p=np.inf,distance_upper_bound=JUMP+1e-10)
    ok=np.isfinite(d)
    return current[ok],idx[ok]



def search(model,positions,rotations,stop,progress,*,diagnostics=False):
    from Aubo_Axial_Analytic import dimensions
    wrist,tool=solver_frame(model)
    geometry=dimensions(wrist)
    if geometry is None:raise ValueError("Unsupported axial model")
    counts=np.zeros(len(positions),int)
    independent=[]
    history=[]
    failure=None
    for i,q in enumerate(_layers(model,wrist,geometry,tool,positions,rotations,stop)):
        stop()
        if i%250==0:progress(f"[F 6-3/4] IK {i}/{len(positions)}")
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
    """Compatibility entry for callers outside the planner."""
    from Trajectory_Search import proposals as solve
    yield from solve(model,positions,rotations,clock,limits,stop)
