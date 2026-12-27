"""Offline AUBO vertical reach study. World positions in metres, angles in radians."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
from Aubo_Axial_Analytic import dimensions, axial_branches, TURN
from Compute_Backend import batch_fk_cpu
from D1_Vertical import limits


def identity(spec, base):
    payload = [3, spec["urdf"], spec["joints"], spec["limits"], np.asarray(base).tolist()]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_path(key):
    return Path.home()/".cache"/"auboi5"/"vertical"/(key+".json")


def save(key, data):
    path=cache_path(key)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        name=f.name
    try:
        Path(name).write_text(json.dumps(data,allow_nan=False))
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def read(key):
    try:
        data=json.loads(cache_path(key).read_text())
        if isinstance(data,dict) and data.get("key")==key and isinstance(data.get("rows"),list):
            return data
    except (OSError,ValueError):
        pass
    return None


def priority(study,xyz,axis,valid):
    """Only suggest stations. Re-evaluate IK and the complete scene separately."""
    if not study:return []
    try:
        if np.dot(study["axis"],axis)<.98:return []
        low,high=xyz[:,2].min(),xyz[:,2].max()
        y=xyz[:,1].mean()
        ranked=[]
        for row in study["rows"]:
            if row["speed"]<=0 or row["low"]>low or row["high"]<high:continue
            target=row["x"]-xyz[0,0]
            i=int(np.argmin(abs(valid-target)))
            if abs(row["y"]-y)<=.06 and abs(valid[i]-target)<=.06:
                ranked.append((abs(row["y"]-y),-row["speed"],i))
        return list(dict.fromkeys(i for _,_,i in sorted(ranked)))[:4]
    except (KeyError,TypeError,ValueError,IndexError):
        return []


def chain_runs(model,geom,positions,rotation,stop):
    """Longest predecessor per IK branch. A missing layer terminates the path."""
    previous=[]
    for i,point in enumerate(positions):
        stop()
        current=[]
        used=set()
        # The coaxial wrist has no effect on TCP or axis. Hold it at midrange.
        for seed in axial_branches(model,point,rotation,geom,model.center[5]):
            if min(abs(np.sin(seed[2])),abs(np.sin(seed[4])))<1e-4:continue
            options=[]
            for j,node in enumerate(previous):
                q=seed+TURN*np.rint((node[0]-seed)/TURN)
                if np.max(abs(q-node[0]))>.26 or np.any(q<model.lower) or np.any(q>model.upper):continue
                cost=node[2]+float(np.sum((q-node[0])**2))
                options.append((node[1],cost,j,q))
            if options:
                start,cost,j,q=min(options,key=lambda v:v[:3])
                used.add(j)
                current.append((q,start,cost,previous[j]))
            # Also allow a fresh start at a different full-turn representation.
            q=seed+TURN*np.rint((model.center-seed)/TURN)
            if (not options or np.max(abs(q-current[-1][0]))>1.) and np.all(q>=model.lower) and np.all(q<=model.upper):
                current.append((q,i,0.,None))
        for j,node in enumerate(previous):
            if j not in used and i-node[1]>=3:yield node,i
        previous=current
    for node in previous:
        if len(positions)-node[1]>=3:yield node,len(positions)


def line(model,geom,inv,x,y,z,axis,bounds,stop):
    positions=(np.column_stack((np.full(len(z),x),np.full(len(z),y),z))@inv[:3,:3].T+inv[:3,3])
    rotation=Rotation.align_vectors((inv[:3,:3]@axis)[None,:],np.array([[0.,0.,1.]]))[0].as_matrix()
    best=None
    for node,end in chain_runs(model,geom,positions,rotation,stop):
        start=node[1]
        span=z[end-1]-z[start]
        if best is not None and span<best["height"]-1e-9:continue
        joints=[]
        while node is not None:
            joints.append(node[0])
            node=node[3]
        q=np.asarray(joints[::-1])
        p,r,jp,ja=batch_fk_cpu(model,q,stop)
        if (np.max(np.linalg.norm(p-positions[start:end],axis=1))>1e-5
                or np.max(np.linalg.norm(r[:,:,2]-rotation[:,2],axis=1))>1e-4):continue
        # Dimensionless five-constraint Jacobian, positions scaled by 1 metre.
        singular=np.linalg.svd(np.concatenate((jp,ja),axis=1)[:,:,:5],compute_uv=False)[:,-1]
        if singular.min()<1e-6:continue
        # One cosine half-cycle with unit duration. Rates scale by 1/T and 1/T².
        phase=np.arccos(np.clip(1-2*(z[start:end]-z[start])/span,-1,1))/np.pi
        dt=np.diff(phase)[:,None]
        v=np.diff(q,axis=0)/dt
        a=np.diff(np.vstack((-v[0],v,-v[-1])),axis=0)/np.vstack((dt[0],(dt[1:]+dt[:-1])/2,dt[-1]))
        duration=max(float(np.max(abs(v)/bounds[0])),math.sqrt(float(np.max(abs(a)/bounds[1]))))
        if not math.isfinite(duration) or duration<=0:continue
        margin=float(np.minimum(q-model.lower,model.upper-q).min())
        speed=float(span/duration)
        if best is None or (round(span,8),speed,margin)>(round(best["height"],8),best["speed"],best["margin"]):
            best=dict(x=float(x),y=float(y),height=float(span),speed=speed,margin=margin,
                      sigma=float(singular.min()),low=float(z[start]),high=float(z[end-1]),
                      joints=q.tolist(),phase=phase.tolist())
    return best or dict(x=float(x),y=float(y),height=0.,speed=0.,margin=0.,sigma=0.,
                        low=float(z[0]),high=float(z[-1]),joints=[],phase=[])


def study(model,spec,base,axis,box,steps,stop,progress,refresh=False):
    key=identity(spec,base)
    axis=np.asarray(axis,float)
    if not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-8:raise ValueError("Invalid spray axis")
    axis=axis/np.linalg.norm(axis)
    geom=dimensions(model)
    if geom is None:raise ValueError("Coaxial AUBO i5 model required")
    params=[np.asarray(box).tolist(),list(steps),axis.tolist()]
    cached=None if refresh else read(key)
    if cached and cached.get("params")==params:return cached
    axes=[]
    for (lo,hi),step in zip(box,steps,strict=True):
        if hi<lo or step<=0:raise ValueError("Check workspace range and spacing")
        axes.append(np.linspace(lo,hi,1+math.ceil(round((hi-lo)/step,10))))
    xs,ys,z=axes
    if len(z)<3 or len(xs)*len(ys)*len(z)>250000:
        raise ValueError("Choose at least 3 Z levels and at most 250000 samples per study")
    inv=np.linalg.inv(base)
    bounds=limits(spec)
    rows=[]
    for x in xs:
        for y in ys:
            rows.append(line(model,geom,inv,x,y,z,axis,bounds,stop))
            progress(len(rows),len(xs)*len(ys))
    stop()
    data=dict(key=key,params=params,axis=axis.tolist(),rows=rows)
    save(key,data)
    return data
