"""Calculated ATX Hole routes only. Proposals require full AT2 and AT4 validation."""
from copy import copy
from itertools import groupby
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

PHASES=("insert","extend","ring","recenter","exit_mid","withdraw")


def boundaries(phases):
    groups=[(key,len(list(rows))) for key,rows in groupby(phases)]
    if tuple(k for k,_ in groups)!=PHASES:return None
    n=[size for _,size in groups]
    if n[0]<2 or n[1]<1 or n[2]<4 or n[3]<2 or n[4:]!=[1,1]:return None
    return [0,n[0]-1,sum(n[:2]),sum(n[:3])-1,sum(n[:4])-1,len(phases)-1]


def automatic(rows):
    return (0<len(rows)<=2048 and all(
        r.get("_atx_special_kind")=="hole" and r.get("_hole_route") is True
        and r.get("_atx_calculated_speed") is True and r.get("spray_on") is True
        and r.get("surface_point_source")=="HOLE_INSERTION_PLANE"
        and r.get("_atx_side_source_group") is None for r in rows)
        and boundaries([r.get("_atx_special_phase") for r in rows]) is not None)


def slot(node,rows,speed):
    from Electrostatic_Pose import exact_stationary_tcp
    metadata=getattr(node,"fixed_x_auto_hole",{})
    if (not metadata or not exact_stationary_tcp() or not 0<len(rows)<=2048
            or len(rows)!=len(metadata) or set(rows)!=set(metadata)
            or any(i not in node.fixed_x_hole_rows or i in node.alternative_constraints
                   or i in node.fixed_x_internal_rows for i in rows)):return None
    edges=boundaries([metadata[i][0] for i in rows])
    values=np.asarray([metadata[i][1:] for i in rows],float)
    if (edges is None or values.shape!=(len(rows),2) or not np.isfinite(values).all()
            or not np.allclose(values,values[0],atol=1e-9,rtol=0)
            or not 0<speed<=values[0,1]<=.350 or values[0,0]<=0):return None
    return (*values[0],edges)


def clock(q,xyz,v,a,window,cap,edges,stop):
    """Allocate time by joint demand on each leg, then fit one continuous spline."""
    from Flange_Clock import propose_clock
    times=[0.]
    for part,(i,k) in enumerate(zip(edges,edges[1:])):
        stop()
        section=q[i:k+1]
        points=xyz[i:k+1]
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if np.any(ds<1e-8):return None
        if part==2:
            t=propose_clock(section,points,v,a,1.,cap,stop)
            if t is None:return None
        else:
            s=np.r_[0.,np.cumsum(ds)]
            s/=s[-1]
            t=np.where(s<.5,np.sqrt(s/2),1-np.sqrt((1-s)/2))
        if np.any(np.diff(t)<=0):return None
        c=CubicSpline(t,section,bc_type="clamped")
        duration=max(np.sqrt(np.max(abs(c(t,2))/a)),np.max(abs(c(t,1))/v),
                     np.max(ds/np.diff(t))/cap)
        times.extend(times[-1]+duration*t[1:])
    # Adjacent phases share derivatives on the final clamped spline.
    # Rebalance whole legs to retain the smooth ramp within each leg.
    t=np.asarray(times)*window/times[-1]
    best=None
    for _ in range(8):
        stop()
        curve=CubicSpline(t,q,bc_type="clamped")
        load=np.maximum(np.max(abs(curve(t,1))/v,axis=1),
                        np.sqrt(np.max(abs(curve(t,2))/a,axis=1)))
        demand=np.maximum(load[:-1],load[1:])
        demand=np.maximum(demand,np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(t)/cap)
        peak=float(np.max(demand))
        if best is None or peak<best[0]:best=peak,t
        if peak<.90 or peak>2.:break
        dt=np.diff(t)
        for i,k in zip(edges,edges[1:]):
            dt[i:k]*=max(.2,float(np.max(demand[i:k])))**.65
        t=np.r_[0.,np.cumsum(dt)]
        t*=window/t[-1]
        t[-1]=window
    return best[1]


def candidates(model,source,v,a,window,cap,edges,roll_limit,stop):
    from Aubo_Axial_Analytic import axial_branches,dimensions
    from Flange_Clock import exact_branch
    from Compute_Backend import batch_fk_cpu
    if len(model.chain)!=7 or not 0<=roll_limit<=180:return
    offset,mount,index,axis=model.chain[-1]
    if index is not None or axis is not None:return
    wrist=copy(model)
    wrist.chain=list(model.chain[:-1])+[(np.zeros(3),np.eye(3),None,None)]
    geom=dimensions(wrist)
    if geom is None:return
    rotations=Rotation.from_quat(source[:,3:]).as_matrix()
    xyz=source[:,:3]
    best=[]
    for roll in sorted(np.linspace(-roll_limit,roll_limit,2*int(np.ceil(roll_limit/10.))+1),key=abs):
        stop()
        target=rotations@Rotation.from_euler("z",roll,degrees=True).as_matrix()
        wr=target@mount.T
        wp=xyz-wr@offset
        reference=np.c_[wp,Rotation.from_matrix(wr).as_quat()]
        for seed in axial_branches(wrist,wp[0],wr[0],geom,0.):
            q=exact_branch(wrist,reference,np.tile(seed,(len(source),1)),stop)
            if q is None or np.max(abs(np.diff(q,axis=0)))>.26:continue
            p,r,*_=batch_fk_cpu(model,q,stop)
            if not (np.allclose(p,xyz,atol=1e-8,rtol=0) and np.allclose(r,target,atol=1e-7,rtol=0)):continue
            t=clock(q,xyz,v,a,window,cap,edges,stop)
            if t is None:continue
            curve=CubicSpline(t,q,bc_type="clamped")
            score=max(np.sqrt(np.max(abs(curve(t,2))/a)),np.max(abs(curve(t,1))/v))
            if score<=1.000001:
                best.append((score,q,np.c_[xyz,Rotation.from_matrix(target).as_quat()],t))
                best.sort(key=lambda e:e[0])
                del best[8:]
    for _,q,poses,t in best:
        stop()
        yield q,poses,t
