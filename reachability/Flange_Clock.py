"""Numerical AT2 proposals for a fixed-duration circular face pass."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack
from scipy.spatial.transform import Rotation


def flange_rows(rows):
    """Only one calculated front-face stroke, including its virtual opening spans."""
    return (4<=len(rows)<=2048 and
            any(r.get("surface_point_source")=="PICKED_SURFACE" for r in rows) and
            all(r.get("_atx_special_kind")=="flange" and r.get("_atx_calculated_speed") is True
                and r.get("surface_point_source") in ("PICKED_SURFACE","CIRCULAR_VOID_PLANE")
                and r.get("spray_on",True) and not r.get("_hole_route")
                and r.get("_atx_side_source_group") is None for r in rows))


def propose_clock(q,xyz,v,a,window,cap,stop):
    """Bound squared path rates using midpoint joint acceleration.

    q''(s) * rate² + q'(s) * d(rate²)/ds / 2 is linear in adjacent
    squared rates on the unit knot grid. Only the downstream C2 retimer
    can accept the smoothed proposal against actual spline extrema.
    """
    n,joints=q.shape
    chord=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if n<4 or np.any(chord<1e-9) or cap<=0 or window<=0:return None
    stop()
    path=CubicSpline(np.arange(n),q)
    mid=np.arange(n-1)+.5
    slope,bend=path(mid,1),path(mid,2)
    coeff=np.stack((bend-slope,bend+slope),axis=-1).reshape(-1,2)*.5
    i=np.arange(len(coeff))
    mat=coo_matrix((coeff.ravel(),(i.repeat(2),(i[:,None]//joints+[0,1]).ravel())),
                   shape=(len(i),n))
    rate=np.minimum(cap/chord,np.min(v/np.maximum(abs(slope),1e-12),axis=1))
    upper=np.r_[0.,np.minimum(rate[:-1],rate[1:])**2,0.]
    fit=linprog(-np.ones(n),vstack((mat,-mat)),np.tile(a,2*(n-1)),
                bounds=np.c_[np.zeros(n),upper],method="highs",options={"time_limit":2.})
    stop()
    if not fit.success:return None
    # Odd extension maintains the rest-to-motion ramp at both ends.
    pad=min(7,n-1)
    squared=gaussian_filter1d(np.pad(fit.x,pad,mode="reflect",reflect_type="odd"),1.5)[pad:-pad]
    speed=np.sqrt(np.clip(squared,0.,upper))
    denom=speed[:-1]+speed[1:]
    if np.any(denom<=0):return None
    clock=np.r_[0.,np.cumsum(2./denom)]
    return window*clock/clock[-1]


def exact_branch(model,reference,seeds,stop):
    """Reconstruct all source poses on the seed branch without MoveIt sample noise."""
    from Aubo_Axial_Analytic import track_branch, TURN
    from Compute_Backend import batch_fk_cpu
    rot=Rotation.from_quat(reference[:,3:]).as_matrix()
    q=track_branch(model,reference[:,:3],rot,seeds,stop)
    if q is None:return None
    actual=batch_fk_cpu(model,q,stop)[1]
    local=actual.transpose(0,2,1)@rot
    q[:,5]+=np.arctan2(local[:,1,0],local[:,0,0])
    q[:,5]=np.unwrap(q[:,5])
    q[:,5]+=TURN*round((seeds[0,5]-q[0,5])/TURN)
    if np.any(q<model.lower) or np.any(q>model.upper):return None
    p,r,*_=batch_fk_cpu(model,q,stop)
    if (not np.isfinite(q).all() or not np.allclose(p,reference[:,:3],rtol=0,atol=1e-8)
            or not np.allclose(r,rot,rtol=0,atol=1e-7)):return None
    return q


def fixed_axis_candidates(model, source, seed, velocity, acceleration, window, cap,
                          roll_limit_deg, stop):
    """Search constant tool rolls on a planar pass, preserving every TCP and axis.

    Transform nozzle targets back to wrist targets before analytic continuation.
    Joint six cannot be treated as free roll for an offset nozzle. Return only
    proposals; the caller must still certify geometry, motion and the live scene.
    """
    from copy import copy
    from Aubo_Axial_Analytic import dimensions
    from Compute_Backend import batch_fk_cpu
    from D1_Vertical import paths

    if (len(model.chain)!=7 or not 0 <= roll_limit_deg <= 180 or
            not 4 <= len(source) <= 2048 or not np.isfinite(source).all()):
        return
    offset,mount,index,axis=model.chain[-1]
    if (index is not None or axis is not None or not np.isfinite(offset).all()
            or not np.allclose(mount.T@mount,np.eye(3),rtol=0,atol=1e-9)
            or not np.isclose(np.linalg.det(mount),1.,rtol=0,atol=1e-9)):
        return
    wrist=copy(model)
    wrist.chain=list(model.chain[:-1])+[(np.zeros(3),np.eye(3),None,None)]
    if dimensions(wrist) is None:return
    xyz=source[:,:3]
    original=Rotation.from_quat(source[:,3:]).as_matrix()
    if not np.allclose(original,original[0],atol=1e-8,rtol=0):return
    lengths=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if np.any(lengths<1e-9):return
    # Slow branch-discovery clock only. All proposals below use the ATX slot.
    probe=np.arange(len(source),dtype=float)*10.
    count=int(np.ceil(roll_limit_deg/10.))
    rolls=np.linspace(-roll_limit_deg,roll_limit_deg,2*count+1)
    ranked=[]
    for roll in sorted(rolls,key=abs):
        stop()
        target=original@Rotation.from_euler("z",roll,degrees=True).as_matrix()
        wr=target@mount.T
        wp=xyz-wr@offset
        for _,margin,q in paths(wrist,wp,wr,probe,(velocity,acceleration),stop):
            p,r,*_=batch_fk_cpu(model,q,stop)
            if (not np.allclose(p,xyz,atol=1e-8,rtol=0)
                    or not np.allclose(r,target,atol=1e-7,rtol=0)):continue
            if any(np.allclose(q,item[1],atol=1e-7,rtol=0) for item in ranked):continue
            t=propose_clock(q,xyz,velocity,acceleration,window,cap,stop)
            if t is None or np.any(np.diff(t)<=0):continue
            curve=CubicSpline(t,q,bc_type="clamped")
            # Cubic acceleration reaches its absolute peak at an interval end.
            ratio=max(float(np.max(abs(curve(t,1))/velocity)),
                      float(np.sqrt(np.max(abs(curve(t,2))/acceleration))),
                      float(np.max(lengths/np.diff(t))/cap))
            if not np.isfinite(ratio):continue
            score=(ratio>1.,float(np.linalg.norm(q[0]-seed[0])),ratio,-margin)
            ranked.append((score,q,np.c_[xyz,Rotation.from_matrix(target).as_quat()],t))
    for _,q,poses,t in sorted(ranked,key=lambda item:item[0])[:8]:
        stop()
        yield q,poses,t
