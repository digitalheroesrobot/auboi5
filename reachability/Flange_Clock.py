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
