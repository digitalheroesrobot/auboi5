"""Joint/arrival-clock co-optimization for moving-side candidate generation.

A sparse sequential linear program co-optimizes every source joint state and
arrival time. Local derivative and surface constraints are only proposal models;
the existing independent spline, source, surface, corridor and collision gates
are authoritative. The original source poses, timings endpoints and limits
are never changed.
"""
import time
import numpy as np
from scipy.interpolate import BPoly,CubicSpline
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,csr_matrix,hstack,vstack
from scipy.spatial.transform import Rotation

from AT4_Side_Timing import clock_bounds,dynamic_demand
from Compute_Backend import get_backend,optimizer_fk_batch


def discrete_dynamics(t,q,limits):
    dt=np.diff(t)
    v=np.diff(q,axis=0)/dt[:,None]
    a=2*np.diff(v,axis=0)/(dt[:-1]+dt[1:])[:,None]
    return np.r_[(v/limits[0]).ravel(),(a/limits[1]).ravel()]


def dynamic_jacobian(t,q,limits):
    """Colored local finite differences: each residual has <=3 source rows."""
    n,k=q.shape;stride=k+1
    base=discrete_dynamics(t,q,limits);rows=[];cols=[];values=[]
    # A positive time perturbation must not collapse a very short interval.
    eps=min(1e-6,float(np.min(np.diff(t)))*1e-3)
    for kind in range(stride):
        for color in range(3):
            idx=np.arange(color,n,3);nt=t.copy();nq=q.copy()
            h=eps if kind==k else 1e-6
            if kind==k:nt[idx]+=h
            else:nq[idx,kind]+=h
            diff=(discrete_dynamics(nt,nq,limits)-base)/h
            for j in idx:
                inds=np.r_[np.arange(max(j-1,0)*k,min(j+1,n-1)*k),
                    np.arange(max(j-2,0)*k,min(j+1,n-2)*k)+(n-1)*k]
                rows.extend(inds);cols.extend([j*stride+kind]*len(inds));values.extend(diff[inds])
    return base,coo_matrix((values,(rows,cols)),shape=(len(base),n*stride)).tocsr()


def joint_clock_candidates(model,poses,clock,seed,limits,velocity,offset,cap,corridor,
                           surface,stop,log,deadline,*,rounds=10):
    """Pose-tolerance-aware alternatives; endpoints and row count immutable.

    The component boxes are strictly inside the existing 0.5 mm, 0.5 degree,
    and 0.1 mm aim tolerances. They do not replace those Euclidean, surface,
    dynamic, speed, or collision checks.
    """
    if surface is None or not 4<=len(clock)<=512:return
    from Aubo_Axial_Analytic import dimensions
    if dimensions(model) is None:return
    poses=np.asarray(poses,float);t=np.asarray(clock,float).copy();q=np.asarray(seed,float).copy()
    velocity,offset=np.asarray(velocity,float),np.asarray(offset,float)
    hits,dist=map(lambda x:np.asarray(x,float),surface)
    n,k=q.shape;stride=k+1
    if (poses.shape!=(n,7) or t.shape!=(n,) or k!=6 or hits.shape!=(n,3)
            or dist.shape!=(n,) or not all(np.isfinite(a).all() for a in (q,t,hits,dist))):return
    bounds=clock_bounds(poses,t,velocity,offset,corridor,cap)
    if bounds is None:return
    lo,hi,floor=bounds
    axes=Rotation.from_quat(poses[:,3:]).as_matrix()[:,:,2]
    backend=get_backend()
    def geometry(at,joints):
        stop()
        p,r,jp,jr=optimizer_fk_batch(model,joints,backend,stop,full_orientation=True)
        axis=r[:,:,2];ja=jr.reshape(-1,3,3,k)[:,:,2,:]
        relative=p-offset-at[:,None]*velocity
        res=np.concatenate([(relative-poses[:,:3])/.00025,(axis-axes)/.004,
            (relative+dist[:,None]*axis-hits)/.00005],axis=1)
        j=np.concatenate([jp/.00025,ja/.004,(jp+dist[:,None,None]*ja)/.00005],axis=1)
        jt=np.tile(np.r_[-velocity/.00025,np.zeros(3),-velocity/.00005],(n,1))
        return res.ravel(),np.concatenate([j,jt[:,:,None]],axis=2)
    idx=np.arange(n-1)*stride+k
    D=coo_matrix((np.tile([-1.,1.],n-1),(np.repeat(np.arange(n-1),2),
        np.column_stack([idx,idx+stride]).ravel())),shape=(n-1,n*stride)).tocsr()
    def zero(mat):
        return hstack([mat,csr_matrix((mat.shape[0],1))],format="csr")
    best=float(np.max(dynamic_demand(BPoly.from_power_basis(CubicSpline(t,q,axis=0)),limits)))
    for iteration in range(rounds):
        stop()
        remaining=deadline-time.monotonic()
        if remaining<=0:return
        r,J=dynamic_jacobian(t,q,limits);g,G=geometry(t,q)
        if not np.isfinite(r).all() or not np.isfinite(g).all() or np.max(abs(g))>1.+1e-7:return
        gj=coo_matrix((G.ravel(),(np.repeat(np.arange(n*9),stride),
            np.tile(np.arange(stride),n*9)+np.repeat(np.arange(n)*stride,9*stride))),
            shape=(n*9,n*stride)).tocsr()
        dt=np.diff(t);score=float(np.max(abs(r)))
        # One epigraph for the worst normalized velocity/acceleration demand.
        # Trust intervals constrain clock changes and keep linearization local.
        A=hstack([vstack([J,-J]),-np.ones((2*len(r),1))],format="csr")
        cons=vstack([A,zero(gj),zero(-gj),zero(-D),zero(D),zero(-D)],format="csr")
        rhs=np.r_[-r,r,.90-g,.90+g,dt-floor,.25*dt,.25*dt]
        low=np.c_[np.maximum(model.lower-q,-.015),np.maximum(lo-t,-.05)].ravel()
        high=np.c_[np.minimum(model.upper-q,.015),np.minimum(hi-t,.05)].ravel()
        low[:stride]=high[:stride]=low[-stride:]=high[-stride:]=0.
        if np.any(low>high):return
        remaining=deadline-time.monotonic()
        if remaining<=0:return
        result=linprog(np.r_[np.zeros(n*stride),1.],A_ub=cons,b_ub=rhs,
            bounds=list(zip(low,high))+[(0,None)],method="highs",
            options={"time_limit":min(6.,remaining)})
        stop()
        if not result.success or not np.isfinite(result.x).all():return
        step=result.x[:-1].reshape(n,stride)
        accepted=False
        for fraction in (1.,.5,.25,.125,.0625):
            stop()
            nt=t+fraction*step[:,k];nq=q+fraction*step[:,:k]
            if (np.any(nq<model.lower) or np.any(nq>model.upper) or
                    np.any(nt<lo-1e-9) or np.any(nt>hi+1e-9) or np.any(np.diff(nt)<floor-1e-9)):
                continue
            ng,_=geometry(nt,nq)
            if np.max(abs(ng))<=1. and np.max(abs(discrete_dynamics(nt,nq,limits)))<score-1e-7:
                t,q=nt,nq;accepted=True;break
        if not accepted:return
        hull=float(np.max(dynamic_demand(BPoly.from_power_basis(CubicSpline(t,q,axis=0)),limits)))
        log(f"[AT4 JOINT CLOCK] trial {iteration+1}: dynamic hull ratio {hull:.3f}; "
            f"{n} immutable source witnesses; window {clock[-1]:.6f}s unchanged")
        if hull<best-1e-6:
            best=hull
            yield t.copy(),q.copy(),hull
