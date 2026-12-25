"""Conveyor-aware fixed-window timing proposals for continuous side painting.

Redistribute time only; every source target and its relative spray axis stay
unchanged. After every clock change, recompute IK at the NEW conveyor X.
Proposals are not certificates. AT4 still checks the exact polynomial, all
source witnesses, the spray corridor, the speed cap and live collisions.
"""
import copy
import time
import numpy as np
from scipy.interpolate import BPoly,CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import LinearConstraint,minimize
from scipy.spatial.transform import Rotation


def clock_bounds(poses,clock,velocity,offset,corridor,cap):
    """Necessary per-knot arrival bounds and relative TCP speed floor."""
    poses=np.asarray(poses,float);clock=np.asarray(clock,float)
    velocity=np.asarray(velocity,float);offset=np.asarray(offset,float)
    if (poses.ndim!=2 or poses.shape[1]!=7 or len(poses)<2 or clock.shape!=(len(poses),)
            or not np.isfinite(poses).all() or not np.isfinite(clock).all()
            or clock[0]!=0. or np.any(np.diff(clock)<=0.)
            or velocity.shape!=(3,) or offset.shape!=(3,) or not np.isfinite(velocity).all()
            or not np.isfinite(offset).all() or not np.isfinite(cap) or not 0.<cap<=.350):
        return None
    ds=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)
    floor=np.maximum(ds/cap,.0001)
    duration=float(clock[-1])
    speed=float(np.linalg.norm(velocity))
    lo=np.zeros(len(clock));hi=np.full(len(clock),duration)
    if corridor is not None and speed>0:
        center,half=corridor
        if not np.isfinite([center,half]).all() or half<=0.:return None
        projected=(poses[:,:3]+offset)@(velocity/speed)
        lo=np.maximum(lo,(center-half-projected)/speed)
        hi=np.minimum(hi,(center+half-projected)/speed)
    # Keep the user's exact selected start/end. Check rather than override a
    # contradictory corridor. Numerical allowance is sub-nanosecond scale.
    if lo[0]>1e-8 or hi[0]<-1e-8 or lo[-1]>duration+1e-8 or hi[-1]<duration-1e-8:
        return None
    lo[0]=hi[0]=0.;lo[-1]=hi[-1]=duration
    for i in range(1,len(clock)):lo[i]=max(lo[i],lo[i-1]+floor[i-1])
    for i in range(len(clock)-2,-1,-1):hi[i]=min(hi[i],hi[i+1]-floor[i])
    if np.any(lo>hi+1e-10):return None
    return lo,hi,floor


def project_clock(proposed,previous,bounds,stop=lambda:None):
    """Convex interval-duration fit with exact finite corridor/time bounds.

    Independent clipping of cumulative arrival times causes short intervals
    at a corridor boundary. Fit all intervals together instead. The current
    input clock is a warm start; never accept an infeasible
    optimizer result, regardless of its success flag.
    """
    lo,hi,floor=bounds
    n=len(previous);duration=previous[-1]
    # The desired clock is already the exact minimizer if feasible.
    proposed=np.asarray(proposed,float)
    if (np.isfinite(proposed).all() and abs(proposed[0])<1e-9
            and abs(proposed[-1]-duration)<1e-9 and np.all(proposed>=lo-1e-9)
            and np.all(proposed<=hi+1e-9) and np.all(np.diff(proposed)>=floor-1e-9)):
        stop()
        trial=proposed.copy();trial[0]=0.;trial[-1]=duration
        return trial
    D=np.diff(np.eye(n),axis=0)
    desired=np.diff(proposed)
    weights=1/np.maximum(desired,.01)**2
    def objective(x):
        stop()
        delta=D@x-desired
        return .5*float(np.sum(weights*delta*delta)),D.T@(weights*delta)
    # scipy's SLSQP solves only a small numerical clock problem; no collision
    # or dynamic admission depends on an optimizer's status.
    result=minimize(objective,np.clip(previous,lo,hi),jac=True,method="SLSQP",
        bounds=list(zip(lo,hi)),constraints=[LinearConstraint(D,floor,np.inf)],
        options=dict(maxiter=80,ftol=1e-9))
    trial=np.asarray(result.x,float)
    if (not np.isfinite(trial).all() or np.any(trial<lo-1e-9) or np.any(trial>hi+1e-9)
            or np.any(np.diff(trial)<floor-1e-9)):
        return None
    trial[0]=0.;trial[-1]=duration
    return trial


def dynamic_demand(curve,limits):
    v,a,j=limits
    ratio=np.maximum(np.max(np.abs(curve.derivative(1).c)/v,axis=(0,2)),
        np.sqrt(np.max(np.abs(curve.derivative(2).c)/a,axis=(0,2))))
    if np.isfinite(j).any():
        ratio=np.maximum(ratio,np.cbrt(np.max(np.abs(curve.derivative(3).c)/j,axis=(0,2))))
    return ratio


def adaptive_clock_candidates(model,poses,clock,seed,limits,velocity,offset,cap,corridor,
                              stop,log,deadline,*,rounds=14,axial_roll_free=False):
    """Predict local dynamic demand, reallocate time, reproject exact IK.

    Try an interior joint-bound margin as a numerical hypothesis only. The
    original live bounds remain authoritative and are never relaxed.
    """
    if not hasattr(model,"solve") or len(clock)<4 or len(clock)>512:return
    poses=np.asarray(poses,float);clock=np.asarray(clock,float);seed=np.asarray(seed,float)
    velocity,offset=np.asarray(velocity,float),np.asarray(offset,float)
    bounds=clock_bounds(poses,clock,velocity,offset,corridor,cap)
    if bounds is None:
        log("[AT4 SIDE CLOCK] No valid arrival clock inside the selected baseline and speed cap")
        return
    lo,hi,floor=bounds
    duration=clock[-1];rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    # A bounded search can use an interior margin to avoid cubic overshoot at
    # an active joint bound. No margin is imposed on final certification.
    interior=copy.copy(model)
    margin=np.minimum(.012,(model.upper-model.lower)*.01)
    interior.lower=model.lower+margin;interior.upper=model.upper-margin
    interior.center=(interior.lower+interior.upper)/2;interior.span=interior.upper-interior.lower
    t=clock.copy();q=seed.copy();prior=None
    def check():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("side adaptive clock proposal budget")
    def project(at,guides,solver):
        points=poses[:,:3]+offset+at[:,None]*velocity
        if axial_roll_free:
            from Aubo_Axial_Analytic import track_branch
            exact=track_branch(solver,points,rotation,guides,check)
            if exact is not None:return exact
        out=[]
        for i,(p,r) in enumerate(zip(points,rotation)):
            check()
            guesses=[guides[i]]
            if i:guesses.append(out[-1]+guides[i]-guides[i-1])
            sol=None
            for guess in guesses:
                sol=solver.solve(p,r,guess)
                if sol is not None:break
            if sol is None:return None
            out.append(sol[0])
        return np.asarray(out)
    try:
        for iteration in range(rounds):
            check()
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
            ratio=dynamic_demand(curve,limits)
            demand=np.maximum(gaussian_filter1d(ratio,1.),ratio*.8)
            dt=np.diff(t)
            weights=np.maximum(dt-floor,1e-5)*np.clip(demand,.3,6.)**.8
            remaining=duration-floor.sum()
            if remaining<=0:return
            revised=floor+remaining*weights/weights.sum()
            proposed=np.r_[0.,np.cumsum(.4*dt+.6*revised)];proposed[-1]=duration
            next_t=project_clock(proposed,t,bounds,check)
            if next_t is None:return
            if prior is not None and np.max(np.abs(next_t-t))<1e-5:return
            prior=t
            next_q=project(next_t,q,interior)
            if next_q is None:next_q=project(next_t,q,model)
            if next_q is None:
                log("[AT4 SIDE CLOCK] Changed clock could not preserve every exact moving pose")
                return
            t,q=next_t,next_q
            curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
            score=float(np.max(dynamic_demand(curve,limits)))
            log(f"[AT4 SIDE CLOCK] trial {iteration+1}: peak dynamic hull ratio {score:.3f}; "
                f"local chord speed {np.min(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)/np.diff(t))*1000:.1f}–"
                f"{np.max(np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1)/np.diff(t))*1000:.1f} mm/s; "
                f"window {duration:.6f}s unchanged")
            yield t.copy(),q.copy(),score
            # Redundant-axis smoothing is a seed only; exact moving IK is
            # re-solved after it. Retain the unsmoothed candidate if it fails.
            smoothed=gaussian_filter1d(q,1.2,axis=0,mode="nearest")
            smoothed[[0,-1]]=q[[0,-1]]
            better=project(t,smoothed,interior)
            if better is not None:q=better
    except TimeoutError:
        return


def global_path_clock(poses,q,limits,cap,floor,*,deadline):
    """Propose a clock using the whole path's joint acceleration constraints.

    Discretized path-speed LP in squared phase speed, not a certificate or
    a lower bound on the time of the moving robot. Its geometry is frozen
    only for this proposal; IK must be recomputed at the proposed arrivals.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix,vstack
    v,a,_=limits
    ds=np.maximum(np.max(np.abs(np.diff(q,axis=0))/v,axis=1),floor)
    u=np.r_[0.,np.cumsum(ds)]
    curve=CubicSpline(u,q,axis=0,bc_type="natural")
    grid=np.sort(np.r_[u,(u[:-1]+u[1:])/2])
    dx=np.diff(grid);mid=(grid[:-1]+grid[1:])/2
    first,second=curve(mid,1),curve(mid,2)
    left=(second-first/dx[:,None])/2
    right=(second+first/dx[:,None])/2
    rows=np.arange(left.size);cols=np.repeat(np.arange(len(dx)),q.shape[1])
    mat=coo_matrix((np.r_[left.ravel(),right.ravel()],
        (np.tile(rows,2),np.r_[cols,cols+1])),shape=(left.size,len(grid))).tocsr()
    tcp=CubicSpline(u,poses[:,:3],axis=0,bc_type="natural")
    upper=np.minimum(np.min((v/np.maximum(abs(curve(grid,1)),1e-12))**2,axis=1),
        (cap/np.maximum(np.linalg.norm(tcp(grid,1),axis=1),1e-12))**2)
    remaining=deadline-time.monotonic()
    if remaining<=0:return None
    result=linprog(-np.ones(len(grid)),A_ub=vstack([mat,-mat]),
        b_ub=np.tile(a,2*len(dx)),bounds=list(zip(np.zeros(len(grid)),upper)),
        method="highs",options={"time_limit":min(5.,remaining)})
    if not result.success or not np.isfinite(result.x).all():return None
    speed=np.sqrt(np.maximum(result.x,0.))
    denom=speed[:-1]+speed[1:]
    if np.any(denom<=1e-10):return None
    clock=np.r_[0.,np.cumsum(2*dx/denom)][::2]
    return clock if np.isfinite(clock).all() else None


def feasible_clock(proposed,bounds):
    """Fast feasible projection in cumulative slack coordinates."""
    lo,hi,floor=bounds
    base=np.r_[0.,np.cumsum(floor)]
    slack=hi[-1]-base[-1]
    if slack<=0:return None
    weights=np.maximum(np.diff(proposed)-floor,0.)
    if weights.sum()<=0:weights=np.ones_like(weights)
    desired=np.r_[0.,np.cumsum(slack*weights/weights.sum())]
    trial=base+np.maximum.accumulate(np.clip(desired,lo-base,hi-base))
    trial[0]=0.;trial[-1]=hi[-1]
    if (not np.isfinite(trial).all() or np.any(trial<lo-1e-9)
            or np.any(trial>hi+1e-9) or np.any(np.diff(trial)<floor-1e-9)):
        return None
    return trial


def global_axial_clock_candidates(model,poses,clock,seed,limits,velocity,offset,cap,corridor,
                                  stop,log,deadline,*,rounds=8):
    """Fast AUBO-specific alternative before the existing generic recovery.

    Try exact axial branches and global acceleration-aware clock proposals.
    All source rows are retained; never modify the reserved interval. The
    estimated frozen-path duration is diagnostic only, not an infeasibility
    proof, and every yielded spline needs ordinary independent validation.
    """
    from Aubo_Axial_Analytic import dimensions, candidates, track_branch
    if dimensions(model) is None or not 4<=len(clock)<=512:return
    poses=np.asarray(poses,float);clock=np.asarray(clock,float)
    bounds=clock_bounds(poses,clock,velocity,offset,corridor,cap)
    if bounds is None:return
    rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
    def check():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("global side clock budget")
    moving=poses.copy();moving[:,:3]+=offset+clock[:,None]*velocity
    try:
        # Include the collision-checked AT2 branch first; other numerical
        # branches are only proposals and must undergo the same live checks.
        seeds=[np.asarray(seed,float)]
        for path in candidates(model,moving,clock,seed[0],limits[0],.26,180.,check,max_paths=4):
            q=np.asarray([entry[0] for entry in path])
            if not any(np.max(np.abs((q-old+np.pi)%(2*np.pi)-np.pi))<1e-7 for old in seeds):
                seeds.append(q)
        for initial in seeds:
            t=clock.copy();q=initial.copy()
            for iteration in range(rounds):
                check()
                proposed=global_path_clock(poses,q,limits,cap,bounds[2],deadline=deadline)
                if proposed is None:break
                estimate=proposed[-1]
                projected=feasible_clock(proposed/proposed[-1]*clock[-1],bounds)
                if projected is None:break
                next_t=.6*projected+.4*t
                if np.max(abs(next_t-t))<1e-6:break
                next_q=track_branch(model,poses[:,:3]+offset+next_t[:,None]*velocity,
                                    rotation,q,check)
                if next_q is None:break
                t,q=next_t,next_q
                curve=BPoly.from_power_basis(CubicSpline(t,q,axis=0))
                score=float(np.max(dynamic_demand(curve,limits)))
                log(f"[AT4 GLOBAL CLOCK] trial {iteration+1}: peak dynamic hull ratio {score:.3f}; "
                    f"frozen-path timing estimate {estimate:.3f}s (not a feasibility bound); "
                    f"window {clock[-1]:.6f}s unchanged")
                yield t.copy(),q.copy(),score
    except TimeoutError:
        return
