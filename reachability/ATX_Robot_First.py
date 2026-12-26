"""Robot-first fixed-window surface optimization (numerical proposals only).

A cubic joint B-spline is the planning variable. Every physical source target
contributes a ray/stand-off residual; virtual connector rows do not become
fake physical paint targets. Multiple branch, phase-clock and spline-resolution
seeds compete under the same joint constraints. CuPy accelerates actual batched
FK/Jacobians when qualified; SciPy's sparse trust-region solve remains on CPU.
The original CAD mesh, ordered source checks, exact joint hulls and live
MoveIt validation remain separate mandatory gates. This is not execution code.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.interpolate import BSpline, BPoly, CubicSpline
from scipy.optimize import least_squares
from scipy.sparse import bsr_matrix, csr_matrix, eye, kron, vstack
from scipy.spatial.transform import Rotation

from Aubo_Axial_Analytic import dimensions, candidates, axial_branches
from AT4_Side_Timing import clock_bounds, feasible_clock, global_path_clock, dynamic_demand
from AT4_Planner import (check_bounds, check_side_corridor, surface_check,
                         sample_times, RelativeModel, RelativeSpline)
from Compute_Backend import get_backend, qualify_six_axis_backend, _batch_fk, _native_chain
from Painting_Timing import PlanRejected, validate_paint_geometry, SIDE_ADAPTIVE_PROFILE


@dataclass
class Proposal:
    curve: object
    clock: np.ndarray
    ratio: float
    aim_mm: float
    axis_deg: float
    chord_speed: float
    rank: tuple


def batch_fk(model,q,backend,stop):
    """The exact same FP64 chain arithmetic for GPU and vectorized CPU."""
    stop()
    q=np.asarray(q,float)
    if not _native_chain(model):
        return tuple(np.asarray(v) for v in zip(*(model.fk(j) for j in q)))
    def packed(xp):
        p,r,jp,ja=_batch_fk(xp,model.chain,xp.asarray(q))
        return xp.concatenate((p,r.reshape(len(q),9),jp.reshape(len(q),18),ja.reshape(len(q),18)),axis=1)
    qualified=backend.cp is not None and qualify_six_axis_backend(model,backend,stop)
    if qualified:
        x=backend.run("robot-first B-spline FK/Jacobians",lambda:packed(np),
            packed,size=len(q),threshold=32,
            check=lambda x:x.shape==(len(q),48) and np.isfinite(x).all())
    else:
        backend.cpu_calls+=1
        x=packed(np)
    stop()
    return x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:30].reshape(-1,3,6),x[:,30:48].reshape(-1,3,6)


def _fit(model,poses,hits,gaps,clock,seed,velocity,corridor,limits,minimum,maximum,
         tilt,cap,controls,backend,stop,*,aim_weight=.002,max_evaluations=70,
         surface_normals=None,guards=None):
    """Simultaneous constrained joint-spline fit over every source row."""
    duration=float(clock[-1])
    knots=np.r_[np.zeros(3),np.linspace(0,duration,controls-2),np.full(3,duration)]
    n=len(knots)-4
    B=BSpline(knots,np.eye(n),3)(clock)
    C=np.clip(np.linalg.lstsq(B,seed,rcond=None)[0],model.lower,model.upper)
    D1=np.diff(np.eye(n),axis=0)*(3/(knots[4:n+3]-knots[1:n]))[:,None]
    D2=np.diff(D1,axis=0)*(2/(knots[4:n+2]-knots[2:n]))[:,None]
    matrices=[D1,D2]
    if np.isfinite(limits[2]).any():
        matrices.append(np.diff(D2,axis=0)/(knots[4:n+1]-knots[3:n])[:,None])
    BK=kron(csr_matrix(B),eye(6),format="csr")
    DK=[kron(csr_matrix(D),eye(6),format="csr") for D in matrices]
    smooth=DK[1].multiply(np.tile(.2/limits[1],len(D2))[:,None]).tocsr()
    physical=~gaps
    worldhit=hits+clock[:,None]*velocity
    worldp=poses[:,:3]+clock[:,None]*velocity
    a0=Rotation.from_quat(poses[:,3:]).as_matrix()[:,:,2]
    # The actual CAD normal, clearance and cone are validated later. A
    # preference towards the supplied ray discourages needless reorientation.
    aw=np.where(physical,1/.35,1/.5)
    pw=np.where(physical,1/.045,1/.035)
    w=np.where(physical,1/aim_weight,0.)
    sw=np.where(physical,1/.004,0.)
    direction=velocity/np.linalg.norm(velocity)
    # Surface tangent-plane and incidence constraints are proposals only:
    # the exact CAD ray, clearance, cone and segment checks still decide.
    if surface_normals is not None:
        normals=np.asarray(surface_normals,float)
        if normals.shape!=(len(clock),3) or not np.isfinite(normals).all():
            raise ValueError("Invalid side surface normals")
        normal_length=np.linalg.norm(normals,axis=1)
        normal_active=physical&(normal_length>.9)
        normals=normals/np.maximum(normal_length[:,None],1e-12)
        clearance_margin=min(.002,max(0.,(maximum-minimum)*.10))
        incidence=np.cos(np.deg2rad(max(0.,tilt-2.)))
    if guards is not None:
        gt,gp,gz=map(lambda x:np.asarray(x,float),guards)
        if (gt.ndim!=1 or gp.shape!=(len(gt),3) or gz.shape!=(len(gt),3)
                or not np.isfinite(np.r_[gt,gp.ravel(),gz.ravel()]).all()
                or np.any(gt<0.) or np.any(gt>duration)):
            raise ValueError("Invalid CAD feedback guard")
        GB=BSpline(knots,np.eye(n),3)(gt)
        GBK=kron(csr_matrix(GB),eye(6),format="csr")
    cache=[None,None,None]
    def evaluate(x):
        stop()
        if cache[0] is not None and np.array_equal(cache[0],x):return cache[1:]
        c=x.reshape(n,6)
        p,r,jp,ja=batch_fk(model,B@c,backend,stop)
        z=r[:,:,2];delta=worldhit-p
        d=np.sum(delta*z,axis=1)
        dc=np.clip(d,minimum,maximum)
        inside=(d>minimum)&(d<maximum)
        jd=-np.einsum("ni,nij->nj",z,jp)+np.einsum("ni,nij->nj",delta,ja)
        err=p+dc[:,None]*z-worldhit
        J=jp+dc[:,None,None]*ja+z[:,:,None]*(jd*inside[:,None])[:,None,:]
        # Original targets are all included, while synthetic gap rows are
        # constrained by clearance in CAD, not by a fictitious ray impact.
        e=np.c_[err*w[:,None],(z-a0)*aw[:,None],(p-worldp)*pw[:,None],(d-dc)*sw]
        blocks=[J*w[:,None,None],ja*aw[:,None,None],jp*pw[:,None,None],
                (jd*(~inside)[:,None]*sw[:,None])[:,None,:]]
        if surface_normals is not None:
            clearance=np.sum((p-worldhit)*normals,axis=1)
            close=normal_active&(clearance<minimum+clearance_margin)
            tilt_dot=-np.sum(z*normals,axis=1)
            oblique=normal_active&(tilt_dot<incidence)
            e=np.c_[e,np.where(close,(minimum+clearance_margin-clearance)/.002,0.),
                    np.where(oblique,(incidence-tilt_dot)/.025,0.)]
            cj=-np.einsum("ni,nij->nj",normals,jp)*(close/.002)[:,None]
            tj=np.einsum("ni,nij->nj",normals,ja)*(oblique/.025)[:,None]
            blocks.extend([cj[:,None,:],tj[:,None,:]])
        if corridor is not None:
            ce=p@direction-corridor[0]
            margin=min(.002,corridor[1]*.1)
            rad=corridor[1]-margin
            cr=np.maximum(abs(ce)-rad,0)/.002
            cj=np.einsum("i,nij->nj",direction,jp)*(np.sign(ce)*(abs(ce)>rad)/.002)[:,None]
            e=np.c_[e,cr];blocks.append(cj[:,None,:])
        # Do not allow a very short clock interval to hide a relative-speed
        # peak. This chord bound complements the independent dense FK check.
        rel=p-clock[:,None]*velocity
        step=np.diff(rel,axis=0);dt=np.diff(clock)
        length=np.linalg.norm(step,axis=1)
        chord=length/dt
        speed_pen=np.maximum(chord/cap-.90,0)*8
        unit=step/np.maximum(length[:,None],1e-12)
        scale=(chord/cap>.90)*8/(dt*cap)
        coeff=np.einsum("ni,nij->nj",unit,jp[1:])*scale[:,None]
        prev=-np.einsum("ni,nij->nj",unit,jp[:-1])*scale[:,None]
        speedjac=bsr_matrix((np.stack((prev,coeff),axis=1).reshape(-1,1,6),
            np.column_stack((np.arange(len(dt)),np.arange(1,len(clock)))).ravel(),
            2*np.arange(len(clock))),shape=(len(dt),len(clock)*6)).tocsr()@BK
        j2=np.concatenate(blocks,axis=1)
        jac=bsr_matrix((j2,np.arange(len(clock)),np.arange(len(clock)+1)),
            shape=(len(clock)*e.shape[1],len(clock)*6)).tocsr()@BK
        vals=[e.ravel(),smooth@x,speed_pen];jacs=[jac,smooth,speedjac]
        if guards is not None:
            pp,rr,jpp,jaa=batch_fk(model,GB@c,backend,stop)
            # Explicit CAD-safe guides, with no constraint change to the
            # original source surface targets. They are not new source rows.
            ge=np.c_[(pp-gp)/.002,(rr[:,:,2]-gz)/.025]
            gj=np.concatenate((jpp/.002,jaa/.025),axis=1)
            G=bsr_matrix((gj,np.arange(len(gt)),np.arange(len(gt)+1)),
                shape=(len(gt)*6,len(gt)*6)).tocsr()@GBK
            vals.append(ge.ravel());jacs.append(G)
        for D,L,Dk in zip(matrices,limits,DK):
            ratio=D@c/L
            pen=np.maximum(abs(ratio)-.84,0)*18
            vals.append(pen.ravel())
            jacs.append(Dk.multiply((np.sign(ratio)*(abs(ratio)>.84)*18/L).ravel()[:,None]))
        results=np.concatenate(vals),vstack(jacs,format="csr")
        cache[:]=[x.copy(),*results]
        return results
    result=least_squares(lambda x:evaluate(x)[0],C.ravel(),jac=lambda x:evaluate(x)[1],
        bounds=(np.tile(model.lower,n),np.tile(model.upper,n)),max_nfev=max_evaluations,
        ftol=1e-5,xtol=1e-5,gtol=1e-5,tr_options={"maxiter":100})
    c=result.x.reshape(n,6)
    curve=BSpline(knots,c,3)
    p,r,*_=batch_fk(model,curve(clock),backend,stop);z=r[:,:,2]
    delta=worldhit-p;d=np.sum(delta*z,axis=1)
    miss=np.linalg.norm(p+np.clip(d,minimum,maximum)[:,None]*z-worldhit,axis=1)
    aim=float(np.max(miss[physical]))*1000 if physical.any() else float("inf")
    angle=float(np.max(np.degrees(np.arccos(np.clip(np.sum(z*a0,axis=1),-1.,1.)))))
    rel=p-clock[:,None]*velocity
    chord=float(np.max(np.linalg.norm(np.diff(rel,axis=0),axis=1)/np.diff(clock)))
    ratio=max(float(np.max(abs(D@c/L)))**(1/(i+1)) for i,(D,L) in enumerate(zip(matrices,limits)))
    # This is a ranking heuristic, never admission. CAD may reject all of
    # these candidates. A 2 mm ray miss is a useful search target, not a
    # substitute for the original spray cone/ray certificate.
    rank=(max(ratio,aim/8.,chord/cap,angle/max(tilt,1.)),ratio,aim,angle)
    return Proposal(curve,clock.copy(),ratio,aim,angle,chord,rank)


def _seed_paths(model,poses,clock,velocity,initial,limits,stop):
    moving=poses.copy();moving[:,:3]+=clock[:,None]*velocity
    # Candidate graph may use a looser *seed* continuity threshold only.
    # The subsequent spline/AT2/AT4 checks retain their original limits.
    for path in candidates(model,moving,clock,initial,limits[0],1.,180.,stop,max_paths=3):
        yield np.asarray([x[0] for x in path])
    # If a dense geometric branch is unavailable, interpolate seed guesses
    # across unreachable rows. The optimizer still retains EVERY target.
    g=dimensions(model)
    if g is None:return
    rot=Rotation.from_quat(poses[:,3:]).as_matrix()
    known=[];values=[];previous=np.asarray(initial,float)
    for i,(p,r) in enumerate(zip(moving[:,:3],rot)):
        stop()
        branches=axial_branches(model,p,r,g,float(initial[5]))
        if not branches:continue
        q=np.asarray(branches)
        q+=2*np.pi*np.rint((previous-q)/(2*np.pi))
        q=np.clip(q,model.lower,model.upper)
        previous=q[np.argmin(np.linalg.norm(q-previous,axis=1))]
        known.append(i);values.append(previous)
    if len(known)>=2:
        yield np.column_stack([np.interp(np.arange(len(poses)),known,np.asarray(values)[:,i]) for i in range(6)])


def proposed_clocks(poses,clock,seed,velocity,corridor,limits,cap,deadline):
    yield clock
    bounds=clock_bounds(poses,clock,velocity,np.zeros(3),corridor,cap)
    if bounds is None:return
    proposed=global_path_clock(poses,seed,limits,cap,bounds[2],deadline=deadline)
    if proposed is None or proposed[-1]<=0:return
    t=feasible_clock(proposed/proposed[-1]*clock[-1],bounds)
    if t is not None and np.max(abs(t-clock))>1e-5:
        yield .8*t+.2*clock
        yield .45*t+.55*clock


def optimize(model,poses,hits,gaps,clock,velocity,corridor,limits,initial,
             minimum,maximum,tilt,cap,stop=lambda:None,*,budget=25.,seed=None,
             backend=None,max_proposals=12,surface_normals=None):
    """Bounded multi-start engine. Return ranked proposals, no certificates."""
    poses=np.asarray(poses,float);hits=np.asarray(hits,float);gaps=np.asarray(gaps,bool)
    clock=np.asarray(clock,float);velocity=np.asarray(velocity,float)
    if (dimensions(model) is None or not 4<=len(poses)<=2048 or poses.shape!=(len(poses),7)
            or hits.shape!=(len(poses),3) or gaps.shape!=(len(poses),) or gaps.all()
            or clock.shape!=(len(poses),) or not np.isfinite(np.r_[poses.ravel(),hits.ravel(),clock,velocity]).all()
            or clock[0]!=0 or np.any(np.diff(clock)<=0) or np.linalg.norm(velocity)<=0
            or not 0<minimum<=maximum or not 0<cap<=.350):
        return []
    limits=tuple(np.asarray(x,float) for x in limits)
    if len(limits)!=3 or any(x.shape!=(6,) or np.isnan(x).any() or np.any(x<=0) for x in limits):
        return []
    if not np.isfinite(limits[0]).all() or not np.isfinite(limits[1]).all():return []
    if backend is None:backend=get_backend()
    end=time.monotonic()+budget
    def check():
        stop()
        if time.monotonic()>=end:raise TimeoutError("robot-first side optimizer budget")
    done=[]
    try:
        seeds=iter([np.asarray(seed,float)]) if seed is not None else _seed_paths(
            model,poses,clock,velocity,initial,limits,check)
        # Iterate across the full path, not waypoint-by-waypoint greedy IK.
        # Vary spline resolution and the whole fixed-window arrival clock.
        for si,q in enumerate(seeds):
            check()
            if q.shape!=(len(poses),6) or not np.isfinite(q).all():continue
            clocks=list(proposed_clocks(poses,clock,q,velocity,corridor,limits,cap,end))
            count=len(poses)
            sizes=list(dict.fromkeys(max(8,min(count,round(count*f),160)) for f in (.18,.28,.10,.40)))
            for ci,t in enumerate(clocks[:2 if si==0 else 1]):
                for k in (sizes[:3] if si==0 else sizes[:2]):
                    check()
                    proposal=_fit(model,poses,hits,gaps,t,q,velocity,corridor,limits,
                        minimum,maximum,tilt,cap,k,backend,check,max_evaluations=70,
                        surface_normals=surface_normals)
                    done.append(proposal)
                    if len(done)>=max_proposals:return sorted(done,key=lambda p:p.rank)
            if si>=2:break
    except TimeoutError:
        pass
    return sorted(done,key=lambda p:p.rank)


def refit_with_cad(model,poses,hits,gaps,proposal,velocity,corridor,limits,
                   minimum,maximum,tilt,cap,backend,stop,guards,surface_normals=None):
    """Re-optimize the whole spline against real CAD feedback, not just the bad knot."""
    sizes=len(proposal.curve.c)
    return _fit(model,poses,hits,gaps,proposal.clock,proposal.curve(proposal.clock),
        velocity,corridor,limits,minimum,maximum,tilt,cap,sizes,backend,stop,
        max_evaluations=55,surface_normals=surface_normals,guards=guards)


def guide_clock(proposal,subdivisions=2):
    """Retain every original source time exactly; add guides at spline breaks.

    No row is deleted, resampled away, or reordered. Guides are distinct
    proposed CAD samples; they are not additional original coverage targets.
    """
    t=proposal.clock
    # Use concatenate rather than starred subscripts (Python 3.11+ syntax).
    guides=np.concatenate([t,np.unique(proposal.curve.t)]+[
        t[:-1]+(t[1:]-t[:-1])*k/subdivisions
        for k in range(1,subdivisions)])
    # Avoid tiny duplicate-time slivers that destabilize cubic interpolation.
    add=[]
    for x in np.unique(guides):
        if np.min(abs(t-x))>1e-5 and (not add or x-add[-1]>1e-5):add.append(x)
    clock=np.sort(np.r_[t,add]);indices=np.searchsorted(clock,t)
    if len(clock)>2048 or not np.array_equal(clock[indices],t):
        raise PlanRejected("Robot-first guide expansion exceeds dense row budget")
    return clock,indices


def certify(model,rows,transform,clock,q,velocity,corridor,limits,nominal_mm,tilt,cap,stop):
    """Run unchanged numerical AT4 gates on the CAD-checked proposed poses.

    Rows must come from actual CAD witnesses for admission by the application.
    No collision or transfer certificate is claimed here.
    """
    rotation=np.asarray(transform,float)[:3,:3];translation=np.asarray(transform)[:3,3]
    positions=np.asarray([r["nozzle_point_product"] for r in rows])@rotation.T+translation
    rotations=rotation@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()
    reference=np.c_[positions,Rotation.from_matrix(rotations).as_quat()]
    duration=float(clock[-1]);speed=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()/duration)
    axis=velocity/np.linalg.norm(velocity)
    check=surface_check(dict(poses=reference,internal_bore=False),rows,transform,1.,nominal_mm,tilt,model,stop)
    reason="No numerical candidate"
    for bc in ("not-a-knot","natural"):
        stop()
        curve=BPoly.from_power_basis(CubicSpline(clock,q,axis=0,bc_type=bc))
        ratio=float(np.max(dynamic_demand(curve,limits)))
        try:
            check_bounds(curve,model,limits)
            ref=dict(spline=curve,times=clock,positions=q,duration=duration,paint=True,
                cruise_speed=speed,speed_profile=SIDE_ADAPTIVE_PROFILE,side_max_speed=cap,
                _at4_moving_side=True,_at4_source_times=clock)
            ts=np.unique(np.r_[sample_times(ref,np.linalg.norm(velocity)),.5*(clock[:-1]+clock[1:])])
            samples=[(float(t),np.r_[curve(t),t]) for t in ts]
            def valid(i,f,q,p,r):
                stop();check_side_corridor(p+q[-1]*velocity,axis,corridor)
                check(i,f,q[:-1],p,r)
            validate_paint_geometry(dict(ref,spline=RelativeSpline(curve)),
                RelativeModel(model,np.zeros(3),velocity),reference,samples,
                sample_validator=valid,source_times=clock,axial_roll_free=True)
            return dict(status="NUMERICAL_PAINT_PASS_ONLY",ratio=ratio,geometry_error=1.,geometry_error_is_bound=True,
                reason="Robot-first spline passed independent numerical moving-paint gates; live AT2/AT4 required.",
                samples=len(samples),window_s=duration,source_rows=len(rows))
        except PlanRejected as exc:reason=str(exc)
    return dict(status="NOT_CERTIFIED",ratio=ratio,reason=reason,window_s=duration,source_rows=len(rows))


def refinement_edges(model,rows,transform,clock,curve,velocity,nominal_mm,tilt,stop):
    """Identify all failing edge midpoints for targeted CAD guide insertion.

    This is only an adaptive proposal generator. Full dense validation is
    still mandatory. Added points receive new actual CAD rays in the GUI.
    """
    R=np.asarray(transform,float)[:3,:3];b=np.asarray(transform,float)[:3,3]
    positions=np.asarray([r["nozzle_point_product"] for r in rows])@R.T+b
    rotations=R@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()
    poses=np.c_[positions,Rotation.from_matrix(rotations).as_quat()]
    validator=surface_check(dict(poses=poses,internal_bore=False),rows,transform,1.,nominal_mm,tilt,model,stop)
    times=(clock[1:]+clock[:-1])*.5
    added=[]
    from scipy.spatial.transform import Slerp
    for i,(t,j) in enumerate(zip(times,curve(times))):
        stop()
        p,r,*_=model.fk(j);p-=t*velocity
        edge=positions[i+1]-positions[i];norm=float(edge@edge)
        if norm<1e-16:raise PlanRejected("Degenerate robot-first source edge")
        f=float(np.clip((p-positions[i])@edge/norm,0.,1.))
        expect=Slerp([0.,1.],Rotation.from_matrix(rotations[i:i+2]))([f]).as_matrix()[0,:,2]
        if (np.linalg.norm(p-positions[i]-f*edge)>.00035
                or np.arctan2(np.linalg.norm(np.cross(expect,r[:,2])),expect@r[:,2])>np.deg2rad(.35)):
            added.append(t);continue
        try:validator(i,f,j,p,r)
        except PlanRejected:added.append(t)
    return np.asarray(added,float)
