"""Stationary hole-only numerical trajectory optimization.

The natural-cubic joint path, actual FK chord lengths and the controller's
sinusoidal time profile are optimized together. The result is a hypothesis:
the existing retimer, geometry checks and MoveIt collision checks still own
certification. No speed or limit relaxation is permitted.
"""
from Joint_Dimensions import joint_count
import time
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, kron, eye, block_diag, vstack
from scipy.spatial.transform import Rotation
from Painting_Timing import PlanRejected, _profile, asymmetric_paint_profile
from Waypoint_Alternatives import axial_roll_deg
from Compute_Backend import get_backend, optimizer_fk_batch


def _profile_inverse(fraction):
    # Unit length and speed; scaling to actual length/speed is exact.
    if isinstance(fraction,tuple):
        first,last=fraction
        t=np.linspace(0.,1.+.5*(first+last),4097)
        s,_,_=asymmetric_paint_profile(t,1.,1.,first,last,smooth=False)
    else:
        ramp=float(fraction)
        t=np.linspace(0.,1.+ramp,4097)
        s,_,_=_profile(t,1.+ramp,ramp,1.)
    s[0],s[-1]=0.,1.
    return PchipInterpolator(s,t)


def _timed_derivatives(lengths,speed,ramp_fraction,values,inverse):
    """Natural-cubic derivatives at ordered subinterval collocation points."""
    s=np.r_[0.,np.cumsum(lengths)]
    # Include endpoints on both sides of each knot for consistency.
    u=(s[:-1,None]+lengths[:,None]*np.linspace(0.,1.,5)).ravel()
    total=s[-1]
    unit_t=inverse(np.clip(u/total,0.,1.))
    if isinstance(ramp_fraction,tuple):
        _,v,a=asymmetric_paint_profile(unit_t,1.,1.,*ramp_fraction,smooth=False)
    else:
        _,v,a=_profile(unit_t,1.+ramp_fraction,ramp_fraction,1.)
    v=v*speed
    a=a*speed**2/total
    path=CubicSpline(s,values,axis=0,bc_type="natural")
    d=path(u,1)
    return d*v[:,None],path(u,2)*v[:,None]**2+d*a[:,None]


def chord_chain_rule(derivatives, length_jacobian):
    """Exploit the exact two-neighbor block structure of chord derivatives.

    Every chord depends only on its two adjacent seven-joint knots. This is
    the same chain-rule product as derivatives @ length_jacobian, without
    multiplying the many mathematically zero blocks.
    """
    if not np.isfinite(derivatives).all() or not np.isfinite(length_jacobian).all():
        return csr_matrix(derivatives@length_jacobian)
    m,n_minus_one=derivatives.shape
    n=n_minus_one+1
    idx=np.arange(n_minus_one)
    blocks=length_jacobian.reshape(n_minus_one,n,joint_count())
    left=blocks[idx,idx]
    right=blocks[idx,idx+1]
    out=np.zeros((m,n,joint_count()),dtype=np.float64)
    out[:,:-1]=derivatives[:,:,None]*left[None,:,:]
    out[:,1:]+=derivatives[:,:,None]*right[None,:,:]
    return csr_matrix(out.reshape(m,n*joint_count()))


def _edge_corridor_residual(mid_xyz,mid_j,edge_start,edge_delta,edge_sq,
                            radius_start,radius_delta,weight):
    """Proposal-only projected edge penalty with its analytic Jacobian."""
    raw_phase=np.einsum("ij,ij->i",mid_xyz-edge_start,edge_delta)/edge_sq
    phase=np.clip(raw_phase,0.,1.)
    phase_grad=(edge_delta/edge_sq[:,None])*((raw_phase>0.)&(raw_phase<1.))[:,None]
    mid_error=mid_xyz-edge_start-phase[:,None]*edge_delta
    projection=np.eye(3)[None,:,:]-edge_delta[:,:,None]*phase_grad[:,None,:]
    projected_j=np.einsum("ijk,ikl->ijl",projection,mid_j)
    raw_radius=radius_start+phase*radius_delta
    interior_radius=np.maximum(.0005,raw_radius)*.95
    radius_grad=(.95*radius_delta*(raw_radius>.0005))[:,None]*phase_grad
    residual=mid_error*100.
    jacobians=projected_j*100.
    for k,e in enumerate(mid_error):
        norm=np.linalg.norm(e)
        if norm>interior_radius[k]:
            gain=weight/1e-5
            residual[k]+=gain*(1.-interior_radius[k]/norm)*e
            jacobians[k]+=gain*((1.-interior_radius[k]/norm)*np.eye(3)
                +interior_radius[k]*np.outer(e,e)/norm**3)@projected_j[k]-gain*np.outer(e/norm,radius_grad[k]@mid_j[k])
    return residual,jacobians



def _corrected_corridor_residual(mid_xyz, left, right, weight, *, source=None):
    """Proposal for the independent corrected-pose polyline corridor.

    Derivatives include both changing chord endpoints, not just the midpoint.
    The original source corridor remains an additional separate objective.
    """
    delta=right-left
    diff=mid_xyz-left
    squared=np.maximum(np.einsum("ij,ij->i",delta,delta),1e-16)
    raw=np.einsum("ij,ij->i",diff,delta)/squared
    phase=np.clip(raw,0.,1.)
    enabled=((raw>0.)&(raw<1.))[:,None]/squared[:,None]
    gx=delta*enabled
    ga=(-delta-diff+2*phase[:,None]*delta)*enabled
    gb=(diff-2*phase[:,None]*delta)*enabled
    eye3=np.eye(3)[None,:,:]
    if source is None:
        e=diff-phase[:,None]*delta
        dx=eye3-delta[:,:,None]*gx[:,None,:]
        da=-(1.-phase[:,None,None])*eye3-delta[:,:,None]*ga[:,None,:]
        db=-phase[:,None,None]*eye3-delta[:,:,None]*gb[:,None,:]
        radius=np.full(len(e),.00045)
        radius_phase=np.zeros(len(e))
    else:
        # This is the original validator's phase: project onto the corrected
        # polyline, then compare against the *original* edge at that phase.
        original_start,original_delta,start_radius,delta_radius=source
        e=mid_xyz-original_start-phase[:,None]*original_delta
        dx=eye3-original_delta[:,:,None]*gx[:,None,:]
        da=-original_delta[:,:,None]*ga[:,None,:]
        db=-original_delta[:,:,None]*gb[:,None,:]
        raw_radius=start_radius+phase*delta_radius
        radius=np.maximum(.0005,raw_radius)*.95
        radius_phase=.95*delta_radius*(raw_radius>.0005)
    norm=np.linalg.norm(e,axis=1)
    gain=weight/1e-5
    residual=np.zeros_like(e)
    shaping=np.zeros_like(dx)
    radial=np.zeros_like(e)
    for k in np.flatnonzero(norm>radius):
        n=norm[k]
        residual[k]=gain*(1.-radius[k]/n)*e[k]
        shaping[k]=gain*((1.-radius[k]/n)*np.eye(3)+radius[k]*np.outer(e[k],e[k])/n**3)
        radial[k]=-gain*e[k]/n*radius_phase[k]
    return (residual,shaping@dx+radial[:,:,None]*gx[:,None,:],
            shaping@da+radial[:,:,None]*ga[:,None,:],
            shaping@db+radial[:,:,None]*gb[:,None,:])


def optimize_integrated_hole(model, targets, poses, seed, velocity, acceleration,
                             speed, roll_limit, allowance, *, stop=lambda:None,
                             budget=20., log=lambda _:None, candidate_validator=None,
                             strict_bore=False):
    """Optimize q and its FK-dependent retiming, without changing cruise speed."""
    p=np.asarray(poses,float)
    q0=np.asarray(seed,float)
    allowance=np.asarray(allowance,float)
    n=len(p)
    if candidate_validator is None:
        raise PlanRejected("Integrated candidate requires independent certification")
    if (n<4 or n>120 or p.shape!=(n,7) or len(targets)!=n or q0.shape!=(n,joint_count()) or allowance.shape!=(n,)
            or not np.isfinite(p).all() or not np.isfinite(q0).all()
            or not np.isfinite(allowance).all() or np.any(allowance<0.)
            or np.any(allowance>.002) or allowance[0]!=0. or allowance[-1]!=0.
            or not np.isfinite(speed) or speed<=0.):
        raise PlanRejected("Invalid integrated hole optimization input")
    velocity=np.asarray(velocity,float); acceleration=np.asarray(acceleration,float)
    if any(x.shape!=(joint_count(),) or not np.isfinite(x).all() or np.any(x<=0)
           for x in (velocity,acceleration)):
        raise PlanRejected("Invalid dynamic limits")
    if strict_bore and np.any(allowance!=0.):
        raise PlanRejected("Strict bore recovery cannot round TCP corners")
    original=np.array([Rotation.from_quat([x.qx,x.qy,x.qz,x.qw]).as_matrix() for x in targets])
    axes=Rotation.from_quat(p[:,3:]).as_matrix()[:,:,2]
    radius=np.maximum(1e-5,allowance)
    safe_radius=radius*.8
    fractions=np.linspace(1./6.,5./6.,5)
    # Every HOLE speed needs an interior corridor objective. Use the closest
    # point on the original edge rather than fixing spatial phase to the
    # spline parameter: a rounded corner can change the local arc length.
    edge_start=np.repeat(p[:-1,:3],len(fractions),axis=0)
    edge_delta=np.repeat(np.diff(p[:,:3],axis=0),len(fractions),axis=0)
    edge_sq=np.einsum("ij,ij->i",edge_delta,edge_delta)
    if np.any(edge_sq<1e-16):
        raise PlanRejected("Degenerate integrated hole source edge")
    radius_start=np.repeat(allowance[:-1],len(fractions))
    radius_delta=np.repeat(np.diff(allowance),len(fractions))
    def interior_path(lengths,values):
        arc=np.r_[0.,np.cumsum(lengths)]
        u=(arc[:-1,None]+lengths[:,None]*fractions).ravel()
        return CubicSpline(arc,values,axis=0,bc_type="natural")(u)
    deadline=time.monotonic()+budget
    lo=np.tile(model.lower,n); hi=np.tile(model.upper,n)
    q0=np.clip(q0.ravel(),lo,hi).reshape(n,joint_count())
    # The approximate source seeds may be outside the strict 10 µm endpoint
    # corridor (e.g. from MoveIt's Cartesian sampling). Project endpoints to
    # the original selected TCP/axis before optimizing the entire interior.
    # Do not pin or accept a failed projection. The existing joint/pose/roll
    # gates and independent dynamic/collision certification stay mandatory.
    def endpoint_ok(i,q):
        xyz,r,_,_=model.fk(q)
        return (np.linalg.norm(xyz-p[i,:3])<=1e-5
                and np.linalg.norm(r[:,2]-axes[i])<=1e-4
                and abs(axial_roll_deg(original[i],r))<=roll_limit+1e-6)
    solve=getattr(model,"solve",None)
    if callable(solve):
        selected_r=Rotation.from_quat(p[:,3:]).as_matrix()
        for i in (0,n-1):
            stop()
            if endpoint_ok(i,q0[i]):
                continue
            sol=solve(p[i,:3],selected_r[i],q0[i],regularization=1e-6)
            if sol is not None:
                q1=np.asarray(sol[0],float)
                if (q1.shape==(joint_count(),) and np.isfinite(q1).all()
                        and np.all(q1>=model.lower) and np.all(q1<=model.upper)
                        and endpoint_ok(i,q1)):
                    q0[i]=q1
                    log(f"Integrated endpoint {targets[i].row_index}: strict axial IK seed restored")
    errors=[]
    backend=get_backend()
    # Stronger geometry penalties on subsequent passes; warm-start the actual
    # coupled solver, rather than discarding the improved dynamic solution.
    current=q0.ravel()
    # Legacy hole mode retains feasible endpoint configurations exactly.
    # Strict bores may change redundant endpoint joints while retaining their
    # exact TCP and axis; the independent live approach is then revalidated.
    free=np.ones(n*joint_count(),dtype=bool)
    for i in (0,n-1):
        if not strict_bore and endpoint_ok(i,q0[i]):
            free[i*joint_count():(i+1)*joint_count()]=False
    def expand(x):
        full=q0.ravel().copy()
        full[free]=x
        return full
    for weight in (1.,4.,12.):
        cache={}
        # Shaping clocks are hypotheses only; the final retimer must still
        # independently prove the requested cruise and exact polynomial.
        ramp_fraction=(.5,1.15) if weight==4. and not strict_bore else .9
        inverse=_profile_inverse(ramp_fraction)
        if time.monotonic()>=deadline:
            break
        trial_deadline=time.monotonic()+max(0.,(deadline-time.monotonic())/(1 if weight==12 else 3 if weight==1 else 2))
        def evaluate(flat):
            stop()
            if time.monotonic()>trial_deadline:
                raise TimeoutError("Integrated optimization time budget")
            if 'x' in cache and np.array_equal(flat,cache['x']):
                return cache['r'],cache['j']
            q=flat.reshape(n,joint_count())
            xyz,rotations,jp,ja=optimizer_fk_batch(model,q,backend,stop)
            axis=rotations[:,:,2]
            e=xyz-p[:,:3]
            aim=e*100.
            j_aim=jp*100.
            # Radial corridor, not independent coordinate boxes.
            for i in range(n):
                norm=np.linalg.norm(e[i])
                if norm>safe_radius[i]:
                    gain=weight/1e-5
                    aim[i]+=gain*(1.-safe_radius[i]/norm)*e[i]
                    j_aim[i]+=gain*((1.-safe_radius[i]/norm)*np.eye(3)
                           +safe_radius[i]*np.outer(e[i],e[i])/norm**3)@jp[i]
            axis_error=(axis-axes)*(weight/2e-5)
            j_axis=ja*(weight/2e-5)
            j_geom=block_diag([np.vstack((a,b)) for a,b in zip(j_aim,j_axis)],format="csr")
            geom=np.column_stack((aim,axis_error)).ravel()
            edges=np.diff(xyz,axis=0)
            actual=np.linalg.norm(edges,axis=1)
            lengths=np.maximum(actual,1e-7)
            # d(log chord length)/dq, through the exact FK Jacobians.
            j_len=np.zeros((n-1,n*joint_count()))
            for i,edge in enumerate(edges):
                if actual[i]>1e-7:
                    j_len[i,i*joint_count():(i+1)*joint_count()]=-edge@jp[i]/lengths[i]**2
                    j_len[i,(i+1)*joint_count():(i+2)*joint_count()]=edge@jp[i+1]/lengths[i]**2
            def dynamics(l,z):
                return _timed_derivatives(l,speed,ramp_fraction,z,inverse)
            vv,aa=dynamics(lengths,q)
            v=vv/velocity; a=aa/acceleration
            # Full chain rule: fixed chord derivative + derivative of the
            # retiming knots themselves. Finite differences only on n-1
            # scalar lengths, not on all seven joint configurations.
            Mv,Ma=dynamics(lengths,np.eye(n))
            Jv=kron(csr_matrix(Mv),eye(joint_count()),format="csr")
            Ja=kron(csr_matrix(Ma),eye(joint_count()),format="csr")
            dv=np.empty((vv.size,n-1)); da=np.empty((aa.size,n-1))
            eps=1e-5
            mid=interior_path(lengths,q)
            mid_basis=interior_path(lengths,np.eye(n))
            dmid=np.empty((mid.size,n-1))
            for i in range(n-1):
                trial=lengths.copy(); trial[i]*=np.exp(eps)
                vp,ap=dynamics(trial,q)
                dv[:,i]=(vp-vv).ravel()/eps
                da[:,i]=(ap-aa).ravel()/eps
                dmid[:,i]=(interior_path(trial,q)-mid).ravel()/eps
            Jv=Jv+chord_chain_rule(dv,j_len)
            Ja=Ja+chord_chain_rule(da,j_len)
            def excess(x): return np.sign(x)*np.maximum(np.abs(x)-.85,0.)
            vs=10.; accs=20.
            rv=vs*excess(v).ravel(); ra=accs*excess(a).ravel()
            Jv=Jv.multiply((vs*(np.abs(v)>.85)/velocity).ravel()[:,None])
            Ja=Ja.multiply((accs*(np.abs(a)>.85)/acceleration).ravel()[:,None])
            # Tiny regularizer discourages branch changes but cannot authorize
            # one; live collision and geometry gates remain mandatory.
            reg=.02*(flat-q0.ravel())
            r=np.r_[geom,rv,ra,reg]
            jac=vstack((j_geom,Jv,Ja,eye(n*joint_count(),format="csr")*.02),format="csr")
            # Source-knot accuracy alone cannot guarantee the original
            # corridor between poses. Penalize actual natural-cubic FK
            # at interior collocation points with a strict shaping margin.
            # Independent dense certification remains authoritative.
            mid_xyz,_,mid_j,_=optimizer_fk_batch(model,mid,backend,stop)
            M=kron(csr_matrix(mid_basis),eye(joint_count()),format="csr")+chord_chain_rule(dmid,j_len)
            edge_indices=np.repeat(np.arange(n-1),len(fractions))
            # Map derivatives of each endpoint to the original joint-knot columns.
            rr=np.arange(len(edge_indices)*3).reshape(-1,3,1)
            def endpoint_blocks(blocks,indices):
                cols=indices[:,None,None]*joint_count()+np.arange(joint_count())[None,None,:]
                shape=blocks.shape
                return csr_matrix((blocks.ravel(),(np.broadcast_to(rr,shape).ravel(),
                    np.broadcast_to(cols,shape).ravel())),shape=(len(edge_indices)*3,n*joint_count()))
            for source in (None,(edge_start,edge_delta,radius_start,radius_delta)):
                residual,dx,da,db=_corrected_corridor_residual(mid_xyz,xyz[edge_indices],xyz[edge_indices+1],weight,source=source)
                local=block_diag(list(dx@mid_j),format="csr")@M
                local=local+endpoint_blocks(da@jp[edge_indices],edge_indices)+endpoint_blocks(db@jp[edge_indices+1],edge_indices+1)
                r=np.r_[r,residual.ravel()]
                jac=vstack((jac,local),format="csr")
            cache.update(x=flat.copy(),r=r,j=jac,max_a=float(np.max(np.abs(a))))
            return r,jac
        try:
            fit=least_squares(lambda x:evaluate(expand(x))[0],np.clip(current,lo,hi)[free],
                     jac=lambda x:evaluate(expand(x))[1][:,free],bounds=(lo[free],hi[free]),max_nfev=80,
                     ftol=1e-6,gtol=1e-6,xtol=1e-7, x_scale="jac")
            current=expand(fit.x)
        except TimeoutError:
            if 'x' in cache:
                current=cache['x']
        q=current.reshape(n,joint_count())
        corrected=[]
        bad=None
        for i,joints in enumerate(q):
            xyz,r,_,_=model.fk(joints)
            error=np.linalg.norm(xyz-p[i,:3])
            axis_error=np.linalg.norm(r[:,2]-axes[i])
            if (error>radius[i] or axis_error>1e-4
                or abs(axial_roll_deg(original[i],r))>roll_limit+1e-6):
                bad=f"waypoint {targets[i].row_index}: TCP {error*1000:.4f}/{radius[i]*1000:.4f} mm, axis chord {axis_error:.6g}"
                break
            corrected.append([*xyz,*Rotation.from_matrix(r).as_quat()])
        if bad:
            errors.append(bad)
            log(f"Integrated weight {weight:g}: {bad}; sampled acceleration ratio {cache.get('max_a',float('nan')):.3f}")
            continue
        corrected=np.asarray(corrected)
        try:
            candidate_validator(q,corrected,np.zeros(n),allowance)
            log(f"Integrated weight {weight:g}: independent numerical preflight accepted")
            return q,corrected,np.zeros(n)
        except PlanRejected as exc:
            errors.append(str(exc))
            log(f"Integrated weight {weight:g}: {exc}; sampled acceleration ratio {cache.get('max_a',float('nan')):.3f}")
    raise PlanRejected("Integrated hole candidate not certified: "+"; ".join(errors))

