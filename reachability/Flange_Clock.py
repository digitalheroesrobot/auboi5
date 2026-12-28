"""Numerical AT2 proposals for a fixed-duration circular face pass."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BPoly, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, linprog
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


def _inverse_speed_integral(x_path, interval, end, count, nodes, weights):
    """Integrate dt/ds=1/sqrt(x(s)) on one source interval."""
    lo=float(interval);hi=float(end)
    if hi<=lo:return 0.
    length=hi-lo
    u=(nodes+1.)*.5
    w=weights*.5
    if interval==0:
        s=lo+length*u*u
        factor=2.*u
    elif interval==count-2:
        s=hi-length*(1.-u)**2
        factor=2.*(1.-u)
    else:
        s=lo+length*u
        factor=np.ones_like(u)
    values=np.asarray(x_path(s),float)
    if not np.isfinite(values).all() or np.any(values<=0.):
        return float("inf")
    return float(length*np.sum(w*factor/np.sqrt(values)))


def propose_profile(q,xyz,velocity,acceleration,window,cap,stop=lambda:None):
    """Find a fixed-window, acceleration-certified clock for a flange circle.

    The LP collocates the exact joint-path acceleration at 19 positions in
    every source interval. It also bounds joint velocity and TCP speed.
    A shape-preserving squared-rate curve is then checked densely before it
    can be used as a proposal. No source joint or TCP waypoint is changed.
    """
    q=np.asarray(q,float);xyz=np.asarray(xyz,float)
    v=np.asarray(velocity,float);a=np.asarray(acceleration,float)
    if (q.ndim!=2 or len(q)<4 or xyz.shape!=(len(q),3) or q.shape[1]!=len(v)
            or v.shape!=a.shape or not np.isfinite(q).all() or not np.isfinite(xyz).all()
            or not np.isfinite(v).all() or not np.isfinite(a).all()
            or np.any(v<=0.) or np.any(a<=0.) or not np.isfinite([window,cap]).all()
            or window<=0. or cap<=0.):
        return None
    n,joints=q.shape
    source=np.arange(n,dtype=float)
    path=CubicSpline(source,q,axis=0)
    tcp_path=CubicSpline(source,xyz,axis=0)
    fractions=np.linspace(.05,.95,19)
    row_index=[];column_index=[];values=[];limits=[]
    row=0
    def add(left_index,left,right_index,right,bound):
        nonlocal row
        if not np.isfinite(bound) or bound<0.:return False
        row_index.extend((row,row))
        column_index.extend((left_index,right_index))
        values.extend((float(left),float(right)))
        limits.append(float(bound))
        row+=1
        return True
    for interval in range(n-1):
        for fraction in fractions:
            stop()
            s=interval+float(fraction)
            qs=np.asarray(path(s,1),float)
            qss=np.asarray(path(s,2),float)
            tcp_s=float(np.linalg.norm(tcp_path(s,1)))
            left=1.-fraction;right=fraction
            for joint in range(joints):
                c0=qss[joint]*left-.5*qs[joint]
                c1=qss[joint]*right+.5*qs[joint]
                if not add(interval,c0,interval+1,c1,a[joint]):
                    return None
                if not add(interval,-c0,interval+1,-c1,a[joint]):
                    return None
                if abs(qs[joint])>1e-12:
                    if not add(interval,left,interval+1,right,
                               (v[joint]/abs(qs[joint]))**2):
                        return None
            if tcp_s>1e-12:
                if not add(interval,left,interval+1,right,(cap/tcp_s)**2):
                    return None
    matrix=coo_matrix((values,(row_index,column_index)),shape=(row,n)).tocsr()
    bounds=[(0.,0.)]+[(0.,None)]*(n-2)+[(0.,0.)]
    try:
        fit=linprog(-np.ones(n),A_ub=matrix,b_ub=np.asarray(limits),
                    bounds=bounds,method="highs",options={"time_limit":5.})
    except (ValueError,RuntimeError,np.linalg.LinAlgError):
        return None
    stop()
    if not fit.success or np.any(fit.x[1:-1]<=1e-12):
        return None

    nodes,weights=leggauss(24)
    raw_path=PchipInterpolator(source,fit.x)
    minimum_dt=np.asarray([
        _inverse_speed_integral(raw_path,i,i+1,n,nodes,weights)
        for i in range(n-1)],float)
    minimum_time=float(minimum_dt.sum())
    if not np.isfinite(minimum_time) or minimum_time<=0. or minimum_time>window+1e-8:
        return None

    # Stretch the fastest feasible profile to the exact ATX slot. Scaling
    # squared path rate by k^2 scales time by 1/k and acceleration by k^2.
    scale=minimum_time/float(window)
    squared=fit.x*scale*scale
    rate_path=PchipInterpolator(source,squared)
    dense=np.linspace(0.,n-1,max(2049,(n-1)*64+1))
    x=np.maximum(np.asarray(rate_path(dense),float),0.)
    dx=np.asarray(rate_path(dense,1),float)
    qs=np.asarray(path(dense,1),float)
    qss=np.asarray(path(dense,2),float)
    joint_velocity=qs*np.sqrt(x)[:,None]
    joint_acceleration=qss*x[:,None]+qs*(.5*dx[:,None])
    velocity_ratio=float(np.max(np.abs(joint_velocity)/v))
    acceleration_ratio=float(np.sqrt(np.max(np.abs(joint_acceleration)/a)))
    tcp_ratio=float(np.max(np.linalg.norm(tcp_path(dense,1),axis=1)*np.sqrt(x))/cap)
    if max(velocity_ratio,acceleration_ratio,tcp_ratio)>1.+1e-6:
        return None

    return dict(kind="FLANGE_CIRCLE_RATE_PROFILE",
        source_q=q.copy(),source_xyz=xyz.copy(),speed_squared=squared.copy(),
        window_s=float(window),minimum_time_s=minimum_time,
        peak_joint_velocity_ratio=velocity_ratio,
        peak_joint_acceleration_ratio=acceleration_ratio,
        peak_tcp_speed_ratio=tcp_ratio,
        source_velocity=v.copy(),source_acceleration=a.copy(),
        maximum_tcp_speed_m_s=float(cap))


def retime_profile(points,model,velocity,acceleration,*,paint_speed,window,
                   maximum_speed,jerk=None,geometry_check,stop=lambda:None,
                   profile=None):
    """Build a dense C2 controller spline from the exact flange path and clock.

    Unlike a fresh cubic through timed source knots, this composes the original
    joint-space circle path with its bounded path-rate law. Every original
    source knot remains an exact interpolation witness.
    """
    from Painting_Timing import (EXTERIOR_ADAPTIVE_PROFILE,PlanRejected,
                                 validate_bounds)
    q=np.asarray(points,float)
    v=np.asarray(velocity,float);a=np.asarray(acceleration,float)
    j=None if jerk is None else np.asarray(jerk,float)
    if (q.ndim!=2 or len(q)<4 or q.shape[1]!=len(v) or v.shape!=a.shape
            or not np.isfinite(q).all() or not callable(geometry_check)
            or not np.isfinite([paint_speed,window,maximum_speed]).all()
            or not 0.<paint_speed<=maximum_speed or window<=0.
            or np.any(q<model.lower-1e-9) or np.any(q>model.upper+1e-9)):
        raise PlanRejected("Invalid flange circle path or fixed timing window")
    xyz=np.asarray([model.fk(x)[0] for x in q],float)
    same=(isinstance(profile,dict)
          and profile.get("kind")=="FLANGE_CIRCLE_RATE_PROFILE"
          and np.asarray(profile.get("source_q",[])).shape==q.shape
          and np.allclose(profile["source_q"],q,rtol=0.,atol=1e-8)
          and np.asarray(profile.get("source_xyz",[])).shape==xyz.shape
          and np.allclose(profile["source_xyz"],xyz,rtol=0.,atol=1e-7)
          and np.asarray(profile.get("source_velocity",[])).shape==v.shape
          and np.allclose(profile["source_velocity"],v,rtol=0.,atol=1e-10)
          and np.asarray(profile.get("source_acceleration",[])).shape==a.shape
          and np.allclose(profile["source_acceleration"],a,rtol=0.,atol=1e-10)
          and np.isclose(profile.get("maximum_tcp_speed_m_s",float("nan")),maximum_speed,rtol=0.,atol=1e-9)
          and np.isclose(profile.get("window_s",float("nan")),window,rtol=0.,atol=1e-9))
    if not same:
        profile=propose_profile(q,xyz,v,a,window,maximum_speed,stop)
    if profile is None:
        raise PlanRejected("No collocation-certified flange circle clock fits the original ATX window")
    squared=np.asarray(profile["speed_squared"],float)
    if squared.shape!=(len(q),) or not np.isfinite(squared).all() or np.any(squared[1:-1]<=0.):
        raise PlanRejected("Invalid flange circle squared-rate profile")

    n=len(q);source=np.arange(n,dtype=float)
    rate_path=PchipInterpolator(source,squared)
    nodes,weights=leggauss(24)
    dt=np.asarray([
        _inverse_speed_integral(rate_path,i,i+1,n,nodes,weights)
        for i in range(n-1)],float)
    if not np.isfinite(dt).all() or np.any(dt<=0.):
        raise PlanRejected("Flange circle clock contains a nonpositive interval")
    source_times=np.r_[0.,np.cumsum(dt)]
    if not np.isclose(source_times[-1],window,rtol=0.,atol=2e-6):
        raise PlanRejected("Flange circle clock does not fill the original ATX window")
    source_times[-1]=float(window)

    def partial_time(interval,end):
        return _inverse_speed_integral(rate_path,interval,end,n,nodes,weights)

    def invert_time(t):
        stop()
        if t<=0.:return 0.
        if t>=window:return float(n-1)
        k=int(np.searchsorted(source_times,t,side="left"))
        if k<n and abs(source_times[k]-t)<=1e-12:return float(k)
        if k>0 and abs(source_times[k-1]-t)<=1e-12:return float(k-1)
        interval=max(0,min(n-2,k-1))
        return float(brentq(lambda s:source_times[interval]+partial_time(interval,s)-t,
                            float(interval),float(interval+1),xtol=1e-12,rtol=1e-14))

    times=np.unique(np.r_[np.arange(0.,window,.002),source_times,window])
    parameter=np.asarray([invert_time(float(t)) for t in times],float)
    x=np.maximum(np.asarray(rate_path(parameter),float),0.)
    dx=np.asarray(rate_path(parameter,1),float)
    path=CubicSpline(source,q,axis=0)
    q_value=np.asarray(path(parameter),float)
    q_s=np.asarray(path(parameter,1),float)
    q_ss=np.asarray(path(parameter,2),float)
    q_velocity=q_s*np.sqrt(x)[:,None]
    q_acceleration=q_ss*x[:,None]+q_s*(.5*dx[:,None])
    q_velocity[[0,-1]]=0.
    spline=BPoly.from_derivatives(times,
        np.stack((q_value,q_velocity,q_acceleration),axis=1))
    validate_bounds(spline,model.lower,model.upper,v,a,j,subdivide_derivatives=True)
    plan=dict(times=times,positions=spline(times),velocities=spline(times,1),
        accelerations=spline(times,2),spline=spline,duration=float(window),
        ramp=0.,paint=True,cruise_speed=float(paint_speed),
        target_speed=float(paint_speed),side_max_speed=float(maximum_speed),
        path_mode="FLANGE_CIRCLE_PATH_PRESERVING_C2",
        speed_profile=EXTERIOR_ADAPTIVE_PROFILE,
        flange_clock_minimum_time_s=float(profile["minimum_time_s"]),
        flange_clock_peak_acceleration_ratio=float(profile["peak_joint_acceleration_ratio"]),
        _flange_source_times_s=source_times.tolist())
    geometry_check(plan)
    if "side_source_times_s" not in plan:
        raise PlanRejected("Flange circle timing did not certify every ordered source TCP row")
    return plan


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
