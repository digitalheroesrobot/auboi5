"""Numerical, non-executable screening of finalized moving-side CAD routes.

ATX can compare actual compensated six-joint trajectories before committing
to a CAD route. These are proposals, not MoveIt state validity, transfer,
hardware or execution certificates. The independent AT2/AT4 gates remain.
"""
import time
import numpy as np
from Compute_Backend import batch_fk_cpu
from scipy.interpolate import BPoly, CubicSpline
from scipy.spatial.transform import Rotation

from Aubo_Axial_Analytic import candidates, dimensions, track_branch
from AT2_Moving_Side import source_clock
from AT4_Planner import (check_bounds, check_side_corridor, sample_times,
                         RelativeModel, RelativeSpline, surface_check)
from AT4_Side_Timing import (clock_bounds, dynamic_demand, feasible_clock,
                             global_path_clock)
from Painting_Timing import PlanRejected, SIDE_ADAPTIVE_PROFILE, validate_paint_geometry

PASS = "NUMERICAL_PAINT_PASS_ONLY"


def screen(model, rows, transform, axis, conveyor, window, speed, maximum,
           corridor, nominal_mm, tilt, limits, initial, stop=lambda:None,
           *, budget=5., refine=False, wall_check=None):
    """Search actual moving IK/spline proposals, with the exact selected window.

    Coordinates are product-local metres. All supplied rows are immutable.
    The alternate local arrival clocks are hypotheses ONLY: ATX retains the
    original arc-length clock and AT2 must solve the original poses again.
    """
    if dimensions(model) is None:
        return dict(status="UNSUPPORTED", reason="No supported analytical six-axis model.")
    if not 4<=len(rows)<=2048:
        return dict(status="UNSUPPORTED", reason="Moving-side numerical screening requires 4–2048 source rows.")
    deadline=time.monotonic()+budget
    def check_time():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("ATX side dynamics search budget")
    poses_local=np.asarray([r["nozzle_point_product"] for r in rows],float)
    rotation=np.asarray(transform,float)[:3,:3]
    translation=np.asarray(transform,float)[:3,3]
    axis=np.asarray(axis,float)
    velocity=axis*conveyor
    rotations=rotation@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()
    poses=np.c_[poses_local@rotation.T+translation,Rotation.from_matrix(rotations).as_quat()]
    t=source_clock(poses,window,speed)
    cap=min(.350,float(maximum))
    offset=np.zeros(3)
    moving=poses.copy();moving[:,:3]+=t[:,None]*velocity
    bounds=clock_bounds(poses,t,velocity,offset,corridor,cap)
    if bounds is None:
        return dict(status="NOT_CERTIFIED", reason="No source arrival clock satisfies the selected corridor and speed cap.")
    # Surface constraints reconstructed in exactly the same way as AT4, with
    # the original ray hits and permitted tilt/standoff, not a surrogate.
    check=surface_check(dict(poses=poses,internal_bore=False),rows,transform,1.,
                        nominal_mm,tilt,model,check_time)
    best=None;geometry_seed=None;estimate=None;branches=0;trials=0
    def examine(curve,clock,reference):
        nonlocal best,geometry_seed,trials
        check_time();trials+=1
        ratio=float(np.max(dynamic_demand(curve,limits)))
        if not np.isfinite(ratio):return None
        # A small coarse geometry score is useful even for a dynamically
        # rejected spline, but never used to certify anything. Evaluate all
        # mid-edges, not just the independently reached source knots.
        mids=(clock[:-1]+clock[1:])*.5
        geom=0.
        hits,dist=check.at4_surface_fit
        points,rotations,*_=batch_fk_cpu(model,curve(mids),check_time)
        for i,(at,p,r) in enumerate(zip(mids,points,rotations)):
            check_time()
            p=p-at*velocity
            edge=reference[i+1,:3]-reference[i,:3]
            f=float(np.clip((p-reference[i,:3])@edge/(edge@edge),0.,1.))
            hit=hits[i]+f*(hits[i+1]-hits[i])
            d=dist[i]+f*(dist[i+1]-dist[i])
            geom=max(geom,float(np.linalg.norm(p+d*r[:,2]-hit)/.0001),
                     float(np.linalg.norm(p-reference[i,:3]-f*edge)/.0005))
        detail=dict(status="NOT_CERTIFIED",ratio=ratio,geometry_error=geom,
                    reason="Joint dynamics not yet certified")
        try:
            check_bounds(curve,model,limits)
        except PlanRejected as exc:
            detail["reason"]=str(exc)
        else:
            # All same dense geometry, axis, surface, speed, and hull gates
            # as AT4. We have no planning scene here, so NEVER claim collision
            # or transfer verification. Check corridor on every FK sample.
            ref=dict(spline=curve,times=curve.x,positions=curve(curve.x),
                     duration=window,paint=True,cruise_speed=speed,
                     speed_profile=SIDE_ADAPTIVE_PROFILE,side_max_speed=cap,
                     _at4_moving_side=True,_at4_source_times=clock)
            try:
                samples=[(float(at),np.r_[curve(at),at])
                         for at in np.unique(np.r_[sample_times(ref,np.linalg.norm(velocity)),mids])]
                if wall_check is not None:
                    for at,q in samples:
                        check_time()
                        why=wall_check(q[:-1])
                        if why:raise PlanRejected(f"Waypoint wall clearance at {at:.3f}s: {why}")
                relative=dict(ref,spline=RelativeSpline(curve))
                def validate(i,f,q,p,r):
                    check_time()
                    check_side_corridor(p+q[-1]*velocity,axis,corridor)
                    check(i,f,q[:-1],p,r)
                validate_paint_geometry(relative,RelativeModel(model,offset,velocity),
                    reference,samples,sample_validator=validate,source_times=clock,axial_roll_free=True)
            except PlanRejected as exc:
                detail.update(status="DYNAMICS_PASS_GEOMETRY_REJECTED",reason=str(exc))
            else:
                detail.update(status=PASS,reason="Numerical moving paint checks passed; live AT2/AT4 required.",
                    samples=len(samples))
        if best is None or quality(detail)<quality(best):
            best=detail
            geometry_seed=(clock.copy(),curve(clock),reference.copy())
        if detail["status"]==PASS:return detail
        return None

    try:
        for path in candidates(model,moving,t,initial,limits[0],.26,180.,check_time,max_paths=3):
            branches+=1
            q=np.array([row[0] for row in path])
            # Match the reference orientation used by AT2: actual axial roll
            # of the exact IK branch on the immutable source clock.
            reference=poses.copy()
            reference[:,3:]=Rotation.from_matrix(batch_fk_cpu(model,q,check_time)[1]).as_quat()
            clock=t.copy()
            for k in range(5 if refine else 3):
                check_time()
                curve=BPoly.from_power_basis(CubicSpline(clock,q,axis=0,
                    bc_type="natural" if k==0 else "not-a-knot"))
                if examine(curve,clock,reference):break
                if k==(4 if refine else 2):break
                proposed=global_path_clock(reference,q,limits,cap,bounds[2],deadline=deadline)
                if proposed is None:break
                # Frozen-path estimate is only a diagnostic, not a physical
                # lower bound or a proof that the selected window is infeasible.
                estimate=float(proposed[-1]) if estimate is None else min(estimate,float(proposed[-1]))
                projected=feasible_clock(proposed/proposed[-1]*window,bounds)
                if projected is None:break
                nt=.6*projected+.4*clock
                nq=track_branch(model,reference[:,:3]+nt[:,None]*velocity,
                                rotations,q,check_time)
                if nq is None:break
                clock,q=nt,nq
            if best is not None and best["status"]==PASS:break
        if refine and geometry_seed is not None and best["status"]!=PASS:
            from AT4_Joint_Clock import joint_clock_candidates
            from AT4_Side_Geometry import geometry_guided_candidates
            clock,q,reference=geometry_seed
            # Geometry correction is deliberately allowed before dynamics
            # become feasible. Unlike the old AT4 recovery loop, do not wait
            # for a 1.2 hull ratio before even proposing intermediate guides.
            # Every inserted guide is numerical only, not a new source row.
            for curve,witnesses in geometry_guided_candidates(model,reference,clock,q,limits,
                    velocity,offset,cap,corridor,check.at4_surface_fit,check_time,lambda _:None,
                    min(deadline,time.monotonic()+budget*.45),rounds=12,
                    axial_roll_free=True,geometry_first=True):
                if examine(curve,witnesses,reference):break
            if best["status"]!=PASS:
                clock,q,reference=geometry_seed
                for nt,nq,_ in joint_clock_candidates(model,reference,clock,q,limits,velocity,offset,
                        cap,corridor,check.at4_surface_fit,check_time,lambda _:None,deadline,rounds=6):
                    curve=BPoly.from_power_basis(CubicSpline(nt,nq,axis=0))
                    if examine(curve,nt,reference):break
    except TimeoutError:
        pass
    if best is None:
        best=dict(status="UNRESOLVED",reason="No complete analytical moving IK proposal found in bounded search.")
    best.update(branches=branches,trials=trials,source_rows=len(rows),window_s=float(window))
    if estimate is not None:best["estimated_duration_s"]=estimate
    return best


def quality(report):
    """Lower is better; missing/unknown evidence never outranks a tested path."""
    if not report:return (3,float("inf"),float("inf"),float("inf"))
    status=report.get("status")
    tier=0 if status==PASS else (1 if report.get("ratio") is not None else 2)
    ratio=float(report.get("ratio",float("inf")))
    geometry=float(report.get("geometry_error",float("inf")))
    return tier,max(ratio,np.sqrt(geometry)),ratio,geometry
