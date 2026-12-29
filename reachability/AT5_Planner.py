"""AT5: fixed-clock, single-robot simulation of complete painting + transfers.

Imported samples are immutable. Reconstruct the joint interpolation explicitly
and certify it again. No ROS calls, controller commands or hardware authority
in this module. Collision and optional MoveIt proposal callbacks are injected.
"""
from Compute_Backend import batch_fk_cpu
from Joint_Dimensions import joint_count
import math
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from AT4_Planner import check_bounds, transfer
from Painting_Timing import PlanRejected, STANDARD_PAINT_SPEED_M_S
from AT5_Transfer_Optimization import boundary_check, optimize_guide, resample_guide
from AT5_Boundary_Recovery import needs_recovery, boundary_candidates
from AT5_Paint_Spline import PaintHermite

SCOPE = "PAINT_AND_TRANSFER_SIMULATION"
INTERPOLATION = "QUINTIC_HERMITE_Q_V_A"
MAX_SAMPLES = 30000
TRANSFER_SIMULATION_ACCELERATION_LIMIT_RAD_S2 = 20.


def simulation_transfer_limits(live_limits):
    """AT5-only hypothetical acceleration cap; never write ROS parameters."""
    return (live_limits[0],np.full_like(live_limits[1],TRANSFER_SIMULATION_ACCELERATION_LIMIT_RAD_S2),live_limits[2])


def sample_times(plan, conveyor):
    """Exactly AT4's time/joint/conveyor grid, without unused spline evaluations."""
    if plan["duration"]*max(100.,abs(conveyor)/.001)>MAX_SAMPLES:
        raise PlanRejected("AT5 phase exceeds dense simulation sample budget")
    knots=plan["times"]
    vc=np.max(np.abs(plan["spline"].derivative().c),axis=(0,2))
    step=.01
    if plan.get("paint") and plan.get("cruise_speed",0.)>STANDARD_PAINT_SPEED_M_S:
        step=min(step,.001/plan["cruise_speed"])
    widths=np.diff(knots)
    counts=np.maximum(1,np.maximum(np.ceil(widths/step),np.ceil(vc*widths/math.radians(.25))))
    if not np.isfinite(counts).all() or counts.sum()>=MAX_SAMPLES:
        raise PlanRejected("AT5 phase exceeds dense simulation sample budget")
    counts=counts.astype(int)
    starts=np.cumsum(counts)-counts
    idx=np.arange(int(counts.sum()))
    # Same arithmetic as linspace with the endpoint left to the next interval.
    base=np.r_[np.repeat(knots[:-1],counts)
               +(idx-np.repeat(starts,counts))*np.repeat(widths/counts,counts),knots[-1]]
    # Same linspace subdivision as AT4, with a fast path for the normal
    # one-millimetre conveyor condition. No sample is removed.
    divisions=np.maximum(1,np.ceil(np.diff(base)*abs(conveyor)/.001)).astype(int)
    if int(np.sum(divisions))+1>MAX_SAMPLES:
        raise PlanRejected("AT5 phase exceeds dense simulation sample budget")
    if np.all(divisions==1):
        samples=np.unique(np.r_[base,plan.get("_at4_source_times",[])])
    else:
        parts=[np.asarray([a]) if n==1 else np.linspace(a,b,n+1)[:-1] for a,b,n in zip(base,base[1:],divisions)]
        samples=np.unique(np.r_[np.concatenate(parts),base[-1],plan.get("_at4_source_times",[])])
    if len(samples)>MAX_SAMPLES:raise PlanRejected("AT5 phase exceeds dense simulation sample budget")
    return samples


def _plan(spline, paint=False, speed=0.):
    return dict(spline=spline, times=spline.x, positions=spline(spline.x),
                duration=float(spline.x[-1]), paint=paint, cruise_speed=speed)


def reconstruct(group, model, limits, stop):
    """Validate all imported TCP witnesses and reconstruct a C2 paint curve.

    The original AT4 cubic coefficients were not exported. A distinct
    reconstruction is not assumed to inherit their certificate.
    """
    ts=np.asarray(group["time_s"],float)
    q=np.asarray(group["joints"],float)
    xyz=np.asarray(group["poses"],float)
    if (ts.ndim!=1 or len(ts)<2 or q.shape!=(len(ts),joint_count())
            or xyz.shape!=(len(ts),7) or not all(np.isfinite(a).all() for a in (ts,q,xyz))
            or np.any(np.diff(ts)<=0)):
        raise PlanRejected("Invalid imported painting samples")
    local=ts-ts[0]
    rot=Rotation.from_quat(xyz[:,3:])
    points,matrices,*_=batch_fk_cpu(model,q,stop)
    for lo in range(0,len(points),256):
        stop()
        hi=min(lo+256,len(points))
        error=np.linalg.norm(points[lo:hi]-xyz[lo:hi,:3],axis=1)
        angle=(rot[lo:hi].inv()*Rotation.from_matrix(matrices[lo:hi])).magnitude()
        bad=np.flatnonzero((error>1e-5)|(angle>1e-4))
        if len(bad):
            raise PlanRejected(f"Group {group['group_id']}: imported joint/TCP witness {lo+bad[0]+1} mismatches live model")
    # Nearly coincident clock witnesses can be present in AT4's union of
    # sample grids. Never silently drop them; reject an ill-conditioned fit.
    if np.min(np.diff(local))<1e-8:
        raise PlanRejected(f"Group {group['group_id']}: painting sample clock has near-duplicate timestamps; export a numerically distinct AT4 pair")
    spline=PaintHermite.from_samples(local,q)
    try:
        check_bounds(spline,model,limits)
    except PlanRejected as exc:
        raise PlanRejected(f"Group {group['group_id']}: reconstructed painting violates configured analysis limits: {exc}") from exc
    return _plan(spline,True,float(group["velocity"]))


def dense_paint_check(plan, group, model, samples, stop):
    """Check reconstructed TCP against the actual imported pose polyline.

    AT5 cannot reconstruct ATX source-surface constraints from a painting-only
    CSV. Keep all captured world poses and bound between-sample deviation.
    """
    t=plan["times"]
    pose=np.asarray(group["poses"],float)
    rot=Rotation.from_quat(pose[:,3:])
    interpolation=Slerp(t,rot)
    target=np.column_stack([np.interp(samples,t,pose[:,k]) for k in range(3)])
    rotations=interpolation(samples)
    joints=plan["spline"](samples)
    points,matrices,*_=batch_fk_cpu(model,joints,stop)
    if "electrostatic_footprint" in group:
        from Electrostatic_Pose import footprint_ok
        trace=group["electrostatic_footprint"]
        witness=np.asarray(trace["witnesses"],float)
        mesh=group.get("_footprint_mesh")
        base=group.get("_footprint_base")
        if (mesh is None or base is None or witness.shape!=(len(t),9) or not np.isfinite(witness).all()
                or not np.allclose(trace["sample_times_s"],t-t[0],rtol=0,atol=1e-8)):
            raise PlanRejected("Missing or inconsistent AT5 adaptive footprint geometry")
        dense=np.column_stack([np.interp(samples,t,witness[:,k]) for k in range(9)])
        xs=np.interp(samples,t,np.asarray(group["world_x_m"],float))
        shift=(xs-group["_footprint_current_x"])[:,None]*group["_footprint_axis"]
        local=(points-base[:3,3]-shift)@base[:3,:3]
        axes=matrices[:,:,2]@base[:3,:3]
        for p,a,w in zip(local,axes,dense):
            stop()
            if np.linalg.norm(p-w[:3])>.0005 or not footprint_ok(p,a,w[3:6],w[6:9],trace["cone_deg"]):
                raise PlanRejected("AT5 reconstructed painting leaves certified electrostatic footprint")
            ray=mesh.first_hit(p,w[3:6]-p,np.linalg.norm(w[3:6]-p)+.0005)
            if ray is None or np.linalg.norm(ray[0]-w[3:6])>.0005:
                raise PlanRejected("AT5 electrostatic target is occluded")
    for lo in range(0,len(points),256):
        stop()
        hi=min(lo+256,len(points))
        error=np.linalg.norm(points[lo:hi]-target[lo:hi],axis=1)
        angle=(rotations[lo:hi].inv()*Rotation.from_matrix(matrices[lo:hi])).magnitude()
        bad=np.flatnonzero((error>.0005)|(angle>math.radians(.5)))
        if len(bad):
            raise PlanRejected(f"Group {group['group_id']}: reconstructed painting leaves captured TCP corridor at {samples[lo+bad[0]]:.6f}s")


def connection_state(plan, end):
    s=plan["spline"]; t=plan["duration"] if end else 0.
    return tuple(s(t,k) for k in range(3))


def waypoint_proposal(nodes, start, end, duration, model, limits, clock_power=1.):
    """C2 quintics through proposed waypoints at a fixed transfer duration.

    Interior velocities/accelerations are derived from a continuous cubic.
    Original boundary q/v/a are pinned, including nonzero painting velocity.
    """
    q=np.asarray(nodes,float)
    if q.ndim!=2 or q.shape[1]!=joint_count() or len(q)<2 or not np.isfinite(q).all():
        raise PlanRejected("Invalid transfer proposal")
    q[0]=start[0]; q[-1]=end[0]
    keep=[q[0]]
    for node in q[1:-1]:
        if np.max(np.abs(node-keep[-1]))>1e-8:keep.append(node)
    if len(keep)>1 and np.max(np.abs(q[-1]-keep[-1]))<=1e-8:keep.pop()
    q=np.vstack((*keep,q[-1]))
    weights=np.maximum(np.max(np.abs(np.diff(q,axis=0))/limits[0],axis=1),1e-4)**clock_power
    t=np.r_[0.,duration*np.cumsum(weights)/np.sum(weights)]
    t[-1]=duration
    baseline=CubicSpline(t,q,axis=0,bc_type=((1,start[1]),(1,end[1])))
    derivatives=np.stack([q,baseline(t,1),baseline(t,2)],axis=1)
    derivatives[0]=start; derivatives[-1]=end
    spline=BPoly.from_derivatives(t,derivatives)
    check_bounds(spline,model,limits)
    return _plan(spline)


def retreat_nodes(model, start, end, gap, stop):
    """Propose axial withdrawal at each endpoint; no clearance assumption."""
    if not hasattr(model,"solve"):
        return
    p0,r0,*_=model.fk(start[0]); p1,r1,*_=model.fk(end[0])
    failed=[]
    for distance in (.05,.10,.18,.25):
        stop()
        targets=((p0-distance*r0[:,2],r0,start[0]),(p1-distance*r1[:,2],r1,end[0]))
        a,b=(model.solve(*target) for target in targets)
        if a is not None and b is not None:
            yield a[0],b[0]
        else:
            failed.append((targets,[a,b]))
    # Preserve all original CPU withdrawals and their order. CUDA is only
    # additional recovery after they have been exhausted; every GPU seed is
    # refined by the unchanged CPU IK and every proposed transfer still
    # goes through the original exact dynamics and moving-scene checks.
    if (not failed or joint_count()!=6 or not hasattr(model,"chain")
            or not hasattr(model,"seeds")):
        return
    from Compute_Backend import get_backend, axial_gpu_seed_batch
    backend=get_backend()
    if backend.cp is None:return
    seeds=[];positions=[];orientations=[];ranges=[]
    for index,(targets,solutions) in enumerate(failed):
        for side,((p,r,q),solution) in enumerate(zip(targets,solutions)):
            if solution is not None:continue
            stop()
            begin=len(seeds)
            local=list(model.seeds(q,8))
            seeds.extend(local);positions.extend([p]*len(local));orientations.extend([r]*len(local))
            ranges.append((index,side,begin,len(seeds)))
    proposals=axial_gpu_seed_batch(model,positions,orientations,seeds,backend,stop)
    if len(proposals)!=len(seeds):return
    for index,side,begin,end_index in ranges:
        p,r,_=failed[index][0][side]
        for seed in proposals[begin:end_index]:
            stop()
            solution=model.solve(p,r,seed)
            if solution is not None:
                q=np.asarray(solution[0],float)
                if (q.shape!=model.lower.shape or not np.isfinite(q).all()
                        or np.any(q<model.lower) or np.any(q>model.upper)):
                    continue
                pos,rot,*_=model.fk(q)
                if (np.isfinite(pos).all() and np.isfinite(rot).all()
                        and np.linalg.norm(pos-p)<=1e-5 and np.linalg.norm(rot[:,2]-r[:,2])<=1e-4):
                    failed[index][1][side]=solution
                    break
    for _,(a,b) in failed:
        if a is not None and b is not None:
            yield a[0],b[0]


def _checked(plan, start, origin, conveyor, collision, stop, reserve, log, label, *, samples=None):
    if samples is None: samples=sample_times(plan,conveyor)
    # At least one interior sample is also needed for explicit spray-off
    # export, even when the duration is shorter than the standard grid.
    if len(samples)==2 and not plan["paint"]:
        samples=np.unique(np.r_[samples,plan["duration"]/2.])
    if len(samples)>MAX_SAMPLES: raise PlanRejected("AT5 sample budget exceeded")
    reserve(len(samples))
    # Quickly reject colliding transfer candidates at representative points.
    # Accepted candidates still check the identical complete sample set.
    order = np.arange(len(samples))
    if not plan["paint"] and len(samples)>9:
        coarse=np.unique(np.linspace(0,len(samples)-1,9).round().astype(int))
        order=np.r_[coarse,np.setdiff1d(order,coarse)]
    joints=plan["spline"](samples)
    batch=getattr(collision,"__dict__",{}).get("batch")
    size=128 if batch is not None else 1
    for offset in range(0,len(order),size):
        stop()
        indices=order[offset:offset+size]
        points=[(origin+conveyor*(start+float(samples[j])),joints[j]) for j in indices]
        if batch is None:
            flags=[collision(*points[0])]
        else:
            flags=np.asarray(batch(points))
            if (flags.shape!=(len(points),) or flags.dtype.kind not in "biu"
                    or not np.isin(flags,[0,1]).all()):
                raise RuntimeError("Malformed AT5 collision results")
        for index,valid,(x,_) in zip(indices,flags,points):
            if not valid:
                raise PlanRejected(f"{label}: collision at t={start+samples[index]:.6f}s, World X={x:.6f}m")
        done=offset+len(indices)
        if done==len(samples) or done//100>offset//100:
            log(f"[AT5] {label}: {done}/{len(samples)} sampled states checked")
    return samples


def plan_gap(previous, following, start, gap, origin, conveyor, model, limits,
             collision, stop, reserve, log, propose, *, limit_label="live"):
    a=connection_state(previous,True);b=connection_state(following,False)
    if gap<=0:raise PlanRejected("No positive spray-off transfer interval")
    # Necessary lower bound; never present a failed search as a proven minimum.
    lower=float(np.max(np.abs(b[0]-a[0])/limits[0]))
    if lower>gap+1e-9:
        raise PlanRejected(f"Transfer {gap:.3f}s is shorter than joint velocity lower bound {lower:.3f}s")
    boundary_check(a,b,gap,model,limits,limit_label=limit_label)
    errors=[]
    def attempt(candidate, label):
        try:
            stop()
            plan=candidate()
            samples=_checked(plan,start,origin,conveyor,collision,stop,reserve,log,label)
            log(f"[AT5] {label} passed in fixed {gap:.6f}s")
            return plan,samples
        except PlanRejected as exc:
            errors.append(str(exc));log(f"[AT5] rejected {label}: {exc}")
    accepted=attempt(lambda:transfer(model,limits,*a,*b,gap),"Direct C2 transfer")
    if accepted:return accepted
    def optimized(nodes, label, configurations):
        for count,tube,warp in configurations:
            def candidate():
                spline=optimize_guide(nodes,a,b,gap,model,limits,stop,
                                      count=count,tube=tube,warp=warp)
                check_bounds(spline,model,limits)
                return _plan(spline)
            accepted=attempt(candidate,f"{label} (n={count}, tube={tube:.2f}, warp={warp:+.2f})")
            if accepted:return accepted

    straight=np.vstack((a[0],b[0]))
    accepted=optimized(straight,"Optimized direct transfer",
                       ((7,.20,0.),(11,.45,0.)))
    if accepted:return accepted
    # Use representative static scenes only to propose paths. Every actual
    # retimed candidate is subsequently checked along the moving conveyor.
    if propose is not None:
        for f in (.5,.25,.75,0.,1.):
            stop()
            path=propose(a[0],b[0],origin+conveyor*(start+gap*f))
            if path is None:continue
            # Optimize short geometric guides first. Arc-length resampling
            # avoids the tiny clock intervals of dense planning output.
            accepted=optimized(path,"Optimized MoveIt detour",
                               ((7,.10,0.),(11,.15,-.4),(11,.15,.4),(9,.30,0.)))
            if accepted:return accepted
            # Retain the original interpolator as a last proposal.
            for power in (1.,.5):
                accepted=attempt(lambda:waypoint_proposal(resample_guide(path,limits[0],min(16,len(path))),a,b,gap,model,limits,power),
                                 "MoveIt detour transfer")
                if accepted:return accepted
    for ra,rb in retreat_nodes(model,a,b,gap,stop):
        nodes=np.vstack((a[0],ra,rb,b[0]))
        accepted=optimized(nodes,"Optimized retract / transfer / approach",
                           ((7,.10,0.),(9,.20,.35),(9,.20,-.35)))
        if accepted:return accepted
        accepted=attempt(lambda:waypoint_proposal(nodes.copy(),a,b,gap,model,limits),
                         "Retract / transfer / approach")
        if accepted:return accepted
        if propose is not None:
            stop()
            path=propose(ra,rb,origin+conveyor*(start+gap*.5))
            if path is not None:
                nodes=np.vstack((a[0],path,b[0]))
                accepted=optimized(nodes,"Optimized retract / MoveIt detour / approach",
                                   ((9,.10,0.),(13,.15,-.4),(13,.15,.4)))
                if accepted:return accepted
                guide=resample_guide(nodes,limits[0],min(16,len(nodes)))
                accepted=attempt(lambda:waypoint_proposal(guide.copy(),a,b,gap,model,limits),
                                 "Retract / MoveIt detour / approach")
                if accepted:return accepted
    raise PlanRejected(f"No certified spray-off transfer in {gap:.6f}s; painting clock unchanged. "
                       "Bounded search exhausted; no feasible route found (not proof of impossibility). "
                       "Choose a larger gap or revise the group order/area. "+"; ".join(dict.fromkeys(errors[-8:])))


def recover_paint_boundary(plan, group, model, paint_limits, limits, at_start, at_end,
                           start, origin, conveyor, collision, stop, reserve, log, *, limit_label="live"):
    """Recover inferred derivatives, never source points or their times.

    AT4 legacy samples carry no original derivatives. A replacement is
    independently checked for dynamics, captured TCP geometry and moving
    collision before it is usable by the transfer planner.
    """
    spline=plan["spline"]
    fix_start=at_start and needs_recovery(spline,False,limits)
    fix_end=at_end and needs_recovery(spline,True,limits)
    if not (fix_start or fix_end):return plan,None
    q=np.asarray(group["joints"],float)
    log(f"[AT5] Group {group['group_id']}: recovering inferred "
        f"{'start and end' if fix_start and fix_end else 'start' if fix_start else 'end'} "
        "painting derivatives; every imported joint/TCP sample and timestamp preserved")
    for end,enabled in ((False,fix_start),(True,fix_end)):
        if not enabled:continue
        _,v,a=connection_state(plan,end)
        for label,value,cap in (("velocity",v,limits[0]),("acceleration",a,limits[1])):
            for j in np.flatnonzero(np.abs(value)>cap+1e-9):
                log(f"[AT5] Group {group['group_id']} {'end' if end else 'start'} joint {j+1} "
                    f"inferred {label} {value[j]:.6f}; {limit_label} limit ±{cap[j]:.6f}")
    original_samples=sample_times(plan,conveyor)
    errors=[]
    for candidate,label in boundary_candidates(spline,q,model,paint_limits,limits,fix_start,fix_end,stop):
        stop()
        try:
            check_bounds(candidate,model,paint_limits)
            if ((at_start and needs_recovery(candidate,False,limits))
                    or (at_end and needs_recovery(candidate,True,limits))):
                raise PlanRejected(f"Recovered painting boundary still exceeds {limit_label} derivative limits")
            if not np.allclose(candidate(candidate.x),q,rtol=0,atol=1e-10):
                raise PlanRejected("Boundary fit changed an imported joint witness")
            # Verify the C2 join explicitly. BPoly evaluates internal knots
            # from the right, so compare both interval endpoint polygons.
            for order in (0,1,2):
                coeff=candidate.derivative(order).c
                if not np.allclose(coeff[-1,:-1],coeff[0,1:],rtol=0,
                                   atol=(1e-10,1e-7,1e-6)[order]):
                    delta=np.abs(coeff[-1,:-1]-coeff[0,1:])
                    i,j=np.unravel_index(np.argmax(delta),delta.shape)
                    raise PlanRejected(f"Boundary fit failed numerical C2 continuity: order {order}, "
                                       f"joint {j+1}, knot {i+2}, mismatch {delta[i,j]:.6g}")
            recovered=_plan(candidate,True,plan["cruise_speed"])
            recovered["boundary_recovery"]=label
            # Keep original dense sample witnesses as well as the recovered
            # interpolation's normal sample grid; never coarsen validation.
            samples=np.union1d(original_samples,sample_times(recovered,conveyor))
            if len(samples)>MAX_SAMPLES:raise PlanRejected("AT5 recovered painting sample budget exceeded")
            dense_paint_check(recovered,group,model,samples,stop)
            _checked(recovered,start,origin,conveyor,collision,stop,reserve,log,
                     f"Recovered painting group {group['group_id']}",samples=samples)
            log(f"[AT5] Group {group['group_id']}: {label} passed; fixed painting clock, {limit_label}-compatible C2 transfer boundary")
            for end,enabled in ((False,fix_start),(True,fix_end)):
                if not enabled:continue
                _,old_v,old_a=connection_state(plan,end)
                _,new_v,new_a=connection_state(recovered,end)
                for kind,old,new,cap in (("velocity",old_v,new_v,limits[0]),
                                         ("acceleration",old_a,new_a,limits[1])):
                    for j in np.flatnonzero(np.abs(old)>cap+1e-9):
                        log(f"[AT5] Group {group['group_id']} {'end' if end else 'start'} joint {j+1} "
                            f"{kind}: {old[j]:.6f} -> {new[j]:.6f} ({limit_label} limit ±{cap[j]:.6f})")
            return recovered,samples
        except PlanRejected as exc:
            errors.append(f"{label}: {exc}");log(f"[AT5] Boundary recovery rejected: {errors[-1]}")
    raise PlanRejected(f"Group {group['group_id']}: no certified boundary reconstruction with immutable painting samples. "
                       f"Reanalyse AT4 with {limit_label}-compatible boundary dynamics or revise the painting window. "
                       +"; ".join(dict.fromkeys(errors[-4:])))


def build_schedule(groups, settings, model, limits, collision, *, stop=lambda:None,
                   reserve=lambda _:None, log=lambda _:None, propose=None, paint_limits=None,
                   transfer_limits=None):
    """All-or-nothing. No file publication and no mutation of source samples."""
    conveyor=float(settings["conveyor"]); low=float(settings["x_min"]);high=float(settings["x_max"])
    if not math.isfinite(conveyor) or conveyor<=0 or not low<high or len(groups)<2:
        raise PlanRejected("AT5 requires two or more nonoverlapping painting groups and valid conveyor settings")
    origin=float(groups[0]["world_x_m"][0]); previous_end=None; phases=[];paint=[]
    transfer_envelope=limits if transfer_limits is None else transfer_limits
    limit_label="live" if transfer_limits is None else "AT5 simulation"
    for index,g in enumerate(groups):
        stop()
        ts=np.asarray(g["time_s"],float);xs=np.asarray(g["world_x_m"],float)
        if (len(ts)<2 or xs.shape!=ts.shape or not np.isfinite(xs).all()
                or not np.allclose(xs,origin+conveyor*ts,atol=3e-9,rtol=0)
                or xs[0]<low-1e-9 or xs[-1]>high+1e-9
                or (previous_end is not None and ts[0]<=previous_end)):
            raise PlanRejected("AT5 painting windows overlap or disagree with conveyor/workspace")
        if previous_end is None and abs(ts[0])>1e-9:raise PlanRejected("AT5 requires common clock starting at zero")
        envelope=limits if paint_limits is None else paint_limits
        plan=reconstruct(g,model,envelope,stop)
        if ((index>0 and needs_recovery(plan["spline"],False,transfer_envelope))
                or (index<len(groups)-1 and needs_recovery(plan["spline"],True,transfer_envelope))):
            try:
                check_bounds(plan["spline"],model,limits)
            except PlanRejected as exc:
                log(f"[AT5 SIMULATION ONLY] Group {g['group_id']} original reconstruction exceeds live painting limits: {exc}")
        plan,prechecked=recover_paint_boundary(plan,g,model,envelope,transfer_envelope,index>0,index<len(groups)-1,
                                               float(ts[0]),origin,conveyor,collision,stop,reserve,log,limit_label=limit_label)
        plan["painting_live_limits_passed"]=True
        try:
            check_bounds(plan["spline"],model,limits)
        except PlanRejected as exc:
            plan["painting_live_limits_passed"]=False
            log(f"[AT5 SIMULATION ONLY] Group {g['group_id']} exceeds live painting limits: {exc}")
        paint.append((g,plan,prechecked))
        previous_end=float(ts[-1])
    # Reject impossible gaps before thousands of paint collision requests.
    # Keep output chronological, and still check every accepted phase.
    bridges={}
    for index,(g,plan,prechecked) in enumerate(paint):
        stop()
        start=float(g["time_s"][0])
        if index:
            old,prev,_=paint[index-1];end=float(old["time_s"][-1])
            log(f"[AT5] Group {old['group_id']} → {g['group_id']}: {start-end:.6f}s transfer window")
            bridge,samples=plan_gap(prev,plan,end,start-end,origin,conveyor,model,transfer_envelope,collision,
                                    stop,reserve,log,propose,limit_label=limit_label)
            bridge["transfer_live_limits_passed"]=True
            bridge["transfer_acceleration_simulation_only"]=transfer_limits is not None
            bridge["transfer_acceleration_limit_rad_s2"]=np.asarray(transfer_envelope[1],float).tolist()
            bridge["live_acceleration_limit_rad_s2"]=np.asarray(limits[1],float).tolist()
            try:
                check_bounds(bridge["spline"],model,limits)
            except PlanRejected as exc:
                bridge["transfer_live_limits_passed"]=False
                log(f"[AT5 SIMULATION ONLY] Transfer {old['group_id']} → {g['group_id']} exceeds live dynamics: {exc}")
            bridges[index]=dict(start=end,plan=bridge,samples=samples,group=None,
                               before=old["group_id"],after=g["group_id"])
    for index,(g,plan,prechecked) in enumerate(paint):
        stop()
        start=float(g["time_s"][0])
        if index:
            phases.append(bridges[index])
        samples=prechecked
        if samples is None:
            samples=sample_times(plan,conveyor)
            dense_paint_check(plan,g,model,samples,stop)
            _checked(plan,start,origin,conveyor,collision,stop,reserve,log,
                     f"Painting group {g['group_id']}",samples=samples)
        phases.append(dict(start=start,plan=plan,samples=samples,group=g))
    stop()
    return phases


def export_schedule(phases, model, settings, robot_name):
    """Emit one strictly increasing sample clock and explicit spray semantics.

    Every row is a joint witness and matching TCP. Spray state applies to the
    interval AFTER that row; the last painting row turns off immediately.
    Transfer boundaries are the adjoining original paint samples (no duplicate
    times). q/v/a at all rows specify the exact certified piecewise polynomial.
    """
    result=[];origin=float(phases[0]["group"]["world_x_m"][0]);speed=float(settings["conveyor"])
    transfer_count=0
    for index,phase in enumerate(phases):
        s=phase["plan"]["spline"];start=phase["start"];g=phase["group"]
        if g is not None:
            # Keep original timestamps/poses. All spline knots are these rows.
            absolute=list(g["time_s"]);local=np.asarray(absolute)-start
            q=np.asarray(g["joints"],float)
            poses=np.asarray(g["poses"],float);xs=list(g["world_x_m"])
            gid=str(g["group_id"]);velocity=g["velocity"];status=[1]*(len(q)-1)+[0]
            kind="PAINT"
        else:
            transfer_count+=1
            # Include every polynomial knot and all certified interior samples.
            local=np.unique(np.r_[phase["samples"],s.x]);local=local[(local>0)&(local<s.x[-1])]
            if not len(local):
                raise PlanRejected("Transfer interval too short to export an interior sample")
            absolute=(start+local).tolist()
            q=s(local);p,r,*_=batch_fk_cpu(model,q)
            poses=np.column_stack((p,Rotation.from_matrix(r).as_quat()))
            xs=[origin+speed*t for t in absolute]
            # AT4's scalar velocity is in m/s. For a spray-off transfer,
            # report the sampled TCP travel distance / full assigned gap,
            # including both neighbouring painting endpoints, not just the
            # interior samples or the straight-line endpoint displacement.
            path=np.vstack((phases[index-1]["group"]["poses"][-1][:3],
                            poses[:,:3],phases[index+1]["group"]["poses"][0][:3]))
            gap=float(s.x[-1])
            mean_speed=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()/gap)
            if not math.isfinite(mean_speed) or mean_speed<0:
                raise PlanRejected("Invalid transfer TCP speed")
            gid=f"T{transfer_count}";velocity=str(mean_speed);status=[0]*len(q);kind="TRANSFER"
        entry=dict(group_id=gid,velocity=velocity,phase=kind,spray_on=status,
                   time_s=absolute,world_x_m=xs,joints=q.tolist(),poses=poses.tolist(),
                   joint_velocity_rad_s=s(local,1).tolist(),joint_acceleration_rad_s2=s(local,2).tolist(),
                   start_s=start,end_s=start+s.x[-1],robot_name=robot_name,joint_names=list(model.names),
                   validation_scope=SCOPE,execution_preflight_required=True,executable=False,
                   interpolation=INTERPOLATION,spray_state_semantics="FOLLOWING_INTERVAL",
                   conveyor_mm_s=speed*1000.,sampled_collision_validation_only=True,
                   approach_and_final_stop_validated=False,multi_robot_collisions_validated=False)
        if g is not None and "electrostatic_footprint" in g:
            entry["electrostatic_footprint"]=g["electrostatic_footprint"]
        if g is None:
            entry.update(before_group_id=phase["before"],after_group_id=phase["after"],
                         live_dynamics_passed=phase["plan"]["transfer_live_limits_passed"],
                         transfer_acceleration_limit_rad_s2=phase["plan"]["transfer_acceleration_limit_rad_s2"],
                         live_acceleration_limit_rad_s2=phase["plan"]["live_acceleration_limit_rad_s2"],
                         transfer_acceleration_simulation_only=phase["plan"]["transfer_acceleration_simulation_only"])
        else:
            entry.update(live_dynamics_passed=phase["plan"]["painting_live_limits_passed"],
                         painting_acceleration_envelope_rad_s2=settings.get("painting_acceleration_envelope_rad_s2"),
                         boundary_recovery=phase["plan"].get("boundary_recovery"),
                         inferred_painting_derivatives=True)
        result.append(entry)
    clock=[t for g in result for t in g["time_s"]]
    if np.any(np.diff(clock)<=0):raise PlanRejected("AT5 output clock is not strictly increasing")
    return result
