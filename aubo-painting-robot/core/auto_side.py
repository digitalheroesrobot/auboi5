"""F: single visible-side simulation. Never send a controller command."""
from contextvars import ContextVar
import numpy as np

scan_cache=ContextVar("auto_side_scan",default=None)


def vertical_choices(model,points,rotations,t,bounds,stop,diagnostics):
    """Reuse one mirrored stroke only when all its poses repeat exactly."""
    from D1_Vertical import paths,demand
    from AT4_Planner import check_bounds,PlanRejected
    from scipy.interpolate import BPoly,CubicSpline
    n=len(t)
    index=np.arange(n)
    turns=np.flatnonzero(np.diff(np.sign(np.diff(points[:,2]))))+1
    if len(turns):
        period=2*int(turns[0])
        reflected=np.minimum(index%period,period-index%period)
        if (np.allclose(points,points[reflected],atol=1e-11,rtol=0)
                and np.allclose(rotations,rotations[reflected],atol=1e-11,rtol=0)):
            index=reflected
    end=int(index.max())+1
    accepted=[]
    for _,margin,short,roll in paths(model,points[:end],rotations[:end],t[:end],
                                     bounds,stop,diagnostics,center_roll=True):
        stop()
        q=short[index]
        ratio=demand(q,t,bounds)
        if ratio>1:continue
        try:
            # Same natural spline as AT4's immutable conveyor reference.
            spline=BPoly.from_power_basis(CubicSpline(t,q,axis=0,bc_type="natural"))
            check_bounds(spline,model,bounds)
        except PlanRejected as exc:
            diagnostics["reason"]=str(exc)
            continue
        accepted.append((ratio,margin,q,roll))
    return sorted(accepted,key=lambda row:(row[0],-row[1]))


def auto_passes(p,normals,weights,axis,vertical,outward,front,profile,speed,upper,
                step,cancel,candidates):
    """Coarse fixed vertical passes first, then tilt, depth and recovery."""
    from core.side_powder import shortlist
    seen=set()
    selected=float(np.max(p@outward))
    planes=[(front,False),(selected,True)]
    if abs(front-selected)>1e-6:planes.append((front,True))
    for plane,recovery in planes:
        staged=[[],[],[]]
        for t,local,aim,count,phase,name in shortlist(
                p,normals,weights,axis,vertical,outward,plane,profile,speed,upper,
                step,cancel,recovery=recovery):
            cancel()
            key=(plane,name,count,phase,round(float(np.ptp(local@vertical)),7))
            if key in seen:continue
            seen.add(key)
            tier=2 if "tracking" in name else int("yaw 0° · tilt 0°" not in name)
            staged[tier].append((t,local,aim,count,phase,name))
        for group in staged:
            for option in group:
                cancel()
                yield option
            if len(candidates)>=5 and max(c[0][2] for c in candidates)>=-20:
                break
        if candidates and not recovery:
            # Refine the most uniform feasible geometry before the expensive
            # scene scans. Preserve the assigned duration and conveyor speed.
            best=max(candidates,key=lambda c:c[0])
            _,t,local,_,aim,_,_,_,gap,_,_,_,count,_,name,phase,_=best
            for delta in (-5.,5.,-2.,2.):
                if gap.min()+delta>=100.-1e-6 and gap.max()+delta<=150.+1e-6:
                    yield t,local-delta*aim,aim,count,phase,name+f" · gap {delta:+g} mm"
            for dz in (-2.,2.):
                yield t,local+dz*vertical,aim,count,phase,name+f" · Z {dz:+g} mm"
        if len(candidates)>=5:return
        if not candidates:
            # Smooth bounded longitudinal correction. Zero displacement and
            # velocity at the ends. Recheck all rays, FK and dynamics.
            for group in staged:
                for t,local,aim,count,phase,name in group[:3]:
                    for amplitude in (-8.,8.):
                        dx=amplitude*np.sin(np.pi*t/t[-1])**2
                        yield t,local+dx[:,None]*axis,aim,count,phase,name+f" · X {amplitude:+g} mm"
            if len(candidates)>=5:return


class Rejected(ValueError):
    """A candidate failed a planning check; trying a different sweep is useful."""


def validate_side(result,geometry,poses,vertices,faces,labels,allowed,profile,spacing,
                  product,robot,motion,tilt,directory,robot_name,event,log):
    """Use the existing simulation workers, without editing interactive records."""
    from core.side_scope import require_planning
    require_planning()
    from core.atx_cyclic_side import confirmed_run
    from core.atx_catalogue import context_signature
    from core.atx_route_draft import sparse_group_records,finish_sparse_groups
    from core.trajectory_x_search import search,cad_signature
    from core.trajectory_4 import run_at4
    guides=[g for g in geometry["special_guides"] if g.get("pattern",{}).get("mode")=="auto_side"]
    if len(guides)!=1:raise ValueError("F requires one visible side group")
    guide=guides[0]
    cfg=guide["conveyor_config"]
    pattern=guide["pattern"]
    route=confirmed_run(result,guide,poses,None)
    if (not route or not route.get("d1_full") or not pattern["all_selected_witnesses_covered"]
            or not np.all(pattern["pass_verified_hit"])):
        raise Rejected("No complete F passage at a checked station")
    sig=context_signature(vertices,faces,labels,allowed,profile,spacing,tilt)
    draft=sparse_group_records(route,1.,np.eye(4),cfg["preferred"],sig)
    try:
        rows=finish_sparse_groups(draft,vertices,faces,labels,allowed,profile,spacing,tilt,
            1.,np.eye(4),cfg["conveyor_mm_s"]/1000.,cfg["minimum"],cfg["maximum"])
    except ValueError as exc:
        raise Rejected(str(exc)) from exc
    if (len(rows)!=len(route["poses"]) or not all(r.get("spray_on") for r in rows)
            or not np.allclose([r["timestamp"] for r in rows],guide["conveyor_clock_s"],rtol=0,atol=1e-8)):
        raise Rejected("F source clock or spray state changed during route assembly")
    # Give AT2 the exact complete branch already checked by ATX. These
    # are seeds only; solve_moving rechecks FK, roll and the moving scene.
    station=next(s for s in result["stations"] if s["index"]==route["passage_index"])
    solved={s["pose_index"]:s["joints_rad"] for s in station["solutions"] if "d1_ratio" in s}
    indices=[i for i,p in enumerate(poses) if p["group_id"]==guide["group_id"]]
    if len(indices)!=len(rows) or not all(i in solved for i in indices):
        raise Rejected("Incomplete ATX seed sequence")
    for row,i in zip(rows,indices):
        row["_atx_side_robot_first_seed_rad"]=list(solved[i])
    base=np.linalg.inv(robot)@product
    axis=np.asarray(robot)[0,:3].copy()
    current=float(product[0,3])
    mesh=np.asarray(vertices,float)*.001
    context=dict(vertices_m=mesh,faces=faces,cad_sha256=cad_signature(vertices,faces,labels,allowed),
                 world_product=product,world_robot=robot,profile=profile,spacing=spacing,
                 tilt=tilt,motion=motion)
    log(f"[F AUTO] AT2 · {len(rows)} spray-on rows at X={route['start_x_m']:.6f} m")
    report=search(rows,np.eye(4),"mm",str(directory),robot_product_transform=base,
        product_world_x_m=current,world_x_robot_direction=axis,search_context=context,
        progress_callback=log,stop_event=event,confirmed_only=True,retain_jobs=True,
        fixed_x_filter=True,robot_name=robot_name,working_distance_mm=float(profile["standoff_mm"]),
        fixed_x_max_tilt_deg=tilt,fixed_x_min_paint_speed_mm_s=cfg["minimum"],
        fixed_x_paint_speed_mm_s=cfg["maximum"])
    if event.is_set() or report.get("stopped"):raise RuntimeError("F AUTO cancelled")
    groups=report["groups"]
    if len(groups)!=1:raise ValueError("F requires exactly one AT2 side group")
    group=groups[0]
    plan=group.get("validated_job",{}).get("plan",{})
    if plan.get("status")!="MOVING_SIDE_POSE_PREFLIGHT":
        attempts=group.get("attempts") or [{}]
        raise Rejected("AT2: "+str(attempts[-1].get("reason") or group.get("note")))
    if abs(group["selected_x_m"]-route["start_x_m"])>1e-9:
        raise Rejected("AT2 changed the selected station")
    settings=dict(conveyor=cfg["conveyor_mm_s"]/1000.,current_x=current,axis=axis,
        x_min=motion["workspace_x_min_m"],x_max=motion["workspace_x_max_m"],
        paint_speed=cfg["maximum"]/1000.,atx_min_speed=cfg["minimum"]/1000.,
        nominal_mm=float(profile["standoff_mm"]),scale=.001,velocity_scale=1.,acceleration_scale=1.)
    log("[F AUTO] AT4 · independent moving-scene and dynamics validation")
    try:
        output=run_at4(groups,mesh,faces,base,settings,directory,stop_event=event,
                       progress_callback=log,robot_name=robot_name)
    except RuntimeError as exc:
        if event.is_set() or "rejected" not in str(exc).lower():raise
        raise Rejected(str(exc)) from exc
    if len(output["phases"])!=1 or output.get("side_pending_coverage"):
        raise Rejected("AT4 did not return one complete side passage")
    return output


def scan_with_cache(cache,generate,*args,**kwargs):
    """One immutable input snapshot; never reuse a result across ATX jobs."""
    token=scan_cache.set(cache)
    try:
        return generate(*args,**kwargs)
    finally:
        scan_cache.reset(token)
