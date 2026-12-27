"""C: adaptive conveyor-synchronised, fixed-X, single-passage preview.

All geometric acceptance uses the existing full-gun and visibility checks.
No trajectory execution, periodic return, or film thickness is certified.
"""
import math
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from core.side_regional_sweep import check, _coverage, unit
from core.side_adaptive_nozzle import periodic_quaternions

MAX_SAMPLES=30000


def sweep_clock(xmin,xmax,zmin,zmax,speed,pitch,margin,step,upper,phase=0):
    left,right=xmin-margin,xmax+margin
    duration=(right-left)/speed
    strokes=max(1,math.ceil((right-left)/pitch))
    amplitude=(zmax-zmin)/2+margin
    if math.pi*amplitude*strokes/duration>upper+1e-9:return None
    n=max(2,math.ceil(duration*(upper+speed)/step)+1)
    if n>MAX_SAMPLES:return None
    t=np.linspace(0.,duration,n)
    x=right-speed*t
    z=(zmin+zmax)/2+(-1 if phase else 1)*amplitude*np.cos(math.pi*strokes*t/duration)
    return t,x,z,strokes,(right-left)/strokes


def depth_field(x,z,p,axis,vertical,outward,standoff,dt,*,tree=None,depths=None):
    if tree is None:tree=cKDTree(np.c_[p@axis,p@vertical])
    k=min(8,len(p))
    dist,ids=tree.query(np.c_[x,z],k=k)
    dist,ids=dist.reshape(len(x),k),ids.reshape(len(x),k)
    w=1/np.maximum(dist,5.)**2
    if depths is None:depths=p@outward
    y=np.sum(w*depths[ids],axis=1)/w.sum(axis=1)
    return .75*gaussian_filter1d(y,max(1.,.20/dt),mode="nearest")+.25*np.quantile(depths,.85)+standoff


def dose_proxy(p,normals,weights,local,aim,t,active,profile,cancel):
    """Bounded area-stratified proxy, with no electrostatics or ray occlusion.
    Full selected-witness coverage is always evaluated separately.
    """
    cumulative=np.cumsum(weights)
    if cumulative[-1]<=0:return float("inf"),0.
    count=min(len(p),512)
    ids=np.clip(np.searchsorted(cumulative,(np.arange(count)+.5)*cumulative[-1]/count),0,len(p)-1)
    targets,n=p[ids],normals[ids]
    dose=np.zeros(count)
    dt=np.diff(t)
    tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    d=float(profile["standoff_mm"])
    beta=max(.1,float(profile.get("deposition_beta",2.)))
    for start in range(0,len(dt),128):
        cancel()
        rows=np.arange(start,min(start+128,len(dt)))
        rows=rows[active[rows]&active[rows+1]]
        if not len(rows):continue
        delta=targets[None,:,:]-(local[rows]+local[rows+1])[:,None,:]/2
        axial=np.einsum("ijk,ik->ij",delta,aim[rows])
        distance=np.linalg.norm(delta,axis=2)
        rho2=np.maximum(0.,distance**2-axial**2)/np.maximum((axial*tangent)**2,1e-12)
        incidence=np.maximum(0.,np.einsum("ijk,jk->ij",-delta,n)/np.maximum(distance,1e-12))
        good=(axial>=d)&(axial<=d+100.)&(rho2<=1.)
        rate=np.where(good,np.maximum(0.,1-rho2)**beta*(d/np.maximum(axial,1.))**2*incidence,0.)
        dose+=np.sum(rate*dt[rows,None],axis=0)
    mean=float(dose.mean())
    return (100.*float(dose.std())/mean if mean>0 else float("inf")),mean


def separated_rows(local,aim,outward,mesh_max,d,surface,profile):
    """Conservative separating plane for the actual fixed-axis gun envelope.
    Only the exact VTKSurface implementation with its known cylinder geometry
    is eligible. All other rows use the full original checks. The final
    winning candidate is rechecked without this shortcut.
    """
    from core.fast_paint_coverage import VTKSurface
    if type(surface) is not VTKSurface or not surface.gun_sections:
        return np.zeros(len(local),dtype=bool)
    # All cylinders point away from CAD. Account for their forwardmost end,
    # including any padding; the full CAD vertex projection bounds triangles.
    front=max(0.,max(float(center+height/2) for height,radius,center in surface.gun_sections))
    tolerance=max(float(profile.get("gun_collision_clearance_mm",2.)),
                  4*surface.tol,1e-4)
    depth=local@outward-mesh_max
    # Strictly parallel, so the cylinder radius contributes no projection.
    parallel=np.all(np.abs(aim+outward)<=1e-14,axis=1)
    return parallel & (depth>=d+max(4*surface.tol,1e-5)) & (depth-front>2*tolerance)


def generate(result,regional,v,f,p,fi,weights,mask,axis,vertical,outward,
             camera,surface,profile,config,center,step,cancel,progress):
    from core.standard_waypoints import progress_event
    mode="conveyor_sync"
    def unavailable(message):
        return dict(status="STANDARD_PATTERN_UNAVAILABLE",executable=False,mode=mode,message=message)
    speed=float(config["conveyor_mm_s"]);upper=float(config["maximum"])
    lower=float(config["minimum"]);pitch=float(result["pitch_mm"])
    d=float(profile["standoff_mm"])
    xmin,xmax=float((p@axis).min()),float((p@axis).max())
    zmin,zmax=float((p@vertical).min()),float((p@vertical).max())
    margin=min(25.,max(10.,d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))))
    clearance=max(.05,4*surface.tol)
    tri=v[f];normals=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    allowed=np.zeros(len(f),bool);allowed[np.unique(fi)]=True
    started=time.perf_counter()
    coverage_tree=cKDTree(p)
    depth_tree=cKDTree(np.c_[p@axis,p@vertical])
    depths=p@outward
    mesh_max=float(np.max(v@outward))
    candidates=[];best=None;tried=0;seen=set();plane_count=0
    checked_count=0;spray_count=0
    stage_seconds=dict(mechanical=0.,spray=0.,coverage=0.,dose=0.,final=0.)
    for factor in (1.,1.5,2.,3.):
        for phase in (0,1):
            cancel()
            proposal=sweep_clock(xmin,xmax,zmin,zmax,speed,pitch*factor,margin,step,upper,phase)
            if proposal is None:continue
            t,x,z,strokes,actual_pitch=proposal
            if (strokes,phase) in seen:continue
            seen.add((strokes,phase))
            entry=center-x[0]
            aim=np.broadcast_to(-outward,(len(t),3)).copy()
            for field in ("adaptive","full-CAD envelope"):
                cancel()
                if field=="adaptive":
                    depth=depth_field(x,z,p,axis,vertical,outward,d+50.+clearance,float(t[1]-t[0]),
                                      tree=depth_tree,depths=depths)
                else:
                    depth=np.full(len(t),mesh_max+d+clearance)
                local=x[:,None]*axis+z[:,None]*vertical+depth[:,None]*outward
                station=local+(entry+speed*t)[:,None]*axis
                distances=np.linalg.norm(np.diff(station,axis=0),axis=1)
                rates=distances/np.diff(t)
                if np.max(rates)>upper+1e-8:continue
                tried+=1
                progress_event(progress,"geometry",f"C candidate {tried}: {strokes} strokes, {field}; {len(t):,} samples.")
                begin=time.perf_counter()
                mechanical=separated_rows(local,aim,outward,mesh_max,d,surface,profile)
                plane_count+=int(mechanical.sum())
                rows=np.flatnonzero(~mechanical)
                checked_count+=len(rows)
                if len(rows):
                    ok,_,_,_=check(local[rows],aim[rows],False,d,surface,camera,allowed,normals,cancel)
                    mechanical[rows]=ok
                stage_seconds["mechanical"]+=time.perf_counter()-begin
                if not mechanical.all():continue
                fast=np.r_[rates[0],np.minimum(rates[:-1],rates[1:]),rates[-1]]>=lower-1e-8
                eligible=np.flatnonzero(fast)
                active=np.zeros(len(t),bool);hit_distance=np.full(len(t),np.nan)
                if len(eligible):
                    begin=time.perf_counter()
                    spray_count+=len(eligible)
                    # Same exact rows already passed the mechanical stage.
                    ok,hits,_,_=check(local[eligible],aim[eligible],True,d,surface,camera,allowed,normals,cancel,
                                     mechanical_checked=True)
                    rows=eligible[ok];active[rows]=True
                    hit_distance[rows]=np.linalg.norm(hits[ok]-local[rows],axis=1)
                    stage_seconds["spray"]+=time.perf_counter()-begin
                active[0]=False;active[-1]=False
                if not active.any():continue
                begin=time.perf_counter()
                covered,coverage=_coverage(dict(nozzle_mm=local,direction=aim,spray_on=active),
                    p,fi,weights,normals,surface,profile,cancel,tree=coverage_tree)
                stage_seconds["coverage"]+=time.perf_counter()-begin
                # If exact coverage is already worse, dose cannot change its
                # rank. Retain every viable candidate for fail-closed fallback.
                rank0=(bool(covered.all()),round(coverage,8))
                candidates.append((rank0,t,local,station,aim,active,covered,coverage,hit_distance,
                                   distances,rates,entry,strokes,actual_pitch,field,phase,mechanical))
                if best is None or rank0>best:
                    best=rank0
                    progress_event(progress,"geometry",f"Conveyor sync: {coverage:.3f}% sampled coverage; "
                        f"{int((~covered).sum())} uncovered; {tried} CAD candidates.")
    # Evaluate dose only for candidates tied at the highest exact coverage.
    # If the final original full-resolution mechanical check rejects all of
    # those, fall back to the next exact-coverage tier, never waive the check.
    winner=None
    for tier in sorted({a[0] for a in candidates},reverse=True):
        ranked=[]
        for a in candidates:
            if a[0]!=tier:continue
            _,t,local,station,aim,active,covered,coverage,hit_distance,distances,rates,entry,strokes,actual_pitch,field,phase,mechanical=a
            begin=time.perf_counter()
            cv,mean=dose_proxy(p,normals[fi],weights,local,aim,t,active,profile,cancel)
            stage_seconds["dose"]+=time.perf_counter()-begin
            ranked.append(((-cv,-float(distances.sum())),a,cv,mean))
        for _,a,cv,mean in sorted(ranked,key=lambda q:q[0],reverse=True):
            _,t,local,station,aim,active,covered,coverage,hit_distance,distances,rates,entry,strokes,actual_pitch,field,phase,mechanical=a
            cancel()
            progress_event(progress,"geometry","C: final full-resolution CAD validation.")
            begin=time.perf_counter()
            exact,_,_,_=check(local,aim,False,d,surface,camera,allowed,normals,cancel)
            stage_seconds["final"]+=time.perf_counter()-begin
            checked_count+=len(local)
            if exact.all():
                mechanical=exact
                winner=True
                break
        if winner:break
    elapsed=time.perf_counter()-started
    progress(f"[C PROFILE] total={elapsed:.3f}s; candidates={tried}; plane_rows={plane_count}; "
             f"full_mechanical_rows={checked_count}; spray_rows={spray_count}; "
             + "; ".join(f"{k}={v:.3f}s" for k,v in stage_seconds.items()))
    if not winner:return unavailable("No fixed-X candidate passed sampled gun-clearance, TCP speed and verified spray-interval checks.")
    duration=float(t[-1])
    starts=np.unique(np.clip(np.searchsorted(t,np.linspace(0.,duration,strokes+1)),0,len(t)-1))
    on=active[:-1]&active[1:];spray_seconds=float(np.diff(t)[on].sum())
    source=np.asarray(regional["source_indices"] if "source_indices" in regional else
                      np.flatnonzero(np.isin(result["face_ids"],fi)),dtype=int)
    return dict(status="STANDARD_PATTERN_PREVIEW",algorithm="ADAPTIVE_CONVEYOR_SYNCHRONIZED_SIDE",
        executable=False,mode=mode,periodic=False,nozzle_mm=station,direction=aim,
        quat_xyzw=periodic_quaternions(aim,vertical),control_rows=starts,stroke_starts=starts[:-1],
        stroke_count=strokes,spray_on=active,clock_s=t,cycle_time_s=duration,
        cycle_travel_mm=speed*duration,station_x_span_mm=float(np.ptp(station@axis)),
        vertical_extent_mm=zmax-zmin,horizontal_extent_mm=xmax-xmin,
        stroke_extent_mm=zmax-zmin+2*margin,lane_spacing_mm=actual_pitch,
        path_length_mm=float(distances.sum()),painting_speed_mm_s=float(distances[on].sum()/spray_seconds) if spray_seconds else 0.,
        conveyor_mm_s=speed,nominal_pitch_mm=pitch,required_vertical_speed_mm_s=float(rates.max()),
        required_pattern_speed_mm_s=float(rates.max()),nominal_recurrence_ok=bool(actual_pitch<=pitch+1e-9),
        entry_offset_mm=entry,entry_phase_s=0.,pass_time_s=duration,complete_cycles=1,
        partial_cycles=0,cycles_intersected=1,cycle_equivalents=1.,spray_active_cycles=int(active.any()),
        pass_cycle_index=np.zeros(len(t),dtype=int),selected_pose_field=field+f" / phase {phase}",
        pose_candidates_checked=tried,all_selected_witnesses_covered=bool(covered.all()),
        sampled_gun_clearance_passed=True,spray_distance_range_mm=(
            float(np.min(hit_distance[active])),float(np.max(hit_distance[active]))) if active.any() else None,
        station_depth_range_mm=float(np.ptp(station@outward)),pass_direction=aim,pass_hit_distance_mm=hit_distance,
        pass_clock_s=t,pass_station_mm=station,pass_product_local_mm=local,
        pass_conveyor_offset_mm=entry+speed*t,pass_mechanical_valid=mechanical,pass_spray_on=active,
        moving_sample_count=len(t),mechanical_invalid_count=0,spray_sample_count=int(active.sum()),
        sampled_swept_coverage_percent=coverage,coverage_witness_passed=covered,
        coverage_witness_indices=np.flatnonzero(mask),uncovered_witness_count=int((~covered).sum()),
        source_indices=source,relative_dose_cv_percent=float(cv) if np.isfinite(cv) else None,
        relative_dose_mean=mean,peak_tcp_speed_mm_s=float(rates.max()),spray_time_s=spray_seconds,
        generation_elapsed_s=elapsed,generation_stage_seconds=stage_seconds,
        candidate_plane_rows=plane_count,full_mechanical_rows=checked_count,
        passage_margin_mm=margin,message="Product-synchronised fixed-X preview; not periodic or executable. "
        "Arrival synchronisation, spray timing, robot IK, collisions, dynamics and return-to-start require separate validation.")
