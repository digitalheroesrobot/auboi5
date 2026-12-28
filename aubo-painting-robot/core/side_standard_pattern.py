"""Final-stage station-fixed serpentine preview (not executable).

Stage 1 witnesses and Stage 2 regional proposal remain immutable. Coordinates
are expressed in the product's reference pose, but the pattern is fixed to
the station: only the collision/coverage query is translated as parts pass.
"""
import math
import numpy as np
from core.side_regional_sweep import unit, check, _coverage
from core.visible_side import CameraView
from core.side_adaptive_nozzle import proposals, periodic_quaternions

MAX_SAMPLES = 30000


def cycle(stroke, cross, outward, depth, lo, hi, lanes, step):
    """Closed, tangent-matched equal-length alternating strokes and semicircles.

    The final broad turn closes the loop with spray off. Every straight has
    exactly the same extent. Return both sampled geometry and segment phases.
    """
    lanes = np.asarray(lanes, float)
    if len(lanes) < 2 or len(lanes) % 2 or hi <= lo or np.any(np.diff(lanes) <= 0):
        raise ValueError("Invalid regular raster dimensions")
    if 2*len(lanes)*(1+(hi-lo)/step)+math.pi*np.ptp(lanes)*2/step > 2*MAX_SAMPLES:
        raise ValueError("Standard pattern sample budget exceeded")
    points=[]; paint=[]; starts=[]; controls=[]
    def add(u,w,on):
        xyz=np.asarray(u)[:,None]*stroke+np.asarray(w)[:,None]*cross+depth*outward
        if points: xyz=xyz[1:]
        points.extend(xyz); paint.extend([on]*len(xyz))
    for i,lane in enumerate(lanes):
        start,end=(lo,hi) if i%2==0 else (hi,lo)
        starts.append(len(points)-1 if points else 0)
        n=max(1,math.ceil((hi-lo)/step))
        add(np.linspace(start,end,n+1),np.full(n+1,lane),True)
        controls.extend((starts[-1],len(points)-1))
        nxt=lanes[(i+1)%len(lanes)]
        r=abs(nxt-lane)/2
        theta=np.linspace(0,math.pi,max(4,math.ceil(math.pi*r/step))+1)
        u=end+np.sign(end-start)*r*np.sin(theta)
        w=lane+(nxt-lane)*.5*(1-np.cos(theta))
        add(u,w,False)
    xyz=np.asarray(points)
    xyz[-1]=xyz[0]
    # Edge state belongs to the destination; first row is a spray-off seam.
    paint=np.asarray(paint,bool);paint[0]=False
    if len(xyz)>MAX_SAMPLES:raise ValueError("Standard pattern sample budget exceeded")
    return xyz,paint,np.asarray(starts),np.unique(controls)


def standardize(result, regional, vertices, faces, labels, side_ids, view, config,
                surface, profile, spacing, event, progress=lambda _:None, mode="vertical"):
    from core.standard_waypoints import progress_event
    def cancel():
        if event.is_set():raise RuntimeError("Standard pattern cancelled.")
    def unavailable(msg):
        return dict(status="STANDARD_PATTERN_UNAVAILABLE", executable=False, mode=mode,message=msg)
    if mode not in ("vertical","horizontal","conveyor_sync","robot_sync","powder_sync","auto_side"):raise ValueError("Unknown standard pattern")
    if mode not in ("conveyor_sync","robot_sync","powder_sync","auto_side") and "nozzle_mm" not in regional:return unavailable("No regional sweep proposal; original targets retained.")
    v=np.asarray(vertices,float);f=np.asarray(faces,int)
    fi=np.asarray(result["coverage_face_ids"],int)
    mask=np.isin(np.asarray(labels)[fi],list(side_ids))
    p=np.asarray(result["coverage_surface_mm"])[mask];fi=fi[mask]
    weights=np.asarray(result["coverage_weights_mm2"])[mask]
    if not len(p):return unavailable("No frozen visible-side witnesses.")
    axis=unit(np.asarray(config["axis"],float))
    camera=CameraView(view,v,surface)
    z=unit(camera.vertical-axis*(camera.vertical@axis))
    outward=unit(np.cross(axis,z))
    if outward@camera.direction>0:outward=-outward
    if min(np.linalg.norm(axis),np.linalg.norm(z),np.linalg.norm(outward))<.99 or abs(outward@camera.direction)<.1:
        return unavailable("View is not suitable for a conveyor-side station.")
    speed=float(config["conveyor_mm_s"]);lower=float(config["minimum"])
    preferred=float(config["preferred"]);upper=float(config["maximum"])
    pitch=float(result["pitch_mm"]);d=float(profile["standoff_mm"])
    step=min(float(spacing),2.5)
    if not np.isfinite([speed,lower,preferred,upper,pitch,d,step]).all() or not (0<lower<=preferred<=upper and min(speed,pitch,d,step)>0):
        return unavailable("Invalid conveyor, spray or velocity configuration.")
    xx=p@axis;zz=p@z
    xmin,xmax=float(xx.min()),float(xx.max());zmin,zmax=float(zz.min()),float(zz.max())
    if min(xmax-xmin,zmax-zmin)<1e-6:return unavailable("Visible target extent is degenerate.")
    # Use the regional painting anchors to locate a stationary centre. Full
    # witness bounds, not a reduced control hull, define the painting extent.
    anchors=(np.asarray(regional["nozzle_mm"])[np.asarray(regional["spray_on"],bool)]
             if "nozzle_mm" in regional else np.empty((0,3)))
    center=float(np.clip(np.median(anchors@axis),xmin,xmax)) if len(anchors) else (xmin+xmax)/2
    if mode in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
        # Station position is a reference translation only; the local path
        # and ATX start-X sweep are independent of the obsolete regional path.
        center=(xmin+xmax)/2
        from core.side_conveyor_sync import generate
        from core.side_regional_sweep import connect
        def regional_factory():
            return connect(result,v,f,labels,side_ids,view,config,surface,profile,spacing,event,progress,conveyor_order=True)
        return generate(result,regional,v,f,p,fi,weights,mask,axis,z,outward,camera,
                        surface,profile,config,center,step,cancel,progress,regional_factory=regional_factory if mode=="conveyor_sync" else None,mode=mode)
    # A fixed plane outboard of the entire CAD is conservative. Inaccessible
    # recesses are reported, never filled by inventing nozzle poses.
    depth=float(np.max(v@outward))+d+max(.05,4*surface.tol)
    if mode=="vertical":
        stroke,cross=z,axis
        width=min(pitch,float(config.get("corridor_mm",20.)))
        if width<=0:return unavailable("Invalid station corridor.")
        lanes=center+np.array([-.5,.5])*width
        lo,hi=zmin,zmax
    else:
        stroke,cross=axis,z
        count=max(2,2*math.ceil(max(1,math.ceil((zmax-zmin)/pitch))/2))
        if count>512:return unavailable("Too many horizontal lanes.")
        lanes=zmin+(np.arange(count)+.5)*(zmax-zmin)/count
        lo,hi=center-(xmax-xmin)/2,center+(xmax-xmin)/2
    try:xyz,paint,starts,controls=cycle(stroke,cross,outward,depth,lo,hi,lanes,step)
    except ValueError as exc:return unavailable(str(exc))
    base_xyz=xyz.copy()
    # The passage must include the largest possible spray footprint and
    # oblique aim, not only the nominal footprint. The same evaluation
    # window is used for all pose/timing candidates.
    max_range=float(profile["standoff_mm"])+100.
    reach=max_range*math.hypot(1.,math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2)))
    xstation=xyz@axis
    entry=float(xstation.min()-xmax-reach)
    leave=float(xstation.max()-xmin+reach)
    duration=(leave-entry)/speed
    tri=v[f];normals=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    allowed=np.zeros(len(f),bool);allowed[np.unique(fi)]=True
    best=None
    tried=0
    def evaluate(label,xyz,aim,velocity_factor,phase_fraction):
        nonlocal best,tried
        cancel()
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
        recurrence=max(np.diff(np.r_[distance[starts],distance[-1]]))
        required=speed*recurrence/pitch if mode=="vertical" else float(distance[-1])/duration
        velocity=min(upper,max(preferred,required)*velocity_factor)
        clock=distance/velocity;period=float(clock[-1])
        phase=period*phase_fraction
        # Bound relative linear and angular sampling independently.
        turns=np.arccos(np.clip(np.sum(aim[1:]*aim[:-1],axis=1),-1.,1.))
        angular_rate=float(np.max(turns/np.diff(clock)))
        samples=max(2,math.ceil(duration*(velocity+speed)/step)+1,
                    math.ceil(duration*angular_rate/math.radians(2.))+1)
        if samples>MAX_SAMPLES:return
        times=np.linspace(0,duration,samples)
        t=(times+phase)%period
        index=np.clip(np.searchsorted(clock,t,side="right")-1,0,len(clock)-2)
        fraction=(t-clock[index])/(clock[index+1]-clock[index])
        station=xyz[index]+fraction[:,None]*(xyz[index+1]-xyz[index])
        local=station-(entry+speed*times)[:,None]*axis
        direction=unit(aim[index]+fraction[:,None]*(aim[index+1]-aim[index]))
        active=paint[index+1]
        mechanical,_,_,_=check(local,direction,False,d,surface,camera,allowed,normals,cancel)
        # A single physical failure disqualifies the proposal. Do not use
        # a partial unsafe trajectory as an optimization winner.
        tried+=1
        if tried%5==0:progress_event(progress,"geometry",f"Adaptive {mode}: {tried} candidate checks; checking {label}.")
        if not mechanical.all() and best is not None and best[0][0]:return
        candidates=np.flatnonzero(active&mechanical)
        gated=np.zeros(samples,bool); hit_distance=np.full(samples,np.nan)
        if len(candidates):
            optical,hits,_,_=check(local[candidates],direction[candidates],True,
                                  d,surface,camera,allowed,normals,cancel)
            gated[candidates]=optical
            rows=candidates[optical]
            hit_distance[rows]=np.linalg.norm(hits[optical]-local[rows],axis=1)
        covered,coverage=_coverage(dict(nozzle_mm=local,direction=direction,spray_on=gated),
                                    p,fi,weights,normals,surface,profile,cancel)
        rank=(bool(mechanical.all()),bool(covered.all()),coverage,-float(np.nanmean(hit_distance)) if gated.any() else -1e9)
        if best is None or rank>best[0]:
            best=(rank,phase,mechanical,gated,covered,coverage,local,station,xyz,aim,clock,period,
                  velocity,required,distance,times,direction,hit_distance,label,velocity_factor)
            progress_event(progress,"geometry",f"Adaptive {mode}: {label}, {coverage:.3f}% sampled coverage; {int((~covered).sum())} uncovered; {tried} candidate checks.")
    fields=list(proposals(base_xyz,starts,paint,v,f,axis,z,outward,d,max(.05,4*surface.tol),p,normals[fi],weights))
    # Search repeatable pose fields first. Try phase and velocity refinement
    # only on the best field, keeping the conveyor velocity fixed.
    for label,q,a in fields:
        evaluate(label,q,a,1.,0.)
        if best is not None and best[0][0] and best[0][1]:break
    if best is None:return unavailable("Moving-product validation sample budget exceeded.")
    if not (best[0][0] and best[0][1]):
        # Compare the opposite phase for every field; adapt timing on winner.
        for label,q,a in fields:
            evaluate(label,q,a,1.,.5)
            if best[0][0] and best[0][1]:break
    if not (best[0][0] and best[0][1]):
        label,q,a=best[-2],best[8],best[9]
        for factor in (1.,1.25,1.6):
            for phase_fraction in (.25,.75,0.,.5):
                evaluate(label,q,a,factor,phase_fraction)
                if best[0][0] and best[0][1]:break
            if best[0][0] and best[0][1]:break
    _,phase,mechanical,gated,covered,coverage,local,station,xyz,aim,clock,period,velocity,required,distance,times,direction,hit_distance,label,_=best
    samples=len(times)
    cycle_ids=np.floor((times+phase)/period+1e-10).astype(int)
    active_cycles=len(np.unique(cycle_ids[gated]))
    full_cycles=max(0,math.floor((phase+duration)/period+1e-9)-math.ceil(phase/period-1e-9))
    cycles_intersected=max(1,math.ceil((phase+duration)/period-1e-9)-math.floor(phase/period+1e-9))
    progress_event(progress,"geometry",f"Adaptive {mode}: {coverage:.3f}% sampled moving coverage; {int((~mechanical).sum())} gun-clearance failures; {full_cycles} full cycles, {cycles_intersected-full_cycles} partial. Preview only.")
    return dict(status=("STANDARD_PATTERN_PREVIEW" if mechanical.all() else "STANDARD_PATTERN_CLEARANCE_FAILED"), algorithm="ADAPTIVE_STATION_FIXED_CYCLIC_RASTER",
        executable=False, mode=mode, nozzle_mm=xyz, direction=aim,quat_xyzw=periodic_quaternions(aim,z),
        control_rows=controls,stroke_starts=starts,stroke_count=len(lanes),
        spray_on=paint,clock_s=clock,cycle_time_s=period,cycle_travel_mm=speed*period,
        station_x_span_mm=float(np.ptp(xyz@axis)),vertical_extent_mm=zmax-zmin,
        horizontal_extent_mm=xmax-xmin,stroke_extent_mm=hi-lo,lane_spacing_mm=float(lanes[1]-lanes[0]),
        path_length_mm=float(distance[-1]),painting_speed_mm_s=velocity,
        conveyor_mm_s=speed,nominal_pitch_mm=pitch,required_vertical_speed_mm_s=required if mode=="vertical" else None,
        required_pattern_speed_mm_s=required,nominal_recurrence_ok=bool(required<=upper+1e-9),
        entry_offset_mm=entry,entry_phase_s=phase,pass_time_s=duration,
        complete_cycles=full_cycles,partial_cycles=cycles_intersected-full_cycles,
        cycles_intersected=cycles_intersected,cycle_equivalents=duration/period,
        spray_active_cycles=active_cycles,pass_cycle_index=cycle_ids,
        selected_pose_field=label,pose_candidates_checked=tried,
        all_selected_witnesses_covered=bool(covered.all()),
        sampled_gun_clearance_passed=bool(mechanical.all()),
        spray_distance_range_mm=(float(np.nanmin(hit_distance)),float(np.nanmax(hit_distance))) if gated.any() else None,
        station_depth_range_mm=float(np.ptp(xyz@outward)),
        pass_direction=direction,pass_hit_distance_mm=hit_distance,
        pass_clock_s=times,pass_station_mm=station,pass_product_local_mm=local,
        pass_conveyor_offset_mm=entry+speed*times,pass_mechanical_valid=mechanical,pass_spray_on=gated,
        moving_sample_count=samples,mechanical_invalid_count=int((~mechanical).sum()),
        spray_sample_count=int(gated.sum()),sampled_swept_coverage_percent=coverage,
        coverage_witness_passed=covered,coverage_witness_indices=np.flatnonzero(mask),
        uncovered_witness_count=int((~covered).sum()),source_indices=regional["source_indices"],
        # A repeated cycle requires equal products with matching entry phase;
        # arbitrary product pitch and robot-arm safety are not certified.
        message="Fixed station cycle; sampled moving-CAD coverage only. Phase-lock identical products; no robot motion certification.")
