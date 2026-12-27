"""Conveyor-synchronous camera-visible side paths, in product-local mm.

One ATX geometry generator serves standard preview and ATX. The full visible
vertical envelope is captured before conveyor alignment. An oblique CAD section
compensates the moving part: product-local X decreases
as world conveyor X increases. Never translate a TCP away from its CAD hit.
"""
import math
import numpy as np

VERSION=2
CORRIDOR_MM=20.

def config(product,motion,bounds):
    from core.atx_side_surface import schedule_config
    c=schedule_config(motion,bounds)
    return dict(version=VERSION,axis=np.asarray(product,float)[:3,:3].T[:,0].tolist(),
                conveyor_mm_s=1000*c["conveyor"],minimum=c["minimum"],
                preferred=c["preferred"],maximum=c["maximum"],corridor_mm=CORRIDOR_MM)


def _clock(route,axis,v,maximum):
    xyz=route["nozzle_mm"]
    dx=xyz@axis
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if np.any(ds<=1e-8):return None
    t=np.zeros(len(xyz))
    for i in range(1,len(t)):
        t[i]=max((dx[0]-dx[i])/v,t[i-1]+ds[i-1]/maximum)
    drift=dx+v*t-dx[0]
    return t,drift


def _section_runs(tri,ids,axis,level,tol,view,normals,step,cancel):
    from core.visible_side import _sections,_sample,_runs
    runs=[]
    for chain in _sections(tri,ids,axis,level,tol,cancel):
        for run in _runs(_sample(chain,step),view,normals,cancel):
            z=np.asarray([p for p,_ in run])@view.vertical
            if np.ptp(z)<=tol:continue
            if z[-1]<z[0]:run=run[::-1]
            runs.append(run)
    return runs


def _reference_tracks(scope,tri,view,normals,pitch,step,tol,cancel):
    """Full-length CAD section references, independent of the conveyor clock."""
    ids=scope["visible_face_ids"]
    pts=scope["_visible_witnesses"][0]
    lo,hi=float((pts@view.horizontal).min()),float((pts@view.horizontal).max())
    count=max(1,math.ceil((hi-lo)/pitch))
    if count>1000:raise ValueError("Visible side pass budget exceeded.")
    tracks=[]
    for level in lo+(np.arange(count)+.5)*(hi-lo)/count:
        cancel()
        runs=_section_runs(tri,ids,view.horizontal,level,tol,view,normals,step,cancel)
        tracks.extend(sorted(runs,key=lambda r:float(r[0][0]@view.vertical)))
    if not tracks:raise ValueError("No camera-visible vertical CAD section.")
    return tracks


def _connect_tracks(tracks,tri,ids,labels,normals,selected,view,surface,profile,step,tol,cancel,preview=False):
    """One connection/checking path for the ATX reference and moving cuts."""
    from core.visible_side import _guide,_turn,SurfaceLinks
    links=None;nodes=[];phases=[]
    for i,run in enumerate(tracks):
        if nodes and np.linalg.norm(nodes[-1][0]-run[0][0])>1e-4:
            turn=_turn(nodes[-1],run[0],tri,ids,view,normals,step,tol,cancel)
            if turn is None:
                if links is None:links=SurfaceLinks(tri,ids,view,normals,tol,cancel,
                                                        require_visible=not preview)
                turn=links.connect(nodes[-1],run[0],step)
            if turn is None:return None,"no camera-visible CAD turn between vertical strokes"
            nodes.extend(turn);phases.extend(["turn"]*len(turn))
        nodes.extend(run);phases.extend([f"stroke_{i+1}"]*len(run))
    return _guide(nodes,phases,tri,labels,normals,selected,view,surface,profile,step,cancel,
                  allow_swept_normal_transition=preview)


def _reference_guide(tracks,tri,ids,labels,normals,selected,view,surface,profile,step,tol,cancel):
    """ATX reference cuts, not a second trajectory-generation algorithm."""
    from core.visible_side import _preview_fragments
    for order in (tracks,tracks[::-1]):
        for start_up in (True,False):
            oriented=[run if (i%2==0)==start_up else run[::-1] for i,run in enumerate(order)]
            route,_=_connect_tracks(oriented,tri,ids,labels,normals,selected,view,surface,profile,step,tol,cancel)
            if route is not None:return route
    return _preview_fragments(tracks,tri,labels,normals,selected,view,surface,profile,step,cancel)


def generate(vertices,faces,labels,allowed,selected,groups,profile,spacing,view_config,surface,event,progress,cfg):
    """Single standard/ATX side generator; no legacy trajectory generator."""
    from core.visible_side import visible_components
    from core.standard_waypoints import progress_event
    scopes,visible,view=visible_components(vertices,faces,labels,allowed,selected,groups,
        profile,spacing,view_config,surface,event)
    tri=np.asarray(vertices)[np.asarray(faces)]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals=cross/np.maximum(np.linalg.norm(cross,axis=1)[:,None],1e-20)
    routes=[]
    for scope in scopes:
        route=design(scope,tri,labels,normals,view,surface,profile,spacing,event,cfg)
        routes.append(route)
        progress_event(progress,"geometry",f"ATX Side Surface {scope['surface_ids']}: {route['vertical_strokes']} vertical passes; "
            f"target vertical range {route['vertical_target_range_mm'][1]-route['vertical_target_range_mm'][0]:.2f} mm; "
            f"generated {route['vertical_generated_range_mm'][1]-route['vertical_generated_range_mm'][0]:.2f} mm.")
    return routes,visible


def design(scope,tri,labels,normals,view,surface,profile,spacing,event,cfg):
    """Generate conveyor-aligned ATX sections without reducing vertical extent."""
    vert=view.vertical
    step=min(float(spacing),2.5)
    d=float(profile["standoff_mm"])
    pitch=2*d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))*(1-float(profile["overlap_percent"])/100)
    def cancel():
        if event.is_set():raise RuntimeError("Conveyor side generation cancelled.")
    ids=np.asarray(scope["visible_face_ids"],int)
    selected=set(scope["surface_ids"])
    tol=max(np.linalg.norm(np.ptp(tri.reshape(-1,3),axis=0))*1e-9,1e-7)
    tracks=_reference_tracks(scope,tri,view,normals,pitch,step,tol,cancel)
    samples=scope["_visible_witnesses"][0]
    points=np.asarray([q for run in tracks for q,_ in run])
    # Include exact visible triangle extrema, not vertices on hidden surfaces.
    vertices=tri[ids].reshape(-1,3)
    faces=np.repeat(ids,3)
    visible=view.mask(vertices,normals[faces],cancel)
    witnesses=np.r_[samples,vertices[visible]]
    zv=witnesses@vert
    # Include a boundary reference slice when the regular spacing would miss
    # a tall edge or a narrow high/low feature. Never fabricate a surface hit.
    for ix in (int(zv.argmin()),int(zv.argmax())):
        target=float(zv[ix]);present=points@vert
        if np.min(abs(present-target))<=step+tol:continue
        extra=_section_runs(tri,ids,view.horizontal,float(witnesses[ix]@view.horizontal),tol,view,normals,step,cancel)
        if extra:
            tracks.extend(extra)
            points=np.asarray([q for run in tracks for q,_ in run])
    tracks.sort(key=lambda r:float(r[0][0]@view.horizontal))
    z=np.r_[points@vert,zv]
    bottom,top=float(z.min()),float(z.max())
    height=top-bottom
    reference_point,reference_face=tracks[0][0]
    reference=(reference_point+(d+.05)*normals[reference_face]).tolist()
    max_length=max(float(np.ptp(np.asarray([q for q,_ in run])@vert)) for run in tracks)
    def annotate(route):
        actual=route["impact_mm"]@vert
        phases=np.asarray(route["phases"])
        spans=[]
        for phase in dict.fromkeys(phases):
            if not phase.startswith("stroke_"):continue
            indices=np.flatnonzero(phases==phase)
            # A deduplicated shared endpoint can belong to the previous phase.
            if indices[0]>0 and indices[0] not in route.get("break_before",[]):
                indices=np.r_[indices[0]-1,indices]
            spans.append(float(np.ptp(actual[indices])))
        generated_max=max(spans,default=0.)
        route.update(visible_face_ids=ids,camera_scope=True,vertical_target_range_mm=[bottom,top],
            vertical_generated_range_mm=[float(actual.min()),float(actual.max())],
            vertical_reference_max_stroke_mm=max_length,vertical_generated_max_stroke_mm=generated_max,
            vertical_tolerance_mm=step+tol,
            vertical_full_range=bool(actual.min()<=bottom+step+tol and actual.max()>=top-step-tol
                                     and generated_max>=max_length-step-tol),
            side_generator="ATX")
        return route
    def failure(reason=None):
        route=_reference_guide(tracks,tri,ids,labels,normals,selected,view,surface,profile,step,tol,cancel)
        if route is None:raise ValueError(f"ATX Side Surface {sorted(selected)}: no checked vertical guide.")
        if not route.get("continuous"):
            route["generation_warning"]="Disconnected checked fragments only; no executable path."
        if cfg is not None:
            route.update(conveyor_status=reason,conveyor_reference_mm=reference,
                       conveyor_config=cfg,conveyor_ready=False,preview_only=True)
            route["generation_warning"]=reason+" ATX reference preview only; no moving motion job."
        return annotate(route)
    if cfg is None:return failure()
    axis=np.asarray(cfg["axis"],float)
    v=float(cfg["conveyor_mm_s"]);maximum=float(cfg["maximum"])
    if not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1)>1e-6 or abs(axis@vert)>1e-6:
        return failure("Conveyor axis must be horizontal in the product frame.")
    if abs(axis@view.horizontal)<.5:
        return failure("Camera must show the conveyor direction from the side; no aligned sweep.")
    # Bound longitudinal cuts using the full visible geometry.
    x=vertices@axis;lo,hi=float(x.min()),float(x.max());width=hi-lo
    if min(width,height)<1e-6:return failure("Visible region has no conveyor/vertical extent.")
    # Two consecutive alternating traversals can be separated by twice the
    # single-stroke conveyor travel at a given height.
    min_count=max(1,math.ceil(2*width/pitch-1e-9))
    max_count=int(math.floor(width*maximum/(v*height)+1e-9))
    if max_count<1:
        return failure("Reduce conveyor speed: no full-height vertical stroke fits the current speed limit.")
    min_count=min(min_count,max_count,1000)
    max_count=min(max_count,1000)
    preferred=max(min_count,min(max_count,round(width*cfg["preferred"]/(v*height))))
    counts=list(dict.fromkeys([preferred,min_count,min(max_count,max(min_count,round(preferred*1.25))),max_count]))
    # Try alternating from both vertical endpoints. Correct conveyor traversal
    # starts at MAX world-X on the product, independent of camera handedness.
    # Moving leftmost reference into the robot plane is one common translation,
    # not separate per-strip offsets. Start world X is chosen later by ATX.
    reason="No continuous conveyor-aligned CAD section sequence."
    best=None;fallback=[];fallback_span=-1.
    from core.fast_paint_coverage import cone_hit_indices
    from scipy.spatial import cKDTree
    pts,fids,weights=scope["_visible_witnesses"]
    tree=cKDTree(pts);tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    axial=d*math.sqrt(1+tangent*tangent)*1.15
    for count in counts:
        if not 1<=count<=1000:continue
        dx=width/count
        for first_up in (False,True):
            oriented=[];failed=False;tracks=[]
            for i in range(count):
                cancel()
                up=(i%2==0)==first_up
                a=hi-i*dx;b=a-dx
                slope=(dx/height)*(1 if up else -1)
                raw=axis+slope*vert
                level=(a+slope*(bottom if up else top))/np.linalg.norm(raw)
                direction=raw/np.linalg.norm(raw)
                runs=_section_runs(tri,ids,direction,level,tol,view,normals,step,cancel)
                if not up:runs=[run[::-1] for run in runs]
                if not runs:failed=True;continue
                # Select only an actual connected sweep spanning its full
                # intended conveyor strip, never jump across occluded gaps.
                runs.sort(key=lambda r:(-np.ptp(np.asarray([q for q,_ in r])@vert),
                    abs(r[0][0]@axis-a)+abs(r[-1][0]@axis-b)))
                run=runs[0]
                tracks.extend(runs)
                # Do not trim a vertical sweep to fit alignment. Irregular
                # silhouettes are evaluated at their actual checked extents.

                oriented.append(run)
            span=sum(np.ptp(np.asarray([q for q,_ in run])@vert) for run in tracks)
            if span>fallback_span:fallback_span=span;fallback=tracks
            if failed:continue
            route,why=_connect_tracks(oriented,tri,ids,labels,normals,selected,view,surface,profile,step,tol,cancel)
            if route is None:reason=why;continue
            annotate(route)
            if not route["vertical_full_range"]:
                reason="Aligned path loses the original vertical extent; retaining full-range reference."
                continue
            clock=_clock(route,axis,v,maximum)
            if clock is None:reason="Degenerate conveyor clock.";continue
            t,drift=clock
            if len(t)>2048:reason="Moving AT2 source-knot limit exceeded; select a smaller region.";continue
            speed=np.linalg.norm(np.diff(route["nozzle_mm"],axis=0),axis=1).sum()/t[-1]
            if np.max(abs(drift))>cfg["corridor_mm"]+1e-8 or not cfg["minimum"]-1e-8<=speed<=maximum+1e-8:
                reason="Conveyor-aligned TCP exceeds vertical corridor or approved speed range.";continue
            # Keep endpoints and every stroke/transition boundary in the
            # exact ATX scan. All dense samples are preserved for AT2/AT4.
            p=np.asarray(route["phases"])
            boundaries=np.flatnonzero(p[1:]!=p[:-1])
            route["control_indices"]=np.unique(np.r_[route["control_indices"],0,len(t)-1,boundaries,boundaries+1]).astype(int)
            stroke_starts=[max(0,int(np.flatnonzero(p==name)[0])-1) for name in dict.fromkeys(p) if name.startswith("stroke_")]
            # Compute actual workpiece displacement from the immutable clock,
            # not merely the nominal CAD strip width.
            pitches=v*np.diff(t[np.asarray(stroke_starts,int)])
            route.update(vertical_strokes=count,conveyor_actual_start_spacing_mm=pitches,
                         conveyor_alignment_shift_mm=float((route["nozzle_mm"][0]-reference)@axis),
                         conveyor_ready=True,conveyor_config=cfg,conveyor_status="Checked moving CAD guide; robot feasibility pending.",
                         conveyor_reference_mm=reference,conveyor_entry_is_left=bool(axis@view.horizontal<0),
                         conveyor_clock_s=t,conveyor_drift_mm=drift,
                         conveyor_strip_pitch_mm=dx,conveyor_speed_mm_s=speed,
                         visible_face_ids=ids,camera_scope=True)
            covered=np.zeros(len(pts),bool)
            for nozzle,aim in zip(route["nozzle_mm"],route["direction"]):
                hit=cone_hit_indices(nozzle,aim,pts,fids,normals,tree,covered,tangent,axial,
                    axial*math.sqrt(1+tangent*tangent),surface,cancel)
                covered[hit]=True
                if covered.all():break
            score=float(weights[covered].sum())
            if covered.all():return route
            if best is None or score>best[0]:best=(score,route)
    if best is not None:return best[1]
    partial=_partial(fallback,tri,labels,normals,view,surface,profile,spacing,event,cfg,selected,reference,ids,reason)
    if partial is not None:
        annotate(partial)
        if partial["vertical_full_range"]:return partial
    return failure(reason)


def _partial(tracks,tri,labels,normals,view,surface,profile,spacing,event,cfg,selected,reference,ids,reason):
    """Probe CAD-valid pieces at their individual conveyor arrivals.

    No gap is filled, no independent segment is called a connected motion,
    and none of these fragments may be applied as a job.
    """
    from core.visible_side import _preview_fragments
    axis=np.asarray(cfg["axis"]);v=cfg["conveyor_mm_s"]
    def cancel():
        if event.is_set():raise RuntimeError("Conveyor fragment generation cancelled.")
    pieces=[]
    for run in tracks:
        # The nominal helper checks full-gun geometry at knots and between
        # knots, subdividing only a failed run into valid pieces.
        g=_preview_fragments([run],tri,labels,normals,selected,view,surface,profile,min(spacing,2.5),cancel)
        if g is None:continue
        split=np.r_[g["break_before"],len(g["nozzle_mm"])]
        for a,b in zip(split,split[1:]):
            if b-a<2:continue
            part={k:g[k][a:b] for k in ("nozzle_mm","direction","quat_xyzw","spray_on","impact_mm","impact_faces")}
            result=_clock(part,axis,v,cfg["maximum"])
            if result is None:continue
            t,drift=result
            if np.max(abs(drift))>cfg["corridor_mm"]+1e-8:continue
            part["clock"]=t;part["drift"]=drift
            part["control_indices"]=np.unique(np.r_[0,g["control_indices"][(g["control_indices"]>=a)&(g["control_indices"]<b)]-a,b-a-1]).astype(int)
            pieces.append(part)
    if not pieces:return None
    # One common longitudinal reference for the entire set. Each fragment
    # is evaluated at the corresponding arrival; overlapping or missing
    # transfer intervals remain explicitly unplanned.
    pieces.sort(key=lambda p:-float(p["nozzle_mm"][0]@axis))
    anchor=float(pieces[0]["nozzle_mm"][0]@axis)
    keys=("nozzle_mm","direction","quat_xyzw","spray_on","impact_mm","impact_faces")
    route={k:np.concatenate([p[k] for p in pieces]) for k in keys}
    offset=0;breaks=[];controls=[];phases=[];clock=[];drifts=[]
    for i,p in enumerate(pieces):
        breaks.append(offset);controls.extend((p["control_indices"]+offset).tolist())
        phases.extend([f"stroke_{i+1}"]*len(p["nozzle_mm"]))
        clock.extend((p["clock"]+(anchor-float(p["nozzle_mm"][0]@axis))/v).tolist())
        drifts.extend(p["drift"].tolist());offset+=len(p["nozzle_mm"])
    route.update(kind="visible_side",surface_id=min(selected),surface_ids=sorted(selected),control_indices=np.asarray(controls),
        break_before=np.asarray(breaks),phases=phases,vertical_strokes=len(pieces),shared_transitions=[],
        continuous=False,preview_only=True,gun_checked=True,gun_samples=0,visible_face_ids=ids,camera_scope=True,
        conveyor_ready=False,conveyor_partial=True,conveyor_config=cfg,conveyor_clock_s=np.asarray(clock),
        conveyor_drift_mm=np.asarray(drifts),conveyor_reference_mm=reference,
        conveyor_status=reason+"; independently timed, CAD-checked vertical fragments retained for ATX. Transfers and full coverage unverified.",
        generation_warning="Disconnected fragments only; no executable path.")
    return route


def vertical_summary(guide):
    target=guide["vertical_target_range_mm"];actual=guide["vertical_generated_range_mm"]
    return (f"ATX vertical target {target[1]-target[0]:.2f} mm · generated {actual[1]-actual[0]:.2f} mm · "
            f"longest stroke {guide['vertical_generated_max_stroke_mm']:.2f}/{guide['vertical_reference_max_stroke_mm']:.2f} mm "
            f"(generated/reference) · {'full range within sampling resolution' if guide['vertical_full_range'] else 'partial vertical range; review required'}.")


def diagnostics(guide,poses,passed,checked):
    """Independent geometry and moving-pose evidence; never motion authority."""
    strokes=[];motion_hits=[]
    phase_hits=guide.get("_conveyor_phase_hits",{})
    weights=guide.get("_conveyor_witness_weights")
    area=guide.get("_conveyor_target_area")
    for name in dict.fromkeys(guide["phases"]):
        dense=np.flatnonzero(np.asarray(guide["phases"])==name)
        # A deduplicated shared start knot belongs to the preceding phase.
        members=[p["pose_id"] for p in poses if p["special_phase"]==name or (p["special_point_index"]==dense[0]-1 and dense[0] not in guide.get("break_before",[]))]
        if not members:continue
        n=len(members);ok=sum(i in passed for i in members);tested=sum(i in checked for i in members)
        hit=phase_hits.get(name)
        if hit is not None and ok==n:motion_hits.append(hit)
        if name.startswith("stroke_"):
            strokes.append(dict(stroke=name,passed=ok,total=n,checked=tested,pose_percent=100.*ok/n,
                sampled_target_coverage_percent=None if hit is None else 100.*float(weights[hit].sum())/area))
    n=len(poses);ok=len(passed)
    coverage=guide.get("coverage_percent")
    moving=bool(guide.get("conveyor_ready") or guide.get("conveyor_partial"))
    candidate_coverage=(100.*float(weights[np.unique(np.concatenate(motion_hits))].sum())/area
                        if motion_hits else 0. if moving else None)
    return dict(geometry_percent=coverage,spray_geometry_percent=100. if moving else None,
                pose_checked_coverage_percent=candidate_coverage,
                moving_geometry= moving,
                all_samples_covered=bool(guide.get("all_samples_covered")),
                vertical_status=vertical_summary(guide),
                pose_percent=100.*ok/n if n else 0.,checked=len(checked),total=n,strokes=strokes,
                actual_paintable_percent=None,continuous_motion_certified=False)


def select(catalogue,guide,poses,window):
    """Rank a start X, not a common stationary intersection or invented band."""
    grid=np.asarray(catalogue["world_x_m"],float)
    source=[p for p in poses if p["group_id"]==guide["group_id"]]
    ids={p["pose_id"] for p in source}
    stations={s["index"]:s for s in catalogue["stations"]}
    lo,hi=window if window is not None else (0,len(grid)-1)
    duration=float(np.max(guide["conveyor_clock_s"])) if "conveyor_clock_s" in guide else 0.
    travel=duration*guide["conveyor_config"]["conveyor_mm_s"]/1000.
    eligible=[i for i in (range(lo,hi+1) if window is None else [lo]) if grid[i]+travel<=grid[hi]+1e-9]
    def evidence(i):
        s=stations.get(i,{})
        good={poses[r["pose_index"]]["pose_id"] for r in s.get("solutions",[])
              if "actual_world_x_m" in r
              and abs(float(r["actual_world_x_m"])-float(grid[i])-float(poses[r["pose_index"]].get("conveyor_offset_m",-1.)))<=1e-9}&ids
        tested={poses[j]["pose_id"] for j in s.get("checked_ids",[])}&ids
        return good,tested
    i=max(eligible,key=lambda j:(len(evidence(j)[0]),len(evidence(j)[1]),-j)) if eligible else lo
    passed,checked=evidence(i)
    report=diagnostics(guide,source,passed,checked)
    start=float(grid[i]);end=start+travel
    route=dict(group=guide["group_id"],start_x_m=start,end_x_m=end,
        explicit_window=window is not None,total=len(source),poses=source,source_poses=source,
        covered_pose_ids=sorted(passed),uncovered_pose_ids=sorted(ids-passed),
        uncovered_surface_ids=sorted(set(p["surface_id"] for p in source if p["pose_id"] not in passed)),
        surface_methods={str(p):"visible_side" for p in guide["surface_ids"]},
        _special_guide=guide,conveyor_side_report=report,
        surface_pose_coverage=[dict(surface_id=p,retained=sum(a["surface_id"]==p and a["pose_id"] in passed for a in source),
                                    total=sum(a["surface_id"]==p for a in source)) for p in guide["surface_ids"]])
    # Footprint coverage is reported, not an admission criterion.
    full=(bool(eligible) and guide.get("conveyor_ready") and guide.get("continuous")
          and guide.get("vertical_full_range",False) and passed==ids and bool(ids))
    if full:return route,None
    route["preview_only"]=True
    reason=summary(report)+(" · "+guide["conveyor_status"] if not guide.get("conveyor_ready") else "")
    if not eligible:reason+=" · Fixed conveyor cycle does not fit selected X window."
    return None,dict(group=guide["group_id"],reason=reason,preview_route=route)


def summary(r):
    geometry=r["geometry_percent"]
    spray=r["spray_geometry_percent"]
    scope="Moving CAD" if r.get("moving_geometry") else "Nominal CAD (no moving path)"
    spray_text="not evaluated on moving path" if spray is None else f"{spray:.1f}% checked guide knots (CAD gun/standoff/aim)"
    area=r.get("pose_checked_coverage_percent")
    area_text="not evaluated" if area is None else f"{area:.2f}% (sampled footprint of fully pose-checked phases; not motion-certified)"
    level="full" if r.get("all_samples_covered") else "partial"
    return (f"{r.get('vertical_status','')} {scope} coverage {geometry:.2f}% ({level}; informational only) · Spray geometry {spray_text} · "
            f"Moving IK/collision controls {r['pose_percent']:.2f}% ({r['checked']}/{r['total']} tested) · "
            f"Pose-checked coverage {area_text} · Continuous robot motion and actual paintable coverage not certified (AT2/AT4 required).")


def stroke_details(r):
    return "\n".join(
        f"{s['stroke'].replace('_',' ').title()}: {s['passed']}/{s['total']} passed ({s['pose_percent']:.1f}%) · {s['checked']} tested"
        + (f" · {s['sampled_target_coverage_percent']:.1f}% of selected target area" if s.get("sampled_target_coverage_percent") is not None else "")
        for s in r["strokes"])
