"""Complete nominal surface-target design, before any CAD/robot feasibility filter.

These are independent proposals only. They must never be materialized directly
as a spray trajectory or treated as measured coating coverage.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def _spray_ray_reaches_target(surface, nozzle_point, target_point, target_face,
                              labels, *, active=True):
    """Return whether the first CAD hit along an active spray ray is its target."""
    if not active:
        return True
    if int(target_face) < 0 or int(target_face) >= len(labels):
        return False
    nozzle = np.asarray(nozzle_point, dtype=float)
    target = np.asarray(target_point, dtype=float)
    ray = target - nozzle
    length = float(np.linalg.norm(ray))
    if length <= 1e-12:
        return False
    epsilon = max(4 * surface.tol, 1e-4)
    hit = surface.first_hit(nozzle, target + (ray / length) * epsilon)
    if hit is None:
        return False
    hit_point, hit_face = hit
    same_patch = (0 <= int(hit_face) < len(labels)
                  and labels[int(hit_face)] == labels[int(target_face)])
    reaches_target = np.linalg.norm(hit_point - target) <= max(4 * surface.tol, 0.05)
    return bool(same_patch and reaches_target)


def footprint_cover(points, normals, patch_ids, weights, cell_bounds, distance, radius,
                    pitch, cancel_event, progress_callback):
    """Conservative, spatially indexed nominal spray-cover selection.

    Every original subtriangle receives a witness-to-waypoint assignment.
    The configured overlap is represented by a smaller coverage core,
    bounded by the triangular-grid covering radius pitch/sqrt(3).
    The full nominal cone is larger.
    No credit across different selected patches or opposing surface normals.
    This is a geometric design, not a visibility or collision certificate.
    """
    from scipy.spatial import cKDTree
    from core.standard_waypoints import progress_event
    n=len(points)
    owner=np.full(n,-1,dtype=np.int64)
    chosen=[]
    core_radius=min(radius,pitch/math.sqrt(3.))
    tangent=core_radius/distance
    # Avoid borrowing behind or far in front of a nearby parallel surface.
    axial_band=min(core_radius,distance*.1)
    search_radius=math.hypot(core_radius*(1+axial_band/distance),axial_band)+1e-8
    cosine=math.cos(math.radians(15.))
    for patch in np.unique(patch_ids):
        ids=np.flatnonzero(patch_ids==patch)
        p=points[ids]
        normal=normals[ids]
        tree=cKDTree(p)
        def covered_by(i):
            near=np.asarray(tree.query_ball_point(p[i],search_radius),int)
            delta=p[near]-p[i]
            h=np.einsum("ij,j->i",delta,normal[i])
            radial=np.sqrt(np.maximum(0.,np.einsum("ij,ij->i",delta,delta)-h*h))
            b=cell_bounds[ids[near]]
            # A subtriangle lies inside its centroid ball of radius b.
            # The complete ball fits within the reduced conical footprint
            # if radial+b <= (axial-b)*tan(core half angle).
            depth=distance-h
            alignment=np.einsum("ij,j->i",normal[near],normal[i])
            ok=((alignment>=cosine-1e-10)
                & (abs(h)+b<=axial_band+1e-8)
                & (depth>b)
                & (radial+b<=(depth-b)*tangent+1e-8))
            # On its own CAD facet the centroid cell is planar and has
            # no depth variation. This is the exact nominal in-plane bound.
            same=((alignment>=1-1e-10)
                  & (abs(h)<=1e-8) & (radial+b<=core_radius+1e-8))
            return near[ok|same]
        # Deterministic spatial order. A local area-weighted centre proposal
        # reduces edge-biased greedy placement without an all-pairs matrix.
        order=np.lexsort((p[:,2],p[:,1],p[:,0]))
        for seed in order:
            if owner[ids[seed]]>=0:continue
            if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
            covered=covered_by(seed)
            if seed not in covered:
                raise RuntimeError("Nominal spray footprint does not contain its own witness cell.")
            new=covered[owner[ids[covered]]<0]
            center=np.average(p[new],axis=0,weights=weights[ids[new]])
            _,candidate=tree.query(center)
            candidate=int(candidate)
            if candidate!=seed:
                proposal=covered_by(candidate)
                proposed=proposal[owner[ids[proposal]]<0]
                if seed in proposal and weights[ids[proposed]].sum()>weights[ids[new]].sum()+1e-12:
                    seed=candidate;new=proposed
            owner[ids[new]]=len(chosen)
            chosen.append(int(ids[seed]))
        progress_event(progress_callback,"geometry",f"Surface {int(patch)}: {len(ids):,} coverage witnesses retained; {len(chosen):,} nominal waypoints selected so far.")
    if np.any(owner<0):raise RuntimeError("Footprint optimization left uncovered target witnesses.")
    return np.asarray(chosen,dtype=int),owner,core_radius


def planar_circle_targets(vertices, faces, labels, target, cross, areas, points, ids,
                          cell_bounds, distance, radius, pitch, spacing, groups, methods,
                          cancel_event, progress_callback):
    """Use ATX's planar ring recognition, clipping and sparse controls.

    Credit only selected CAD witness cells within the swept nominal footprint
    of an actual clipped guide. No solver, clearance or visibility screening.
    """
    from scipy.spatial import cKDTree
    from core.standard_spray_patterns import circular_pattern,circular_pass_levels,circular_segments,orient_circle_chain
    from core.standard_waypoints import _chains,_axis,progress_event
    from core.standard_drafts import control_indices
    from core.trajectory_x_pose import standard_controls
    owner=np.full(len(points),-1,int)
    stroke_owner=np.full(len(points),-1,int)
    controls=[]; paths=[]
    norms=2*areas
    tol=max(float(np.linalg.norm(np.ptp(vertices,axis=0)))*1e-9,1e-7)
    tri=vertices[faces]
    def cancel():
        if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    for patch in sorted(groups):
        cancel()
        if methods.get(patch,"auto") not in ("auto","circular"):continue
        face_ids=np.flatnonzero(target&(labels==patch)&(norms>0))
        if len(face_ids)<3:continue
        parent=np.flatnonzero((labels==patch)&(norms>tol**2))
        if not len(parent):continue
        pattern=circular_pattern(vertices,faces,face_ids,cross,norms,parent)
        if pattern is None or pattern["kind"]!="planar_circle":continue
        normal=pattern["normal"]
        # The exact 90° nominal preview permits a shared normal only for a
        # genuinely coplanar face. Curved/slightly warped shapes use the
        # per-face footprint fallback instead of claiming perpendicularity.
        if (np.max(np.linalg.norm(cross[face_ids]/norms[face_ids,None]-normal,axis=1))>1e-8
                or np.max(abs((vertices[np.unique(faces[face_ids])]-pattern["plane_origin"])@normal))>tol):
            continue
        witnesses=np.flatnonzero(labels[ids]==patch)
        if not len(witnesses):continue
        lo,hi=float(pattern["lo"].min()),float(pattern["hi"].max())
        # Same ATX radial pass policy, with a small extra reserve for the
        # complete subtriangle cells rather than just their centroids.
        reserve=float(cell_bounds[witnesses].max())+.1
        effective=max(radius*.5,radius-reserve)
        levels=circular_pass_levels(lo,hi,2*effective,pitch)
        if len(levels)>30000:raise ValueError("Circular preview pass budget exceeded.")
        reference=None
        quat=Rotation.from_matrix(_axis(normal)).as_quat()
        before=len(paths)
        for level in levels:
            cancel()
            if level<=tol:continue
            segments=circular_segments(pattern,tri,face_ids,float(level),spacing,tol,cancel)
            for chain in _chains(segments,tol*8):
                cancel()
                if not chain or all(k<0 for _,_,k in chain):continue
                chain=orient_circle_chain(chain,pattern,reference,tol*8)
                xyz=np.asarray([a for a,_,_ in chain]+[chain[-1][1]])
                if len(xyz)<2:continue
                # Keep true CAD anchors at void boundaries, but no pose is
                # emitted for an unbacked hole-plane sample.
                real_faces=[]
                for j in range(len(xyz)):
                    incident=[chain[k][2] for k in (j-1,j) if 0<=k<len(chain)]
                    real_faces.append(next((k for k in incident if k>=0),-1))
                dense=[dict(surface=p,nozzle=p+distance*normal,normal=normal,quat=quat,face=face)
                       for p,face in zip(xyz,real_faces)]
                stroke=dict(patch_id=patch,points=dense,control_indices=control_indices(dense,spacing,2*radius))
                anchor=standard_controls(dict(strokes=[stroke]),groups)
                if len(anchor)<2:continue
                pending=witnesses[owner[witnesses]<0]
                if not len(pending):break
                # Nearest actual dense guide vertex is a conservative upper
                # bound on distance to the swept path. Include the whole
                # witness subtriangle ball in the configured physical cone.
                dist,_=cKDTree(xyz).query(points[pending])
                hit=pending[dist+cell_bounds[pending]<=radius+1e-8]
                if not len(hit):continue
                start=len(controls)
                controls.extend(anchor)
                _,nearest=cKDTree([a["surface_mm"] for a in anchor]).query(points[hit])
                owner[hit]=start+nearest
                stroke_owner[hit]=len(paths)
                paths.append(dict(surface_id=int(patch),group_id=groups[patch],radius_mm=float(level),
                    surface_mm=xyz,nozzle_mm=xyz+distance*normal,
                    control_indices=list(range(start,len(controls))),closed=bool(np.linalg.norm(xyz[0]-xyz[-1])<=tol*8)))
                reference=xyz[-1]
        if len(paths)>before:
            remaining=int(np.count_nonzero(owner[witnesses]<0))
            progress_event(progress_callback,"geometry",f"Surface {patch}: {len(paths)-before} ATX circular guide(s); {remaining:,} residual coverage samples for footprint repair.")
    return controls,paths,owner,stroke_owner


def build_standard_target_preview(vertices, faces, labels, allowed, selected, profile,
                                  spacing, cancel_event, *, surface_groups,
                                  progress_callback=lambda _:None, sample_budget=1_000_000,methods=None,hole_entry_views=None,side_view=None,side_conveyor=None,connect_side_paths=False,standard_side_pattern=None):
    from core.fast_paint_coverage import _triangle_samples
    from core.standard_waypoints import validate_surface_groups,progress_event
    from core.compute_backend import get_backend

    v=np.asarray(vertices,float)
    f=np.asarray(faces,int)
    labels=np.asarray(labels,int)
    allowed=np.asarray(allowed,bool)
    selected=sorted(set(map(int,selected)))
    groups=validate_surface_groups(selected,surface_groups)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v)
            or labels.shape!=(len(f),) or allowed.shape!=(len(f),)):
        raise ValueError("Invalid CAD mesh or robot painting areas.")
    target=allowed & np.isin(labels,selected)
    if not target.any() or set(selected)!=set(map(int,labels[target])):
        raise ValueError("Select only surfaces assigned to this robot.")
    d=float(profile["standoff_mm"])
    cone=float(profile["spray_cone_angle_deg"])
    overlap=float(profile["overlap_percent"])
    spacing=float(spacing)
    if not (all(map(math.isfinite,(d,cone,overlap,spacing))) and d>=50.
            and 0<cone<150 and 0<=overlap<100 and spacing>0):
        raise ValueError("Invalid nominal spray distance, angle, overlap or spacing.")
    methods={int(k):("visible_side" if value=="side_surface" else value) for k,value in (methods or {}).items()}
    from core.standard_special_patterns import SPECIAL_METHODS,FLANGE_METHODS,design_special_guides,sample_special_coverage,flange_guide,_interpolate_checks,make_spray_check
    special_paths=[]; special_patches=set(); special_surface=None
    # Visible-side work is deliberately a point-target preview first.
    # Do not invoke the legacy side-stroke/turn generator at this stage.
    side_patch_ids={q for q in selected if methods.get(q)=="visible_side"}
    from core.side_scope import INSPECTION_ONLY
    if INSPECTION_ONLY and standard_side_pattern=="auto_side" and side_patch_ids:
        from core.side_scope import analyse
        return analyse(v,f,labels,allowed,selected,methods,profile,side_view,cancel_event,
                       progress_callback,min(sample_budget,250000),product=(side_conveyor or {}).get("product_frame"))
    other_special=[q for q in selected if methods.get(q) in SPECIAL_METHODS
                   and methods.get(q)!="visible_side"]
    if other_special:
        other_methods={q:methods[q] for q in other_special}
        other_groups={q:groups[q] for q in other_special}
        special_paths,special_patches,other_groups,special_surface=design_special_guides(
            v,f,labels,allowed,other_special,other_methods,other_groups,profile,spacing,
            cancel_event,progress_callback,hole_entry_views=hole_entry_views,
            side_view=None,side_conveyor=None,side_preview_only=True)
        groups.update(other_groups)
        selected=sorted(groups)
        target=allowed & np.isin(labels,selected)
    radius=d*math.tan(math.radians(cone/2))
    pitch=2*radius*(1-overlap/100)
    # Retain fine coverage witnesses independently of nozzle count. A smaller
    # overlap core ensures the planned centre spacing responds to overlap.
    core_radius=min(radius,pitch/math.sqrt(3.))
    resolution=min(spacing,core_radius/2)
    backend=get_backend()
    before=backend.gpu_calls
    nominal_patches={q for route in special_paths if route.get("geometry_only") for q in route["surface_ids"]}
    coverage_target=target & ~np.isin(labels,list(nominal_patches))
    if coverage_target.any():
        progress_event(progress_callback,"geometry","Generating CAD coverage witnesses for surface-matched methods (no robot screening).")
        p,ids,weights,cross,areas=_triangle_samples(v,f,coverage_target,resolution,cancel_event,
            max(int(sample_budget),int(coverage_target.sum())),backend=backend)
    else:
        # Hole-only drawings do not generate a CAD coverage quadrature at all.
        from core.standard_special_patterns import _mesh_geometry
        cross,norms=_mesh_geometry(v,f);areas=norms/2
        p=np.empty((0,3));ids=np.empty(0,int);weights=np.empty(0)
    if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    side_ids=set(side_patch_ids)
    side_collision_surface=None
    if side_ids:
        from core.fast_paint_coverage import VTKSurface
        from core.visible_side import CameraView
        camera_surface=special_surface or VTKSurface(v,f,profile,1.,solid_gun=True)
        side_collision_surface=camera_surface
        camera=CameraView(side_view,v,camera_surface)
        is_side=np.isin(labels[ids],list(side_ids))
        keep=np.ones(len(ids),bool)
        def stop():
            if cancel_event.is_set():raise RuntimeError("Side surface preview cancelled.")
        keep[is_side]=camera.mask(p[is_side],cross[ids[is_side]]/(2*areas[ids[is_side],None]),stop)
        p,ids,weights=p[keep],ids[keep],weights[keep]
        # A partly visible triangle contributes only its visible quadrature.
        visible_cells=np.unique(ids[np.isin(labels[ids],list(side_ids))])
        target=target & (~np.isin(labels,list(side_ids))|np.isin(np.arange(len(f)),visible_cells))
        coverage_target=coverage_target & target
    witness_normal=cross[ids]/(2*areas[ids,None])
    tris=v[f]
    longest=np.max(np.stack([np.linalg.norm(tris[:,a]-tris[:,b],axis=1)
                            for a,b in ((0,1),(1,2),(2,0))]),axis=0)
    # Centroid-to-vertex distance <= 2/3 of longest subtriangle edge.
    cell_bounds=(2./3.)*longest[ids]/np.maximum(1.,np.ceil(longest[ids]/resolution))
    normal_groups={key:value for key,value in groups.items() if key not in special_patches}
    circle_controls,circle_paths,owner,stroke_owner=planar_circle_targets(
        v,f,labels,target,cross,areas,p,ids,cell_bounds,d,radius,pitch,spacing,normal_groups,
        methods,cancel_event,progress_callback)
    special_controls=[]
    if special_paths:
        from scipy.spatial import cKDTree
        norms=2*areas
        for route_index,route in enumerate(special_paths):
            geometry_only=bool(route.get("geometry_only"))
            hit=np.empty(0,dtype=int) if geometry_only else sample_special_coverage(route,special_surface,p,ids,cross,norms,labels,profile,cancel_event,backend)
            eligible=np.flatnonzero(np.isin(labels[ids],route["surface_ids"]))
            # Increase circular pass density only. Never insert scattered
            # points or separate side strokes into the integrated operation.
            if route["kind"] in FLANGE_METHODS and len(hit)<len(eligible):
                best=route
                spray_check=make_spray_check(v,f,labels,allowed,route["surface_ids"],profile,special_surface,route["kind"])
                for scale in (.75,.5,.35):
                    candidate=flange_guide(route["_flange_fit"],route["surface_id"],d,2*radius,
                        pitch*scale,spacing,cancel_event,side_tilt_deg=route["side_tilt_deg"],kind=route["kind"])
                    ok,num=_interpolate_checks(candidate,special_surface,cancel_event,spatial=min(spacing,2.5),spray_check=spray_check)
                    if not ok:continue
                    proposed=sample_special_coverage(candidate,special_surface,p,ids,cross,norms,labels,profile,cancel_event,backend)
                    if weights[proposed].sum()>weights[hit].sum()+1e-10:
                        best=candidate;best["gun_samples"]=num;hit=proposed
                    if len(hit)==len(eligible):break
                route=best;special_paths[route_index]=route
            route.pop("_flange_fit",None)
            route["coverage_percent"]=None if geometry_only else 100*float(weights[hit].sum())/float(weights[eligible].sum())
            route["all_samples_covered"]=not geometry_only and len(hit)==len(eligible)
            route["coverage_samples"]=None if geometry_only else len(eligible)
            route["uncovered_samples"]=None if geometry_only else len(eligible)-len(hit)
            if route.get("conveyor_ready") or route.get("conveyor_partial"):
                # Reuse the exact CAD cone test per stroke/transition. This
                # gives union coverage of fully pose-checked phases, not an
                # inferred area from the number of IK poses that pass.
                phases=np.asarray(route["phases"])
                phase_hits={}
                for phase in dict.fromkeys(phases):
                    inds=np.flatnonzero(phases==phase)
                    local=dict(route,**{k:route[k][inds] for k in ("nozzle_mm","direction","spray_on")})
                    phase_hits[phase]=sample_special_coverage(local,special_surface,p,ids,cross,norms,labels,profile,cancel_event,backend)
                route["_conveyor_phase_hits"]=phase_hits
                route["_conveyor_witness_weights"]=weights
                route["_conveyor_target_area"]=float(weights[eligible].sum())
            indices=route["control_indices"]
            base=len(circle_controls)+len(special_controls)
            # Real hits only: spray-off and true void controls have face -1.
            for i in indices:
                nozzle=route["nozzle_mm"][i]; direction=route["direction"][i]
                active=route["spray_on"][i]
                actual=special_surface.first_hit(nozzle,nozzle+(d+.5)*direction) if active and not geometry_only else None
                face=-1
                target_point=nozzle+d*direction
                if route["kind"]=="visible_side":
                    target_point,face=route["impact_mm"][i],int(route["impact_faces"][i])
                elif actual is not None and int(actual[1])>=0 and allowed[int(actual[1])] and labels[int(actual[1])] in route["surface_ids"]:
                    target_point,face=np.asarray(actual[0]),int(actual[1])
                special_controls.append(dict(nozzle_mm=nozzle,surface_mm=target_point,face=face,
                    # Geometry-only bore samples and unobstructed flange openings
                    # define motion without claiming a direct CAD impact.
                    motion_only=geometry_only or (route["kind"] in FLANGE_METHODS and actual is None),
                    normal=-direction,quat_xyzw=route["quat_xyzw"][i],
                    surface_id=int(labels[face]) if face>=0 else route["surface_id"],spray_on=active))
            # Ownership is bookkeeping by nearest active control; the actual
            # evidence is the sampled, visible swept cone above.
            active_indices=np.flatnonzero(route["spray_on"][indices])
            if len(hit):
                _,near=cKDTree(route["nozzle_mm"][indices[active_indices]]).query(p[hit])
                owner[hit]=base+active_indices[near]
                stroke_owner[hit]=len(circle_paths)+route_index
            if geometry_only:
                progress_event(progress_callback,"geometry",f"Hole {route['surface_id']}: gun-checked guide drawn; coating coverage not evaluated.")
            else:
                progress_event(progress_callback,"geometry",
                    f"{route['kind'].title()} {route['surface_id']}: {route['coverage_percent']:.2f}% sampled CAD coverage; {route['uncovered_samples']:,} uncovered samples."
                    + (" Coverage is informational; generated waypoints retained." if route["kind"]=="visible_side" else ""))
    remaining=np.flatnonzero((owner<0)&~np.isin(labels[ids],list(special_patches)))
    chosen=np.empty(0,dtype=int)
    if len(remaining):
        chosen_local,local_owner,core_radius=footprint_cover(p[remaining],witness_normal[remaining],
            labels[ids[remaining]],weights[remaining],cell_bounds[remaining],d,radius,pitch,cancel_event,progress_callback)
        chosen=remaining[chosen_local]
        owner[remaining]=len(circle_controls)+len(special_controls)+local_owner
    if not len(chosen) and not circle_controls and not special_controls:raise RuntimeError("No nominal target waypoint selected.")
    normal=witness_normal[chosen]
    surface=p[chosen]
    nozzle=surface+d*normal
    gun_collision_removed=0
    gun_standoff_adjusted=0
    spray_ray_removed=0
    gun_standoff_extra_mm=np.zeros(len(chosen),dtype=float)
    if len(chosen):
        # One shared CAD locator/envelope serves both body-clearance and
        # spray-axis checks. Validate each candidate once, rather than
        # running a second ray pass over the same waypoint set.
        from core.fast_paint_coverage import VTKSurface
        gun_collision_surface=side_collision_surface or VTKSurface(v,f,profile,1.,solid_gun=True)
        keep=np.ones(len(chosen),dtype=bool)
        base_control=len(circle_controls)+len(special_controls)

        for local_index in range(len(chosen)):
            if cancel_event.is_set():
                raise RuntimeError("Standard waypoint preview cancelled.")

            axis=-normal[local_index]
            candidate_nozzle=nozzle[local_index]
            extra_mm=0
            clear=not gun_collision_surface.collides(candidate_nozzle,axis)

            # Preserve the original impact and spray direction. Only retract
            # along the same normal, in 10 mm increments, up to +100 mm.
            if not clear:
                for extra_mm in range(10,101,10):
                    if cancel_event.is_set():
                        raise RuntimeError("Standard waypoint preview cancelled.")
                    candidate_nozzle=surface[local_index]+(d+extra_mm)*normal[local_index]
                    if not gun_collision_surface.collides(candidate_nozzle,axis):
                        clear=True
                        break

            if not clear:
                keep[local_index]=False
                gun_collision_removed+=1
                continue

            # The spray-axis ray must intersect the intended target patch at
            # the original impact point as its first CAD hit. Extend slightly
            # INTO the surface so a valid endpoint is not left outside CAD.
            expected_face = int(ids[chosen[local_index]])
            if not _spray_ray_reaches_target(
                    gun_collision_surface, candidate_nozzle,
                    surface[local_index], expected_face, labels):
                keep[local_index] = False
                spray_ray_removed += 1
                continue

            if extra_mm:
                nozzle[local_index]=candidate_nozzle
                gun_standoff_extra_mm[local_index]=float(extra_mm)
                gun_standoff_adjusted+=1

        removed=~keep
        if removed.any():
            # Compact residual-control ownership as well as the point arrays.
            # Otherwise a removed middle waypoint leaves stale owner indices
            # beyond the shortened nozzle array and corrupts per-waypoint area.
            old_count=len(keep)
            old_local=np.arange(old_count)
            new_local=np.full(old_count,-1,dtype=int)
            new_local[keep]=np.arange(int(np.count_nonzero(keep)))
            owned=(owner>=base_control)&(owner<base_control+old_count)
            owner_local=owner[owned]-base_control
            remapped=new_local[owner_local]
            owner[owned]=np.where(remapped>=0,base_control+np.maximum(remapped,0),-1)

            chosen=chosen[keep]
            normal=normal[keep]
            surface=surface[keep]
            nozzle=nozzle[keep]
            gun_standoff_extra_mm=gun_standoff_extra_mm[keep]

        progress_event(progress_callback,"geometry",
            f"Sprayer validation: {gun_standoff_adjusted:,} waypoints retracted in 10 mm steps (maximum +100 mm); "
            f"{gun_collision_removed:,} unrecoverable body collisions and {spray_ray_removed:,} blocked spray rays removed; "
            f"{len(chosen):,} retained.")
    # Apply one shared first-hit test to circular and special guide controls.
    # Ownership indices use the canonical order: circle, special, footprint.
    guide_ray_removed=0
    if circle_controls or special_controls:
        ray_surface = locals().get("gun_collision_surface") or side_collision_surface
        if ray_surface is None:
            from core.fast_paint_coverage import VTKSurface
            ray_surface = VTKSurface(v, f, profile, 1., solid_gun=True)

        old_circle_count = len(circle_controls)
        old_special_count = len(special_controls)
        circle_keep = np.asarray([
            _spray_ray_reaches_target(
                ray_surface, control["nozzle_mm"], control["surface_mm"],
                control["face"], labels)
            for control in circle_controls
        ], dtype=bool)
        special_keep = np.asarray([
            _spray_ray_reaches_target(
                ray_surface, control["nozzle_mm"], control["surface_mm"],
                control["face"], labels, active=control["spray_on"] and not control["motion_only"])
            for control in special_controls
        ], dtype=bool)

        guide_ray_removed = int((~circle_keep).sum() + (~special_keep).sum())
        if guide_ray_removed:
            # Re-index every owner after removing guide controls. This keeps
            # coverage weights aligned with the final [circle, special,
            # footprint] waypoint array, including removals in the middle.
            footprint_count = len(chosen)
            old_total = old_circle_count + old_special_count + footprint_count
            remap = np.full(old_total, -1, dtype=int)
            next_index = 0
            circle_old_indices = np.flatnonzero(circle_keep)
            remap[circle_old_indices] = np.arange(
                next_index, next_index + len(circle_old_indices))
            next_index += len(circle_old_indices)
            special_start = old_circle_count
            special_old_indices = np.flatnonzero(special_keep)
            remap[special_start + special_old_indices] = np.arange(
                next_index, next_index + len(special_old_indices))
            next_index += int(special_keep.sum())
            remap[old_circle_count + old_special_count:] = np.arange(
                next_index, next_index + footprint_count)

            valid_owner = (owner >= 0) & (owner < old_total)
            owner[~valid_owner] = -1
            owner[valid_owner] = remap[owner[valid_owner]]
            circle_controls = [c for c, keep in zip(circle_controls, circle_keep) if keep]
            special_controls = [c for c, keep in zip(special_controls, special_keep) if keep]

    spray_ray_removed += guide_ray_removed
    if guide_ray_removed:
        progress_event(progress_callback,"geometry",
            f"Guide spray visibility: {guide_ray_removed:,} circular/special waypoints removed because another CAD surface blocked the spray ray.")

    # Build a proper right-handed tool frame with +Z pointing toward CAD.
    z=-normal
    ref=np.eye(3)[np.argmin(abs(z),axis=1)]
    x=ref-z*np.einsum("ij,ij->i",ref,z)[:,None]
    x/=np.linalg.norm(x,axis=1)[:,None]
    y=np.cross(z,x)
    quat=Rotation.from_matrix(np.stack((x,y,z),axis=2)).as_quat() if len(chosen) else np.empty((0,4))
    face_ids=ids[chosen]
    control_surfaces=labels[face_ids]
    spray_on=np.ones(len(chosen),bool)
    if special_controls:
        special_faces=np.asarray([a["face"] for a in special_controls],int)
        surface=np.vstack(([a["surface_mm"] for a in special_controls],surface))
        nozzle=np.vstack(([a["nozzle_mm"] for a in special_controls],nozzle))
        normal=np.vstack(([a["normal"] for a in special_controls],normal))
        quat=np.vstack(([a["quat_xyzw"] for a in special_controls],quat))
        face_ids=np.r_[special_faces,face_ids]
        control_surfaces=np.r_[[a["surface_id"] for a in special_controls],control_surfaces]
        spray_on=np.r_[[a["spray_on"] for a in special_controls],spray_on]
    if circle_controls:
        circle_faces=np.asarray([a["face"] for a in circle_controls],int)
        surface=np.vstack(([a["surface_mm"] for a in circle_controls],surface))
        nozzle=np.vstack(([a["nozzle_mm"] for a in circle_controls],nozzle))
        normal=np.vstack((cross[circle_faces]/(2*areas[circle_faces,None]),normal))
        quat=np.vstack(([a["quat_xyzw"] for a in circle_controls],quat))
        face_ids=np.r_[circle_faces,face_ids]
        control_surfaces=np.r_[labels[circle_faces],control_surfaces]
        spray_on=np.r_[np.ones(len(circle_faces),bool),spray_on]
    expected=np.flatnonzero(coverage_target&(areas>0))
    distinct=np.setdiff1d(expected,np.unique(ids[owner<0]))
    if not np.array_equal(np.unique(ids),expected):
        raise RuntimeError("Incomplete surface-target design; no preview accepted.")
    if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    area=float(weights.sum()+areas[target & np.isin(labels,list(nominal_patches))].sum())
    progress_event(progress_callback,"geometry",f"{len(p):,} coverage witnesses → {len(nozzle):,} nominal waypoints · {len(distinct):,}/{int(target.sum()):,} selected CAD faces represented (no IK checks).",done=1,total=1)
    progress_callback(f"[STANDARD PREVIEW COMPUTE] active={backend.name}; GPU batches={backend.gpu_calls-before}; {backend.device}")
    result = dict(status="NOMINAL_TARGET_PREVIEW_NOT_EXECUTABLE",executable=False,
        surface_mm=surface,nozzle_mm=nozzle,normal=normal,quat_xyzw=quat,face_ids=face_ids,
        surface_ids=control_surfaces,group_ids=np.array([groups[int(g)] for g in control_surfaces],int),
        spray_on=spray_on,target_valid=face_ids>=0,
        weights_mm2=np.bincount(owner[owner>=0],weights=weights[owner>=0],minlength=len(nozzle)),
        special_paths=special_paths,special_control_count=len(special_controls),
        coverage_complete_evaluation=not any(r.get("geometry_only") for r in special_paths),
        sampled_coverage_percent=None if nominal_patches else 100*float(weights[owner>=0].sum())/area,
        all_samples_covered=not nominal_patches and bool((owner>=0).all()),
        circle_paths=circle_paths,circle_control_count=len(circle_controls),
        footprint_control_count=len(chosen),coverage_stroke_index=stroke_owner,
        coverage_surface_mm=p,coverage_face_ids=ids,coverage_owner_index=owner,
        coverage_weights_mm2=weights,coverage_cell_radius_mm=cell_bounds,
        coverage_sample_count=len(p),selected_mask=target,selected_face_count=int(target.sum()),
        represented_face_count=len(distinct),degenerate_face_count=int(np.sum(target&(areas<=0))),
        selected_area_mm2=area,represented_area_mm2=float(weights[owner>=0].sum()),
        standoff_mm=d,cone_deg=cone,incidence_deg=90.,footprint_mm=2*radius,
        pitch_mm=pitch,overlap_percent=overlap,coverage_core_radius_mm=core_radius,
        resolution_mm=resolution,selected_surface_ids=selected,
        gun_collision_removed=gun_collision_removed,
        gun_standoff_adjusted=gun_standoff_adjusted,
        spray_ray_removed=spray_ray_removed,
        guide_ray_removed=guide_ray_removed,
        gun_standoff_extra_mm=gun_standoff_extra_mm,
        side_collision_removed=gun_collision_removed,
        side_standoff_adjusted=gun_standoff_adjusted,
        side_standoff_extra_mm=gun_standoff_extra_mm,
        surface_groups=groups)

    # Standard Generation and automatic ATX both use these shared stages.
    # ATX adapts the final time-dependent cycle to independent pose checks.
    if connect_side_paths and side_ids:
        from core.side_zigzag_connection import connect
        if side_conveyor is None:
            raise ValueError("Side-surface connection requires conveyor settings.")
        if standard_side_pattern in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
            # C builds its own timed path from the complete frozen witnesses.
            # The regional path is neither consumed nor painted by C.
            # Preserve the original control rows for display bookkeeping.
            regional=dict(source_indices=np.flatnonzero(np.isin(result["surface_ids"],list(side_ids))))
            progress_callback("[C] Regional stroke/connection generation skipped; frozen witnesses retained.")
        else:
            regional=connect(result, v, f, labels, side_ids, side_view, side_conveyor,
                side_collision_surface, profile, spacing, cancel_event, progress_callback)
            result["side_connected_path"]=regional
        if standard_side_pattern is not None:
            from core.side_standard_pattern import standardize
            result["standard_side_pattern"] = standardize(
                result, regional, v, f, labels, side_ids, side_view,
                side_conveyor, side_collision_surface, profile, spacing, cancel_event,
                progress_callback, mode=standard_side_pattern)
    return result
