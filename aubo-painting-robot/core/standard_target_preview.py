"""Complete nominal surface-target design, before any CAD/robot feasibility filter.

These are independent proposals only. They must never be materialized directly
as a spray trajectory or treated as measured coating coverage.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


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


def build_standard_target_preview(vertices, faces, labels, allowed, selected, profile,
                                  spacing, cancel_event, *, surface_groups,
                                  progress_callback=lambda _:None, sample_budget=1_000_000):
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
    radius=d*math.tan(math.radians(cone/2))
    pitch=2*radius*(1-overlap/100)
    # Retain fine coverage witnesses independently of nozzle count. A smaller
    # overlap core ensures the planned centre spacing responds to overlap.
    core_radius=min(radius,pitch/math.sqrt(3.))
    resolution=min(spacing,core_radius/2)
    backend=get_backend()
    before=backend.gpu_calls
    progress_event(progress_callback,"geometry","Generating every selected CAD face at nominal perpendicular spray pose (no robot screening).")
    p,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,cancel_event,
        max(int(sample_budget),int(target.sum())),backend=backend)
    if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    witness_normal=cross[ids]/(2*areas[ids,None])
    tris=v[f]
    longest=np.max(np.stack([np.linalg.norm(tris[:,a]-tris[:,b],axis=1)
                            for a,b in ((0,1),(1,2),(2,0))]),axis=0)
    # Centroid-to-vertex distance <= 2/3 of longest subtriangle edge.
    cell_bounds=(2./3.)*longest[ids]/np.maximum(1.,np.ceil(longest[ids]/resolution))
    chosen,owner,core_radius=footprint_cover(p,witness_normal,labels[ids],weights,
        cell_bounds,d,radius,pitch,cancel_event,progress_callback)
    if not len(chosen):raise RuntimeError("No nominal target waypoint selected.")
    normal=witness_normal[chosen]
    surface=p[chosen]
    nozzle=surface+d*normal
    # Build a proper right-handed tool frame with +Z pointing toward CAD.
    z=-normal
    ref=np.eye(3)[np.argmin(abs(z),axis=1)]
    x=ref-z*np.einsum("ij,ij->i",ref,z)[:,None]
    x/=np.linalg.norm(x,axis=1)[:,None]
    y=np.cross(z,x)
    quat=Rotation.from_matrix(np.stack((x,y,z),axis=2)).as_quat()
    distinct=np.unique(ids)
    expected=np.flatnonzero(target&(areas>0))
    if not np.array_equal(distinct,expected):
        raise RuntimeError("Incomplete surface-target design; no preview accepted.")
    if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    area=float(areas[target].sum())
    progress_event(progress_callback,"geometry",f"{len(p):,} coverage witnesses → {len(chosen):,} nominal waypoints · {len(distinct):,}/{int(target.sum()):,} selected CAD faces represented (no IK checks).",done=1,total=1)
    progress_callback(f"[STANDARD PREVIEW COMPUTE] active={backend.name}; GPU batches={backend.gpu_calls-before}; {backend.device}")
    return dict(status="NOMINAL_TARGET_PREVIEW_NOT_EXECUTABLE",executable=False,
        surface_mm=surface,nozzle_mm=nozzle,normal=normal,quat_xyzw=quat,face_ids=ids[chosen],
        surface_ids=labels[ids[chosen]],group_ids=np.array([groups[int(g)] for g in labels[ids[chosen]]],int),
        weights_mm2=np.bincount(owner,weights=weights,minlength=len(chosen)),
        coverage_surface_mm=p,coverage_face_ids=ids,coverage_owner_index=owner,
        coverage_weights_mm2=weights,coverage_cell_radius_mm=cell_bounds,
        coverage_sample_count=len(p),selected_mask=target,selected_face_count=int(target.sum()),
        represented_face_count=len(distinct),degenerate_face_count=int(np.sum(target&(areas<=0))),
        selected_area_mm2=area,represented_area_mm2=float(areas[distinct].sum()),
        standoff_mm=d,cone_deg=cone,incidence_deg=90.,footprint_mm=2*radius,
        pitch_mm=pitch,overlap_percent=overlap,coverage_core_radius_mm=core_radius,
        resolution_mm=resolution,selected_surface_ids=selected,
        surface_groups=groups)
