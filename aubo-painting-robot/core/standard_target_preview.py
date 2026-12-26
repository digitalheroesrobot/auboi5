"""Complete nominal surface-target design, before any CAD/robot feasibility filter.

These are independent proposals only. They must never be materialized directly
as a spray trajectory or treated as measured coating coverage.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation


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
    # Every subtriangle has edge length <= resolution. Consequently every
    # point on it is within the ideal nominal circular footprint of its
    # centroid. No decimation, no choosing only feasible robot targets.
    resolution=min(spacing,radius,pitch)
    backend=get_backend()
    before=backend.gpu_calls
    progress_event(progress_callback,"geometry","Generating every selected CAD face at nominal perpendicular spray pose (no robot screening).")
    p,ids,weights,cross,areas=_triangle_samples(v,f,target,resolution,cancel_event,
        max(int(sample_budget),int(target.sum())),backend=backend)
    if cancel_event.is_set():raise RuntimeError("Standard waypoint preview cancelled.")
    normal=cross[ids]/(2*areas[ids,None])
    nozzle=p+d*normal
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
    progress_event(progress_callback,"geometry",f"{len(p):,} nominal waypoints · {len(distinct):,}/{int(target.sum()):,} selected CAD faces represented (no deletion or IK checks).",done=1,total=1)
    progress_callback(f"[STANDARD PREVIEW COMPUTE] active={backend.name}; GPU batches={backend.gpu_calls-before}; {backend.device}")
    return dict(status="NOMINAL_TARGET_PREVIEW_NOT_EXECUTABLE",executable=False,
        surface_mm=p,nozzle_mm=nozzle,normal=normal,quat_xyzw=quat,face_ids=ids,
        surface_ids=labels[ids],group_ids=np.array([groups[int(g)] for g in labels[ids]],int),
        weights_mm2=weights,selected_mask=target,selected_face_count=int(target.sum()),
        represented_face_count=len(distinct),degenerate_face_count=int(np.sum(target&(areas<=0))),
        selected_area_mm2=area,represented_area_mm2=float(areas[distinct].sum()),
        standoff_mm=d,cone_deg=cone,incidence_deg=90.,footprint_mm=2*radius,
        pitch_mm=pitch,resolution_mm=resolution,selected_surface_ids=selected,
        surface_groups=groups)
