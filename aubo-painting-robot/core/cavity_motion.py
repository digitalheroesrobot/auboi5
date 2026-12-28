"""ATX simulation for entrance-guided powder spraying."""
import numpy as np


def closed_mesh(vertices,faces):
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Missing faces or nonfinite CAD vertices")
    _,index=np.unique(vertices,axis=0,return_inverse=True)
    rows=index.ravel()[faces]
    n=np.int64(len(vertices))
    a=rows.ravel().astype(np.int64)
    b=np.roll(rows,-1,axis=1).ravel()
    if np.any(a==b):
        raise ValueError("Degenerate CAD edge")
    _,count=np.unique(np.minimum(a,b)*n+np.maximum(a,b),return_counts=True)
    return bool(np.all(count==2))


def check_open_orbit(result,route,vertices,faces,profile,product,base,config,name,event,stop,progress):
    from core.fast_paint_coverage import VTKSurface
    from core.flange_auto import _inspect,guide_curve,sample
    from core.side_validation import clearance,gun_test
    from core.standard_special_patterns import HOLE_COLLISION_STEP_MM,HOLE_COLLISION_ANGLE_DEG
    from scipy.spatial.transform import Rotation

    stop()
    progress("[ATX Big Hole] Checking full CAD and inserted gun envelope")
    result["paired_edges"]=closed_mesh(vertices,faces)
    if not result["paired_edges"]:
        result["mesh_warning"]="Unpaired CAD edges · collision checks cover supplied triangles only"
        progress("[ATX Big Hole] "+result["mesh_warning"])
    stop()
    gap=float(profile.get("gun_collision_clearance_mm",2.))
    arm=(float(profile.get("nozzle_length_mm",25.))+float(profile["gun_body_length_mm"])
         +max(float(profile["gun_body_diameter_mm"])/2,float(profile.get("nozzle_orifice_mm",1.4)))+gap)
    if not np.isfinite([gap,arm]).all() or gap<0 or arm<=0:
        raise ValueError("Invalid gun envelope")
    padding=gap+HOLE_COLLISION_STEP_MM/2+arm*np.deg2rad(HOLE_COLLISION_ANGLE_DEG)*.51+.05
    surface=VTKSurface(vertices,faces,profile,1.,solid_gun=True,envelope_padding_mm=padding)
    surface.open_orbit=True
    curve=guide_curve([route],kind="big_hole")
    _,xyz,frames=sample(curve,np.eye(4),curve[0]/config[1])
    candidate=dict(display_mm=xyz,world_quat_xyzw=Rotation.from_matrix(frames).as_quat(),
                   met=True,hole_guide=True)
    clearance(candidate,np.eye(4),surface,stop)
    result.update(guides=[xyz],guide_axes=frames[:,:,2],
                  minimum_cad_mm=float(candidate["nearest_cad_mm"].min()))
    if not candidate["met"] or gun_test(candidate,np.eye(4),surface,stop).any():
        result["reason"]="Inserted TCP or expanded gun envelope failed full CAD clearance"
        return result
    result.update(preview_only=False,open_orbit=True,classification="ATX Big Hole orbit",
                  coverage_verified=False)
    result.pop("reason",None)
    progress("[ATX Big Hole] Checking conveyor window, IK and F6 simulation replay")
    try:
        _inspect(result,[route],vertices,faces,profile,(),product,base,config,name,
                 event,stop,progress,profile["standoff_mm"],cavity_surface=surface)
        if not result["paired_edges"] and "at4" in result:
            result.pop("at4")
            result["reason"]="Simulation completed. Repair unpaired CAD edges before replay export."
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        stop()
        result.pop("at4",None)
        result["reason"]=str(exc)
    return result
