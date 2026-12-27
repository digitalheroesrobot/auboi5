"""Pure ATX waypoint preview transforms and per-waypoint inspection."""
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_waypoints import preview_world_points


def side_preview(guide, matrix, *, compensated=True):
    xyz=preview_world_points(guide["nozzle_mm"],matrix)
    cfg=guide.get("conveyor_config")
    if compensated and cfg is not None and guide.get("conveyor_axis_valid",True):
        xyz[:,0]+=np.asarray(guide["conveyor_clock_s"])*cfg["conveyor_mm_s"]
    directions=np.asarray(guide["direction"])@matrix[:3,:3].T
    rotations=Rotation.from_matrix(matrix[:3,:3]) * Rotation.from_quat(guide["quat_xyzw"])
    rpy=rotations.as_euler("xyz",degrees=True)
    differences=np.diff(xyz,axis=0)
    motion=np.vstack([differences,differences[-1]]) if len(xyz)>1 else np.zeros_like(xyz)
    norm=np.linalg.norm(motion,axis=1)
    motion/=np.maximum(norm[:,None],1e-12)
    valid=guide["cad_knot_valid"]
    lines=["Waypoint      X / Y / Z (mm)                 Roll / pitch / yaw (deg)        Nozzle direction (XYZ)        Motion direction (XYZ)      CAD"]
    cyclic=guide.get("cyclic_preview")
    if cyclic:lines[0]+="       Cycle / spray"
    cycles=guide.get("pattern",{}).get("pass_cycle_index")
    for i,(p,r,a,m) in enumerate(zip(xyz,rpy,directions,motion)):
        lines.append(f"{i+1:05d}  "+"  ".join(f"{x:8.2f}" for x in p)+"     "+"  ".join(f"{x:7.2f}" for x in r)+"     "+" ".join(f"{x:+.3f}" for x in a)+"     "+" ".join(f"{x:+.3f}" for x in m)+f"    {'OK' if valid[i] else 'INVALID/UNVERIFIED'}")
        if cyclic:
            cycle=str(int(cycles[i])+1) if cycles is not None else "—"
            lines[-1]+=f"    {cycle} / {'ON' if guide['spray_on'][i] else 'OFF'}"
    return dict(world_xyz_mm=xyz,rpy_deg=rpy,nozzle_direction=directions,motion_direction=motion,details="\n".join(lines))
