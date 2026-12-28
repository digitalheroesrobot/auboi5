"""F6-8 continuous spray and F6-9 offline RViz round trip. No controller output."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from core.aubo_replay import _chain, load_track
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
from auboi5_painting_moveit.tcp import model_identity


def prepare(path, report, spec, station, base, bases, product):
    from core.aubo_workplace import require_signature
    from core import compute_backend
    from core.side_motion import bounds
    from types import SimpleNamespace
    from core.aubo_preview import joint_bounds
    require_signature(report,station,base,bases)
    t=np.asarray(path["time_s"],float)
    x=path["origin_x_mm"]/1000.
    q=report["joints_rad"]
    spray=np.asarray(path["spray_on"])
    if (not report["passed"] or report["scene"]!="CLEAR_AT_SAMPLES"
            or not all(report["stages"].get(f"6-{i}") is True for i in range(1,8))
            or report["robot_model_sha256"]!=model_identity(spec)
            or not path["met"] or spray.shape!=t.shape or spray.dtype!=bool or not spray.all()):
        raise ValueError("F requires a cleared, continuous spray-on trajectory")
    lo,hi=np.asarray(joint_bounds(spec)).T
    curve,check=bounds(t,q,SimpleNamespace(lower=lo,upper=hi),spec)
    if not check["position_ok"] or not check["dynamics_ok"]:
        raise ValueError("F spline limits changed")
    xyz=(path["world_mm"]/1000.-base[:3,3])@base[:3,:3]
    rot=Rotation.from_matrix(base[:3,:3]).inv()*Rotation.from_quat(path["world_quat_xyzw"])
    group=dict(group_id="F_SIDE",phase="PAINT",robot_name=station,robot_family="aubo_i5_proxy",
        robot_model_sha256=model_identity(spec),model_signature=_chain(spec)[1],
        workplace_sha256=report["workplace_sha256"],joint_names=list(spec["joints"]),
        robot_base_frame=spec["base"],validation_scope="F_SIDE_SIMULATION",
        product_matrix=np.asarray(product).tolist(),interpolation="QUINTIC_HERMITE_Q_V_A",
        spray_state_semantics="FOLLOWING_INTERVAL",live_dynamics_passed=True,executable=False,
        execution_preflight_required=True,sampled_collision_validation_only=True,
        conveyor_mm_s=report["conveyor_mm_s"],time_s=t.tolist(),world_x_m=x.tolist(),
        joints=q.tolist(),joint_velocity_rad_s=curve(t,1).tolist(),
        joint_acceleration_rad_s2=curve(t,2).tolist(),poses=np.c_[xyz,rot.as_quat()].tolist(),
        spray_on=[1]*(len(t)-1)+[0])  # final knot has no following interval
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/"F.csv"
        write_pair(file,group)
        replay=load_track(file,station,spec,group["conveyor_mm_s"],base,bases,product=product)
        mid=t[:-1]+np.diff(t)/2
        if not np.allclose(replay.spline(mid),curve(mid),atol=1e-10,rtol=0):
            raise ValueError("F replay changed the checked spline")
    return group


def write_pair(file,group):
    file=Path(file)
    companion=Path(str(file)+".joints.json")
    if file.suffix.lower()!=".csv" or file.exists() or companion.exists():
        raise ValueError("Choose a new CSV filename for both replay files")
    with companion.open("x",encoding="utf-8") as out:
        json.dump([group],out,allow_nan=False)
    try:
        with file.open("x",newline="",encoding="utf-8") as out:
            writer=csv.writer(out)
            writer.writerow(AT4_WAYPOINT_COLUMNS+("spray_on",))
            for t,x,pose,on in zip(group["time_s"],group["world_x_m"],group["poses"],group["spray_on"],strict=True):
                writer.writerow([t,x,*pose,group["group_id"],on])
    except Exception:
        companion.unlink()
        raise
