"""Private, non-executable numerical reproducer for a rejected AT2 side stroke.

No ROS calls, mesh, scene contents, controller program or network upload.
Only the exact already-prepared inputs required to reproduce the IK failure.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import numpy as np

SCHEMA = "AUBO_AT2_MOVING_SIDE_FAILURE_V1"


def _json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f"Unsupported diagnostic value: {type(value).__name__}")


def save_failure(request,description,frame,tip,joint_names,signature,poses,clock,
                 initial,velocity,acceleration,reason,*,destination=None):
    """Atomically save the numerical input only, locally and owner-readable."""
    directory=Path(destination) if destination is not None else Path.home()/".cache/auboi5/at2_failures"
    directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    record=dict(schema=SCHEMA,scope="NUMERICAL_DIAGNOSTICS_ONLY",
        executable=False,collision_certified=False,
        privacy_notice="May contain proprietary waypoint geometry and robot model; share only with authorized recipients.",
        failure=str(reason),robot=request["robot"],world_x_m=request["x"],
        settings=request["settings"],transform=request["transform"],
        tilt_deg=request["tilt"],roll_deg=request["roll"],
        rows=request["rows"],stationary_source_poses=poses,source_times_s=clock,
        robot_description=description,frame=frame,tip=tip,joint_names=list(joint_names),
        model_signature=signature,initial_joints_rad=initial,
        velocity_limits_rad_s=velocity,acceleration_limits_rad_s2=acceleration)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    # No caller filenames or group identifiers enter the path.
    fd,temporary=tempfile.mkstemp(prefix=f"at2_side_failure_{stamp}_",suffix=".json.part",dir=directory)
    path=Path(temporary).with_suffix("")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as stream:
            json.dump(record,stream,default=_json_default,allow_nan=False,indent=2)
            stream.write("\n")
        os.replace(temporary,path)
        return path
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def load_numerical_inputs(path):
    """Read back and verify the exact kinematic inputs, not a motion certificate."""
    from Axial_IK import AxialIK
    from Painting_Plan import model_signature
    record=json.loads(Path(path).read_text(encoding="utf-8"))
    if (record.get("schema")!=SCHEMA or record.get("scope")!="NUMERICAL_DIAGNOSTICS_ONLY"
            or record.get("executable") is not False or record.get("collision_certified") is not False):
        raise ValueError("Not an AT2 numerical diagnostic")
    model=AxialIK(record["robot_description"],record["frame"],record["tip"],record["joint_names"])
    if model_signature(model)!=record["model_signature"]:
        raise ValueError("AT2 diagnostic model signature mismatch")
    poses=np.asarray(record["stationary_source_poses"],float);clock=np.asarray(record["source_times_s"],float)
    axis=np.asarray(record["settings"]["axis"],float)
    initial=np.asarray(record["initial_joints_rad"],float)
    velocity=np.asarray(record["velocity_limits_rad_s"],float)
    acceleration=np.asarray(record["acceleration_limits_rad_s2"],float)
    n=len(record["rows"]);d=len(model.names);conveyor=float(record["settings"]["conveyor"])
    if (not 4<=n<=2048 or d not in (6,7) or poses.shape!=(n,7) or clock.shape!=(n,)
            or axis.shape!=(3,) or any(a.shape!=(d,) for a in (initial,velocity,acceleration))
            or not all(np.isfinite(a).all() for a in (poses,clock,axis,initial,velocity,acceleration))
            or not np.isfinite(conveyor) or conveyor<=0 or not np.isclose(np.linalg.norm(axis),1.)
            or clock[0]!=0 or np.any(np.diff(clock)<=0)
            or np.any(velocity<=0) or np.any(acceleration<=0)
            or np.any(initial<model.lower) or np.any(initial>model.upper)):
        raise ValueError("Invalid AT2 numerical diagnostic inputs")
    return record,model,poses,clock,axis,conveyor,initial,velocity,acceleration
