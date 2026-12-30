"""Run the six-axis scan in system ROS Python, not the GUI venv."""
import json
import os
import signal
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from core.aubo_preview import load_model
from auboi5_painting_moveit.tcp import model_identity, load_tcp

FAMILY = "aubo_i5_proxy"


def active():
    return os.environ.get("AUBO_PAINTING_MODE")=="1"


def identity(workspace=None):
    root=Path(workspace) if workspace else Path(__file__).resolve().parents[2]
    model,_=load_model(root)
    return model["joints"],model_identity(model)


def validate_profile(profile):
    settings=load_tcp()
    for profile_key,tcp_key in (("gun_body_length_mm","body_length_mm"),("gun_body_diameter_mm","body_diameter_mm"),
                                ("gun_collision_clearance_mm","clearance_mm")):
        if not np.isclose(float(profile[profile_key]),settings[tcp_key],rtol=0,atol=1e-6):
            raise ValueError("Sprayer profile and AUBO TCP collision dimensions differ. Match them in Sprayer Settings and AUBO Robot / Sprayer TCP.")
    if abs(float(profile.get("tcp_to_nozzle_tip_mm",0)))>1e-6:
        raise ValueError("The AUBO TCP is the nozzle exit; set TCP-to-nozzle-tip offset to zero in Sprayer Settings.")


def run_scan(request,vertices,faces,directory,cancel_event,progress_callback):
    from core.compute_backend import configured_mode
    stage="F AT3" if "side_six" in request else "AUBO ATX"
    directory=Path(directory)
    workspace=directory.parent
    joints,digest=identity(workspace)
    request=dict(request,model_sha256=digest)
    request.setdefault("robot_name","robot1")
    from core.aubo_workplace import saved_bases,signature
    bases=saved_bases(workspace)
    if not np.allclose(request["robot"],bases[request["robot_name"]],atol=1e-9,rtol=0):
        raise ValueError(f"{stage} station differs from saved installation; reopen Robot Settings")
    request["cell_bases"]={s:b.tolist() for s,b in bases.items()}
    if cancel_event.is_set():raise RuntimeError(f"{stage} cancelled")
    from core.aubo_motion import planning_scene
    with planning_scene(cancel_event), tempfile.TemporaryDirectory(prefix="aubo_atx_") as tmp:
        root=Path(tmp)
        req=root/"request.json";mesh=root/"mesh.npz";output=root/"result.json";stop=root/"stop"
        req.write_text(json.dumps(request,allow_nan=False))
        np.savez(mesh,vertices=vertices,faces=faces)
        # Always use clean system ROS Python; do not leak the GUI virtualenv.
        env=dict(os.environ)
        for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX"):env.pop(key,None)
        env.update(ROS_DOMAIN_ID="85",ROS_LOCALHOST_ONLY="1",PYTHONNOUSERSITE="1",
                   AUBO_COMPUTE_BACKEND=configured_mode(),
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        env.pop("AUBO_AT3_RETRY",None)
        from core.aubo_motion import select_analysis_python,command as worker_command
        python,env=select_analysis_python(directory,env)
        command=worker_command(directory,python,directory/"Aubo_ATX.py",req,mesh,output,stop)
        if stage=="F AT3":
            progress_callback("[F AT3] Checking the live MoveIt model and moving CAD in the isolated simulation")
        else:
            progress_callback("[AUBO ATX] Checking isolated MoveIt and six-axis TCP; optional CUDA proposals with CPU IK/collision verification.")
        _run_checked(command,env,root,request,cancel_event,progress_callback,stage)
        result=json.loads(output.read_text())
    if (result.get("workplace_sha256")!=signature(request["robot_name"],request["robot"],bases) or result.get("joint_names")!=joints or result.get("robot_model_sha256")!=digest
            or result.get("robot_family")!=FAMILY or result.get("robot_name")!=request["robot_name"]
            or result.get("executable") is not False):
        raise RuntimeError(f"{stage} returned an incompatible robot/model result")
    return result


def _launch(command,env,root,cancel_event,progress_callback,stage):
    stop=root/"stop"
    with open(root/"log","w",encoding="utf-8") as log,open(root/"log","r",encoding="utf-8",errors="replace") as reader:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
        tail=[]
        try:
            while proc.poll() is None:
                if cancel_event.is_set():stop.touch()
                for line in reader.readlines():
                    tail=(tail+[line])[-30:];progress_callback(line.rstrip())
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                stop.touch();proc.wait() # allow collision scene cleanup
        for line in reader.readlines():
            tail=(tail+[line])[-30:];progress_callback(line.rstrip())
    if cancel_event.is_set():raise RuntimeError(f"{stage} cancelled")
    return proc.returncode,"".join(tail)


def _run_checked(command,env,root,request,cancel_event,progress_callback,stage):
    """Retry only an interrupted parallel AT3 process, under the same scene lock."""
    output=root/"result.json"
    checkpoint=root/"parallel-scene.json"
    failures=[]
    for attempt in range(2):
        if cancel_event.is_set():
            raise RuntimeError(f"{stage} cancelled")
        output.unlink(missing_ok=True)
        code,tail=_launch(command,env,root,cancel_event,progress_callback,stage)
        if cancel_event.is_set():
            raise RuntimeError(f"{stage} cancelled")
        if code==0 and output.is_file():
            return
        status=f"exit {code}, result file {'present' if output.exists() else 'missing'}"
        if code<0:
            try:
                status+=f" ({signal.Signals(-code).name})"
            except ValueError:
                pass
        failures.append(f"{stage} failed; no feasibility result ({status}):\n{tail}")
        if (stage!="F AT3" or "roll_probes" in request["side_six"]
                or (not attempt and env.get("AUBO_AT3_SERIAL")=="1") or not checkpoint.is_file()
                or output.exists() or "Traceback (most recent call last)" in tail
                or (root/"worker-error").exists()):
            break
        if attempt:
            raise RuntimeError("AT3 worker interrupted twice · "+"\n".join(failures))
        # The child records only scene identity, never a partial feasibility result.
        # A new ROS process must independently verify and restore it before retry.
        progress_callback(f"[F AT3] Interrupted parallel worker · {status} · "
                          "discarding partial checks and restarting serial MoveIt from sample 1")
        env=dict(env,AUBO_AT3_SERIAL="1",AUBO_AT3_RETRY="1")
    raise RuntimeError("\n".join(failures))
