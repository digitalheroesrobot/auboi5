"""AUBO-specific worker launch and export identity; never starts hardware."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex


def enabled():
    return os.environ.get("AUBO_PAINTING_MODE")=="1"


def selected_context(workspace=None):
    from core.aubo_preview import load_model
    from auboi5_painting_moveit.tcp import model_identity
    root=Path(workspace) if workspace else Path(__file__).resolve().parents[2]
    model,_=load_model(root)
    return dict(joints=model["joints"],base=model["base"],tip=model["tip"],
                group=model["group"],sha256=model_identity(model))


def environment(directory,robot):
    if robot not in ("robot1","robot2","robot3"):raise ValueError("Unknown AUBO station")
    from core.compute_backend import configured_mode
    context=selected_context(Path(directory).parent)
    from core.aubo_workplace import saved_bases,signature
    bases=saved_bases(Path(directory).parent);base=bases[robot]
    context.update(workplace_base=base.tolist(),cell_bases={s:b.tolist() for s,b in bases.items()},workplace_sha256=signature(robot,base,bases))
    env=dict(os.environ)
    for name in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX","LEGACY7_ANALYSIS_ROBOT"):env.pop(name,None)
    env.update(ROS_DOMAIN_ID="85",ROS_LOCALHOST_ONLY="1",PYTHONNOUSERSITE="1",
               AUBO_ANALYSIS_STATION=robot,AUBO_MOTION_CONTEXT=json.dumps(context),
               AUBO_COMPUTE_BACKEND=configured_mode(),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    return select_analysis_python(directory,env)


def command(directory,python,*args):
    from core.compute_backend import configured_mode  # ensure shared reachability module is importable
    from GPU_Environment import ROS_GPU_OVERLAY
    setup=shlex.quote(str(Path(directory).parent/"install/setup.bash"))
    return ["/bin/bash","-c","source /opt/ros/humble/setup.bash && source "+setup+
            ' && export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1 && { '+ROS_GPU_OVERLAY+'exec "$@"; }',
            "aubo-ros",python,"-u",*map(str,args)]


def worker_context():
    value=os.environ.get("AUBO_ANALYSIS_STATION")
    if not value:return None
    if value not in ("robot1","robot2","robot3") or os.environ.get("ROS_DOMAIN_ID")!="85" or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Invalid AUBO worker isolation")
    return dict(json.loads(os.environ["AUBO_MOTION_CONTEXT"]),station=value)


def export_identity(robot):
    if enabled():
        context=selected_context()
        return context["joints"],context["sha256"]
    return [f"legacy7_{robot}_left_joint{i}" if robot!="robot1" else f"legacy7_left_joint{i}" for i in range(1,8)],None


def select_analysis_python(directory,env):
    # Import through the same shared module path used by GUI computation.
    from core.compute_backend import configured_mode
    from GPU_Environment import select_worker
    return select_worker(env,configured_mode(),lambda python,*args:command(directory,python,*args))


@contextmanager
def planning_scene(event):
    """Queue a cell batch before the ROS workers' nonblocking scene lock."""
    lock = getattr(event, "cell_scene_lock", None)
    if lock is None:
        yield
        return
    while not lock.acquire(timeout=.1):
        if event.is_set():
            raise RuntimeError("F6 cancelled while waiting for MoveIt")
    try:
        if event.is_set():
            raise RuntimeError("F6 cancelled")
        yield
    finally:
        lock.release()
