"""Managed, optional CUDA environment for the clean ROS worker interpreter.

No packages are installed by an analysis worker. Only the explicit setup tool
publishes a verified environment; CPU mode never reads or probes it.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

SYSTEM_PYTHON="/usr/bin/python3"


def gpu_root():
    return Path.home()/".local/share/auboi5/ros-gpu"


def clean_environment(inherited):
    env=dict(inherited)
    for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX","AUBO_ROS_GPU_SITE","AUBO_GPU_ENV_WARNING"):
        env.pop(key,None)
    # A GUI can use the same GPU wheels when its Python minor matches.
    # Do not leak its optional Python directory or library overlay to ROS.
    gui_libs=env.pop("AUBO_GUI_CUDA_LIBS","").split(os.pathsep)
    if any(gui_libs):
        env["LD_LIBRARY_PATH"]=os.pathsep.join(p for p in env.get("LD_LIBRARY_PATH","").split(os.pathsep)
                                                if p and p not in gui_libs)
    env.pop("AUBO_GUI_CUDA_SITE",None)
    env["PYTHONNOUSERSITE"]="1"
    return env


def cuda_library_environment(venv, env):
    """Make bundled NVIDIA userspace libraries visible *before* Python starts."""
    env=dict(env)
    venv=Path(venv)
    sites=sorted(p for p in venv.glob("lib/python*/site-packages") if p.is_dir())
    if len(sites)==1:
        # ROS setup scripts can add Python directories ahead of venv site
        # packages. The launcher reapplies this specific path after sourcing.
        env["AUBO_ROS_GPU_SITE"]=str(sites[0])
    dirs=sorted({str(p) for p in venv.glob("lib/python*/site-packages/nvidia/*/lib")
                 if p.is_dir()})
    if dirs:
        existing=env.get("LD_LIBRARY_PATH","").split(os.pathsep)
        env["LD_LIBRARY_PATH"]=os.pathsep.join(dict.fromkeys(dirs+[p for p in existing if p]))
    return env


def managed_candidate(env, *, root=None):
    """Return only a published, locally validated environment."""
    root=(Path(root) if root is not None else gpu_root()).resolve()
    try:
        record=json.loads((root/"current.json").read_text(encoding="utf-8"))
        path=(root/record["generation"]).resolve()
        if path.parent!=root or not path.name.startswith("env-"):
            return None
        python=path/"bin/python"
        # venv python is a symlink; do not resolve it before execution.
        if (record.get("system_python")!=SYSTEM_PYTHON or
                not (path/"pyvenv.cfg").is_file() or
                not python.is_file() or not os.access(python,os.X_OK)):
            return None
        return str(python),cuda_library_environment(path,env)
    except (OSError,ValueError,KeyError,TypeError):
        return None


def select_worker(env, mode, command, *, root=None, runner=subprocess.run):
    """Choose a validated candidate, or retain the clean system interpreter.

    The ABI probe starts no ROS node. Actual GPU/model qualification is also
    repeated by the analysis worker on its own device and runtime model.
    """
    env=clean_environment(env)
    if mode=="cpu":return SYSTEM_PYTHON,env
    candidate=managed_candidate(env,root=root)
    if candidate is None:
        env["AUBO_GPU_ENV_WARNING"]=("No validated managed CUDA environment; using system Python. "
            "For NumPy/CuPy incompatibility run /usr/bin/python3 reachability/Setup_CUDA.py --repair")
        return SYSTEM_PYTHON,env
    python,candidate_env=candidate
    # Use the exact shared backend and run a real CUDA arithmetic probe,
    # not just an import. A driver reset can invalidate a published venv.
    reachability=str(Path(__file__).resolve().parent)
    code=(f"import sys; sys.path.insert(0,{reachability!r}); "
          "import numpy, scipy, rclpy; from moveit_msgs.srv import GetStateValidity; "
          "from sensor_msgs.msg import JointState; GetStateValidity.Request(); JointState(); "
          "from GPU_Environment import verify_managed_imports; verify_managed_imports(); "
          "from Compute_Backend import ComputeBackend; b=ComputeBackend('gpu'); "
          "assert b.name=='GPU', b.reason; verify_managed_imports(b.cp); print('AUBO_GPU_ABI_OK', flush=True)")
    try:
        result=runner(command(python,"-c",code),env=candidate_env,
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                      timeout=25,check=False)
        if result.returncode==0 and "AUBO_GPU_ABI_OK" in (result.stdout or "").splitlines():
            return candidate
        reason=(result.stdout or "")[-1200:]
    except (OSError,subprocess.SubprocessError) as exc:
        reason=str(exc)
    env["AUBO_GPU_ENV_WARNING"]="Managed CUDA environment failed ABI probe; trying system Python: "+reason
    return SYSTEM_PYTHON,env


# Shared exact launcher fragment for both setup and analysis.
# Keep ROS Python paths intact, but give the explicitly provisioned
# scientific wheels priority after ROS setup has finished.
ROS_GPU_OVERLAY = ('if [ -n "${AUBO_ROS_GPU_SITE:-}" ]; then '
                   'export PYTHONPATH="$AUBO_ROS_GPU_SITE${PYTHONPATH:+:$PYTHONPATH}"; fi; ')

def verify_managed_imports(cupy=None):
    """Reject mixing system and managed scientific packages."""
    path=os.environ.get("AUBO_ROS_GPU_SITE")
    if not path:return
    import numpy,scipy
    root=Path(path).resolve()
    for module in (numpy,scipy) if cupy is None else (numpy,scipy,cupy):
        origin=Path(module.__file__).resolve()
        if root not in origin.parents:
            raise RuntimeError(f"Managed CUDA package shadowed: {module.__name__} at {origin}; expected {root}")


def gui_paths(env):
    """Only share optional wheels with an ABI-matching GUI interpreter."""
    candidate=managed_candidate(env)
    if candidate is None:return None
    python,_=candidate
    path=Path(python).parent.parent
    packages=path/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
    if not (packages/"cupy"/"__init__.py").is_file():return None
    libs=sorted(str(p) for p in packages.glob("nvidia/*/lib") if p.is_dir())
    return str(packages),os.pathsep.join(libs)


if __name__=="__main__":
    # Used only by run.sh: two literal newline-separated paths, no shell eval.
    paths=gui_paths(os.environ)
    if paths:
        print(*paths,sep="\n")
