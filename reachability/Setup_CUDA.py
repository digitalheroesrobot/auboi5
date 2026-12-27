#!/usr/bin/env python3
"""Explicit one-time CUDA setup for AUBO's ROS Python; never starts ROS nodes."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import venv

from GPU_Environment import (SYSTEM_PYTHON, clean_environment,
    cuda_library_environment, gpu_root, managed_candidate, ROS_GPU_OVERLAY, verify_managed_imports)

WORKSPACE=Path(__file__).resolve().parents[1]
# These published NVIDIA toolkit releases support bundled matching components.
# Prefer the newest of these that the installed driver reports supporting.
TOOLKITS=((12090,"12.9.1"),(12080,"12.8.1"),(12060,"12.6.3"),
          (12050,"12.5.1"),(12040,"12.4.1"),(12030,"12.3.2"))


def driver_version():
    try:
        lib=ctypes.CDLL("libcuda.so.1")
        version=ctypes.c_int()
        count=ctypes.c_int()
        for call in (lambda:lib.cuInit(0),lambda:lib.cuDeviceGetCount(ctypes.byref(count)),
                     lambda:lib.cuDriverGetVersion(ctypes.byref(version))):
            status=call()
            if status!=0:raise RuntimeError(f"CUDA driver call failed ({status})")
        if count.value<1:raise RuntimeError("NVIDIA driver reports no visible CUDA device")
        return version.value
    except OSError as exc:
        raise RuntimeError("NVIDIA CUDA driver is missing or inaccessible; check nvidia-smi") from exc


def wheel_requirements(version):
    if version<11020:
        raise RuntimeError("CUDA 11.2 or newer NVIDIA driver required")
    # v13 supports Python 3.10 (ROS Humble); CuPy 14 requires Python 3.11+.
    family="12x" if version>=12000 else "11x"
    packages=[f"cupy-cuda{family}==13.6.0","numpy==1.26.4","scipy==1.14.1"]
    for minimum,release in TOOLKITS:
        if version>=minimum:
            packages.append("cuda-toolkit[cudart,nvrtc,cublas,cusolver,cusparse,nvjitlink,curand,cufft]=="+release)
            break
    # Older driver/toolkit: use its installed CUDA libraries rather than
    # silently installing newer JIT components unsupported by that driver.
    return packages


def sourced(python,*args):
    setup=shlex.quote(str(WORKSPACE/"install/setup.bash"))
    return ["/bin/bash","-c","source /opt/ros/humble/setup.bash && source "+setup+
            ' && { '+ROS_GPU_OVERLAY+'exec "$@"; }',"aubo-cuda",str(python),"-u",*map(str,args)]


def probe(python,env):
    subprocess.run(sourced(python,Path(__file__).resolve(),"--probe-worker"),
                   env=env,check=True,timeout=180)


def probe_worker():
    """The actual ROS ABI, real CUDA kernels and configured six-axis model."""
    sys.path.insert(0,str(WORKSPACE/"aubo-painting-robot"))
    sys.path.insert(0,str(WORKSPACE/"src/auboi5_painting_moveit"))
    import numpy as np
    import scipy
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    from sensor_msgs.msg import JointState
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from Compute_Backend import ComputeBackend,qualify_six_axis_backend,optimizer_fk_batch,batch_fk_cpu
    # Import the stage dependencies without starting a node or any motion.
    import ATX_Pose_Feasibility, AT2_Moving_Side, AT4_Planner, AT5_Planner
    import core.trajectory_x_search
    GetStateValidity.Request()
    JointState()
    print(f"[GPU SETUP] Python={sys.executable}; NumPy {np.__version__} at {np.__file__}; SciPy {scipy.__version__} at {scipy.__file__}",flush=True)
    verify_managed_imports()
    backend=ComputeBackend("gpu")
    if backend.cp is None:raise RuntimeError(backend.reason)
    verify_managed_imports(backend.cp)
    model,_=load_model(WORKSPACE)
    ik=AxialIK(model["urdf"],model["base"],model["tip"],model["joints"])
    if not qualify_six_axis_backend(ik,backend):raise RuntimeError(backend.reason)
    q=np.tile(ik.center,(512,1))
    values=optimizer_fk_batch(ik,q,backend)
    expected=batch_fk_cpu(ik,q)
    for a,b in zip(values,expected):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
    if backend.name!="GPU" or backend.gpu_calls<1:
        raise RuntimeError("Actual six-axis CUDA kernel did not run: "+backend.reason)
    print(f"[GPU SETUP] PASS: {backend.device}; Python {sys.version.split()[0]}; "
          f"NumPy {np.__version__}; SciPy {scipy.__version__}; CuPy {backend.cp.__version__}; "
          f"GPU batches={backend.gpu_calls}; ROS messages and model parity verified",flush=True)


def setup(check_only=False, *, repair=False):
    env=clean_environment(os.environ)
    root=gpu_root()
    candidate=managed_candidate(env,root=root)
    if candidate is not None and not repair:
        try:
            probe(*candidate)
            return
        except (OSError,subprocess.SubprocessError) as exc:
            print(f"[GPU SETUP] Existing managed GPU environment failed: {exc}",flush=True)
    # If an ordinary system/dedicated CuPy installation is already working,
    # don't install a duplicate. A real qualification must pass.
    if not repair:
        try:
            probe(SYSTEM_PYTHON,env)
            return
        except (OSError,subprocess.SubprocessError):
            if check_only:raise RuntimeError("No qualified CUDA environment; run Setup_CUDA.py --repair")
    if not (WORKSPACE/"install/setup.bash").is_file():
        raise RuntimeError("Build the ROS workspace before GPU setup (install/setup.bash missing)")
    try:
        version=driver_version()
    except RuntimeError as exc:
        from CUDA_Diagnostics import inspect_host
        print(json.dumps(inspect_host(),indent=2),flush=True)
        raise RuntimeError(f"Host driver/device check failed ({exc}); reinstalling CuPy cannot repair this. Run --diagnose and resolve the NVIDIA driver/device access first.") from exc
    requirements=wheel_requirements(version)
    print(f"[GPU SETUP] CUDA driver API {version}; isolated wheels: {requirements}",flush=True)
    root.mkdir(parents=True,exist_ok=True)
    generation=Path(tempfile.mkdtemp(prefix="env-",dir=root))
    published=False
    try:
        # Never replace system NumPy or SciPy or mutate the GUI venv.
        try:
            venv.EnvBuilder(with_pip=True,system_site_packages=True).create(generation)
        except (OSError,subprocess.SubprocessError) as exc:
            raise RuntimeError("Unable to create isolated Python environment. Install Ubuntu python3-venv and retry.") from exc
        python=generation/"bin/python"
        # --ignore-installed applies only to packages in this new venv.
        # Use wheels rather than attempting a CUDA source build.
        subprocess.run([str(python),"-m","pip","--isolated","install","--only-binary=:all:",
                        "--ignore-installed","--disable-pip-version-check",*requirements],
                       env=env,check=True,timeout=1800)
        probe(python,cuda_library_environment(generation,env))
        # Atomic publication: workers cannot see a partially installed venv.
        fd,name=tempfile.mkstemp(prefix=".current-",dir=root,text=True)
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f:
                json.dump(dict(generation=generation.name,system_python=SYSTEM_PYTHON,
                               python_version=list(sys.version_info[:2]),driver=version),f)
            os.replace(name,root/"current.json")
            published=True
        finally:
            if os.path.exists(name):os.unlink(name)
        print("[GPU SETUP] GPU environment ready for ROBOT1, ROBOT2 and ROBOT3 (ATX–AT5).",flush=True)
    finally:
        if not published:shutil.rmtree(generation,ignore_errors=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose",action="store_true",help="read-only NVIDIA driver, CUDA visibility and environment diagnostics")
    mode.add_argument("--check",action="store_true",help="verify installed CUDA only, never install")
    mode.add_argument("--repair",action="store_true",help="create a fresh isolated NumPy/SciPy/CuPy environment; do not change system packages")
    parser.add_argument("--probe-worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:
        if args.probe_worker:probe_worker()
        else:
            if Path(sys.executable).resolve()!=Path(SYSTEM_PYTHON).resolve() or sys.prefix!=sys.base_prefix:
                raise RuntimeError("Run with /usr/bin/python3, not the GUI or a virtualenv")
            if args.diagnose:
                from CUDA_Diagnostics import inspect_host
                report=inspect_host()
                print(json.dumps(report,indent=2),flush=True)
                if not report.get("driver_ok"):
                    raise RuntimeError("Driver API cannot access a CUDA device; check the NVIDIA driver and device permissions before package repair")
                print("[GPU SETUP] Checking real CUDA arithmetic and ROS model compatibility.",flush=True)
                setup(True)
            else:
                setup(args.check,repair=args.repair)
    except Exception as exc:
        print(f"[GPU SETUP] FAILED: {exc}. CPU mode remains available.",file=sys.stderr,flush=True)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
