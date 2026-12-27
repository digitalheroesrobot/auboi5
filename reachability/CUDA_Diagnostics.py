"""Read-only CUDA host diagnostics; never resets a GPU or modifies drivers."""
import ctypes
import glob
import os
import subprocess


def inspect_host():
    report={}
    try:
        proc=subprocess.run(["nvidia-smi","--query-gpu=index,name,driver_version","--format=csv,noheader"],
                            capture_output=True,text=True,timeout=5,check=False)
        report["nvidia_smi"]=f"exit={proc.returncode}: "+(proc.stdout.strip() or proc.stderr.strip())[:600]
    except (OSError,subprocess.SubprocessError) as exc:
        report["nvidia_smi"]=str(exc)
    nodes=sorted(glob.glob("/dev/nvidia*"))
    report["device_nodes"]=", ".join(f"{p} (rw={os.access(p,os.R_OK|os.W_OK)})" for p in nodes) or "none"
    report["CUDA_VISIBLE_DEVICES"]=os.environ.get("CUDA_VISIBLE_DEVICES","<unset>")
    try:
        lib=ctypes.CDLL("libcuda.so.1")
        status=lib.cuInit(0)
        if status:report["driver_api"]=f"cuInit failed ({status})"
        else:
            count=ctypes.c_int();status=lib.cuDeviceGetCount(ctypes.byref(count))
            report["driver_api"]=f"cuDeviceGetCount status={status}; devices={count.value}"
            report["driver_ok"]=status==0 and count.value>0
    except (OSError,AttributeError) as exc:report["driver_api"]=str(exc)
    return report


def runtime_failure(reason):
    return any(x in reason.lower() for x in ("cudaerrorunknown","cudaerrorinitializationerror",
        "cudaerrorinsufficientdriver","cudaerrornodevice","cudaerrordevicesunavailable",
        "cudaerrorsystemdrivermismatch","cudaerrorsystemnotready","cudaerroroperatingsystem"))


def diagnostic_hint(reason):
    if runtime_failure(reason):
        return ("CUDA runtime/driver initialization failed (not necessarily a Python package issue). "
                "Run /usr/bin/python3 reachability/Setup_CUDA.py --diagnose; "
                "inspect NVIDIA device access and driver first. CPU fallback preserved.")
    return ("CUDA setup: /usr/bin/python3 reachability/Setup_CUDA.py --repair "
            "(from workspace root); CPU fallback preserved")
