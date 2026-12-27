import subprocess
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from CUDA_Diagnostics import inspect_host, diagnostic_hint
from Compute_Backend import ComputeBackend

class CUDADiagnosticsTests(unittest.TestCase):
    def test_runtime_failure_not_package_reinstall(self):
        def fail():raise RuntimeError("cudaErrorUnknown: unknown error")
        cp=SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(getDeviceCount=fail)))
        logs=[]
        b=ComputeBackend("auto",importer=lambda _:cp,log=logs.append)
        self.assertEqual(b.name,"CPU")
        self.assertIn("--diagnose",logs[-1])
        self.assertNotIn("--repair",logs[-1])
        self.assertEqual(b.run("test",lambda:42,lambda _:None,size=10000),42)
    def test_missing_package_still_repair(self):
        self.assertIn("--repair",diagnostic_hint("ModuleNotFoundError: cupy"))
    def test_driver_failure_and_nvidia_smi_output(self):
        with patch("CUDA_Diagnostics.subprocess.run",return_value=subprocess.CompletedProcess([],1,"","driver failure")), \
             patch("CUDA_Diagnostics.ctypes.CDLL",side_effect=OSError("no libcuda")), \
             patch("CUDA_Diagnostics.glob.glob",return_value=[]):
            r=inspect_host()
        self.assertFalse(r.get("driver_ok",False))
        self.assertIn("driver failure",r["nvidia_smi"])
        self.assertEqual(r["device_nodes"],"none")
    def test_second_device_selected_and_used_if_first_failed(self):
        import numpy as np
        class Device:
            def __init__(self,index):self.index=index
            def __enter__(self):
                if self.index==0:raise RuntimeError("cudaErrorUnknown")
            def __exit__(self,*args):pass
        cp=SimpleNamespace(cuda=SimpleNamespace(Device=Device,runtime=SimpleNamespace(
            getDeviceCount=lambda:2,getDeviceProperties=lambda i:{"name":f"GPU {i}"})),
            asarray=np.asarray,asnumpy=np.asarray,float64=np.float64)
        b=ComputeBackend("auto",importer=lambda _:cp,log=lambda _:None)
        self.assertEqual(b.device_index,1)
        self.assertEqual(b.name,"GPU")
        self.assertEqual(b.run("test",lambda:0,lambda _:np.array(42),size=10000),42)
