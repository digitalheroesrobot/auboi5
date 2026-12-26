"""Offline CUDA provisioning and worker dispatch regressions (no GPU needed)."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import GPU_Environment as env
import Setup_CUDA as setup


class GPUEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.path=self.root/"env-test"
        self.python=self.path/"bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.write_text("# fake executable")
        self.python.chmod(0o755)
        (self.path/"pyvenv.cfg").touch()
        self.lib=self.path/"lib/python3.10/site-packages/nvidia/cublas/lib"
        self.lib.mkdir(parents=True)
        self.marker=self.root/"current.json"
        self.marker.write_text(json.dumps(dict(generation=self.path.name,system_python=env.SYSTEM_PYTHON)))
        self.command=lambda python,*args:[python,*args]

    def test_verified_environment_selected_for_auto_and_gpu(self):
        for mode in ("auto","gpu"):
            runner=Mock(return_value=subprocess.CompletedProcess([],0,"AUBO_GPU_ABI_OK\n"))
            python,values=env.select_worker({"PYTHONPATH":"/gui","LD_LIBRARY_PATH":"/ros"},mode,
                self.command,root=self.root,runner=runner)
            self.assertEqual(python,str(self.python))
            self.assertEqual(values["LD_LIBRARY_PATH"],str(self.lib)+":/ros")
            self.assertNotIn("PYTHONPATH",values)
            self.assertEqual(values["PYTHONNOUSERSITE"],"1")
            runner.assert_called_once()

    def test_cpu_and_missing_marker_do_not_probe(self):
        runner=Mock()
        self.assertEqual(env.select_worker({},"cpu",self.command,root=self.root,runner=runner)[0],env.SYSTEM_PYTHON)
        self.marker.unlink()
        self.assertEqual(env.select_worker({},"gpu",self.command,root=self.root,runner=runner)[0],env.SYSTEM_PYTHON)
        runner.assert_not_called()

    def test_failed_probe_falls_back_cleanly(self):
        runner=Mock(return_value=subprocess.CompletedProcess([],1,"ABI error"))
        python,values=env.select_worker({"LD_LIBRARY_PATH":"/ros"},"auto",self.command,root=self.root,runner=runner)
        self.assertEqual(python,env.SYSTEM_PYTHON)
        self.assertEqual(values["LD_LIBRARY_PATH"],"/ros")
        self.assertIn("ABI error",values["AUBO_GPU_ENV_WARNING"])

    def test_unpublished_or_outside_path_is_never_selected(self):
        self.marker.write_text(json.dumps(dict(generation="../env-other",system_python=env.SYSTEM_PYTHON)))
        self.assertIsNone(env.managed_candidate({},root=self.root))

    def test_gui_overlay_removed_from_worker(self):
        values=env.clean_environment({"AUBO_GUI_CUDA_SITE":"/gui/optional",
            "AUBO_GUI_CUDA_LIBS":"/cuda/a:/cuda/b","LD_LIBRARY_PATH":"/cuda/a:/ros:/cuda/b",
            "PYTHONPATH":"/gui"})
        self.assertNotIn("AUBO_GUI_CUDA_SITE",values)
        self.assertNotIn("PYTHONPATH",values)
        self.assertEqual(values["LD_LIBRARY_PATH"],"/ros")

    def test_driver_selects_matching_published_wheel_bundle(self):
        for driver,version in ((12060,"12.6.3"),(12080,"12.8.1"),(13000,"12.9.1")):
            packages=setup.wheel_requirements(driver)
            self.assertIn("cupy-cuda12x==13.6.0",packages)
            self.assertTrue(packages[-1].endswith("=="+version))
        self.assertIn("cupy-cuda11x==13.6.0",setup.wheel_requirements(11080))
        with self.assertRaises(RuntimeError):setup.wheel_requirements(10000)

    def test_system_gpu_already_working_no_duplicate_install(self):
        self.marker.unlink()
        with patch.object(setup,"gpu_root",return_value=self.root),patch.object(setup,"probe") as probe,patch.object(setup,"driver_version") as driver:
            setup.setup()
            self.assertEqual(probe.call_args.args[0],env.SYSTEM_PYTHON)
            driver.assert_not_called()

    def test_compatible_user_site_discovery_keeps_existing_path_precedence(self):
        import Compute_Backend as compute
        import sys
        import site
        user=self.root/"usersite"
        (user/"cupy").mkdir(parents=True)
        (user/"cupy"/"__init__.py").touch()
        original=list(sys.path)
        try:
            with patch.object(site,"getusersitepackages",return_value=str(user)),patch.object(compute,"cuda_package_directory",return_value=self.root/"absent"),patch.object(compute.importlib,"import_module",return_value=object()) as importer:
                compute._import_cuda("cupy")
                self.assertEqual(sys.path[:-1],original)
                self.assertEqual(sys.path[-1],str(user))
                importer.assert_called_once_with("cupy")
        finally:
            sys.path[:]=original

    def test_no_install_when_check_fails(self):
        with patch.object(setup,"gpu_root",return_value=self.root),patch.object(setup,"probe",side_effect=subprocess.CalledProcessError(1,[])),patch.object(setup,"driver_version") as driver:
            with self.assertRaisesRegex(RuntimeError,"No qualified CUDA"):
                setup.setup(check_only=True)
            driver.assert_not_called()


if __name__=="__main__":
    unittest.main()
