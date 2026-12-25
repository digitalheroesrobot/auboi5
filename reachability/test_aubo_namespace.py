"""Regression for the AUBO-only workspace paths and worker environment."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/"aubo-painting-robot"


class AuboNamespaceTests(unittest.TestCase):
    def test_worker_paths_use_renamed_application(self):
        import Compute_Backend
        self.assertEqual(Compute_Backend.CONFIG,APP/"config/robot_settings.json")
        self.assertTrue(Compute_Backend.CONFIG.is_file())
        self.assertIn('"aubo-painting-robot"',(ROOT/"reachability/Aubo_Motion.py").read_text())
        self.assertIn("AUBO_APP_PYTHON",(APP/"run.sh").read_text())

    def test_all_three_station_workers_are_isolated(self):
        from core.aubo_motion import environment
        model=dict(joints=["j"+str(i) for i in range(6)],base="base_link",
                   tip="sprayer_tcp",group="manipulator",sha256="a"*64)
        for station in ("robot1","robot2","robot3"):
            with patch("core.aubo_motion.selected_context",return_value=model),                     patch.dict(os.environ,{"PYTHONPATH":"bad","AUBO_COMPUTE_BACKEND":"gpu"}):
                interpreter,env=environment(ROOT/"reachability",station)
                self.assertEqual(interpreter,"/usr/bin/python3")
                self.assertEqual(env["AUBO_ANALYSIS_STATION"],station)
                self.assertEqual(env["ROS_DOMAIN_ID"],"85")
                self.assertEqual(env["ROS_LOCALHOST_ONLY"],"1")
                self.assertEqual(env["AUBO_COMPUTE_BACKEND"],"gpu")
                self.assertNotIn("PYTHONPATH",env)

    def test_all_modes_propagate_without_gui_venv(self):
        from core.aubo_motion import environment
        model=dict(joints=["j"+str(i) for i in range(6)],base="base_link",
                   tip="sprayer_tcp",group="manipulator",sha256="a"*64)
        for requested,expected in (("auto","auto"),("gpu","gpu"),("cpu","cpu"),("invalid","cpu")):
            with patch("core.aubo_motion.selected_context",return_value=model), patch.dict(
                    os.environ,{"AUBO_COMPUTE_BACKEND":requested,"VIRTUAL_ENV":"/tmp/gui"}):
                interpreter,env=environment(ROOT/"reachability","robot1")
                self.assertEqual(interpreter,"/usr/bin/python3")
                self.assertEqual(env["AUBO_COMPUTE_BACKEND"],expected)
                self.assertEqual(env["PYTHONNOUSERSITE"],"1")
                self.assertNotIn("VIRTUAL_ENV",env)

    def test_both_entry_points_launch_aubo(self):
        source=(APP/"app/main.py").read_text()
        main=next(n for n in ast.parse(source).body
                  if isinstance(n,ast.FunctionDef) and n.name=="main")
        self.assertIn("from app.aubo_main import main",ast.unparse(main))
        self.assertIn("-m app.aubo_main",(APP/"run.sh").read_text())


if __name__=="__main__":
    unittest.main()
