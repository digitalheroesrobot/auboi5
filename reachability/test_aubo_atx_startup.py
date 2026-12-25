"""Offline checks of the AUBO ATX/MoveIt gate, without ROS or Qt."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/"aubo-painting-robot"/"app"


def method(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    scope = {"REASON": "legacy blocked"}
    exec(compile(module, str(path), "exec"), scope)
    return scope[name]


GATE = method(APP/"aubo_main.py", "_gate")
RECOVER = method(APP/"aubo_main.py", "_aubo_recovery_requested")
FINISH = method(APP/"aubo_main.py", "_check_finished")
FINISH_PENDING = method(APP/"aubo_main.py", "_finish_pending_atx")
BASE_FINISH = method(APP/"main_window.py", "_atx_runtime_finished")


class StartupGateTests(unittest.TestCase):
    def window(self, *, ready=False, owned=False, starting=True):
        return SimpleNamespace(
            _simulation_starting=starting, _trajectory_runtime_ready=ready,
            _supervisor_ready=owned, _atx_pending_worker=Mock(),
            _atx_progress=Mock(), _atx_stop=Mock(), _closing=False,
            _start_supervisor=Mock(), _run_moveit_check=Mock(),
            _atx_runtime_finished=Mock(), _finish_pending_atx=Mock(),
            _check_output=Mock(), _check_tail="verification log", _check_popup=False,
            _refresh_workflow_ui=Mock(), runtime_readiness_label=Mock(),
            status_bar=Mock())

    def test_startup_does_not_disable_atx(self):
        w=self.window()
        w.atx_button=Mock()
        w.analyse_trajectory_2_button=Mock()
        w.standard_waypoints_button=Mock()
        GATE(w)
        w.atx_button.setEnabled.assert_not_called()
        w.analyse_trajectory_2_button.setEnabled.assert_called_once_with(False)
        w.standard_waypoints_button.setEnabled.assert_called_once_with(False)

    def test_waiting_request_does_not_start_worker(self):
        w=self.window()
        RECOVER(w,"pose_x")
        w._atx_runtime_finished.assert_not_called()
        w._atx_pending_worker.start.assert_not_called()
        w._start_supervisor.assert_not_called()
        w._atx_progress.update_progress.assert_called_once()

    def test_ready_owned_request_runs(self):
        w=self.window(ready=True,owned=True,starting=False)
        RECOVER(w,"pose_x")
        self.assertTrue(w._atx_runtime_finished.call_args.args[0]["trajectory_ready"])

    def test_unowned_request_retries_startup_even_if_ready_flag_stale(self):
        w=self.window(ready=True,owned=False,starting=False)
        RECOVER(w,"pose_x")
        w._atx_runtime_finished.assert_not_called()
        w._start_supervisor.assert_called_once()

    def test_owned_failed_check_retries(self):
        w=self.window(ready=False,owned=True,starting=False)
        RECOVER(w,"pose_x")
        w._run_moveit_check.assert_called_once()
        w._atx_runtime_finished.assert_not_called()

    def test_check_success_releases_queued_request(self):
        w=self.window(owned=True)
        FINISH(w,0,None)
        self.assertTrue(w._trajectory_runtime_ready)
        self.assertFalse(w._simulation_starting)
        self.assertTrue(w._finish_pending_atx.call_args.args[0])

    def test_check_failure_or_missing_owner_rejects_queued_request(self):
        for code,owned in ((1,True),(0,False)):
            w=self.window(owned=owned)
            FINISH(w,code,None)
            self.assertFalse(w._trajectory_runtime_ready)
            self.assertFalse(w._finish_pending_atx.call_args.args[0])

    def test_cancelled_pending_worker_not_released(self):
        w=self.window()
        w._atx_pending_worker=None
        FINISH_PENDING(w,True,"ready")
        w._atx_runtime_finished.assert_not_called()

    def test_base_worker_only_starts_after_approved_result(self):
        for ready in (True,False):
            w=self.window()
            w._atx_stop.is_set.return_value=False
            w._atx_failed=Mock()
            worker=w._atx_pending_worker
            BASE_FINISH(w,{"trajectory_ready":ready,"trajectory_reason":"test"})
            if ready:worker.start.assert_called_once()
            else:
                worker.start.assert_not_called()
                worker.deleteLater.assert_called_once()
                w._atx_failed.assert_called_once()

    def test_all_aubo_stations_take_deferred_dispatch(self):
        tree=ast.parse((APP/"main_window.py").read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_analyse_trajectory_x")
        dispatch=next(n for n in ast.walk(fn) if isinstance(n,ast.If) and "aubo_simulation" in ast.unparse(n.test))
        condition=compile(ast.Expression(dispatch.test),"<dispatch>","eval")
        for robot in ("robot1","robot2","robot3"):
            self.assertFalse(eval(condition,{"self":SimpleNamespace(selected_robot=robot,aubo_simulation=True)}))
        self.assertTrue(eval(condition,{"self":SimpleNamespace(selected_robot="robot2",aubo_simulation=False)}))


if __name__=="__main__":
    unittest.main()
