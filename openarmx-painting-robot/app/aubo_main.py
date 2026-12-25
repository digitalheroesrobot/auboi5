"""AUBO GUI entry point; legacy seven-axis algorithms remain isolated."""
from pathlib import Path
import os
import shlex
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = PROJECT_ROOT.parent
# The shared TCP definition is pure Python and also works with the GUI venv.
sys.path.insert(0, str(WORKSPACE/"src/auboi5_painting_moveit"))

from PySide6.QtCore import QProcess, QSettings
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox, QLabel
from app.main_window import MainWindow, MM_PER_UNIT
from ui.hud import load_local_fonts, apply_hud_style
from ui.aubo_robot_dialog import AuboRobotDialog


REASON = "AUBO ATX available; AT2–AT5 and validated joint export require the six-axis motion adapter."


class AuboWindow(MainWindow):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.product_file_settings = QSettings("DigitalHeroesRobot","AuboI5PaintingRobot")
        self.setWindowTitle("AUBO i5 PAINTING CONTROL SYSTEM — SIMULATION")
        for label in self.findChildren(QLabel):
            if label.text()=="OPENARMX PAINTING CONTROL SYSTEM":
                label.setText("AUBO i5 PAINTING CONTROL SYSTEM")
        for index in range(self.viewer.robot_selector.count()):
            self.viewer.robot_selector.setItemText(index,f"AUBO {index+1}")
        self.viewer.robot_selector.setToolTip("Select the logical installation station; preview uses the standard i5 proxy.")
        self.runtime_recovery_requested.connect(self._aubo_recovery_requested)
        self.runtime_retry_button.setText("CHECK")
        self.runtime_retry_button.clicked.connect(self.check_moveit)
        self._check = QProcess(self)
        self._check.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._check.finished.connect(self._check_finished)
        self._check.errorOccurred.connect(lambda _: self.runtime_readiness_label.setText("AUBO CHECK: process error"))
        self.runtime_readiness_label.setText("AUBO i5 proxy · MoveIt not checked\n"+REASON)
        self.runtime_readiness_label.setWordWrap(True)
        self._gate()

    def _build_left_panel(self):
        panel = super()._build_left_panel()
        self.aubo_tcp_button = QPushButton("AUBO ROBOT / SPRAYER TCP")
        self.aubo_tcp_button.setObjectName("PrimaryButton")
        self.aubo_tcp_button.clicked.connect(self.open_robot_preview)
        panel.layout().insertWidget(panel.layout().indexOf(self.world_robot_settings_button)+1,self.aubo_tcp_button)
        return panel

    def open_robot_preview(self):
        if self._operation_running:
            return
        try:
            product = None
            if self.current_mesh is not None and self._source_unit_ready():
                vertices=np.asarray(self.current_mesh.vertices,float)*MM_PER_UNIT[self.coordinate_unit]/1000.
                t=self._get_selected_robot_product_transform()
                vertices=vertices@t[:3,:3].T+t[:3,3]
                product=(vertices,np.asarray(self.current_mesh.faces,int).copy())
            dialog=AuboRobotDialog(WORKSPACE,self,product,self.selected_robot)
            dialog.exec()
            from core.aubo_atx import identity
            if getattr(self,"_aubo_atx_model_sha",None) and self._aubo_atx_model_sha!=identity()[1]:
                self._atx_handoff=None
                self._side_optimization_handoff=None
                self._refresh_workflow_ui()
                self.status_bar.showMessage("AUBO TCP changed. Run ATX again before reusing waypoints.",15000)
            self.runtime_readiness_label.setText("AUBO TCP preview closed · recheck after any changes\n"+REASON)
        except Exception as exc:
            QMessageBox.warning(self,"AUBO robot / TCP",str(exc))

    def _gate(self):
        # The original analysis implementations and callbacks remain in place;
        # only this new AUBO window prevents entry into the legacy runtime.
        for name in ("standard_waypoints_button","merge_at4_button","at5_import_button",
                     "analyse_trajectory_button","analyse_trajectory_2_button",
                     "analyse_trajectory_3_button","analyse_trajectory_4_button",
                     "analyse_trajectory_5_button","standard_waypoint_report_button"):
            button=getattr(self,name,None)
            if button is not None:
                button.setEnabled(False)
                button.setToolTip(REASON)

    def _refresh_workflow_ui(self):
        super()._refresh_workflow_ui()
        self._gate()

    def _refresh_analysis_buttons(self):
        super()._refresh_analysis_buttons()
        self._gate()

    def _blocked(self,*args,**kwargs):
        QMessageBox.information(self,"AUBO integration",REASON)
        return False

    _generate_standard_waypoints = _blocked
    _analyse_interactive_trajectory = _analyse_fixed_x_trajectory = _blocked
    _analyse_trajectory_3 = _analyse_trajectory_4 = _analyse_trajectory_5 = _blocked
    _merge_at4_trajectories = _export_confirmed_x_jobs = _blocked

    def _aubo_recovery_requested(self,mode):
        # Robot1's legacy GUI queues the ATX worker for its old readiness
        # monitor. Start that exact worker; the AUBO adapter itself performs
        # all real live model, domain and scene checks before any scan.
        if mode != "pose_x":
            self._blocked()
            return
        worker=self._atx_pending_worker
        if worker is None:return
        self._atx_pending_worker=None
        if self._atx_stop.is_set():
            worker.deleteLater()
            self._atx_failed("ATX cancelled.")
            return
        self._atx_progress.stage.setText("Verifying dedicated AUBO simulation…")
        self._worker=worker
        worker.start()

    def _atx_completed(self,result):
        self._aubo_atx_model_sha=result[0].get("robot_model_sha256")
        return super()._atx_completed(result)

    def _validate_atx_handoff(self,handoff):
        from core.aubo_atx import identity
        if getattr(self,"_aubo_atx_model_sha",None)!=identity()[1]:
            self._atx_handoff=None
            raise ValueError("AUBO TCP or model changed; rerun ATX.")
        return super()._validate_atx_handoff(handoff)

    def _export_analysis_route_csv(self, *args, **kwargs):
        return self._export_current_route_csv(REASON)

    def check_moveit(self):
        if self._operation_running or self._check.state()!=QProcess.ProcessState.NotRunning:
            return
        self.runtime_readiness_label.setText("Checking AUBO MoveIt on local domain 85…")
        # System ROS Python, not the GUI virtual environment. Never launch
        # an OpenArmX node or a physical AUBO driver.
        command=("source /opt/ros/humble/setup.bash && source "+
                 shlex.quote(str(WORKSPACE/"install/setup.bash"))+
                 " && export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1"
                 " && timeout 60s ros2 run auboi5_painting_moveit check_simulation.py --require-sprayer")
        self._check.start("/bin/bash",["-c",command])

    def _check_finished(self,code,_):
        result=bytes(self._check.readAllStandardOutput()).decode("utf-8","replace")
        self.runtime_readiness_label.setText(
            ("AUBO simulation smoke test PASSED" if code==0 else "AUBO simulation check FAILED")+"\n"+REASON)
        QMessageBox.information(self,"AUBO MoveIt check",result[-4000:] or f"Exit code {code}. Start the simulation first.")

    def closeEvent(self,event):
        if hasattr(self,"_check") and self._check.state()!=QProcess.ProcessState.NotRunning:
            self._check.kill()
            self._check.waitForFinished(1000)
        super().closeEvent(event)


def main():
    os.environ["AUBO_PAINTING_MODE"]="1"
    app=QApplication(sys.argv)
    app.setApplicationName("AUBO i5 Painting Control System")
    fonts=load_local_fonts(PROJECT_ROOT)
    apply_hud_style(app,fonts)
    window=AuboWindow(project_root=PROJECT_ROOT,fonts=fonts)
    window.show()
    return app.exec()


if __name__=="__main__":
    sys.exit(main())
