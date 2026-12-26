"""Native X11 identity checks and optional live Qt foreign-window regression."""
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import Mock

from core.aubo_rviz_window import owned_main_window, is_descendant, window_candidates, reparent_child, child_visible, fit_child


def properties(pid,name="RViz",kind="_NET_WM_WINDOW_TYPE_NORMAL"):
    return (f'_NET_WM_PID(CARDINAL) = {pid}\n'
            f'_NET_WM_NAME(UTF8_STRING) = "{name}"\n'
            f'WM_NAME(STRING) = "{name}"\n'
            f'_NET_WM_WINDOW_TYPE(ATOM) = {kind}\n')


class NativeWindowTests(unittest.TestCase):
    def test_owned_window_not_same_title_from_other_process(self):
        by_id={0x10:properties(12),0x20:properties(99),
               0x30:properties(99,"RViz","_NET_WM_WINDOW_TYPE_DIALOG"),
               0x40:properties(99,"RViz","_NET_WM_WINDOW_TYPE_SPLASH"),
               0x50:properties(99,"Other window")}
        def read(*args):
            if args[1]=="-root":return "_NET_CLIENT_LIST(WINDOW): window id # 0x10, 0x20, 0x30, 0x40, 0x50"
            return by_id[int(args[2],16)]
        self.assertEqual(owned_main_window(99,read),0x20)
        self.assertIsNone(owned_main_window(123,read))

    def test_ambiguous_window_fails_closed(self):
        def read(*args):
            if args[1]=="-root":return "_NET_CLIENT_LIST(WINDOW): window id # 0x10, 0x20"
            return properties(99)
        self.assertIsNone(owned_main_window(99,read))

    def test_tree_fallback_without_window_manager(self):
        def read(*args):
            if args[0]=="xprop":return "_NET_CLIENT_LIST: not found."
            return '  Root window id: 0x1 (the root window)\n     0x20 "RViz": ()\n        0x30 (child)\n'
        self.assertEqual(window_candidates(read),[0x20,0x30])

    def test_confirm_actual_parent_and_reject_unrelated_or_destroyed_window(self):
        def read(*args):
            parent={0x20:0x30,0x30:0x40,0x40:0x1,0x1:0}.get(int(args[2],16))
            return "" if parent is None else f"  Parent window id: 0x{parent:x} (parent)\n"
        self.assertTrue(is_descendant(0x20,0x40,read))
        self.assertFalse(is_descendant(0x20,0x50,read))
        self.assertFalse(is_descendant(0x99,0x40,read))
        self.assertFalse(is_descendant(0x20,0x20,read))

    def test_cyclic_parent_fails_closed(self):
        read=Mock(return_value="  Parent window id: 0x20")
        self.assertFalse(is_descendant(0x20,0x40,read))

    def test_direct_reparent_uses_owned_pid_and_exact_viewport(self):
        parent=0x1
        commands=[]
        def read(*args):
            if args[0]=="xprop":return properties(99)
            return f"Parent window id: {hex(parent)}"
        def command(*args):
            nonlocal parent
            commands.append(args)
            if args[1]=="windowreparent":parent=int(args[3],16)
            return True
        self.assertFalse(reparent_child(0x20,0x30,98,800,600,read,command))
        self.assertEqual(commands,[])
        self.assertTrue(reparent_child(0x20,0x30,99,800,600,read,command))
        self.assertEqual(commands,[("xdotool","windowreparent","0x20","0x30"),
            ("xdotool","windowsize","0x20","800","600"),
            ("xdotool","windowmove","0x20","0","0"),
            ("xdotool","windowmap","0x20")])

    def test_direct_visibility_rejects_wrong_parent_hidden_and_wrong_size(self):
        def read(parent=0x30,mapped="IsViewable",width=800):
            return lambda *args:f"Parent window id: {hex(parent)}\nWidth: {width}\nHeight: 600\nMap State: {mapped}"
        self.assertTrue(child_visible(0x20,0x30,800,600,read()))
        self.assertFalse(child_visible(0x20,0x30,800,600,read(parent=1)))
        self.assertFalse(child_visible(0x20,0x30,800,600,read(mapped="IsUnviewable")))
        self.assertFalse(child_visible(0x20,0x30,800,600,read(width=700)))

    def test_direct_reparent_does_not_accept_failed_command(self):
        read=lambda *args:properties(99) if args[0]=="xprop" else "Parent window id: 0x1"
        self.assertFalse(reparent_child(0x20,0x30,99,800,600,read,Mock(return_value=False)))


class QtReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            raise unittest.SkipTest("PySide6 unavailable")
        if not os.environ.get("DISPLAY"):
            os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        cls.app=QApplication.instance() or QApplication([])

    def test_controls_wait_for_worker_and_native_parent(self):
        from ui.aubo_replay_dialog import AuboReplayPanel
        panel=AuboReplayPanel(lambda:None)
        try:
            self.assertFalse(panel.file_buttons[0].isEnabled())
            panel.worker_ready=True
            panel.maybe_ready()
            self.assertFalse(panel.file_buttons[0].isEnabled())
            panel.embedded=True
            panel.maybe_ready()
            self.assertTrue(panel.file_buttons[0].isEnabled())
            self.assertFalse(panel.play.isEnabled())
            panel.duration=10
            panel.update_controls()
            self.assertTrue(panel.play.isEnabled())
            self.assertTrue(panel.stop.isEnabled())
            self.assertTrue(panel.reset.isEnabled())
            self.assertFalse(panel.slider.isEnabled())
            panel.phase="planning"
            panel.update_controls()
            self.assertFalse(panel.play.isEnabled())
            self.assertFalse(panel.file_buttons[0].isEnabled())
            self.assertTrue(panel.stop.isEnabled())
            panel.phase="painting"
            panel.update_controls()
            self.assertTrue(panel.slider.isEnabled())
            panel.close_session()
            self.assertFalse(panel.file_buttons[0].isEnabled())
            self.assertEqual(panel.duration,0)
            self.assertTrue(panel.start_button.isEnabled())
        finally:panel.deleteLater()

    def test_hud_layout_keeps_viewport_and_full_diagnostics(self):
        from PySide6.QtWidgets import QTabWidget,QWidget
        from PySide6.QtGui import QPalette
        from ui.aubo_replay_dialog import AuboReplayPanel
        from ui.aubo_replay_hud import workspace_tab_style
        tabs=QTabWidget()
        tabs.setObjectName("AuboWorkspaceTabs")
        tabs.tabBar().setObjectName("AuboWorkspaceTabBar")
        tabs.tabBar().setExpanding(False)
        tabs.setDocumentMode(False)
        tabs.tabBar().setDrawBase(False)
        tabs.setStyleSheet(workspace_tab_style())
        tabs.addTab(QWidget(),"CAD / 3D Viewer")
        panel=AuboReplayPanel(lambda:None)
        tabs.addTab(panel,"AUBO i5 – RViz Replay")
        tabs.setCurrentWidget(panel)
        try:
            tabs.resize(480,650)
            tabs.show()
            self.app.processEvents()
            self.assertGreaterEqual(panel.host.width(),350)
            self.assertGreaterEqual(panel.host.height(),250)
            self.assertFalse(tabs.tabBar().drawBase())
            self.assertEqual(panel.host.palette().color(QPalette.ColorRole.Window).name(),"#07111d")
            diagnostic="Native window verification failed. "+"Detailed log " * 80
            panel.set_status(diagnostic,"error")
            self.assertEqual(panel.status.toolTip(),diagnostic)
            self.assertLess(len(panel.status.text()),len(diagnostic))
            self.assertEqual(panel.status.property("state"),"error")
            panel.worker_ready=panel.embedded=True
            panel.maybe_ready()
            self.assertEqual(panel.status.property("state"),"ready")
            self.assertTrue(panel.file_buttons[0].isEnabled())
        finally:
            panel.close_session()
            tabs.close()
            tabs.deleteLater()
            self.app.processEvents()

    def test_progress_and_fatal_diagnostic_are_not_replaced_by_state_json(self):
        from ui.aubo_replay_dialog import AuboReplayPanel
        from unittest.mock import patch
        from PySide6.QtWidgets import QFileDialog
        from PySide6.QtCore import QProcess
        panel=AuboReplayPanel(lambda:None)
        class Process:
            def __init__(self):self.messages=[]
            def state(self):return QProcess.ProcessState.Running
            def write(self,msg):self.messages.append(msg)
            def readAllStandardOutput(self):return b""
            def readAllStandardError(self):return b""
            def deleteLater(self):pass
        try:
            panel.process=Process()
            panel.startup_progress(45,"TF 0/3")
            panel.startup_progress(35,"Still verifying")
            self.assertEqual(panel.progress.value(),45)
            panel.update_controls()
            self.assertTrue(panel.file_buttons[0].isEnabled())
            self.assertFalse(panel.play.isEnabled())
            with patch.object(QFileDialog,"getOpenFileName",return_value=("/tmp/robot1.csv","")):
                panel.load("robot1")
            self.assertIn("robot1",panel.pending_tracks)
            self.assertEqual(panel.process.messages,[])
            panel.worker_ready=panel.embedded=True
            panel.maybe_ready()
            self.assertEqual(panel.progress.value(),100)
            self.assertIn(b'"action": "load"',panel.process.messages[0])
            self.assertFalse(panel.pending_tracks)
            panel.set_failure("Missing exact TF for robot2")
            panel.tail='AUBO_REPLAY {"kind":"state"}'
            panel.finished(1,None)
            self.assertIn("Missing exact TF for robot2",panel.status.toolTip())
            self.assertNotIn("kind",panel.status.toolTip())
            self.assertFalse(panel.file_buttons[0].isEnabled())
        finally:
            panel.process=None
            panel.close_session()
            panel.deleteLater()

    def test_recovers_missing_ready_frame_from_verified_repeated_state(self):
        from ui.aubo_replay_dialog import AuboReplayPanel
        from PySide6.QtCore import QProcess
        from unittest.mock import patch
        from io import StringIO
        import json
        panel=AuboReplayPanel(lambda:None)
        class Process:
            def __init__(self):self.messages=[];self.stdout=b"";self.stderr=b""
            def state(self):return QProcess.ProcessState.Running
            def readAllStandardOutput(self):
                data=self.stdout;self.stdout=b"";return data
            def readAllStandardError(self):
                data=self.stderr;self.stderr=b"";return data
            def write(self,data):self.messages.append(data)
            def deleteLater(self):pass
        try:
            panel.process=Process()
            panel.log_file=StringIO()
            panel.startup_progress(45,"TF 0/3 · RViz attaching · models 0/3")
            # PID-only event lost. Repeated complete window offers are idempotent.
            with patch.object(panel,"verify_embedding") as verify:
                panel.attach_window(123,456)
                panel.attach_window(123,456)
                verify.assert_called_once()
            self.assertEqual(panel.rviz_pid,123)
            state=dict(kind="state",ready=True,domain=86,tf_verified=3,models=3,
                       elapsed=0.,duration=0.,x=0.,playing=False,verified_frames=76,
                       stations={s:dict(path="",state="No CSV loaded",spray=False) for s in ("robot1","robot2","robot3")})
            # Verified worker state alone does not bypass native window gate.
            panel.handle_replay_event(state)
            self.assertTrue(panel.worker_ready)
            self.assertFalse(panel.ready)
            panel.worker_ready=False
            panel.embedded=True
            panel.pending_tracks["robot1"]="/tmp/robot1.csv"
            panel.process.stderr=b"Native renderer output without a newline"
            panel.read_native_output()
            panel.process.stdout=("AUBO_REPLAY "+json.dumps(state)+"\n").encode()
            panel.read_output()
            self.assertTrue(panel.ready)
            self.assertEqual(panel.progress.value(),100)
            self.assertTrue(panel.file_buttons[0].isEnabled())
            self.assertEqual(len(panel.process.messages),1)
            self.assertIn("TCP 76",panel.status.toolTip())
            for i in range(20):
                state["verified_frames"]+=1
                panel.process.stdout=("AUBO_REPLAY "+json.dumps(state)+"\n").encode()
                panel.read_output()
            self.assertEqual(panel.log_file.getvalue().count('"kind": "state"'),1)
            self.assertEqual(len(panel.process.messages),1)
            self.assertIn("Native renderer output",panel.log_file.getvalue())
        finally:
            panel.process=None
            panel.close_session()
            panel.deleteLater()
    
    def test_native_window_embeds_and_survives_tab_switch(self):
        # This exercises real X11 reparenting using a tiny foreign Qt test
        # window, not RViz/ROS rendering; actual ROS validation is separate.
        if self.app.platformName().lower()!="xcb":
            self.skipTest("Requires X11/XWayland Qt xcb display")
        from PySide6.QtWidgets import QMainWindow,QTabWidget,QWidget
        from core.aubo_rviz_window import requirements
        requirements()
        from ui.aubo_replay_dialog import AuboReplayPanel
        host=QMainWindow()
        tabs=QTabWidget();cad=QWidget()
        panel=AuboReplayPanel(lambda:None)
        tabs.addTab(cad,"CAD");tabs.addTab(panel,"RViz")
        host.setCentralWidget(tabs);host.resize(900,700);host.show();tabs.setCurrentWidget(panel)
        child=subprocess.Popen([sys.executable,"-c",
            "from PySide6.QtWidgets import QApplication,QMainWindow; a=QApplication([]); "
            "w=QMainWindow();w.setWindowTitle('RViz native test fixture');w.show();a.exec()"],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+10
            xid=None
            while xid is None and time.monotonic()<deadline:
                self.app.processEvents();xid=owned_main_window(child.pid);time.sleep(.05)
            self.assertIsNotNone(xid)
            panel.rviz_pid=child.pid
            panel.attach_window(child.pid,xid);panel.worker_ready=True
            deadline=time.monotonic()+10
            while not panel.embedded and time.monotonic()<deadline:
                self.app.processEvents();time.sleep(.05)
            self.assertTrue(panel.embedded)
            self.assertTrue(panel.ready)
            self.assertTrue(is_descendant(xid,int(panel.host.winId())))
            tabs.setCurrentWidget(cad);self.app.processEvents()
            tabs.setCurrentWidget(panel);self.app.processEvents()
            self.assertEqual(panel.rviz_xid,xid)
            self.assertTrue(is_descendant(xid,int(panel.host.winId())))
        finally:
            child.terminate()
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            panel.close_session();host.close();self.app.processEvents()


if __name__=="__main__":
    unittest.main()
