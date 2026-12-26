"""Central workspace panel for an actual ROS 2/RViz three-station replay."""
import json
import os
from pathlib import Path
import shlex
import tempfile
import time

import numpy as np
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QEvent
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                                QPushButton, QFileDialog, QSlider, QMessageBox,
                                QSizePolicy)
from auboi5_painting_moveit.tcp import model_identity
from core.aubo_preview import load_model
from core.aubo_replay import STATIONS
from core.aubo_rviz import DOMAIN, base_matrix
from core.aubo_rviz_window import (requirements, direct_parent, reparent_child, fit_child, child_visible, owned_window_id)


class AuboReplayPanel(QWidget):
    """Own one replay worker, its temporary inputs and its embedded RViz window.

    The CAD viewer is a separate tab. Switching tabs never launches another
    worker or discards the three loaded tracks. Close Simulation stops only
    domain 86; the app-owned analysis MoveIt on domain 85 is independent.
    """
    def __init__(self, snapshot, parent=None):
        super().__init__(parent)
        self.snapshot=snapshot
        self.process=None;self.temp=None
        self.ready=False;self.worker_ready=False;self.embedded=False
        self.playing=False;self.closing=False
        self.duration=0.;self.output="";self.tail=""
        self.rviz_pid=None;self.rviz_xid=None;self.embed_deadline=0.
        self.attempted=False
        layout=QVBoxLayout(self)
        layout.setContentsMargins(6,6,6,6)
        layout.setSpacing(5)
        top=QHBoxLayout()
        self.status=QLabel("Start the three-robot RViz simulation to load AT4 CSV files.")
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        top.addWidget(self.status,1)
        self.start_button=QPushButton("Start simulation")
        self.start_button.clicked.connect(self.start)
        self.close_button=QPushButton("Close simulation")
        self.close_button.clicked.connect(self.close_session)
        top.addWidget(self.start_button);top.addWidget(self.close_button)
        layout.addLayout(top)
        self.labels={};self.file_buttons=[]
        for station in STATIONS:
            row=QHBoxLayout()
            label=QLabel(station.upper())
            row.addWidget(label)
            load=QPushButton("Load CSV")
            load.clicked.connect(lambda checked=False,s=station:self.load(s))
            clear=QPushButton("Clear")
            clear.clicked.connect(lambda checked=False,s=station:self.send("clear",station=s))
            self.file_buttons.extend((load,clear))
            row.addWidget(load);row.addWidget(clear)
            label=QLabel("No CSV loaded")
            label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
            label.setMinimumWidth(0)
            self.labels[station]=label
            row.addWidget(label,1)
            layout.addLayout(row)
        controls=QHBoxLayout()
        self.play=QPushButton("Play")
        self.play.clicked.connect(lambda:self.send("pause" if self.playing else "play"))
        self.stop=QPushButton("Stop")
        self.stop.setToolTip("Stop playback at the current frame")
        self.stop.clicked.connect(lambda:self.send("pause"))
        self.reset=QPushButton("Reset")
        self.reset.setToolTip("Stop playback and return to the start")
        self.reset.clicked.connect(lambda:self.send("reset"))
        self.clear_all=QPushButton("Clear all")
        self.clear_all.clicked.connect(lambda:self.send("clear_all"))
        for button in (self.play,self.stop,self.reset,self.clear_all):controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)
        timeline=QHBoxLayout()
        self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,100000)
        self.slider.sliderReleased.connect(lambda:self.send("seek",fraction=self.slider.value()/self.slider.maximum()))
        timeline.addWidget(self.slider,1)
        self.time_label=QLabel("0.00 s")
        timeline.addWidget(self.time_label)
        layout.addLayout(timeline)
        self.host=QWidget()
        self.host.setAttribute(Qt.WidgetAttribute.WA_NativeWindow,True)
        self.host.setStyleSheet("background: #182331;")
        self.host.installEventFilter(self)
        self.host.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.host.setMinimumHeight(230)
        self.host_layout=QVBoxLayout(self.host)
        self.host_layout.setContentsMargins(0,0,0,0)
        self.placeholder=QLabel("RViz will appear here")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setStyleSheet("background-color: #182331; color: #A0B4C2;")
        self.host_layout.addWidget(self.placeholder,1)
        layout.addWidget(self.host,1)
        note=QLabel("AT4 paint-only replay: gaps hold a known endpoint. Approach, transfer, final stop and inter-robot collisions are not certified. Restart after CAD or station settings change.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.embed_timer=QTimer(self)
        self.embed_timer.setInterval(200)
        self.embed_timer.timeout.connect(self.verify_embedding)
        self.update_controls()

    def update_controls(self):
        active=self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning
        self.start_button.setEnabled(not active and not self.closing)
        self.close_button.setEnabled(active and not self.closing)
        for button in self.file_buttons+[self.clear_all]:button.setEnabled(self.ready and not self.closing)
        for widget in (self.play,self.stop,self.reset,self.slider):
            widget.setEnabled(self.ready and self.duration>0 and not self.closing)

    def start(self):
        if self.closing or self.process is not None:return
        self.attempted=True
        try:
            if QGuiApplication.platformName().lower()!="xcb" or not os.environ.get("DISPLAY"):
                raise RuntimeError("Embedded RViz needs X11/XWayland. Restart the app with QT_QPA_PLATFORM=xcb on an X11-capable desktop.")
            requirements()
            workspace,settings,product=self.snapshot()
            workspace=Path(workspace)
            model,_=load_model(workspace)
            for station in STATIONS:base_matrix(settings["robots"][station])
            self.temp=tempfile.TemporaryDirectory(prefix="aubo-rviz-")
            directory=Path(self.temp.name)
            config=dict(robots=settings["robots"],embed_rviz=True,
                        workspace_conveyor_speed_mm_s=float(settings["workspace_conveyor_speed_mm_s"]),
                        model_sha256=model_identity(model),product_matrix=None)
            if product is not None:
                import trimesh
                vertices,faces,matrix=product
                mesh=trimesh.Trimesh(vertices=np.asarray(vertices,float),faces=np.asarray(faces,int),process=False)
                mesh.export(str(directory/"product.stl"))
                config["product_matrix"]=np.asarray(matrix,float).tolist()
            (directory/"settings.json").write_text(json.dumps(config,allow_nan=False))
            self.output=self.tail=""
            self.host.winId()
            self.worker_ready=self.embedded=self.ready=self.playing=False
            self.rviz_pid=self.rviz_xid=None
            self.duration=0.
            self.status.setText("Starting ROS 2 and verifying all three robot TF trees…")
            self.placeholder.setText("Starting RViz…")
            self.placeholder.show()
            self.process=QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyReadStandardOutput.connect(self.read_output)
            self.process.finished.connect(self.finished)
            self.process.errorOccurred.connect(self.process_error)
            env=QProcessEnvironment.systemEnvironment()
            for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX",
                        "QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH","QML2_IMPORT_PATH"):
                env.remove(key)
            env.insert("PYTHONNOUSERSITE","1")
            env.insert("QT_QPA_PLATFORM","xcb")
            self.process.setProcessEnvironment(env)
            command=("source /opt/ros/humble/setup.bash && source "+shlex.quote(str(workspace/"install/setup.bash"))+
                     f" && export ROS_DOMAIN_ID={DOMAIN} ROS_LOCALHOST_ONLY=1 && exec "+
                     shlex.join(["/usr/bin/python3","-u",str(workspace/"reachability/Aubo_RViz_Replay.py"),str(directory)]))
            self.process.start("/bin/bash",["-c",command])
        except Exception as exc:
            self.status.setText(str(exc))
            self.placeholder.setText("RViz not started")
            self.close_session(preserve_status=True)
        self.update_controls()

    def send(self,action,**data):
        if self.ready and not self.closing and self.process is not None:
            self.process.write((json.dumps(dict(action=action,**data))+"\n").encode())

    def load(self,station):
        self.send("pause")
        path,_=QFileDialog.getOpenFileName(self,f"Load {station.upper()} AT4 CSV","","AT4 CSV (*.csv)")
        if path:self.send("load",station=station,path=path)

    def viewport_size(self):
        scale=float(self.host.devicePixelRatioF())
        return max(1,round(self.host.width()*scale)),max(1,round(self.host.height()*scale))

    def attach_window(self,pid,xid):
        if (self.closing or not isinstance(pid,int) or pid<=0 or self.rviz_pid!=pid
                or not isinstance(xid,int) or xid<=0 or self.rviz_xid is not None):
            raise RuntimeError("Unexpected native RViz window identity")
        self.rviz_xid=xid
        self.embed_deadline=time.monotonic()+45.
        self.embed_timer.start()
        self.verify_embedding()

    def verify_embedding(self):
        if self.closing or self.rviz_xid is None:return
        if self.embedded:
            return
        parent=int(self.host.winId())
        width,height=self.viewport_size()
        if reparent_child(self.rviz_xid,parent,self.rviz_pid,width,height):
            self.placeholder.hide()
            if self.host.isVisible() and child_visible(self.rviz_xid,parent,width,height):
                # The Qt5 host initializes Ogre only once this native child is
                # actually visible and sized, never as a standalone RViz UI.
                if self.temp is not None:
                    (Path(self.temp.name)/"rviz-attached").touch()
                self.embedded=True
                self.embed_timer.stop()
                self.maybe_ready()
                return
        if time.monotonic()>self.embed_deadline:
            self.status.setText("Direct RViz X11 embedding failed. Check xdotool, x11-utils and the X11 desktop.")
            self.close_session(preserve_status=True)

    def eventFilter(self,obj,event):
        if obj is self.host and event.type() in (QEvent.Type.Resize,QEvent.Type.Show):
            if getattr(self,"embedded",False) and self.rviz_xid is not None:
                QTimer.singleShot(0,self.fit_viewport)
        return super().eventFilter(obj,event)

    def fit_viewport(self):
        if not self.embedded or self.closing or self.rviz_xid is None:return
        parent=int(self.host.winId())
        if not owned_window_id(self.rviz_xid,self.rviz_pid) or direct_parent(self.rviz_xid)!=parent:
            self.ready=False
            self.status.setText("RViz lost its native viewport parent; stopping the owned session.")
            self.close_session(preserve_status=True)
            return
        fit_child(self.rviz_xid,*self.viewport_size())

    def maybe_ready(self):
        self.ready=self.worker_ready and self.embedded and not self.closing
        if self.ready:self.status.setText(f"ROS domain {DOMAIN} · three live TF trees verified · RViz embedded")
        self.update_controls()

    def read_output(self):
        if self.process is None:return
        self.output+=bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        while "\n" in self.output:
            line,self.output=self.output.split("\n",1)
            self.tail=(self.tail+line+"\n")[-6000:]
            if self.closing or not line.startswith("AUBO_REPLAY "):continue
            try:msg=json.loads(line[len("AUBO_REPLAY "):])
            except ValueError:continue
            kind=msg.get("kind")
            if kind=="building_renderer":
                self.status.setText("First launch: building the native RViz RenderPanel host…")
            elif kind=="rviz_process":
                self.rviz_pid=msg.get("pid")
            elif kind=="rviz_window":
                try:self.attach_window(msg.get("pid"),msg.get("xid"))
                except Exception as exc:
                    self.status.setText(str(exc))
                    QTimer.singleShot(0,lambda:self.close_session(preserve_status=True))
            elif kind=="ready":
                self.worker_ready=True
                self.maybe_ready()
            elif kind=="state":
                self.duration=msg["duration"];self.playing=msg["playing"]
                if self.ready:
                    self.status.setText(f"ROS domain {DOMAIN} · three TF trees verified · live TCP checks: {msg['verified_frames']}")
                self.play.setText("Pause" if self.playing else "Play")
                if not self.slider.isSliderDown():
                    self.slider.setValue(round(self.slider.maximum()*msg["elapsed"]/self.duration) if self.duration else 0)
                self.time_label.setText(f"{msg['elapsed']:.2f} / {self.duration:.2f} s  |  X {msg['x']:.3f} m")
                for station,state in msg["stations"].items():
                    value=(state["path"]+" — " if state["path"] else "")+state["state"]
                    self.labels[station].setText(value);self.labels[station].setToolTip(value)
            elif kind in ("error","fatal"):
                if kind=="fatal":
                    self.ready=False;self.worker_ready=False
                    self.status.setText(msg["message"])
                else:QMessageBox.warning(self,"RViz replay",msg["message"])
            elif kind=="closed":
                self.ready=False;self.worker_ready=False
                self.status.setText("RViz closed.")
            self.update_controls()

    def process_error(self,_error):
        if not self.closing and self.process is not None:
            self.ready=False;self.worker_ready=False
            self.status.setText("ROS replay error: "+self.process.errorString())
            if self.process.state()==QProcess.ProcessState.NotRunning:
                self.release_session()
            self.update_controls()

    def finished(self,exit_code,_status):
        self.read_output()
        if self.closing:return
        if exit_code:self.status.setText("ROS replay stopped with an error. "+self.tail[-1000:])
        else:self.status.setText("RViz closed. Start simulation to open a new session.")
        self.release_session()
        self.update_controls()

    def release_session(self):
        """Release the native child only after its owning process exits."""
        self.embed_timer.stop()
        if self.process is not None:
            self.process.deleteLater()
            self.process=None
        if self.temp is not None:
            self.temp.cleanup();self.temp=None
        self.ready=self.worker_ready=self.embedded=self.playing=False
        self.rviz_pid=self.rviz_xid=None
        self.duration=0.
        self.play.setText("Play")
        self.slider.setValue(0);self.time_label.setText("0.00 s")
        for label in self.labels.values():label.setText("No CSV loaded");label.setToolTip("")
        self.placeholder.setText("RViz will appear here");self.placeholder.show()

    def close_session(self,checked=False,*,preserve_status=False):
        if self.closing:return
        self.closing=True;self.ready=False
        self.embed_timer.stop()
        self.update_controls()
        if self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.write(b'{"action":"close"}\n')
            self.process.closeWriteChannel()
            if not self.process.waitForFinished(12000):
                self.process.terminate()
                if not self.process.waitForFinished(12000):
                    self.process.kill()
                    self.process.waitForFinished(3000)
        # Never remove temporary files while the worker is still alive.
        if self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning:
            self.status.setText("RViz worker is still stopping; retry Close simulation.")
        else:
            self.release_session()
            if not preserve_status:self.status.setText("Simulation closed. Start simulation to replay CSV files.")
        self.closing=False
        self.update_controls()
