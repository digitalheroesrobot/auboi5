"""Central workspace panel for an actual ROS 2/RViz three-station replay."""
import json
import os
from pathlib import Path
import shlex
import tempfile
import time

import numpy as np
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QEvent
from PySide6.QtGui import QGuiApplication, QPalette, QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                                QPushButton, QFileDialog, QSlider, QMessageBox,
                                QSizePolicy, QFrame, QMenu, QProgressBar)
from auboi5_painting_moveit.tcp import model_identity
from core.aubo_preview import load_model
from core.aubo_replay import STATIONS
from core.aubo_rviz import DOMAIN, base_matrix, STATION_COLORS
from ui.aubo_replay_hud import replay_style
from core.aubo_rviz_window import (requirements, direct_parent, reparent_child, fit_child, child_visible, owned_window_id)


class ReplayText(QLabel):
    """Single-line HUD text with full diagnostics available on hover/copy."""
    def __init__(self,text="",parent=None):
        super().__init__(parent)
        self._full_text=""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self,text):
        self._full_text=str(text)
        self.setToolTip(self._full_text)
        self._refresh()

    def _refresh(self):
        line=" ".join(self._full_text.split())
        super().setText(self.fontMetrics().elidedText(line,Qt.TextElideMode.ElideRight,max(0,self.contentsRect().width())))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._refresh()

    def contextMenuEvent(self,event):
        menu=QMenu(self)
        copy=menu.addAction("Copy full text")
        if menu.exec(event.globalPos())==copy:
            QGuiApplication.clipboard().setText(self._full_text)


def hud_frame(name):
    frame=QFrame()
    frame.setObjectName(name)
    frame.setFrameShape(QFrame.Shape.NoFrame)
    return frame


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
        self.phase="idle";self.approach_ready=False;self.elapsed=0.;self.planner_active=False
        self.duration=0.;self.output="";self.tail=""
        self.rviz_pid=None;self.rviz_xid=None;self.embed_deadline=0.
        self.attempted=False
        self.pending_tracks={}
        self.failure_message=""
        self.native_tail=""
        self.log_path=Path.home()/".cache/auboi5/simulation/replay.log"
        self.log_file=None
        self.log_state_signature=None
        self.setObjectName("AuboReplayPanel")
        self.setStyleSheet(replay_style())
        layout=QVBoxLayout(self)
        layout.setContentsMargins(0,4,0,0)
        layout.setSpacing(5)

        header=hud_frame("ReplayHeader")
        top=QHBoxLayout(header)
        top.setContentsMargins(9,4,7,4)
        top.setSpacing(6)
        self.status=ReplayText("Start simulation to load AT4/AT5 CSV files.")
        self.status.setObjectName("ReplayStatus")
        self.status.setProperty("state","idle")
        top.addWidget(self.status,1)
        self.start_button=QPushButton("Start simulation")
        self.start_button.setObjectName("ReplayPrimary")
        self.start_button.clicked.connect(self.start)
        self.close_button=QPushButton("Close simulation")
        self.close_button.setObjectName("ReplayClose")
        self.close_button.clicked.connect(self.close_session)
        top.addWidget(self.start_button);top.addWidget(self.close_button)
        layout.addWidget(header)
        self.progress=QProgressBar()
        self.progress.setObjectName("ReplayStartupProgress")
        self.progress.setRange(0,100)
        self.progress.setTextVisible(True)
        self.progress.setFormat("Starting · %p%")
        self.progress.hide()
        layout.addWidget(self.progress)

        tracks=hud_frame("ReplayTracks")
        tracks_layout=QVBoxLayout(tracks)
        tracks_layout.setContentsMargins(9,5,7,5)
        tracks_layout.setSpacing(3)
        self.labels={};self.file_buttons=[]
        for station,color in zip(STATIONS,STATION_COLORS):
            row=QHBoxLayout()
            row.setSpacing(6)
            name=QLabel(station.upper().replace("ROBOT","ROBOT "))
            name.setObjectName("ReplayStation")
            name.setStyleSheet("color: #%02x%02x%02x;"%tuple(round(v*255) for v in color))
            row.addWidget(name)
            label=ReplayText("No CSV loaded")
            label.setObjectName("ReplayTrackFile")
            self.labels[station]=label
            row.addWidget(label,1)
            load=QPushButton("Load CSV")
            load.clicked.connect(lambda checked=False,s=station:self.load(s))
            clear=QPushButton("Clear")
            clear.clicked.connect(lambda checked=False,s=station:self.clear_track(s))
            self.file_buttons.extend((load,clear))
            row.addWidget(load);row.addWidget(clear)
            tracks_layout.addLayout(row)
        layout.addWidget(tracks)

        # A one-pixel dark HUD frame outside the native child. The child itself
        # has no border, margin, or layout padding, so its XID fills the scene.
        viewport=hud_frame("ReplayViewportFrame")
        viewport_layout=QVBoxLayout(viewport)
        viewport_layout.setContentsMargins(1,1,1,1)
        viewport_layout.setSpacing(0)
        self.host=QWidget()
        self.host.setObjectName("ReplayViewport")
        self.host.setAttribute(Qt.WidgetAttribute.WA_NativeWindow,True)
        self.host.setAttribute(Qt.WidgetAttribute.WA_StyledBackground,True)
        palette=self.host.palette()
        palette.setColor(QPalette.ColorRole.Window,QColor("#07111D"))
        self.host.setPalette(palette)
        self.host.setAutoFillBackground(True)
        self.host.installEventFilter(self)
        self.host.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.host.setMinimumHeight(150)
        self.host_layout=QVBoxLayout(self.host)
        self.host_layout.setContentsMargins(0,0,0,0)
        self.host_layout.setSpacing(0)
        self.placeholder=QLabel("RViz will appear here")
        self.placeholder.setObjectName("ReplayPlaceholder")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.host_layout.addWidget(self.placeholder,1)
        viewport_layout.addWidget(self.host,1)
        layout.addWidget(viewport,1)

        transport=hud_frame("ReplayTransport")
        transport_layout=QVBoxLayout(transport)
        transport_layout.setContentsMargins(7,4,7,4)
        transport_layout.setSpacing(3)
        controls=QHBoxLayout()
        controls.setSpacing(5)
        self.play=QPushButton("Play")
        self.play.setObjectName("ReplayPrimary")
        self.play.clicked.connect(lambda:self.send("pause" if self.playing else "play"))
        self.play.setToolTip("Play the precomputed MoveGroup approach, then the loaded CSVs; no painting preflight")
        self.check_play=QPushButton("Validate & Play")
        self.check_play.setToolTip("Optional combined collision preflight and planned initial MoveGroup approaches")
        self.check_play.clicked.connect(lambda:self.send("check_play"))
        self.retry_approach=QPushButton("Retry approach")
        self.retry_approach.clicked.connect(lambda:self.send("prepare"))
        self.retry_approach.hide()
        self.stop=QPushButton("Stop")
        self.stop.setToolTip("Stop playback at the current frame")
        self.stop.clicked.connect(lambda:self.send("pause"))
        self.reset=QPushButton("Reset")
        self.reset.setToolTip("Stop playback and return to the start")
        self.reset.clicked.connect(lambda:self.send("reset"))
        self.clear_all=QPushButton("Clear all")
        self.clear_all.clicked.connect(self.clear_tracks)
        for button in (self.play,self.stop,self.reset,self.check_play,self.retry_approach):controls.addWidget(button)
        controls.addStretch(1)
        controls.addWidget(self.clear_all)
        transport_layout.addLayout(controls)
        timeline=QHBoxLayout()
        timeline.setSpacing(8)
        self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName("ReplayTimeline")
        self.slider.setRange(0,100000)
        self.slider.sliderReleased.connect(lambda:self.send("seek",fraction=self.slider.value()/self.slider.maximum()))
        timeline.addWidget(self.slider,1)
        self.time_label=QLabel("0.00 s")
        self.time_label.setObjectName("ReplayTime")
        timeline.addWidget(self.time_label)
        transport_layout.addLayout(timeline)
        layout.addWidget(transport)
        legend=QLabel("Colored lines: CSV targets  ·  Yellow arrows: nozzle spray direction  ·  Green lines: verified live TCP")
        legend.setObjectName("ReplayNote")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        note=QLabel("Initial MoveGroup approaches are prepared on CSV load. Play uses the prepared approaches and CSVs without rechecking AT4. AT4 gaps hold then jump; use AT5 for real transfers. Validate & Play is optional.")
        note.setObjectName("ReplayNote")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.embed_timer=QTimer(self)
        self.embed_timer.setInterval(200)
        self.embed_timer.timeout.connect(self.verify_embedding)
        self.update_controls()

    def set_status(self,text,state="idle"):
        self.status.setText(text)
        if self.status.property("state")!=state:
            self.status.setProperty("state",state)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
            self.status.update()

    def update_controls(self):
        active=self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning
        self.start_button.setEnabled(not active and not self.closing)
        self.close_button.setEnabled(active and not self.closing)
        planning=self.phase in ("preparing","planning","cancelling")
        can_select=(self.ready or (active and not self.failure_message)) and not self.closing
        for button in self.file_buttons+[self.clear_all]:button.setEnabled(can_select)
        playable=self.ready and self.duration>0 and not self.closing
        resumable=self.phase=="approach" or (self.phase=="painting" and self.elapsed<self.duration)
        self.play.setEnabled(playable and not planning and (self.approach_ready or resumable or self.playing))
        self.check_play.setEnabled(playable and not planning and not self.playing)
        self.retry_approach.setVisible(playable and self.phase=="prepare_failed")
        self.retry_approach.setEnabled(playable and self.phase=="prepare_failed")
        self.stop.setEnabled(playable and self.phase!="cancelling" and (self.playing or planning))
        self.reset.setEnabled(playable)
        self.slider.setEnabled(playable and self.phase=="painting")

    def start(self):
        if self.closing or self.process is not None:return
        self.attempted=True
        self.failure_message=self.native_tail=""
        self.log_state_signature=None
        self.progress.setRange(0,100);self.progress.setValue(2);self.progress.setFormat("Starting · %p%");self.progress.show()
        self.set_status("Preparing replay inputs…","starting")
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
                np.savez(directory/"product.npz",vertices=np.asarray(vertices,float),faces=np.asarray(faces,int))
                config["product_matrix"]=np.asarray(matrix,float).tolist()
            (directory/"settings.json").write_text(json.dumps(config,allow_nan=False))
            self.output=self.tail=""
            self.log_path.parent.mkdir(parents=True,exist_ok=True)
            self.log_file=self.log_path.open("w",encoding="utf-8",buffering=1)
            self.host.winId()
            self.worker_ready=self.embedded=self.ready=self.playing=False
            self.rviz_pid=self.rviz_xid=None
            self.duration=0.;self.elapsed=0.;self.approach_ready=False;self.planner_active=False;self.phase="idle"
            self.set_status("Starting ROS 2 and verifying all three robot TF trees…","starting")
            self.placeholder.setText("Starting RViz…")
            self.placeholder.show()
            self.process=QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            self.process.readyReadStandardOutput.connect(self.read_output)
            self.process.readyReadStandardError.connect(self.read_native_output)
            self.process.finished.connect(self.finished)
            self.process.errorOccurred.connect(self.process_error)
            env=QProcessEnvironment.systemEnvironment()
            for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX",
                        "QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH","QML2_IMPORT_PATH",
                        "GTK_PATH","LD_PRELOAD","LD_AUDIT","QT_STYLE_OVERRIDE","QT_QPA_PLATFORMTHEME"):
                env.remove(key)
            # Keep the Qt5 ROS process on its own ROS/system libraries, not
            # the GUI virtualenv CUDA or Snap Qt/OpenGL paths.
            gui_cuda=set(env.value("AUBO_GUI_CUDA_LIBS").split(":"))
            ld=[v for v in env.value("LD_LIBRARY_PATH").split(":")
                if v and v not in gui_cuda and not v.startswith("/snap/")]
            env.insert("LD_LIBRARY_PATH",":".join(ld))
            env.insert("PYTHONNOUSERSITE","1")
            env.insert("QT_QPA_PLATFORM","xcb")
            self.process.setProcessEnvironment(env)
            command=("source /opt/ros/humble/setup.bash && source "+shlex.quote(str(workspace/"install/setup.bash"))+
                     f" && export ROS_DOMAIN_ID={DOMAIN} ROS_LOCALHOST_ONLY=1 && exec "+
                     shlex.join(["/usr/bin/python3","-u",str(workspace/"reachability/Aubo_RViz_Replay.py"),str(directory)]))
            self.process.start("/bin/bash",["-c",command])
        except Exception as exc:
            self.set_failure(str(exc))
            self.placeholder.setText("RViz not started")
            self.close_session(preserve_status=True)
        self.update_controls()

    def send(self,action,**data):
        if self.ready and not self.closing and self.process is not None:
            self.process.write((json.dumps(dict(action=action,**data))+"\n").encode())
            if action in ("load","clear","clear_all","reset","prepare"):
                # Prevent a stale enabled Play button between the load command
                # and the next worker state notification.
                self.approach_ready=False;self.playing=False;self.phase="preparing"
                self.set_status("Preparing initial MoveGroup approaches…","starting")
                self.update_controls()

    def set_failure(self,message):
        self.failure_message=str(message)
        self.set_status(f"{message} · Log: {self.log_path}","error")
        self.progress.setRange(0,100);self.progress.setFormat("Replay failed")
        self.progress.show()

    def startup_progress(self,percent,message):
        if self.failure_message or self.ready:return
        self.progress.setValue(max(self.progress.value(),min(99,int(percent))))
        self.progress.setFormat("Starting · %p%")
        self.progress.show()
        self.set_status(message,"starting")

    def load(self,station):
        if self.ready and self.playing:self.send("pause")
        path,_=QFileDialog.getOpenFileName(self,f"Load {station.upper()} AT4/AT5 CSV","","AT4/AT5 CSV (*.csv)")
        if not path:return
        if self.ready:self.send("load",station=station,path=path)
        elif self.process is not None and not self.failure_message:
            self.pending_tracks[station]=path
            self.labels[station].setText(Path(path).name+" — queued for verified RViz")

    def clear_track(self,station):
        self.pending_tracks.pop(station,None)
        if self.ready:self.send("clear",station=station)
        else:self.labels[station].setText("No CSV loaded")

    def clear_tracks(self):
        self.pending_tracks.clear()
        if self.ready:self.send("clear_all")
        else:
            for label in self.labels.values():label.setText("No CSV loaded")

    def viewport_size(self):
        scale=float(self.host.devicePixelRatioF())
        return max(1,round(self.host.width()*scale)),max(1,round(self.host.height()*scale))

    def attach_window(self,pid,xid):
        if (self.closing or not isinstance(pid,int) or pid<=0
                or not isinstance(xid,int) or xid<=0 or
                (self.rviz_pid is not None and self.rviz_pid!=pid)):
            raise RuntimeError("Unexpected native RViz window identity")
        # The owned worker sends a complete PID/XID pair. It is safe to receive
        # the same offer more than once or without the earlier PID-only event.
        if self.rviz_xid is not None:
            if self.rviz_xid!=xid:raise RuntimeError("Unexpected second RViz window")
            return
        self.rviz_pid=pid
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
            self.set_failure("Direct RViz X11 embedding failed. Check xdotool, x11-utils and the X11 desktop.")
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
            self.set_failure("RViz lost its native viewport parent; stopping the owned session.")
            self.close_session(preserve_status=True)
            return
        fit_child(self.rviz_xid,*self.viewport_size())

    def maybe_ready(self):
        self.ready=self.worker_ready and self.embedded and not self.closing
        if self.ready:
            self.set_status(f"RViz ready · 3 TF verified · domain {DOMAIN}","ready")
            self.progress.setValue(100);self.progress.setFormat("Ready");self.progress.hide()
            if self.process is not None:
                queued=self.pending_tracks.copy();self.pending_tracks.clear()
                for station,path in queued.items():self.send("load",station=station,path=path)
        self.update_controls()

    def read_native_output(self):
        if self.process is None:return
        chunk=bytes(self.process.readAllStandardError()).decode("utf-8",errors="replace")
        if self.log_file is not None:self.log_file.write(chunk)
        self.native_tail=(self.native_tail+chunk)[-4000:]

    def log_protocol_line(self,line,msg):
        # Idle state messages at 10 Hz used to bury the very first startup
        # diagnostics. Keep every non-state event and meaningful state changes.
        if msg is not None and msg.get("kind")=="state":
            signature=(msg.get("ready"),msg.get("playing"),msg.get("duration"),
                       json.dumps(msg.get("stations",{}),sort_keys=True))
            if signature==self.log_state_signature:return
            self.log_state_signature=signature
        if self.log_file is not None:self.log_file.write(line+"\n")

    def handle_replay_event(self,msg):
        if self.closing:return
        kind=msg.get("kind")
        if kind=="progress":
            self.startup_progress(msg["percent"],msg["message"])
        elif kind=="building_renderer":
            self.startup_progress(28,"First launch: building native RViz renderer…")
        elif kind=="rviz_process":
            pid=msg.get("pid")
            if self.rviz_pid is None:self.rviz_pid=pid
        elif kind=="rviz_window":
            try:self.attach_window(msg.get("pid"),msg.get("xid"))
            except Exception as exc:
                self.set_failure(str(exc))
                QTimer.singleShot(0,lambda:self.close_session(preserve_status=True))
        elif kind=="ready":
            if msg.get("domain")==DOMAIN and not self.failure_message:
                self.worker_ready=True
                self.maybe_ready()
        elif kind=="approach":
            if self.ready:self.set_status(msg["message"],"starting")
        elif kind=="state":
            # Explicit repeated readiness makes startup recover if the one-shot
            # ready frame was lost. The GUI's native-window gate remains separate.
            if (not self.worker_ready and not self.failure_message and
                    msg.get("ready") is True and msg.get("domain")==DOMAIN and
                    msg.get("tf_verified")==3 and msg.get("models")==3 and
                    msg.get("verified_frames",0)>=1):
                self.worker_ready=True
                self.maybe_ready()
            self.duration=msg["duration"];self.playing=msg["playing"];self.elapsed=msg["elapsed"]
            self.approach_ready=msg.get("approach_ready",False);self.planner_active=msg.get("planner_active",False)
            self.phase=msg.get("phase","painting")
            if self.ready:
                if self.phase in ("preparing","planning","cancelling"):
                    default="Preparing initial MoveGroup approaches…" if self.phase=="preparing" else "Checking synchronized cell and initial approaches…" if self.phase=="planning" else "Cancelling MoveGroup approach…"
                    self.set_status(msg.get("planning_detail") or default,"starting")
                    self.progress.setRange(0,0);self.progress.show()
                else:
                    self.progress.setRange(0,100);self.progress.hide()
                if self.phase=="prepared":
                    self.set_status(f"Initial approaches ready · {msg.get('approach_duration',0.):.2f}s · press Play","ready")
                elif self.phase=="prepare_failed":
                    self.set_status(msg.get("prepare_error") or "Approach unavailable — retry or Reset","error")
                elif self.phase=="approach":
                    self.set_status(f"MoveGroup approach · {msg.get('approach_elapsed',0.):.2f} / {msg.get('approach_duration',0.):.2f}s · conveyor held","ready")
                elif self.phase=="painting":
                    mode="Checked replay" if msg.get("checked_mode") else "CSV preview · no combined collision check"
                    self.set_status("Playback finished · Reset to replay" if self.elapsed>=self.duration else f"{mode} · 3 TF · TCP {msg['verified_frames']}","ready")
                elif self.phase not in ("preparing","planning","cancelling"):
                    self.set_status(f"RViz ready · 3 TF · TCP {msg['verified_frames']} · domain {DOMAIN}","ready")
            self.play.setText("Pause" if self.playing else "Play")
            if not self.slider.isSliderDown():
                self.slider.setValue(round(self.slider.maximum()*msg["elapsed"]/self.duration) if self.duration else 0)
            self.time_label.setText(f"{msg['elapsed']:.2f} / {self.duration:.2f} s  |  X {msg['x']:.3f} m")
            for station,state in msg["stations"].items():
                if station in self.pending_tracks and not self.ready:continue
                value=(state["path"]+" — " if state["path"] else "")+state["state"]
                self.labels[station].setText(value)
        elif kind in ("error","fatal"):
            if kind=="fatal":
                self.ready=False;self.worker_ready=False
                self.set_failure(msg["message"])
            else:QMessageBox.warning(self,"RViz replay",msg["message"])
        elif kind=="closed":
            self.ready=False;self.worker_ready=False
            if not self.failure_message:self.set_status("RViz closed.")
        self.update_controls()

    def read_output(self):
        if self.process is None:return
        self.output+=bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        while "\n" in self.output:
            line,self.output=self.output.split("\n",1)
            self.tail=(self.tail+line+"\n")[-6000:]
            msg=None
            if line.startswith("AUBO_REPLAY "):
                try:msg=json.loads(line[len("AUBO_REPLAY "):])
                except ValueError:pass
            self.log_protocol_line(line,msg)
            if msg is None:
                self.native_tail=(self.native_tail+line+"\n")[-4000:]
                continue
            self.handle_replay_event(msg)

    def process_error(self,_error):
        if not self.closing and self.process is not None:
            self.ready=False;self.worker_ready=False
            if not self.failure_message:self.set_failure("ROS replay error: "+self.process.errorString())
            if self.process.state()==QProcess.ProcessState.NotRunning:
                self.release_session()
            self.update_controls()

    def finished(self,exit_code,_status):
        self.read_output()
        self.read_native_output()
        if self.closing:return
        if exit_code:
            if not self.failure_message:
                detail=self.native_tail.strip().splitlines()
                self.set_failure("ROS replay exited ("+str(exit_code)+"). "+(detail[-1] if detail else "Check native renderer output."))
        elif not self.failure_message:self.set_status("RViz closed. Start simulation to open a new session.")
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
        if self.log_file is not None:
            self.log_file.close();self.log_file=None
        self.pending_tracks.clear()
        if not self.failure_message:self.progress.hide()
        self.ready=self.worker_ready=self.embedded=self.playing=False
        self.phase="idle";self.approach_ready=False;self.elapsed=0.;self.planner_active=False
        self.rviz_pid=self.rviz_xid=None
        self.duration=0.
        self.play.setText("Play")
        self.slider.setValue(0);self.time_label.setText("0.00 s")
        for label in self.labels.values():label.setText("No CSV loaded")
        self.placeholder.setText("RViz will appear here");self.placeholder.show()

    def close_session(self,checked=False,*,preserve_status=False):
        if self.closing:return
        self.closing=True;self.ready=False
        self.embed_timer.stop()
        self.update_controls()
        if self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning:
            self.process.write(b'{"action":"close"}\n')
            self.process.closeWriteChannel()
            wait=45000 if self.planner_active or self.phase in ("preparing","planning","cancelling") else 12000
            if not self.process.waitForFinished(wait):
                self.process.terminate()
                if not self.process.waitForFinished(12000):
                    self.process.kill()
                    self.process.waitForFinished(3000)
        # Never remove temporary files while the worker is still alive.
        if self.process is not None and self.process.state()!=QProcess.ProcessState.NotRunning:
            self.set_status("RViz worker is still stopping; retry Close simulation.","error")
        else:
            self.release_session()
            if not preserve_status:
                self.failure_message=""
                self.progress.hide()
                self.set_status("Simulation closed. Start simulation to replay CSV files.")
        self.closing=False
        self.update_controls()
