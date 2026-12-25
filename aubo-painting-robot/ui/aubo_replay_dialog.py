"""Control a real ROS 2/RViz three-station replay session."""
import json
from pathlib import Path
import shlex
import tempfile

import numpy as np
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                QPushButton, QFileDialog, QSlider, QMessageBox)
from auboi5_painting_moveit.tcp import model_identity
from core.aubo_preview import load_model
from core.aubo_replay import STATIONS
from core.aubo_rviz import DOMAIN, base_matrix


class AuboReplayDialog(QDialog):
    def __init__(self, workspace, settings, parent, product=None):
        super().__init__(parent)
        self.setWindowTitle("AUBO i5 — Three-robot ROS 2 / RViz replay")
        self.resize(950, 360)
        self.ready = self.playing = self.closed = False
        self.duration = 0.
        self.output = self.tail = ""
        self.temp = tempfile.TemporaryDirectory(prefix="aubo-rviz-")
        directory = Path(self.temp.name)
        workspace = Path(workspace)
        model,_ = load_model(workspace)
        for station in STATIONS:
            base_matrix(settings["robots"][station])
        config=dict(robots=settings["robots"],
                    workspace_conveyor_speed_mm_s=float(settings["workspace_conveyor_speed_mm_s"]),
                    model_sha256=model_identity(model),product_matrix=None)
        if product is not None:
            import trimesh
            vertices,faces,matrix = product
            mesh=trimesh.Trimesh(vertices=np.asarray(vertices,float),faces=np.asarray(faces,int),process=False)
            mesh.export(str(directory/"product.stl"))
            config["product_matrix"]=np.asarray(matrix,float).tolist()
        (directory/"settings.json").write_text(json.dumps(config,allow_nan=False))
        layout=QVBoxLayout(self)
        note=QLabel("Real ROS 2 robot state and TF replay in RViz, isolated from MoveIt. AT4 does not "
                    "validate approach, transfer, final stopping or robot-to-robot collisions. In gaps "
                    "the robot holds an endpoint until the next painting group; no transfer is simulated.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.status=QLabel("Starting ROS 2 and verifying all three robot TF trees…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.labels={}
        self.file_buttons=[]
        for station in STATIONS:
            row=QHBoxLayout()
            row.addWidget(QLabel(station.upper()))
            load=QPushButton("Load AT4 CSV")
            load.clicked.connect(lambda checked=False,s=station:self.load(s))
            clear=QPushButton("Clear")
            clear.clicked.connect(lambda checked=False,s=station:self.send("clear",station=s))
            self.file_buttons.extend((load,clear))
            row.addWidget(load);row.addWidget(clear)
            self.labels[station]=QLabel("Waiting for ROS")
            row.addWidget(self.labels[station],1)
            layout.addLayout(row)
        if product is None:
            layout.addWidget(QLabel("No CAD product loaded — robot replay only."))
        controls=QHBoxLayout()
        self.play=QPushButton("Play")
        self.play.clicked.connect(lambda:self.send("pause" if self.playing else "play"))
        self.stop=QPushButton("Stop / reset")
        self.stop.clicked.connect(lambda:self.send("reset"))
        controls.addWidget(self.play);controls.addWidget(self.stop)
        self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,100000)
        self.slider.sliderReleased.connect(lambda:self.send("seek",fraction=self.slider.value()/self.slider.maximum()))
        controls.addWidget(self.slider,1)
        self.time_label=QLabel("0.00 s")
        controls.addWidget(self.time_label)
        layout.addLayout(controls)
        close=QPushButton("Close RViz session")
        close.clicked.connect(self.accept)
        layout.addWidget(close)
        self.update_controls()
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        env=QProcessEnvironment.systemEnvironment()
        for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX"):
            env.remove(key)
        env.insert("PYTHONNOUSERSITE","1")
        self.process.setProcessEnvironment(env)
        command=("source /opt/ros/humble/setup.bash && source "+shlex.quote(str(workspace/"install/setup.bash"))+
                 f" && export ROS_DOMAIN_ID={DOMAIN} ROS_LOCALHOST_ONLY=1 && exec "+
                 shlex.join(["/usr/bin/python3","-u",str(workspace/"reachability/Aubo_RViz_Replay.py"),str(directory)]))
        self.process.start("/bin/bash",["-c",command])

    def update_controls(self):
        for button in self.file_buttons:button.setEnabled(self.ready)
        for widget in (self.play,self.stop,self.slider):widget.setEnabled(self.ready and self.duration>0)

    def send(self, action, **data):
        if self.ready and not self.closed:
            self.process.write((json.dumps(dict(action=action,**data))+"\n").encode())

    def load(self, station):
        self.send("pause")
        path,_=QFileDialog.getOpenFileName(self,f"Load {station.upper()} AT4 CSV","","AT4 CSV (*.csv)")
        if path:self.send("load",station=station,path=path)

    def read_output(self):
        self.output+=bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        while "\n" in self.output:
            line,self.output=self.output.split("\n",1)
            self.tail=(self.tail+line+"\n")[-6000:]
            if not line.startswith("AUBO_REPLAY "):continue
            try:msg=json.loads(line[len("AUBO_REPLAY "):])
            except ValueError:continue
            if self.closed:continue
            kind=msg["kind"]
            if kind=="ready":
                self.ready=True
                self.status.setText(f"ROS domain {DOMAIN} · three live TF trees verified · RViz launched")
            elif kind=="state":
                self.duration=msg["duration"];self.playing=msg["playing"]
                self.status.setText(f"ROS domain {DOMAIN} · three TF trees verified · live TCP checks: {msg['verified_frames']}")
                self.play.setText("Pause" if self.playing else "Play")
                if not self.slider.isSliderDown():
                    self.slider.setValue(round(self.slider.maximum()*msg["elapsed"]/self.duration) if self.duration else 0)
                self.time_label.setText(f"{msg['elapsed']:.2f} / {self.duration:.2f} s  |  X {msg['x']:.3f} m")
                for station,state in msg["stations"].items():
                    self.labels[station].setText((state["path"]+" — " if state["path"] else "")+state["state"])
            elif kind in ("error","fatal"):
                if kind=="fatal":
                    self.ready=False
                    self.status.setText(msg["message"])
                QMessageBox.warning(self,"RViz replay",msg["message"])
            elif kind=="closed":
                self.ready=False
                self.status.setText("RViz closed.")
            self.update_controls()

    def process_error(self,_error):
        if not self.closed:
            self.ready=False
            self.status.setText("ROS replay error: "+self.process.errorString())
            self.update_controls()

    def finished(self,exit_code,_status):
        self.read_output()
        if not self.closed:
            self.ready=False
            self.update_controls()
            if exit_code:
                self.status.setText("ROS replay stopped with an error. "+self.tail[-1000:])
            else:self.status.setText("ROS replay closed. Close this dialog to start another session.")

    def done(self,result):
        if not self.closed:
            self.closed=True
            if self.process.state()!=QProcess.ProcessState.NotRunning:
                self.process.write(b'{"action":"close"}\n')
                self.process.closeWriteChannel()
                if not self.process.waitForFinished(12000):
                    self.process.terminate()
                    if not self.process.waitForFinished(12000):
                        self.process.kill()
                        self.process.waitForFinished(3000)
            self.temp.cleanup()
        super().done(result)
