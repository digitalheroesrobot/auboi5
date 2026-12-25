"""Three AUBO stations in one world; sample animation only, no ROS publishers."""
import time
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                QPushButton, QFileDialog, QSlider, QMessageBox)
from core.aubo_preview import load_model, link_transforms, origin_matrix
from core.aubo_replay import STATIONS, load_track, clock
from ui.world_robot_settings import _pose_matrix

COLORS = ("#65c8ff", "#69e4b9", "#eab86c")


class AuboReplayDialog(QDialog):
    def __init__(self, workspace, settings, parent, product=None):
        super().__init__(parent)
        self.setWindowTitle("AUBO i5 — Three-robot AT4 simulation replay")
        self.resize(1280, 820)
        self.model, mesh_path = load_model(workspace)
        self.speed_mm_s = float(settings["workspace_conveyor_speed_mm_s"])
        self.bases = {station: _pose_matrix(settings["robots"][station]) for station in STATIONS}
        if any(not np.isfinite(t).all() for t in self.bases.values()):
            raise ValueError("Invalid station poses in Robot Settings.")
        self.tracks, self.actors, self.labels = {}, {}, {}
        self.elapsed = self.duration = self.origin = self.speed = 0.
        self.started = None
        self.closed = False
        layout = QVBoxLayout(self)
        note = QLabel("Simulation replay only · AT4 validates painting samples, not approaches, transfers, "
                      "stopping or robot-to-robot collisions. Arms are faded at their nominal pose outside "
                      "painting windows; no transfer is invented. Sprayer arrow turns orange while painting.")
        note.setWordWrap(True)
        layout.addWidget(note)
        for station, color in zip(STATIONS, COLORS):
            row = QHBoxLayout()
            title = QLabel(station.upper())
            title.setStyleSheet(f"color:{color};font-weight:bold")
            row.addWidget(title)
            load = QPushButton("Load AT4 CSV")
            load.clicked.connect(lambda checked=False, s=station: self.load(s))
            row.addWidget(load)
            clear = QPushButton("Clear")
            clear.clicked.connect(lambda checked=False, s=station: self.clear(s))
            row.addWidget(clear)
            self.labels[station] = QLabel("No CSV loaded")
            row.addWidget(self.labels[station],1)
            layout.addLayout(row)
        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor,1)
        self.plotter.set_background("#142331",top="#253d4e")
        self.nominal = [self.model["initial"][j] for j in self.model["joints"]]
        shapes = []
        cache = {}
        for link in ET.fromstring(self.model["urdf"]).findall("link"):
            for shape in link.findall("collision"):
                geo = shape.find("geometry")
                m, c = geo.find("mesh"), geo.find("cylinder")
                if m is not None:
                    path = mesh_path(m.get("filename"))
                    if path not in cache:
                        cache[path] = pv.read(str(path))
                    mesh = cache[path].copy()
                    if m.get("scale"):
                        mesh.points = mesh.points*np.asarray([float(x) for x in m.get("scale").split()])
                elif c is not None:
                    mesh = pv.Cylinder(direction=(0,0,1),radius=float(c.get("radius")),height=float(c.get("length")))
                else:
                    raise ValueError("Unsupported collision geometry in AUBO model.")
                shapes.append((link.get("name"), mesh, origin_matrix(shape.find("origin"))))
        for station, color in zip(STATIONS, COLORS):
            self.actors[station] = [(name, self.plotter.add_mesh(mesh.copy(),color=color,smooth_shading=True), mat)
                                    for name,mesh,mat in shapes]
            arrow = pv.Arrow(start=(0,0,0),direction=(0,0,1),scale=.12)
            self.arrows = getattr(self,"arrows",{})
            self.arrows[station] = self.plotter.add_mesh(arrow,color="#ffbc65")
            base = self.bases[station][:3,3]
            self.plotter.add_point_labels([base+[0,0,.08]],[station.upper()],point_size=0,
                                          font_size=14,text_color=color,always_visible=True)
        self.product_actor = None
        if product is not None:
            vertices, faces, matrix = product
            cells = np.c_[np.full(len(faces),3),faces].astype(np.int64).ravel()
            self.product_actor = self.plotter.add_mesh(pv.PolyData(vertices,cells),color="#b5c3cc",opacity=.65)
            self.product_matrix = np.asarray(matrix,float).copy()
            self.product_actor.user_matrix = self.product_matrix
        else:
            layout.addWidget(QLabel("No CAD product loaded — robot replay only."))
        self.plotter.add_axes()
        controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.play.clicked.connect(self.toggle)
        controls.addWidget(self.play)
        stop = QPushButton("Stop / reset")
        stop.clicked.connect(self.reset)
        controls.addWidget(stop)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,100000)
        self.slider.valueChanged.connect(self.seek)
        controls.addWidget(self.slider,1)
        self.time_label = QLabel()
        controls.addWidget(self.time_label)
        layout.addLayout(controls)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(close)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.render_frame()
        self.plotter.reset_camera()

    def load(self, station):
        self.pause()
        path, _ = QFileDialog.getOpenFileName(self, f"Load {station.upper()} AT4 CSV", "", "AT4 CSV (*.csv)")
        if not path:
            return
        try:
            track = load_track(path,station,self.model,self.speed_mm_s)
            candidate = {**self.tracks,station:track}
            clock(candidate.values())
            self.tracks = candidate
            self.rebuild_clock()
        except Exception as exc:
            QMessageBox.warning(self,"CSV rejected",str(exc))

    def clear(self, station):
        self.pause()
        self.tracks.pop(station,None)
        self.rebuild_clock()

    def rebuild_clock(self):
        self.origin,self.duration,self.speed = clock(self.tracks.values())
        self.reset()
        self.plotter.reset_camera()

    def pause(self):
        self.timer.stop()
        self.started = None
        self.play.setText("Play")

    def toggle(self):
        if self.started is not None:
            self.pause()
        elif self.duration > 0:
            if self.elapsed >= self.duration:
                self.elapsed = 0.
            self.started = time.monotonic()-self.elapsed
            self.play.setText("Pause")
            self.timer.start()

    def reset(self):
        self.pause()
        self.elapsed = 0.
        self.render_frame()

    def seek(self, value):
        self.elapsed = self.duration*value/self.slider.maximum()
        if self.started is not None:
            self.started = time.monotonic()-self.elapsed
        self.render_frame()

    def tick(self):
        if self.started is None:
            return
        self.elapsed = min(self.duration,time.monotonic()-self.started)
        if self.elapsed >= self.duration:
            self.pause()
        self.render_frame()

    def render_frame(self):
        x = self.origin + self.elapsed*self.speed
        for station in STATIONS:
            track = self.tracks.get(station)
            q,state,spray = track.sample(x) if track else (None,"No CSV loaded",False)
            transforms = link_transforms(self.model,self.nominal if q is None else q)
            for name,actor,mat in self.actors[station]:
                actor.user_matrix = self.bases[station] @ transforms[name] @ mat
                actor.prop.opacity = .23 if q is None else 1.
            arrow = self.arrows[station]
            arrow.user_matrix = self.bases[station] @ transforms[self.model["tip"]]
            arrow.visibility = bool(spray)
            self.labels[station].setText(f"{track.path.name} — {state}" if track else state)
        if self.product_actor is not None:
            matrix = self.product_matrix.copy()
            if self.tracks:
                matrix[0,3] = x
            self.product_actor.user_matrix = matrix
        self.slider.blockSignals(True)
        self.slider.setValue(round(self.slider.maximum()*self.elapsed/self.duration) if self.duration else 0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(bool(self.duration))
        self.play.setEnabled(bool(self.duration))
        self.time_label.setText(f"{self.elapsed:.2f} / {self.duration:.2f} s   |   World X: {x:.3f} m")
        self.plotter.render()

    def done(self, result):
        if not self.closed:
            self.pause()
            self.plotter.close()
            self.closed = True
        super().done(result)
