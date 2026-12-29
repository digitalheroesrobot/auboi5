"""On-demand diagnostics for a single station and product X."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)
from core.flange_regions import category, inspect_regions
from core.standard_waypoints import preview_world_points


class RegionView(QWidget):
    def __init__(self, dialog, ctx, data):
        super().__init__(dialog)
        self.ctx, self.data = ctx, data
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        layout.addLayout(bar)
        bar.addWidget(QLabel(data["robot_name"] + " · Product world X"))
        self.x = QDoubleSpinBox()
        self.x.setRange(-1e6, 1e6)
        self.x.setDecimals(3)
        self.x.setSuffix(" mm")
        self.x.setValue(1000 * np.asarray(ctx["product"])[0, 3])
        bar.addWidget(self.x)
        self.button = QPushButton("Check MoveIt")
        bar.addWidget(self.button)
        self.button.clicked.connect(self.toggle)
        self.status = QLabel("Independent points only · up to 120 per face · no path or coating approval")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.plot = QtInteractor(self)
        layout.addWidget(self.plot.interactor, 1)
        self.future = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        dialog.finished.connect(self.shutdown)
        self.x.valueChanged.connect(self.clear_result)

    def clear_result(self):
        self.plot.clear()
        self.status.setText("Run Check MoveIt for the selected X")

    def shutdown(self, *_):
        self.timer.stop()
        if self.future is not None:
            self.cancel.set()
        self.plot.close()

    def toggle(self):
        if self.future is not None:
            self.cancel.set()
            self.button.setEnabled(False)
            return
        self.clear_result()
        self.status.setText("Checking nozzle visibility and clearance…")
        self.x.setEnabled(False)
        self.button.setText("Cancel")
        self.cancel, self.messages = Event(), Queue()
        pool = ThreadPoolExecutor(max_workers=1)
        self.future = pool.submit(inspect_regions, self.ctx, self.data, self.x.value(),
                                  self.cancel, self.messages.put)
        pool.shutdown(wait=False)
        self.timer.start(150)

    def poll(self):
        if not self.future.done():
            try:
                while True:
                    self.status.setText(self.messages.get_nowait()[-250:])
            except Empty:
                return
        self.timer.stop()
        future, self.future = self.future, None
        self.button.setEnabled(True)
        self.x.setEnabled(True)
        self.button.setText("Check MoveIt")
        if self.cancel.is_set():
            self.status.setText("Cancelled")
            return
        try:
            self.render_result(*future.result())
        except Exception as exc:
            self.plot.clear()
            self.status.setText("Inspection failed · " + str(exc)[-450:])

    def render_result(self, product, points, checks):
        faces = np.asarray(self.ctx["faces"], int)
        mesh = pv.PolyData(preview_world_points(self.ctx["vertices"], product),
                           np.c_[np.full(len(faces), 3), faces].ravel())
        self.plot.add_mesh(mesh, color="lightgrey", opacity=.25)
        groups = np.array([category(c) for c in checks])
        colors = {"Passed": "#18b875", "Collision": "#ee384d", "IK / limits": "#ffac22",
                  "Gun": "#b765ff", "Occluded": "#458fff"}
        for name, color in colors.items():
            mask = groups == name
            if mask.any():
                self.plot.add_points(preview_world_points(points[mask], product), color=color,
                                     point_size=9, render_points_as_spheres=True,
                                     label=f"{name} ({mask.sum()})")
        self.plot.add_legend()
        self.plot.reset_camera()
        blocked = [c["failures"] for c in checks if category(c) == "Collision"]
        causes = " · ".join(f"{k} {sum(k in row for row in blocked)}"
                            for k in ("self", "product", "wall", "peer", "unknown")
                            if any(k in row for row in blocked))
        self.status.setText(f"{len(points)} independent points · no path approval. "
                            "Collision causes may overlap. " + causes)
