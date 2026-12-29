"""On-demand diagnostics for a single station and product X."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event

import json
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
        self.report = self.save_button = None
        if "selected" in data:
            bar.addWidget(QLabel("Sample spacing"))
            self.spacing = QDoubleSpinBox()
            self.spacing.setRange(1, 100)
            self.spacing.setValue(30)
            self.spacing.setSuffix(" mm")
            self.spacing.valueChanged.connect(self.clear_result)
            bar.addWidget(self.spacing)
            self.save_button = QPushButton("Save NPZ")
            self.save_button.setEnabled(False)
            self.save_button.clicked.connect(self.save_report)
            bar.addWidget(self.save_button)
            self.status.setText("Each selected triangle is sampled. Spacing may increase for large meshes. Point checks only.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.plot = QtInteractor(self)
        layout.addWidget(self.plot.interactor, 1)
        self.future = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        dialog.finished.connect(self.shutdown)
        self.x.valueChanged.connect(self.clear_result)

    def save_report(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        if self.report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save station analysis", "paintable_area.npz", "NPZ (*.npz)")
        if path:
            try:
                with open(path if path.lower().endswith(".npz") else path + ".npz", "wb") as out:
                    np.savez_compressed(out, **self.report)
            except OSError as exc:
                QMessageBox.warning(self, "Save failed", str(exc))

    def clear_result(self):
        self.report = None
        if self.save_button is not None:
            self.save_button.setEnabled(False)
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
        inspect = inspect_regions
        if self.save_button is not None:
            from core.paintable_area import inspect_selection
            inspect = inspect_selection
            self.data["spacing_mm"] = self.spacing.value()
            self.spacing.setEnabled(False)
        self.future = pool.submit(inspect, self.ctx, self.data, self.x.value(),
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
        if self.save_button is not None:
            self.spacing.setEnabled(True)
        self.button.setText("Check MoveIt")
        if self.cancel.is_set():
            self.status.setText("Cancelled")
            return
        try:
            self.render_result(*future.result())
        except Exception as exc:
            self.plot.clear()
            self.status.setText("Inspection failed · " + str(exc)[-450:])

    def render_result(self, product, points, checks, report=None):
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
        if report is not None:
            fraction = report["triangle_fraction"]
            for mask, color in ((fraction == 1, "#18b875"), (fraction == 0, "#ee384d"),
                                ((fraction > 0) & (fraction < 1), "#ffcf52")):
                if mask.any():
                    self.plot.add_mesh(mesh.extract_cells(report["triangles"][mask]),
                                       color=color, opacity=.48)
        self.plot.add_legend()
        self.plot.reset_camera()
        blocked = [c["failures"] for c in checks if category(c) == "Collision"]
        causes = " · ".join(f"{k} {sum(k in row for row in blocked)}"
                            for k in ("self", "product", "wall", "peer", "unknown")
                            if any(k in row for row in blocked))
        if report is not None:
            total, passed = report["selected_area_mm2"], report["passed_area_mm2"]
            self.status.setText(
                f"Estimated pass {passed:,.1f} / {total:,.1f} mm² ({100*passed/total:.2f}%) · "
                f"Unconfirmed {total-passed:,.1f} mm² · {len(points):,} samples · "
                "Triangles: green all passed, yellow mixed, red none. Independent points only. " + causes)
            self.report = dict(report, checks_json=json.dumps(checks, allow_nan=False),
                               spacing_requested_mm=self.spacing.value(),
                               vertices_mm=self.ctx["vertices"], faces=self.ctx["faces"])
            self.save_button.setEnabled(True)
            return
        self.status.setText(f"{len(points)} independent points · no path approval. "
                            "Collision causes may overlap. " + causes)
