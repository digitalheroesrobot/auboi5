"""Single-station diagnostics and three-robot F6 comparison."""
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
        self.cell = "motion" in data and "links" in data
        bar.addWidget(QLabel("All robots · conveyor scan" if self.cell else data["robot_name"] + " · Product world X"))
        self.x = QDoubleSpinBox()
        self.x.setRange(-1e6, 1e6)
        self.x.setDecimals(3)
        self.x.setSuffix(" mm")
        self.x.setValue(1000 * np.asarray(ctx["product"])[0, 3])
        bar.addWidget(self.x)
        self.x.setVisible(not self.cell)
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
        if self.cell:
            from PySide6.QtWidgets import QComboBox
            self.layer = QComboBox()
            self.layer.addItems(["Combined", "Assignments", "Robot 1", "Robot 2", "Robot 3", "Split assignments"])
            self.layer.currentIndexChanged.connect(self.draw_cell)
            bar.addWidget(self.layer)
            self.apply = QPushButton("Apply assignments")
            self.apply.setEnabled(False)
            self.apply.clicked.connect(dialog.accept)
            bar.addWidget(self.apply)
            self.apply.setVisible(not data.get("comparison_only", False))
            self.status.setText("Independent MoveIt samples across conveyor positions. Overlap may occur at different X positions.")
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
        if self.cell:
            self.apply.setEnabled(False)
        if self.save_button is not None:
            self.save_button.setEnabled(False)
        self.plot.clear()
        self.status.setText("Run Check MoveIt for the conveyor scan" if self.cell else "Run Check MoveIt for the selected X")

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
        if self.cell:
            from core.cell_areas import compare
            inspect = compare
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
            self.clear_result()
            self.status.setText("Inspection failed · " + str(exc)[-450:])

    def render_result(self, product, points, checks, report=None):
        if self.cell:
            self.report = dict(report, vertices_mm=self.ctx["vertices"], faces=self.ctx["faces"],
                               spacing_requested_mm=self.spacing.value())
            self.draw_cell()
            self.save_button.setEnabled(True)
            assigned = report["draft_owner_index"] >= 0
            self.apply.setEnabled(set(report["patch_ids"][assigned]) == set(report["patch_ids"]))
            if report["pending_mm2"] > 0:
                self.layer.setCurrentIndex(5)
            return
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

    def draw_cell(self, *_):
        if self.report is None:
            return
        r = self.report
        faces = np.asarray(r["faces"], int)
        pose = r["product_reference"]
        mesh = pv.PolyData(preview_world_points(r["vertices_mm"], pose),
                           np.c_[np.full(len(faces), 3), faces].ravel())
        camera = self.plot.camera_position if getattr(self, "_cell_drawn", False) else None
        self.plot.clear()
        self.plot.add_mesh(mesh, color="lightgrey", opacity=.2)
        passed, owner, w = r["passed"], r["owner_index"], r["weights_mm2"]
        mode = self.layer.currentIndex()
        colors = ["#4BA8FF", "#2AC5A0", "#F59E42"]
        if mode == 0:
            code = np.minimum(passed.sum(axis=0), 2)
            legend = [("No pass", "#ed4853"), ("One robot", "#27bb82"), ("Shared", "#f6b93b")]
        elif mode in (1, 5):
            code = (owner if mode == 1 else r["draft_owner_index"]) + 1
            legend = [("Review", "#ed4853")] + [(f"R{i+1}", c) for i,c in enumerate(colors)]
        else:
            code = passed[mode-2].astype(int)
            legend = [("No pass", "#ed4853"), ("Passed", colors[mode-2])]
        points = preview_world_points(r["points_mm"], pose)
        for index, (name, color) in enumerate(legend):
            mask = code == index
            if mask.any():
                self.plot.add_points(points[mask], color=color, point_size=8,
                                     render_points_as_spheres=True, label=f"{name} {w[mask].sum():,.1f} mm²")
        self.plot.add_legend()
        self._cell_drawn = True
        if camera is None:
            self.plot.reset_camera()
        else:
            self.plot.camera_position = camera
        area = r["draft_load_mm2"] if mode == 5 else r["load_mm2"]
        loads = " · ".join(f"R{i+1} {a:,.1f}" for i,a in enumerate(area))
        label = "Split assignments" if mode == 5 else "Whole groups"
        advice = ("Preview only. Apply whole groups in Surface Identification." if self.data.get("comparison_only")
                  else "Apply uses split assignments. Red points excluded. Run F6 per robot.")
        if "estimated_active_s" in r:
            advice += " Estimated F6 active time R1/R2/R3 " + " / ".join(
                f"{s:.2f}s" for s in r["estimated_active_s"]) + f" · conveyor {r['conveyor_window_s']:.2f}s"
            advice += " · peak active {:.2f} → {:.2f}s · estimated overrun {:.2f}s (transfers excluded)".format(
                max(r["baseline_active_s"]),max(r["estimated_active_s"]),max(r["estimated_overrun_s"]))
        else:
            advice += " Area balancing until all three robots have compatible F6 timings."
        self.status.setText(
            f"Total {w.sum():,.1f} · Union {r['union_mm2']:,.1f} · Shared across X {r['overlap_mm2']:,.1f} · "
            f"No pass {r['missing_mm2']:,.1f} mm²\n{label} (mm²) · {loads} · "
            f"Area requiring split or review {r['pending_mm2']:,.1f}. "
            + advice)
