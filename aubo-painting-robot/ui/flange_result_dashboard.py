"""High-clarity post-generation dashboard for the F6 flange simulation result."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QWidget, QFrame, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QTabWidget, QPlainTextEdit, QSizePolicy,
)

from core.standard_waypoints import preview_world_points


def trajectory_segment_profile(path):
    """Return product X position and product-relative TCP speed for each valid interval."""
    points = np.asarray(path.get("display_mm", []), dtype=float)
    clock = np.asarray(path.get("time_s", []), dtype=float)
    x_positions = np.asarray(path.get("origin_x_mm", []), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or clock.shape != (len(points),) or x_positions.shape != (len(points),)):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    if not (np.isfinite(points).all() and np.isfinite(clock).all()
            and np.isfinite(x_positions).all()):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    dt = np.diff(clock)
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    segment_x = 0.5 * (x_positions[:-1] + x_positions[1:])
    valid = (dt > 1e-9) & np.isfinite(distance) & np.isfinite(segment_x)
    return segment_x[valid], distance[valid] / dt[valid]


def trajectory_segment_speeds(path):
    """Return product-relative TCP speed (mm/s) for each valid sampled interval."""
    return trajectory_segment_profile(path)[1]


def quaternion_z_axes(quaternions):
    """Return each tool-frame +Z axis in the same world frame as the quaternion."""
    q = np.asarray(quaternions, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4 or not np.isfinite(q).all():
        return np.empty((0, 3), dtype=float)
    norm = np.linalg.norm(q, axis=1)
    valid = norm > 1e-12
    if not np.all(valid):
        return np.empty((0, 3), dtype=float)
    x, y, z, w = (q / norm[:, None]).T
    axes = np.column_stack((
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    ))
    lengths = np.linalg.norm(axes, axis=1)
    return axes / np.maximum(lengths[:, None], 1e-12)


class CoveragePieChart(QWidget):
    """Two-slice pie chart showing painted and remaining selected surface area."""
    def __init__(self, painted_area, missed_area, parent=None):
        super().__init__(parent)
        self.painted_area = max(0.0, float(painted_area))
        self.missed_area = max(0.0, float(missed_area))
        self.setMinimumSize(176, 176)
        self.setFixedWidth(190)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        side = max(90.0, min(float(self.width()), float(self.height())) - 24.0)
        rect = QRectF((self.width() - side) / 2.0,
                      (self.height() - side) / 2.0, side, side)
        total = self.painted_area + self.missed_area
        painter.setPen(Qt.NoPen)
        if total <= 1e-9:
            percent = 0.0
            painter.setBrush(QColor("#52616b"))
            painter.drawPie(rect, 0, 360 * 16)
        else:
            percent = 100.0 * self.painted_area / total
            painter.setBrush(QColor("#e45b63"))
            painter.drawPie(rect, 0, 360 * 16)
            painted_span = int(360.0 * 16.0 * self.painted_area / total)
            if painted_span > 0:
                painter.setBrush(QColor("#22c98a"))
                painter.drawPie(rect, 90 * 16, -painted_span)

        # Put the painted-area percentage directly inside the pie.
        if abs(percent - 100.0) < 1e-6:
            percent_label = "100%"
        elif abs(percent) < 1e-6:
            percent_label = "0%"
        else:
            percent_label = f"{percent:.1f}%"
        painter.setFont(QFont("DejaVu Sans", 22, QFont.Bold))
        painter.setPen(QColor("#06202b"))
        painter.drawText(rect.translated(1.5, 2.0), Qt.AlignCenter, percent_label)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(rect, Qt.AlignCenter, percent_label)


class SegmentSpeedGraph(QWidget):
    """Interactive speed-vs-product-X graph; click to inspect a local value."""
    def __init__(self, x_positions, speeds, parent=None):
        super().__init__(parent)
        self.x_positions = np.asarray(x_positions, dtype=float)
        self.speeds = np.asarray(speeds, dtype=float)
        if self.x_positions.shape != self.speeds.shape:
            self.x_positions = np.empty(0, dtype=float)
            self.speeds = np.empty(0, dtype=float)
        valid = np.isfinite(self.x_positions) & np.isfinite(self.speeds)
        self.x_positions = self.x_positions[valid]
        self.speeds = self.speeds[valid]
        self.selected_index = None
        self.on_selection = None
        self.setMinimumHeight(166)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("Click anywhere in the graph to inspect speed at that product X position.")

    def _plot_bounds(self):
        return 62.0, 15.0, float(self.width() - 18), float(self.height() - 43)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0b1923"))
        if not len(self.speeds):
            painter.setPen(QColor("#a9bbc5"))
            painter.drawText(self.rect(), Qt.AlignCenter, "X-position speed data unavailable")
            return

        left, top, right, bottom = self._plot_bounds()
        width, height = max(10.0, right - left), max(10.0, bottom - top)
        x_min, x_max = float(np.min(self.x_positions)), float(np.max(self.x_positions))
        if x_max - x_min < 1e-9:
            x_min -= 0.5
            x_max += 0.5
        maximum = max(5.0, float(np.max(self.speeds)) * 1.18)
        maximum = float(np.ceil(maximum / 5.0) * 5.0)

        painter.setFont(QFont("DejaVu Sans", 8))
        for tick in range(5):
            value = maximum * tick / 4.0
            y = bottom - height * tick / 4.0
            painter.setPen(QPen(QColor("#24404d"), 1))
            painter.drawLine(int(left), int(y), int(right), int(y))
            painter.setPen(QColor("#b8c8d1"))
            painter.drawText(QRectF(2, y - 9, 52, 18), Qt.AlignRight | Qt.AlignVCenter,
                             f"{value:.0f}")

        for tick in range(5):
            fraction = tick / 4.0
            x = left + width * fraction
            value = x_min + (x_max - x_min) * fraction
            painter.setPen(QPen(QColor("#1c3541"), 1))
            painter.drawLine(int(x), int(top), int(x), int(bottom))
            painter.setPen(QColor("#b8c8d1"))
            painter.drawText(QRectF(x - 34, bottom + 5, 68, 17),
                             Qt.AlignHCenter | Qt.AlignTop, f"{value:.1f}")

        coords = [
            (left + width * (float(x) - x_min) / (x_max - x_min),
             bottom - height * float(np.clip(speed, 0.0, maximum)) / maximum)
            for x, speed in zip(self.x_positions, self.speeds)
        ]
        curve = QPainterPath()
        curve.moveTo(*coords[0])
        for x, y in coords[1:]:
            curve.lineTo(x, y)
        fill = QPainterPath(curve)
        fill.lineTo(coords[-1][0], bottom)
        fill.lineTo(coords[0][0], bottom)
        fill.closeSubpath()
        painter.fillPath(fill, QColor(0, 208, 202, 42))
        pen = QPen(QColor("#13d6d1"), 2.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(curve)

        if self.selected_index is not None and 0 <= self.selected_index < len(coords):
            sx, sy = coords[self.selected_index]
            marker_pen = QPen(QColor("#ffd34d"), 2)
            marker_pen.setStyle(Qt.DashLine)
            painter.setPen(marker_pen)
            painter.drawLine(int(sx), int(top), int(sx), int(bottom))
            painter.setPen(QPen(QColor("#07131d"), 1))
            painter.setBrush(QColor("#ffd34d"))
            painter.drawEllipse(QRectF(sx - 5, sy - 5, 10, 10))

        painter.setPen(QColor("#dce8ee"))
        painter.setFont(QFont("DejaVu Sans", 8, QFont.Bold))
        painter.drawText(QRectF(left, self.height() - 19, width, 16),
                         Qt.AlignCenter, "PRODUCT X POSITION (mm)")
        painter.save()
        painter.translate(14, top + height / 2.0)
        painter.rotate(-90)
        painter.drawText(QRectF(-height / 2.0, -8, height, 16),
                         Qt.AlignCenter, "TCP SPEED (mm/s)")
        painter.restore()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and len(self.speeds):
            px = float(event.position().x()) if hasattr(event, "position") else float(event.x())
            left, _top, right, _bottom = self._plot_bounds()
            width = max(1.0, right - left)
            fraction = float(np.clip((px - left) / width, 0.0, 1.0))
            x_min, x_max = float(np.min(self.x_positions)), float(np.max(self.x_positions))
            target_x = x_min if x_max - x_min < 1e-9 else x_min + fraction * (x_max - x_min)
            index = int(np.argmin(np.abs(self.x_positions - target_x)))
            self.selected_index = index
            self.update()
            if callable(self.on_selection):
                self.on_selection(float(self.x_positions[index]),
                                  float(self.speeds[index]), index)
            event.accept()
            return
        super().mousePressEvent(event)


class FlangeResultDashboard(QWidget):
    """Dashboard for a generated flange trajectory; never modifies motion data."""
    def __init__(self, ctx, data, parent=None):
        super().__init__(parent)
        self.ctx, self.data = ctx, data
        self.path = data["trajectory"]
        self.report = data.get("six") or {}
        self.stages = self.report.get("stages", {})
        self.speed_x_positions, self.speeds = trajectory_segment_profile(self.path)
        self.at4_passed = bool("at4" in data and self.report.get("passed")
                               and self.stages.get("6-9"))
        self.plot = None
        self.replay_stage_label = None
        self._build()

    @staticmethod
    def _state(value):
        return "PASS" if value is True else "FAIL" if value is False else "NOT CHECKED"

    @staticmethod
    def _badge(text, value):
        badge = QLabel(text)
        badge.setObjectName("PassBadge" if value is True else
                            "FailBadge" if value is False else "NeutralBadge")
        badge.setAlignment(Qt.AlignCenter)
        return badge

    @staticmethod
    def _panel(title, icon=""):
        panel = QFrame()
        panel.setObjectName("DashboardPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(7)
        heading = QLabel((icon + "  " if icon else "") + title)
        heading.setObjectName("PanelTitle")
        layout.addWidget(heading)
        return panel, layout

    def _metric_card(self, icon, title, value, accent):
        card = QFrame()
        card.setObjectName("MetricCard")
        card.setStyleSheet(f"QFrame#MetricCard {{ border: 1px solid {accent}; }}")
        row = QHBoxLayout(card)
        row.setContentsMargins(13, 8, 13, 8)
        row.setSpacing(10)
        symbol = QLabel(icon)
        symbol.setObjectName("MetricIcon")
        symbol.setStyleSheet(f"color:{accent};")
        symbol.setFixedWidth(38)
        symbol.setAlignment(Qt.AlignCenter)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        caption = QLabel(title)
        caption.setObjectName("MetricCaption")
        number = QLabel(value)
        number.setObjectName("MetricValue")
        number.setStyleSheet(f"color:{accent};")
        number.setTextInteractionFlags(Qt.TextSelectableByMouse)
        texts.addWidget(caption)
        texts.addWidget(number)
        row.addWidget(symbol)
        row.addLayout(texts, 1)
        return card

    def _build(self):
        self.setObjectName("FlangeResultDashboard")
        self.setStyleSheet("""
            QWidget#FlangeResultDashboard {
                background:#07131d; color:#edf5f8;
                font-family:'DejaVu Sans';
            }
            QFrame#MetricCard, QFrame#DashboardPanel {
                background:#0d202b; border:1px solid #294c5d; border-radius:9px;
            }
            QLabel#MetricIcon { font-size:28px; font-weight:700; }
            QLabel#MetricCaption { color:#b9cbd4; font-size:12px; }
            QLabel#MetricValue { color:#f4fbff; font-size:24px; font-weight:800; }
            QLabel#PanelTitle { color:#f0f8fb; font-size:14px; font-weight:800;
                                padding-bottom:5px; border-bottom:1px solid #294b5b; }
            QLabel#HeaderTitle { color:#f5fbff; font-size:22px; font-weight:800; }
            QLabel#HeaderSubtitle { color:#aebfc9; font-size:11px; }
            QLabel#MetaLine { color:#d2e0e6; font-size:11px; padding:2px 4px; }
            QLabel#PassBadge { color:#a6ffc4; background:#103b2b; border:1px solid #31c878;
                               border-radius:8px; padding:7px 10px; font-weight:800; }
            QLabel#FailBadge { color:#ffc0bd; background:#482323; border:1px solid #e35b57;
                               border-radius:8px; padding:7px 10px; font-weight:800; }
            QLabel#NeutralBadge { color:#c0ced5; background:#1a2a34; border:1px solid #536875;
                                  border-radius:8px; padding:7px 10px; font-weight:700; }
            QTabWidget::pane { border:1px solid #294c5d; border-radius:8px; background:#0a1923; }
            QTabBar::tab { background:#10232e; color:#c5d4dc; padding:9px 15px;
                           border:1px solid #294c5d; border-bottom:0; }
            QTabBar::tab:selected { background:#123b46; color:#f3ffff; font-weight:800; }
            QPlainTextEdit { background:#091721; color:#d9e6eb; border:1px solid #294c5d;
                             border-radius:7px; font-size:11px; padding:8px; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        mark = QLabel("◉")
        mark.setStyleSheet("color:#72d9e7;font-size:34px;font-weight:800;")
        mark.setFixedWidth(48)
        title_col = QVBoxLayout()
        title = QLabel("Flange Painting")
        title.setObjectName("HeaderTitle")
        subtitle = QLabel("Painting Simulation · Automatic Trajectory (Post-Generation Result)")
        subtitle.setObjectName("HeaderSubtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addWidget(mark)
        header.addLayout(title_col, 1)
        badges = QHBoxLayout()
        badges.setSpacing(6)
        raw_at2 = self.report.get("at2_passed")
        at2 = None if raw_at2 is None else bool(raw_at2)
        at3 = bool(self.report["at3_samples"]) if "at3_samples" in self.report else None
        raw_at4 = self.stages.get("6-9")
        at4 = bool(raw_at4) if raw_at4 is not None else ("at4" in self.data)
        badges.addWidget(self._badge("AT2  " + self._state(at2), at2))
        badges.addWidget(self._badge("AT3  " + self._state(at3), at3))
        badges.addWidget(self._badge("AT4 + RViz  " + self._state(at4), at4))
        spray_on = np.asarray(self.path.get("spray_on", []), dtype=bool)
        spray_ok = bool(len(spray_on) and np.all(spray_on))
        badges.addWidget(self._badge("SPRAY ON  ·  THROUGHOUT", spray_ok))
        header.addLayout(badges)
        root.addLayout(header)

        time_values = np.asarray(self.path.get("time_s", []), dtype=float)
        x_values = np.asarray(self.path.get("origin_x_mm", []), dtype=float)
        conveyor = float(self.data.get("motion", {}).get("workspace_conveyor_speed_mm_s", 0.0))
        start_x = float(x_values[0]) if len(x_values) else 0.0
        end_x = float(x_values[-1]) if len(x_values) else 0.0
        duration = max(0.0, float(time_values[-1] - time_values[0])) if len(time_values) > 1 else 0.0
        metrics = QHBoxLayout()
        metrics.setSpacing(8)
        metrics.addWidget(self._metric_card("⛓", "CONVEYOR SPEED", f"{conveyor:.2f} mm/s", "#25d6e7"), 1)
        metrics.addWidget(self._metric_card("➜", "START X · TRAJECTORY", f"{start_x:.1f} mm", "#eaf5fb"), 1)
        metrics.addWidget(self._metric_card("➜", "END X · TRAJECTORY", f"{end_x:.1f} mm", "#eaf5fb"), 1)
        metrics.addWidget(self._metric_card("◷", "TOTAL EXECUTION TIME", f"{duration:.3f} s", "#ffcf38"), 1)
        root.addLayout(metrics)

        meta = []
        meta.append(f"Candidates: <b>{len(self.data.get('attempts', []))}</b>")
        if self.data.get("bolt_openings"):
            crossings = int(np.count_nonzero(self.path.get("opening_crossing", [])))
            meta.append(f"Bolt openings verified: <b>{int(self.data['bolt_openings'])} / {crossings} poses</b>")
        if "timing_before_s" in self.data and "timing_after_s" in self.data:
            before, after = float(self.data["timing_before_s"]), float(self.data["timing_after_s"])
            change = 100.0 * (after / before - 1.0) if before > 0 else 0.0
            meta.append(f"Validated time: <b>{before:.3f} → {after:.3f} s</b> "
                        f"<span style='color:#45e487;font-weight:800'>({change:.1f}%)</span>")
        self.meta_label = QLabel("　 |　 ".join(meta))
        self.meta_label.setObjectName("MetaLine")
        self.meta_label.setTextFormat(Qt.RichText)
        root.addWidget(self.meta_label)

        tabs = QTabWidget()
        overview = QWidget()
        overview_row = QHBoxLayout(overview)
        overview_row.setContentsMargins(5, 7, 5, 5)
        overview_row.setSpacing(9)

        viewer_panel, viewer_layout = self._panel("Trajectory & Coverage", "⬡")
        viewer_panel.setMinimumWidth(500)
        self.plot = QtInteractor(viewer_panel)
        self.plot.set_background("#ffffff")
        self.plot.interactor.setMinimumHeight(470)
        viewer_layout.addWidget(self.plot.interactor, 1)
        overview_row.addWidget(viewer_panel, 11)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        selected_area = max(0.0, float(self.data.get("selected_area_mm2", 0.0)))
        raw_painted_area = max(0.0, float(self.data.get("represented_area_mm2", 0.0)))
        painted_area = min(selected_area, raw_painted_area) if selected_area > 0 else 0.0
        missed_area = max(0.0, selected_area - painted_area)
        coverage = 100.0 * painted_area / selected_area if selected_area > 1e-9 else 0.0
        coverage_panel, coverage_layout = self._panel("Paintable Coverage · Selected Surface", "◔")
        coverage_body = QHBoxLayout()
        coverage_body.setSpacing(12)
        pie = CoveragePieChart(painted_area, missed_area)
        coverage_body.addWidget(pie)
        area_legend = QVBoxLayout()
        area_legend.setSpacing(13)
        for color, name, area, percent in (
            ("#22c98a", "PAINTED AREA", painted_area, coverage),
            ("#e45b63", "UNPAINTED AREA", missed_area, 100.0 - coverage),
        ):
            entry = QHBoxLayout()
            swatch = QFrame()
            swatch.setFixedSize(16, 16)
            swatch.setStyleSheet(f"background:{color};border-radius:4px;")
            entry.addWidget(swatch, 0, Qt.AlignTop)
            details = QVBoxLayout()
            title_label = QLabel(name)
            title_label.setStyleSheet(f"color:{color};font-size:11px;font-weight:800;")
            area_label = QLabel(f"{area:,.1f} mm²")
            area_label.setStyleSheet("color:#f2f8fa;font-size:17px;font-weight:800;")
            percent_label = QLabel(f"{percent:.2f}% of selected area")
            percent_label.setStyleSheet("color:#9fb4be;font-size:10px;")
            details.addWidget(title_label)
            details.addWidget(area_label)
            details.addWidget(percent_label)
            entry.addLayout(details, 1)
            area_legend.addLayout(entry)
        area_legend.addStretch(1)
        coverage_body.addLayout(area_legend, 1)
        coverage_layout.addLayout(coverage_body, 1)
        right_layout.addWidget(coverage_panel, 4)

        speed_panel, speed_layout = self._panel("Trajectory Speed · By Product X Position", "⌁")
        speed_body = QHBoxLayout()
        speed_body.setSpacing(10)
        self.speed_graph = SegmentSpeedGraph(self.speed_x_positions, self.speeds)
        speed_body.addWidget(self.speed_graph, 1)
        selected_readout = QFrame()
        selected_readout.setObjectName("DashboardPanel")
        selected_readout.setMinimumWidth(142)
        selected_readout.setMaximumWidth(176)
        readout_layout = QVBoxLayout(selected_readout)
        readout_layout.setContentsMargins(10, 12, 10, 12)
        readout_layout.setSpacing(8)
        readout_title = QLabel("SELECTED POSITION")
        readout_title.setStyleSheet("color:#9fb4be;font-size:10px;font-weight:800;")
        self.selected_speed_x = QLabel("— mm")
        self.selected_speed_x.setStyleSheet("color:#f4fbff;font-size:20px;font-weight:800;")
        self.selected_speed_value = QLabel("— mm/s")
        self.selected_speed_value.setStyleSheet("color:#13d6d1;font-size:22px;font-weight:800;")
        self.selected_speed_segment = QLabel("Click graph")
        self.selected_speed_segment.setWordWrap(True)
        self.selected_speed_segment.setStyleSheet("color:#9fb4be;font-size:10px;")
        readout_layout.addWidget(readout_title)
        readout_layout.addWidget(self.selected_speed_x)
        readout_layout.addWidget(QLabel("TCP SPEED"))
        readout_layout.addWidget(self.selected_speed_value)
        readout_layout.addStretch(1)
        readout_layout.addWidget(self.selected_speed_segment)
        speed_body.addWidget(selected_readout)
        speed_layout.addLayout(speed_body, 1)
        self.speed_graph.on_selection = self._update_speed_selection
        if len(self.speeds):
            speed_line = (f"MIN  {np.min(self.speeds):.1f} mm/s"
                          f"　　 AVG  {np.mean(self.speeds):.1f} mm/s"
                          f"　　 MAX  {np.max(self.speeds):.1f} mm/s")
        else:
            speed_line = "Segment speed unavailable · check product X trajectory data"
        speed_stats = QLabel(speed_line)
        speed_stats.setStyleSheet("color:#a9c0cb;font-size:10px;font-weight:700;")
        speed_layout.addWidget(speed_stats)
        right_layout.addWidget(speed_panel, 4)

        overview_row.addWidget(right, 10)
        tabs.addTab(overview, "⬡  TRAJECTORY & COVERAGE")

        summary_page = QWidget()
        summary_layout = QGridLayout(summary_page)
        summary_layout.setContentsMargins(20, 18, 20, 18)
        summary_layout.setHorizontalSpacing(12)
        summary_layout.setVerticalSpacing(12)
        summary_heading = QLabel("TRAJECTORY & PROCESS SUMMARY")
        summary_heading.setStyleSheet("color:#f2f8fa;font-size:20px;font-weight:800;padding:4px;")
        summary_layout.addWidget(summary_heading, 0, 0, 1, 3)
        window = (f"{time_values[0]:.3f} → {time_values[-1]:.3f} s"
                  if len(time_values) else "—")
        selected_faces = np.asarray(self.data.get("selected_surface_ids", []))
        selected_face_count = int(selected_faces.size)
        spray_flags = np.asarray(self.path.get("spray_on", []), dtype=bool)
        spray_state = "SPRAY ON THROUGHOUT" if len(spray_flags) and np.all(spray_flags) else "CHECK SPRAY FLAGS"
        if "timing_before_s" in self.data and "timing_after_s" in self.data:
            before = float(self.data["timing_before_s"])
            after = float(self.data["timing_after_s"])
            reduction = 100.0 * (1.0 - after / before) if before > 1e-9 else 0.0
            validated_time = f"{before:.3f} → {after:.3f} s ({reduction:.1f}% shorter)"
        else:
            validated_time = "Not separately retimed"
        summary_items = [
            ("◉", "TRAJECTORY TYPE", "Circular trajectory", "#25d6e7"),
            ("▱", "SELECTED SURFACE", f"{selected_face_count:,} selected faces", "#a9c8d8"),
            ("◎", "RINGS", str(self.data.get("rings", "—")), "#e9c95a"),
            ("↕", "SPRAYER STANDOFF", f"{float(self.data.get('standoff_mm', 0.0)):.2f} mm", "#a9c8d8"),
            ("⌁", "TRAJECTORY POSES", f"{len(time_values):,}", "#25d6e7"),
            ("↔", "PRODUCT X WINDOW", f"{start_x:.1f} → {end_x:.1f} mm", "#e9c95a"),
            ("◷", "TRAJECTORY TIME WINDOW", window, "#a9c8d8"),
            ("◷", "TOTAL EXECUTION TIME", f"{duration:.3f} s", "#ffcf38"),
            ("⛓", "CONVEYOR SPEED", f"{conveyor:.2f} mm/s", "#25d6e7"),
            ("▣", "ROBOT", str(self.data.get("robot_name", "—")), "#a9c8d8"),
            ("⌕", "IK CANDIDATES", f"{len(self.data.get('attempts', [])):,}", "#a9c8d8"),
            ("◉", "BOLT OPENINGS", str(self.data.get("bolt_openings", "—")), "#a9c8cb"),
            ("✓", "VALIDATED TIME", validated_time, "#45e487"),
            ("●", "SPRAY STATE", spray_state, "#45e487" if spray_state == "SPRAY ON THROUGHOUT" else "#ffcf38"),
        ]
        for index, (icon, label_text, value_text, accent) in enumerate(summary_items):
            card = self._metric_card(icon, label_text, value_text, accent)
            card.setMinimumHeight(82)
            summary_layout.addWidget(card, 1 + index // 3, index % 3)
        summary_layout.setRowStretch(6, 1)
        tabs.addTab(summary_page, "▤  TRAJECTORY & PROCESS SUMMARY")
        diagnostics = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics)
        diagnostics_layout.setContentsMargins(8, 8, 8, 8)
        raw_at2 = self.report.get("at2_passed")
        at2_state = None if raw_at2 is None else bool(raw_at2)
        at3_state = bool(self.report["at3_samples"]) if "at3_samples" in self.report else None
        raw_at4 = self.stages.get("6-9")
        at4_state = bool(raw_at4) if raw_at4 is not None else ("at4" in self.data)
        self.replay_stage_label = QLabel(
            "AT2 · " + self._state(at2_state) +
            "　　 AT3 · " + self._state(at3_state) +
            "　　 AT4 + RViz · " + self._state(at4_state) +
            ("　　 Replay files READY TO EXPORT" if self.at4_passed else "　　 Replay export BLOCKED")
        )
        self.replay_stage_label.setWordWrap(True)
        self.replay_stage_label.setStyleSheet("padding:10px;border:1px solid #385768;border-radius:7px;font-weight:800;color:#dceaf0;")
        diagnostics_layout.addWidget(self.replay_stage_label)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText(self._diagnostic_text())
        diagnostics_layout.addWidget(details, 1)
        tabs.addTab(diagnostics, "⌁  IK, COLLISION & TIMING CHECKS")
        root.addWidget(tabs, 1)
        self._draw_scene()

    def _update_speed_selection(self, x_position, speed, index):
        self.selected_speed_x.setText(f"{x_position:,.1f} mm")
        self.selected_speed_value.setText(f"{speed:,.2f} mm/s")
        self.selected_speed_segment.setText(f"Segment {index + 1:,} · nearest sampled X position")

    def _diagnostic_text(self):
        lines = [
            "FLANGE · AUTOMATIC TRAJECTORY VALIDATION",
            f"Robot: {self.data.get('robot_name', '—')}",
            f"Candidates: {len(self.data.get('attempts', []))}",
            f"Conveyor: {float(self.data.get('motion', {}).get('workspace_conveyor_speed_mm_s', 0.0)):.3f} mm/s",
            f"Sampled guide coverage: {float(self.data.get('sampled_coverage_percent', 0.0)):.4f}%",
            f"Painted / selected area: {float(self.data.get('represented_area_mm2', 0.0)):.4f} / "
            f"{float(self.data.get('selected_area_mm2', 0.0)):.4f} mm²",
        ]
        for key in ("at2_passed", "at3_samples", "peak_step_deg", "margin_deg",
                    "velocity_ratio", "acceleration_ratio", "conveyor_mm_s",
                    "collision_cause", "checked_samples", "total_samples",
                    "first_break", "error", "replay_error", "scene"):
            if key in self.report:
                lines.append(f"{key}: {self.report[key]}")
        lines.append("")
        lines.append("STAGE STATUS")
        lines.extend(f"{key}: {self._state(value)}" for key, value in sorted(self.stages.items()))
        lines.append("")
        lines.append("SEARCH ATTEMPTS")
        for index, attempt in enumerate(self.data.get("attempts", []), 1):
            lines.append(f"{index}. {attempt}")
        if self.data.get("reason"):
            lines.extend(["", "RESULT NOTE", str(self.data["reason"])])
        if "timing_before_s" in self.data and "timing_after_s" in self.data:
            lines.append(f"Validated time: {self.data['timing_before_s']:.6f} → "
                         f"{self.data['timing_after_s']:.6f} s")
        if "at4" in self.data:
            lines.extend(["", "AT4 PAINT SUMMARY", str(self.data["at4"].get("paint_summary", ""))])
        lines.extend(["", "SIMULATION / INSPECTION ONLY",
                      "This dashboard does not authorize hardware execution."])
        return "\n".join(lines)

    def _add_direction_glyphs(self, origins, directions, color, length, count=16):
        origins = np.asarray(origins, dtype=float)
        directions = np.asarray(directions, dtype=float)
        if origins.ndim != 2 or directions.shape != origins.shape or len(origins) < 2:
            return
        norms = np.linalg.norm(directions, axis=1)
        valid = np.isfinite(origins).all(axis=1) & np.isfinite(directions).all(axis=1) & (norms > 1e-9)
        ids = np.flatnonzero(valid)
        if not len(ids):
            return
        ids = ids[np.linspace(0, len(ids) - 1, min(count, len(ids)), dtype=int)]
        cloud = pv.PolyData(origins[ids])
        cloud["direction"] = directions[ids] / norms[ids, None]
        glyph = cloud.glyph(orient="direction", scale=False, factor=float(length), geom=pv.Arrow())
        self.plot.add_mesh(glyph, color=color, lighting=True)

    def _draw_scene(self):
        vertices = np.asarray(self.ctx["vertices"], dtype=float)
        faces = np.asarray(self.ctx["faces"], dtype=int)
        product = self.ctx["product"]
        world_vertices = preview_world_points(vertices, product)
        mesh = pv.PolyData(world_vertices, np.c_[np.full(len(faces), 3), faces].ravel())
        self.plot.add_mesh(mesh, color="#aab3ba", opacity=0.34, show_edges=False)

        samples = np.asarray(self.data.get("coverage_surface_mm", []), dtype=float)
        owners = np.asarray(self.data.get("coverage_owner_index", []), dtype=int)
        if samples.ndim == 2 and samples.shape[1] == 3 and owners.shape == (len(samples),):
            covered = owners >= 0
            if np.any(covered):
                self.plot.add_points(preview_world_points(samples[covered], product),
                                     color="#27c98b", point_size=4, render_points_as_spheres=True)
            if np.any(~covered):
                self.plot.add_points(preview_world_points(samples[~covered], product),
                                     color="#e64b4b", point_size=4, render_points_as_spheres=True)

        points = np.asarray(self.path.get("display_mm", []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            self.plot.add_text("Trajectory samples unavailable", position="upper_left",
                               font_size=12, color="#263746")
            self.plot.reset_camera()
            return
        self.plot.add_mesh(pv.lines_from_points(points), color="#e7b900", line_width=4)
        tangent = np.gradient(points, axis=0)
        self._add_direction_glyphs(points, tangent, "#e7b900", 11.0, count=18)

        quaternions = self.path.get("world_quat_xyzw")
        axes = quaternion_z_axes(quaternions) if quaternions is not None else np.empty((0, 3))
        if axes.shape == points.shape:
            raw_distance = np.asarray(self.path.get("spray_mm", []), dtype=float)
            raw_distance = raw_distance[np.isfinite(raw_distance)] if raw_distance.size else raw_distance
            standoff = (float(np.median(raw_distance)) if len(raw_distance)
                        else float(self.path.get("flange_standoff_mm", self.data.get("standoff_mm", 50.0))))
            arrow_length = float(np.clip(standoff * 0.72, 12.0, 90.0))
            self._add_direction_glyphs(points, axes, "#00bfe8", arrow_length, count=18)

        self.plot.add_points(points[[0]], color="#16c66a", point_size=20,
                             render_points_as_spheres=True)
        self.plot.add_points(points[[-1]], color="#e43f43", point_size=20,
                             render_points_as_spheres=True)
        try:
            span = max(20.0, float(np.max(np.ptp(points, axis=0))))
            callouts = (
                (points[0], "#168342", "START", np.array([-0.18, 0.12, 0.22])),
                (points[-1], "#bd3438", "END", np.array([0.18, -0.12, 0.22])),
            )
            for point, color, text, offset_scale in callouts:
                label_point = point + offset_scale * span
                leader = pv.lines_from_points(np.vstack((label_point, point)))
                self.plot.add_mesh(leader, color=color, line_width=3)
                delta = point - label_point
                arrow = pv.Arrow(start=label_point, direction=delta,
                                 scale=float(np.linalg.norm(delta)), tip_length=0.32,
                                 tip_radius=0.16, shaft_radius=0.045)
                self.plot.add_mesh(arrow, color=color)
                self.plot.add_point_labels(label_point.reshape(1, 3), [text], font_size=13,
                    text_color="white", shape="rounded_rect", shape_color=color,
                    shape_opacity=0.96, margin=5, always_visible=True)
        except (TypeError, AttributeError, ValueError):
            self.plot.add_text("START · green     END · red", position="upper_right",
                               font_size=11, color="#1b2932")
        self.plot.add_axes(line_width=2)
        self.plot.view_isometric()
        self.plot.reset_camera()
