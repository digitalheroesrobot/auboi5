"""Shared final trajectory dashboard for F6 flange, hole, big-hole and side results."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy,
)

from core.standard_waypoints import preview_world_points


def trajectory_segment_profile(path):
    """Return product X positions and speeds for valid intervals."""
    return _indexed_profile(path)[:2]


def _indexed_profile(path):
    """Return product X position in metres and TCP speed in mm/s per interval."""
    points = np.asarray(path.get("display_mm", []), dtype=float)
    clock = np.asarray(path.get("time_s", []), dtype=float)
    x_positions = np.asarray(path.get("origin_x_mm", []), dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or clock.shape != (len(points),) or x_positions.shape != (len(points),)):
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    if not (np.isfinite(points).all() and np.isfinite(clock).all()
            and np.isfinite(x_positions).all()):
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    dt = np.diff(clock)
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    segment_x = 0.5 * (x_positions[:-1] + x_positions[1:]) / 1000.0
    valid = (dt > 1e-9) & np.isfinite(distance) & np.isfinite(segment_x)
    if "paint" in path:
        paint = np.asarray(path["paint"], dtype=bool)
        if paint.shape != (len(points),):
            return np.empty(0), np.empty(0), np.empty(0, dtype=int)
        valid &= paint[:-1] & paint[1:]
        phase = path.get("phase")
        if phase is not None:
            phase = np.asarray(phase)
            if phase.shape != (len(points),):
                return np.empty(0), np.empty(0), np.empty(0, dtype=int)
            valid &= phase[:-1] == phase[1:]
    indices = np.flatnonzero(valid)
    speeds = distance[indices] / dt[indices]
    finite = np.isfinite(speeds)
    return segment_x[indices[finite]], speeds[finite], indices[finite]


def trajectory_segment_speeds(path):
    """Return product-relative TCP speed (mm/s) for each valid sampled interval."""
    return trajectory_segment_profile(path)[1]


def trajectory_speed_statistics(path):
    """Return minimum, arithmetic mean and maximum TCP segment speed in mm/s."""
    speeds = trajectory_segment_speeds(path)
    speeds = speeds[np.isfinite(speeds)]
    if not len(speeds):
        return None, None, None
    return float(np.min(speeds)), float(np.mean(speeds)), float(np.max(speeds))


def _generation_time_text(value):
    """Format measured F6/ATXX wall-clock generation time as HH:MM:SS.ss."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return "—"
    if not np.isfinite(seconds) or seconds < 0.0:
        return "—"

    # Convert once to centiseconds so rounding carries correctly across
    # seconds, minutes, and hours (including durations longer than 24 hours).
    total_centiseconds = int(round(seconds * 100.0))
    hours, remainder = divmod(total_centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{centiseconds:02d}"


def _spray_on_waypoint_count(path, fallback_path=None):
    """Count Spray-ON samples; fall back when replay display omits spray metadata."""
    if not isinstance(path, dict):
        path = {}
    for key in ("spray_on", "paint"):
        if key not in path:
            continue
        raw = np.asarray(path[key])
        if raw.ndim != 1 or raw.size == 0:
            continue
        if np.issubdtype(raw.dtype, np.bool_):
            state = raw
        elif np.issubdtype(raw.dtype, np.number):
            if not np.isfinite(raw).all() or not np.isin(raw, (0, 1)).all():
                continue
            state = raw.astype(bool)
        elif raw.dtype.kind in ("U", "S") and np.isin(raw, ("0", "1", "False", "True")).all():
            state = np.isin(raw, ("1", "True"))
        else:
            continue

        clock = np.asarray(path.get("time_s", []))
        if clock.size and (clock.ndim != 1 or clock.shape != state.shape):
            continue
        for position_key in ("display_mm", "world_mm", "origin_x_mm"):
            if position_key in path:
                positions = np.asarray(path[position_key])
                if positions.ndim == 0 or len(positions) != len(state):
                    break
        else:
            return int(np.count_nonzero(state))
    if fallback_path is not None and fallback_path is not path:
        return _spray_on_waypoint_count(fallback_path)
    return None


def _dashboard_coverage(data):
    """Return display-only coverage samples and areas without changing source data."""
    empty_points = np.empty((0, 3), dtype=float)
    empty_owner = np.empty(0, dtype=int)
    status = data.get("status")
    if status == "HOLE_INSPECTION" or data.get("coverage_evaluated") is False:
        return empty_points, empty_owner, 0.0, 0.0, "COVERAGE NOT EVALUATED", False

    if status == "F_SIDE_SCOPE_ONLY":
        points = np.asarray(data.get("points_mm", []), dtype=float)
        weights = np.asarray(data.get("weights_mm2", []), dtype=float)
        auto = data.get("auto") or {}
        excluded = np.asarray(auto.get("excluded", np.zeros(len(points), dtype=bool)), dtype=bool)
        if (points.ndim != 2 or points.shape[1] != 3 or weights.shape != (len(points),)
                or excluded.shape != (len(points),) or not np.isfinite(points).all()
                or not np.isfinite(weights).all() or np.any(weights < 0)):
            return empty_points, empty_owner, 0.0, 0.0, "SIDE COVERAGE", False
        cycle = data.get("cycle") or {}
        covered = np.asarray(cycle.get("mask", []), dtype=bool)
        label = "TIMED SIDE COVERAGE"
        if covered.shape != (len(points),):
            covered = np.asarray(auto.get("covered", []), dtype=bool)
            label = "SIDE GEOMETRIC COVERAGE"
        if covered.shape != (len(points),):
            return empty_points, empty_owner, 0.0, 0.0, "SIDE COVERAGE", False
        target = ~excluded
        target_weights = weights[target]
        target_covered = covered[target]
        return (points[target], np.where(target_covered, 0, -1),
                float(target_weights.sum()), float(target_weights[target_covered].sum()),
                label, True)

    points = np.asarray(data.get("coverage_surface_mm", []), dtype=float)
    owners = np.asarray(data.get("coverage_owner_index", []), dtype=int)
    weights = np.asarray(data.get("coverage_weights_mm2", []), dtype=float)
    if status == "CAVITY_INSPECTION" and "visit_count" not in data:
        return empty_points, empty_owner, 0.0, 0.0, "SAMPLED COVERAGE", False
    if (points.ndim == 2 and points.shape[1] == 3 and owners.shape == (len(points),)
            and weights.shape == (len(points),) and np.isfinite(points).all()
            and np.isfinite(weights).all() and np.all(weights >= 0)):
        selected = float(data.get("selected_area_mm2", weights.sum()))
        represented = float(data.get("represented_area_mm2", weights[owners >= 0].sum()))
        return points, owners, max(0.0, selected), max(0.0, represented), "SAMPLED COVERAGE", True

    if "selected_area_mm2" in data and "represented_area_mm2" in data:
        return (empty_points, empty_owner, max(0.0, float(data["selected_area_mm2"])),
                max(0.0, float(data["represented_area_mm2"])), "SAMPLED COVERAGE", True)
    return empty_points, empty_owner, 0.0, 0.0, "COVERAGE", False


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


def flange_stage_statuses(data):
    """Return compact PASS/FAIL/NOT_REACHED states for the F6 result stages."""
    report = data.get("six") or {}
    stages = report.get("stages") or {}
    path = data.get("trajectory") or {}

    at2_checks = ("6-1", "6-3", "6-4", "6-5", "6-6", "6-7")
    failed_at2 = [key for key in at2_checks if stages.get(key) is False]
    if report.get("at2_passed") is True or all(stages.get(key) is True for key in at2_checks):
        at2_state = "PASS"
        at2_detail = "All AT2 geometry, IK, joint-limit, dynamics and conveyor checks passed."
    elif failed_at2:
        at2_state = "FAIL"
        at2_detail = "Failed checks: " + ", ".join(failed_at2)
    else:
        at2_state = "NOT_REACHED"
        at2_detail = "AT2 did not complete."

    at3_samples = report.get("at3_samples") or 0
    if stages.get("6-2") is True or at3_samples > 0:
        at3_state = "PASS"
        at3_detail = f"Moving-scene collision check passed ({at3_samples} samples)."
    elif stages.get("6-2") is False:
        at3_state = "FAIL"
        at3_detail = str(report.get("collision_cause") or report.get("scene") or
                         "MoveIt collision check failed.")
    elif report.get("at2_passed") is True and report.get("scene") == "UNAVAILABLE":
        at3_state = "FAIL"
        at3_detail = str(report.get("error") or "AT3 validation could not complete.")
    else:
        at3_state = "NOT_REACHED"
        at3_detail = "AT3 was not reached because AT2 did not pass."

    at4_present = bool(data.get("at4"))
    if stages.get("6-9") is True and at4_present:
        at4_state = "PASS"
        at4_detail = "AT4 replay payload was validated and imported."
    elif stages.get("6-9") is False or report.get("replay_error"):
        at4_state = "FAIL"
        at4_detail = str(report.get("replay_error") or "AT4 replay validation failed.")
    elif stages.get("6-9") is True and not at4_present:
        at4_state = "FAIL"
        at4_detail = "AT4 passed its stage flag, but the replay payload is missing."
    else:
        at4_state = "NOT_REACHED"
        at4_detail = "AT4 was not reached because an earlier stage did not pass."

    spray = np.asarray(path.get("spray_on", path.get("paint", [])))
    clock = np.asarray(path.get("time_s", []))
    spray_stage = stages.get("6-8")
    if spray.size and (spray.dtype != np.bool_ or spray.ndim != 1 or spray.shape != clock.shape):
        spray_state = "FAIL"
        spray_detail = "Spray-state samples do not match the trajectory clock."
    elif spray.size and not spray.all():
        spray_state = "FAIL"
        spray_detail = f"Spray OFF detected at {int(np.count_nonzero(~spray))} trajectory samples."
    elif spray_stage is False:
        spray_state = "FAIL"
        spray_detail = "Continuous-spray validation failed."
    elif spray_stage is True:
        spray_state = "PASS"
        spray_detail = "Spray remained ON for the complete validated trajectory."
    else:
        spray_state = "NOT_REACHED"
        spray_detail = "The continuous-spray validation stage was not reached."

    return [
        ("AT2", at2_state, at2_detail),
        ("AT3", at3_state, at3_detail),
        ("AT4 + RViz", at4_state, at4_detail),
        ("SPRAY ON", spray_state, spray_detail),
    ]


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
        self.setToolTip("Click a speed sample to highlight its 3D segment. Click again to cycle through overlaps.")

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

        left, top, right, bottom, width, height, x_min, x_max, maximum = self._scales()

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
                             Qt.AlignHCenter | Qt.AlignTop, f"{value:.4f}")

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
                         Qt.AlignCenter, "X POSITION (m)")
        painter.save()
        painter.translate(14, top + height / 2.0)
        painter.rotate(-90)
        painter.drawText(QRectF(-height / 2.0, -8, height, 16),
                         Qt.AlignCenter, "TCP SPEED (mm/s)")
        painter.restore()

    def _scales(self):
        left, top, right, bottom = self._plot_bounds()
        width, height = max(10.0, right - left), max(10.0, bottom - top)
        x_min, x_max = float(np.min(self.x_positions)), float(np.max(self.x_positions))
        if x_max - x_min < 1e-9:
            x_min -= 0.0005
            x_max += 0.0005
        maximum = max(5.0, float(np.max(self.speeds)) * 1.18)
        maximum = float(np.ceil(maximum / 5.0) * 5.0)
        return left, top, right, bottom, width, height, x_min, x_max, maximum

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and len(self.speeds):
            pos = event.position() if hasattr(event, "position") else event
            left, _, _, bottom, width, height, low, high, maximum = self._scales()
            xs = left + width * (self.x_positions - low) / (high - low)
            ys = bottom - height * self.speeds / maximum
            distances = np.hypot(xs - pos.x(), ys - pos.y())
            nearest = np.flatnonzero(np.isclose(distances, distances.min(), rtol=0, atol=1e-7))
            # Repeated clicks cycle through samples at identical graph coordinates.
            index = int(nearest[0])
            if self.selected_index in nearest:
                index = int(nearest[np.searchsorted(nearest, self.selected_index, side="right") % len(nearest)])
            self.selected_index = index
            self.update()
            if callable(self.on_selection):
                self.on_selection(float(self.x_positions[index]),
                                  float(self.speeds[index]), index)
            event.accept()
            return
        super().mousePressEvent(event)


class TrajectoryResultDashboard(QWidget):
    """Shared final dashboard for F6 flange, hole, big-hole and side trajectories."""
    def __init__(self, ctx, data, parent=None):
        super().__init__(parent)
        self.ctx, self.data = ctx, data
        self.method_label = {
            "FLANGE_INSPECTION": "FLANGE",
            "HOLE_INSPECTION": "HOLE",
            "CAVITY_INSPECTION": "BIG HOLE",
            "F_SIDE_SCOPE_ONLY": "SIDE",
        }.get(data.get("status"), "ATXX" if data.get("atxx") else "TRAJECTORY")
        (self.coverage_surface_mm, self.coverage_owner_index,
         self.selected_area_mm2, self.represented_area_mm2,
         self.coverage_label, self.coverage_available) = _dashboard_coverage(data)
        self.path = data.get("trajectory") or {}
        self.generation_time_text = _generation_time_text(
            data.get("generation_time_s")
        )
        source_trajectory = data.get("trajectory") or {}
        self.spray_on_waypoints = _spray_on_waypoint_count(self.path, source_trajectory)
        self.report = data.get("six") or {}
        self.stages = self.report.get("stages", {})
        self.speed_x_positions, self.speeds, self.segment_indices = _indexed_profile(self.path)
        self.at4_passed = bool("at4" in data and self.report.get("passed")
                               and self.stages.get("6-9"))
        if self.at4_passed:
            self.path=data["at4"].get("at4_display",self.path)
            self.spray_on_waypoints = _spray_on_waypoint_count(
                self.path, data.get("trajectory") or {})
            self.speed_x_positions,self.speeds,self.segment_indices=_indexed_profile(self.path)
        self.plot = None
        self.replay_stage_label = None
        self._build()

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

    def _speed_summary_panel(self):
        """Show min/average/max TCP speed in the free space beside coverage."""
        panel, layout = self._panel("TCP SPEED SUMMARY", "⌁")
        layout.setSpacing(8)
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(8)
        minimum, average, maximum = trajectory_speed_statistics(self.path)
        metrics = (
            ("MAX SPEED", maximum, "#ffcf38"),
            ("AVG SPEED", average, "#25d6e7"),
            ("MIN SPEED", minimum, "#35d99a"),
        )
        for title_text, value, accent in metrics:
            card = QFrame()
            card.setObjectName("SpeedSummaryMetric")
            card.setStyleSheet(
                f"QFrame#SpeedSummaryMetric {{ background:#0a1a24; "
                f"border:1px solid {accent}; border-radius:8px; }}"
            )
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(9, 12, 9, 12)
            card_layout.setSpacing(12)
            title = QLabel(title_text)
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet(
                f"color:{accent};font-size:10px;font-weight:800;border:0;"
            )
            number = QLabel("—" if value is None else f"{value:,.2f}")
            number.setAlignment(Qt.AlignCenter)
            number.setTextInteractionFlags(Qt.TextSelectableByMouse)
            number.setStyleSheet(
                f"color:#f2f8fa;font-size:17px;font-weight:900;border:0;"
            )
            unit = QLabel("mm/s" if value is not None else "NO DATA")
            unit.setAlignment(Qt.AlignCenter)
            unit.setStyleSheet("color:#9fb4be;font-size:10px;font-weight:700;border:0;")
            card_layout.addStretch(1)
            card_layout.addWidget(title)
            card_layout.addWidget(number)
            card_layout.addWidget(unit)
            card_layout.addStretch(1)
            row.addWidget(card, 1)
        layout.addLayout(row, 1)
        panel.setMinimumHeight(220)
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return panel

    def _method_summary(self):
        """Keep method-specific context visible inside the shared result layout."""
        status = self.data.get("status")
        robot = str(self.data.get("robot_name") or "").upper()
        if status == "HOLE_INSPECTION":
            holes = self.data.get("holes", [])
            diameters = [float(item["diameter_mm"]) for item in holes if item.get("diameter_mm") is not None]
            diameter_text = (" · orbit diameters " + ", ".join(f"Ø{x:.1f} mm" for x in diameters[:6])
                             + (" …" if len(diameters) > 6 else "")) if diameters else ""
            retries = len(self.data.get("radius_history", []))
            retry_text = f" · {retries} radius refinements" if retries else ""
            return (f"{robot} · {len(holes)} circular bore(s){diameter_text}{retry_text}"
                    " · coating coverage not evaluated")
        if status == "CAVITY_INSPECTION":
            details = [str(self.data.get("classification") or "Big Hole")]
            if self.data.get("depth_mm") is not None:
                details.append(f"depth {float(self.data['depth_mm']):.1f} mm")
            if "sampled_coverage_percent" in self.data:
                details.append(f"sampled coverage {float(self.data['sampled_coverage_percent']):.2f}%")
            if self.data.get("excess_samples"):
                details.append(f"{int(self.data['excess_samples'])} high-exposure samples")
            return " · ".join(details)
        if status == "F_SIDE_SCOPE_ONLY":
            auto = self.data.get("auto") or {}
            vertical = self.data.get("vertical") or {}
            passage = self.data.get("passage") or {}
            cycle = self.data.get("cycle") or {}
            details = [f"same-side geometry {float(auto.get('percent', 0.0)):.2f}%"]
            if vertical.get("percent") is not None:
                details.append(f"vertical reach {float(vertical['percent']):.2f}% at X {float(vertical.get('x', 0.0)):.1f} mm")
            if passage.get("status"):
                details.append(f"full-stroke {passage['status']} · {float(passage.get('seconds', 0.0)):.2f} s")
            if cycle.get("percent") is not None:
                details.append(f"timed sample coverage {float(cycle['percent']):.2f}%")
            if cycle.get("seconds") is not None:
                details.append(f"{float(cycle['seconds']):.2f} s")
            if self.data.get("trajectory_error"):
                details.append(str(self.data["trajectory_error"]))
            return " · ".join(details)
        if status == "FLANGE_INSPECTION":
            details = [f"{int(self.data.get('rings', 0))} rings"]
            if "sampled_coverage_percent" in self.data:
                details.append(f"sampled coverage {float(self.data['sampled_coverage_percent']):.2f}%")
            return " · ".join(([robot] if robot else []) + details)
        return ""

    def _stage_status_bar(self):
        """Show AT2–AT4 validation plus measured total trajectory generation time."""
        bar = QFrame()
        bar.setObjectName("StageStatusBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(5)
        appearances = {
            "PASS": ("✓", "#35d99a", "#103b2d", "PASS"),
            "FAIL": ("✕", "#ff6670", "#421e27", "FAIL"),
            "NOT_REACHED": ("○", "#8797a1", "#1b2932", "NOT REACHED"),
        }
        # AT2, AT3 and AT4 + RViz remain validation stages. The former
        # SPRAY ON chip is replaced by the measured generation duration.
        for name, state, detail in flange_stage_statuses(self.data)[:3]:
            symbol, accent, background, state_text = appearances[state]
            chip = QFrame()
            chip.setObjectName("StageStatusChip")
            chip.setStyleSheet(
                f"QFrame#StageStatusChip {{ background:{background}; "
                f"border:1px solid {accent}; border-radius:8px; }}"
            )
            chip.setToolTip(f"{name} · {state_text}\\n{detail}")
            chip_row = QHBoxLayout(chip)
            chip_row.setContentsMargins(10, 6, 10, 6)
            chip_row.setSpacing(8)
            icon = QLabel(symbol)
            icon.setAlignment(Qt.AlignCenter)
            icon.setFixedWidth(25)
            icon.setStyleSheet(f"color:{accent};font-size:23px;font-weight:900;border:0;")
            text_column = QVBoxLayout()
            text_column.setSpacing(1)
            title = QLabel(name)
            title.setStyleSheet("color:#f1f7fa;font-size:12px;font-weight:800;border:0;")
            state_label = QLabel(state_text)
            state_label.setStyleSheet(f"color:{accent};font-size:9px;font-weight:800;border:0;")
            text_column.addWidget(title)
            text_column.addWidget(state_label)
            chip_row.addWidget(icon)
            chip_row.addLayout(text_column, 1)
            row.addWidget(chip, 1)
            separator = QLabel("›")
            separator.setAlignment(Qt.AlignCenter)
            separator.setStyleSheet("color:#68818d;font-size:22px;font-weight:700;")
            row.addWidget(separator)

        generation_chip = QFrame()
        generation_chip.setObjectName("StageStatusChip")
        generation_chip.setStyleSheet(
            "QFrame#StageStatusChip { background:#332b13; "
            "border:1px solid #ffcf38; border-radius:8px; }"
        )
        generation_chip.setToolTip(
            "Total wall-clock time spent generating this trajectory, "
            "from starting F6/ATXX calculation until the result was ready."
        )
        generation_row = QHBoxLayout(generation_chip)
        generation_row.setContentsMargins(10, 6, 10, 6)
        generation_row.setSpacing(8)
        generation_icon = QLabel("⏱")
        generation_icon.setAlignment(Qt.AlignCenter)
        generation_icon.setFixedWidth(25)
        generation_icon.setStyleSheet(
            "color:#ffcf38;font-size:23px;font-weight:900;border:0;"
        )
        generation_text = QVBoxLayout()
        generation_text.setSpacing(1)
        generation_title = QLabel("TOTAL GENERATION TIME")
        generation_title.setStyleSheet(
            "color:#f1f7fa;font-size:12px;font-weight:800;border:0;"
        )
        generation_value = QLabel(self.generation_time_text)
        generation_value.setStyleSheet(
            "color:#ffcf38;font-size:12px;font-weight:900;border:0;"
        )
        generation_text.addWidget(generation_title)
        generation_text.addWidget(generation_value)
        generation_row.addWidget(generation_icon)
        generation_row.addLayout(generation_text, 1)
        row.addWidget(generation_chip, 1)
        return bar

    def _build(self):
        self.setObjectName("TrajectoryResultDashboard")
        self.setStyleSheet("""
            QWidget#TrajectoryResultDashboard {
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
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(8)
        if self.data.get("atxx"):
            plan = self.data["atxx"]
            stages = "AT2–AT4 ✓   ·   Replay ✓   ·   Cyan arrows = spray direction"
            if len(plan) > 1:
                gaps = [(b["start_mm"]-a["end_mm"])/a["speed"] for a,b in zip(plan,plan[1:])]
                stages += "   ·   AT5 ✓   ·   Spray OFF (blue)  " + " / ".join(f"{g:.3f} s" for g in gaps)
            missing = [str(i) for c in plan for i in c.get("unverified_openings", [])]
            if missing:
                root.addWidget(QLabel("Big Hole " + ", ".join(missing) +
                                      " · Interior coverage unverified and excluded from totals. CAD checks use supplied triangles only."))
            root.addWidget(QLabel(stages+"   ·   Paint speed only   ·   Sampled coverage"))
        else:
            root.addWidget(self._stage_status_bar())
        method_summary = self._method_summary()
        if method_summary:
            summary = QLabel(method_summary)
            summary.setWordWrap(True)
            summary.setStyleSheet("color:#b9cbd4;font-size:11px;padding:2px 4px;")
            root.addWidget(summary)

        time_values = np.asarray(self.path.get("time_s", []), dtype=float)
        x_values = np.asarray(self.path.get("origin_x_mm", []), dtype=float)
        motion = self.data.get("motion") or {}
        conveyor = float(motion.get("workspace_conveyor_speed_mm_s", 0.0))
        if self.report.get("conveyor_mm_s"):
            conveyor=float(self.report["conveyor_mm_s"])
        elif len(time_values)>1 and len(x_values)==len(time_values) and time_values[-1]>time_values[0]:
            conveyor=float((x_values[-1]-x_values[0])/(time_values[-1]-time_values[0]))
        start_x = float(x_values[0]) / 1000.0 if len(x_values) else None
        end_x = float(x_values[-1]) / 1000.0 if len(x_values) else None
        duration = max(0.0, float(time_values[-1] - time_values[0])) if len(time_values) > 1 else None
        spray_on_waypoints = self.spray_on_waypoints
        metrics = QHBoxLayout()
        metrics.setSpacing(8)
        metrics.addWidget(self._metric_card("⛓", "CONVEYOR SPEED", f"{conveyor:.2f} mm/s", "#25d6e7"), 1)
        metrics.addWidget(self._metric_card("➜", "START X", "—" if start_x is None else f"{start_x:.4f} m", "#eaf5fb"), 1)
        metrics.addWidget(self._metric_card("➜", "END X", "—" if end_x is None else f"{end_x:.4f} m", "#eaf5fb"), 1)
        metrics.addWidget(self._metric_card("◷", "TOTAL EXECUTION TIME", "—" if duration is None else f"{duration:.3f} s", "#ffcf38"), 1)
        metrics.addWidget(self._metric_card("●", "SPRAY ON WAYPOINTS", "—" if spray_on_waypoints is None else f"{spray_on_waypoints:,}", "#35d99a"), 1)
        root.addLayout(metrics)

        overview = QWidget()
        overview_row = QHBoxLayout(overview)
        overview_row.setContentsMargins(5, 7, 5, 5)
        overview_row.setSpacing(9)

        viewer_panel, viewer_layout = self._panel(f"{self.method_label} TRAJECTORY", "⬡")
        viewer_panel.setMinimumWidth(500)
        self.plot = QtInteractor(viewer_panel)
        self.plot.set_background("#ffffff")
        self.plot.interactor.setMinimumHeight(470)
        viewer_layout.addWidget(self.plot.interactor, 1)
        overview_row.addWidget(viewer_panel, 10)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        selected_area = max(0.0, float(self.selected_area_mm2))
        raw_painted_area = max(0.0, float(self.represented_area_mm2))
        painted_area = min(selected_area, raw_painted_area) if selected_area > 0 else 0.0
        missed_area = max(0.0, selected_area - painted_area)
        coverage = 100.0 * painted_area / selected_area if selected_area > 1e-9 else 0.0
        coverage_panel, coverage_layout = self._panel(self.coverage_label, "◔")
        coverage_panel.setMaximumWidth(520)
        coverage_panel.setMinimumHeight(220)
        coverage_body = QHBoxLayout()
        coverage_body.setSpacing(12)
        if self.coverage_available:
            pie = CoveragePieChart(painted_area, missed_area)
            coverage_body.addWidget(pie)
            area_legend = QVBoxLayout()
            area_legend.setSpacing(13)
            for color, name, area, percent in (
                ("#22c98a", "COVERED AREA", painted_area, coverage),
                ("#e45b63", "UNCOVERED AREA", missed_area, 100.0 - coverage),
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
                percent_label = QLabel(f"{percent:.2f}% of target area")
                percent_label.setStyleSheet("color:#9fb4be;font-size:10px;")
                details.addWidget(title_label)
                details.addWidget(area_label)
                details.addWidget(percent_label)
                entry.addLayout(details, 1)
                area_legend.addLayout(entry)
            area_legend.addStretch(1)
            coverage_body.addLayout(area_legend, 1)
        else:
            unavailable = QLabel("NOT EVALUATED\nNo sampled coating-coverage result is available for this trajectory.")
            unavailable.setAlignment(Qt.AlignCenter)
            unavailable.setWordWrap(True)
            unavailable.setStyleSheet("color:#a9bbc5;font-size:12px;font-weight:700;padding:16px;")
            coverage_body.addWidget(unavailable, 1)
        coverage_layout.addLayout(coverage_body, 1)
        top_metrics = QWidget()
        top_metrics_row = QHBoxLayout(top_metrics)
        top_metrics_row.setContentsMargins(0, 0, 0, 0)
        top_metrics_row.setSpacing(8)
        top_metrics_row.addWidget(coverage_panel, 0)
        top_metrics_row.addWidget(self._speed_summary_panel(), 1)
        right_layout.addWidget(top_metrics, 2)

        speed_panel, speed_layout = self._panel("Speed by X Position", "⌁")
        speed_body = QHBoxLayout()
        speed_body.setSpacing(10)
        self.speed_graph = SegmentSpeedGraph(self.speed_x_positions, self.speeds)
        speed_body.addWidget(self.speed_graph, 1)
        selected_readout = QFrame()
        selected_readout.setObjectName("DashboardPanel")
        selected_readout.setMinimumWidth(124)
        selected_readout.setMaximumWidth(148)
        readout_layout = QVBoxLayout(selected_readout)
        readout_layout.setContentsMargins(10, 12, 10, 12)
        readout_layout.setSpacing(8)
        readout_title = QLabel("X POSITION")
        readout_title.setStyleSheet("color:#9fb4be;font-size:10px;font-weight:800;")
        self.selected_speed_x = QLabel("— m")
        self.selected_speed_x.setStyleSheet("color:#f4fbff;font-size:20px;font-weight:800;")
        self.selected_speed_value = QLabel("— mm/s")
        self.selected_speed_value.setStyleSheet("color:#13d6d1;font-size:22px;font-weight:800;")
        readout_layout.addWidget(readout_title)
        readout_layout.addWidget(self.selected_speed_x)
        readout_layout.addWidget(QLabel("SPEED"))
        readout_layout.addWidget(self.selected_speed_value)
        readout_layout.addStretch(1)
        speed_body.addWidget(selected_readout)
        speed_layout.addLayout(speed_body, 1)
        self.speed_graph.on_selection = self._update_speed_selection
        speed_panel.setMinimumHeight(300)
        right_layout.addWidget(speed_panel, 5)

        overview_row.addWidget(right, 12)

        root.addWidget(overview, 1)
        self._draw_scene()

    def _update_speed_selection(self, x_position, speed, index):
        self.selected_speed_x.setText(f"{x_position:,.4f} m")
        self.selected_speed_value.setText(f"{speed:,.2f} mm/s")

        start = int(self.segment_indices[index])
        segment = np.asarray(self.path["display_mm"][start:start + 2], dtype=float)
        self.plot.add_points(segment, name="speed-endpoints", color="#ff45ce",
                             point_size=14, render_points_as_spheres=True,
                             reset_camera=False, render=False)
        self.plot.add_mesh(pv.lines_from_points(segment), name="speed-segment",
                           color="#ff45ce", line_width=9, reset_camera=False)
        self.selected_speed_value.setToolTip(f"Trajectory samples {start + 1} → {start + 2}")

    def _add_direction_glyphs(self, points, vectors, color, length, count=18):
        """Draw evenly spaced arrows for path travel or the sprayer +Z direction."""
        points = np.asarray(points, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or
                vectors.shape != points.shape or not len(points)):
            return
        if not np.isfinite(points).all() or not np.isfinite(vectors).all():
            return
        indices = np.unique(np.linspace(
            0, len(points) - 1, num=min(max(1, int(count)), len(points)), dtype=int
        ))
        for index in indices:
            direction = vectors[index]
            magnitude = float(np.linalg.norm(direction))
            if not np.isfinite(magnitude) or magnitude <= 1e-9:
                continue
            arrow = pv.Arrow(
                start=points[index],
                direction=direction / magnitude,
                scale=float(length),
                tip_length=0.32,
                tip_radius=0.16,
                shaft_radius=0.045,
            )
            self.plot.add_mesh(arrow, color=color)

    def _draw_scene(self):
        vertices = np.asarray(self.ctx["vertices"], dtype=float)
        faces = np.asarray(self.ctx["faces"], dtype=int)
        product = self.ctx["product"]
        world_vertices = preview_world_points(vertices, product)
        mesh = pv.PolyData(world_vertices, np.c_[np.full(len(faces), 3), faces].ravel())
        self.plot.add_mesh(mesh, color="#aab3ba", opacity=0.34, show_edges=False)

        samples = np.asarray(self.coverage_surface_mm, dtype=float)
        owners = np.asarray(self.coverage_owner_index, dtype=int)
        if samples.ndim == 2 and samples.shape[1] == 3 and owners.shape == (len(samples),):
            covered = owners >= 0
            if np.any(covered):
                self.plot.add_points(preview_world_points(samples[covered], product),
                                     color="#27c98b", point_size=4, render_points_as_spheres=True)
            if np.any(~covered):
                self.plot.add_points(preview_world_points(samples[~covered], product),
                                     color="#e64b4b", point_size=4, render_points_as_spheres=True)

        path=self.path
        points = np.asarray(path.get("display_mm", []), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            self.plot.add_text("Trajectory samples unavailable", position="upper_left",
                               font_size=12, color="#263746")
            self.plot.reset_camera()
            return
        paint = np.asarray(path.get("paint", []), dtype=bool)
        if paint.shape == (len(points),):
            on = paint[:-1] & paint[1:]
            breaks = np.flatnonzero(on[1:] != on[:-1])+1
            for start, end in zip(np.r_[0,breaks], np.r_[breaks,len(points)-1]):
                self.plot.add_mesh(pv.lines_from_points(points[start:end+1]),
                                   color="#e7b900" if on[start] else "#008ad4", line_width=4)
            visible = paint
        else:
            self.plot.add_mesh(pv.lines_from_points(points), color="#e7b900", line_width=4)
            visible = slice(None)
        tangent = np.gradient(points, axis=0)
        self._add_direction_glyphs(points[visible], tangent[visible], "#e7b900", 11.0, count=18)

        quaternions = path.get("world_quat_xyzw")
        axes = quaternion_z_axes(quaternions) if quaternions is not None else np.empty((0, 3))
        if axes.shape == points.shape:
            raw_distance = np.asarray(path.get("spray_mm", []), dtype=float)
            raw_distance = raw_distance[np.isfinite(raw_distance)] if raw_distance.size else raw_distance
            standoff = (float(np.median(raw_distance)) if len(raw_distance)
                        else float(path.get("flange_standoff_mm", self.data.get("standoff_mm", 50.0))))
            arrow_length = float(np.clip(standoff * 0.72, 12.0, 90.0))
            self._add_direction_glyphs(points[visible], axes[visible], "#00bfe8", arrow_length, count=18)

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


# Backwards-compatible name retained for ATXX and existing imports.
FlangeResultDashboard = TrajectoryResultDashboard
