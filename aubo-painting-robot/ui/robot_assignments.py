"""Surface assignment controls for the painting area panel."""
from PySide6.QtCore import Qt, QRectF, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QVBoxLayout, QWidget)

from core.painting_geometry import ROBOT_AREA_COLORS, assigned_robots, painting_area_counts


LABELS = {**{r: f"Robot {i}" for i, r in enumerate(ROBOT_AREA_COLORS, 1)},
          "shared": "Shared", "unassigned": "Unassigned", "other": "Not eligible"}
COLORS = {**ROBOT_AREA_COLORS, "shared": "#BD9BFF", "unassigned": "#FF798A",
          "other": "#71899D"}


def distribution(ids, eligible, owners):
    """Each face belongs to one sector. Robot totals include shared faces."""
    ids = set(ids)
    eligible = ids.intersection(eligible)
    counts = painting_area_counts(eligible, owners)
    sectors = dict.fromkeys(LABELS, 0)
    for pid in eligible:
        robots = assigned_robots(owners.get(pid))
        if len(robots) == 1:
            sectors[robots[0]] += 1
    sectors.update(shared=counts["overlap"], unassigned=counts["unassigned"],
                   other=len(ids)-len(eligible))
    return sectors, {**sectors, **counts["per_robot"]}


class SurfaceRing(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(112, 112)
        self.sectors = {}

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(9, 9, 94, 94)
        painter.setPen(QPen(QColor("#253C4E"), 13))
        painter.drawEllipse(rect)
        total = sum(self.sectors.values())
        start = used = 0
        for key, count in self.sectors.items():
            if count:
                used += count
                end = round(5760 * used / total)
                painter.setPen(QPen(QColor(COLORS[key]), 13, Qt.SolidLine, Qt.FlatCap))
                painter.drawArc(rect, 1440-start, start-end)
                start = end
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(22 if total < 10000 else 17)
        painter.setFont(font)
        painter.setPen(QColor("#F0F8FF"))
        painter.drawText(0, 33, 112, 28, Qt.AlignCenter, str(total))
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(QColor("#ABC3D4"))
        painter.drawText(0, 61, 112, 18, Qt.AlignCenter, "SURFACES")
        painter.end()


class AssignmentOverview(QFrame):
    filter_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("AssignmentOverview")
        self.setStyleSheet("""
            #AssignmentOverview { background: #101F2C; border: 1px solid #2C4658; border-radius: 8px; }
            #AssignmentOverview QLabel { background: transparent; border: none; padding: 0;
                font-size: 12px; color: #C8DBE8; }
            #AssignmentOverview QComboBox, #AssignmentOverview QLineEdit {
                background: #0B1721; border: 1px solid #38566A; border-radius: 5px;
                padding: 4px 6px; min-height: 21px; color: #EBF6FF; font-size: 12px; }
            #AssignmentOverview QLineEdit:focus, #AssignmentOverview QComboBox:focus {
                border: 1px solid #39D9ED; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        summary = QHBoxLayout()
        self.ring = SurfaceRing()
        summary.addWidget(self.ring)
        summary.addSpacing(10)
        legend = QGridLayout()
        legend.setVerticalSpacing(2)
        legend.setColumnStretch(1, 1)
        self.values = {}
        for row, (key, label) in enumerate(LABELS.items()):
            legend.addWidget(QLabel(f'<font color="{COLORS[key]}">●</font>'), row, 0)
            legend.addWidget(QLabel(label), row, 1)
            value = QLabel("0")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.values[key] = value
            legend.addWidget(value, row, 2)
        summary.addLayout(legend, 1)
        layout.addLayout(summary)
        note = QLabel("Robot totals include shared faces. The chart counts each face once.")
        note.setWordWrap(True)
        layout.addWidget(note)
        filters = QHBoxLayout()
        self.scope = QComboBox()
        self.scope.setAccessibleName("Filter surfaces by robot or assignment")
        self.scope.addItem("All surfaces", "all")
        for key, label in LABELS.items():
            self.scope.addItem(label, key)
        self.search = QLineEdit()
        self.search.setAccessibleName("Search by surface ID or type")
        self.search.setPlaceholderText("Surface ID or type")
        self.search.setClearButtonEnabled(True)
        filters.addWidget(self.scope)
        filters.addWidget(self.search, 1)
        layout.addLayout(filters)
        self.matches = QLabel()
        layout.addWidget(self.matches)
        self.scope.currentIndexChanged.connect(lambda _: self.filter_changed.emit())
        self.search.textChanged.connect(lambda _: self.filter_changed.emit())

    def refresh(self, ids, eligible, owners):
        sectors, totals = distribution(ids, eligible, owners)
        self.ring.sectors = sectors
        self.ring.update()
        self.ring.setToolTip("\n".join(
            LABELS[k] + (" only" if k in ROBOT_AREA_COLORS else "") + f"  {v}"
            for k, v in sectors.items()))
        self.ring.setAccessibleName(f"{sum(sectors.values())} surfaces")
        for key, value in self.values.items():
            value.setText(f"<b>{totals[key]}</b>")

    def accepts(self, pid, label, eligible, robots):
        key = self.scope.currentData()
        query = self.search.text().strip().casefold()
        return (key == "all" or key in robots or
                (key == "shared" and len(robots) > 1) or
                (key == "unassigned" and eligible and not robots) or
                (key == "other" and not eligible)) and query in f"surface {pid} {label}".casefold()


class RobotCheckBox(QCheckBox):
    """The entire visible robot column toggles its assignment."""
    def hitButton(self, position):
        return self.rect().contains(position)


class SurfaceOwners(QWidget):
    changed = Signal(int, str, bool)

    def __init__(self, pid):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        self.eligible = False
        self.robots = ()
        self.boxes = {}
        for robot, color in ROBOT_AREA_COLORS.items():
            box = RobotCheckBox(LABELS[robot])
            box.setProperty("robotAssignment", True)
            box.setAccessibleName(f"Surface {pid}, {LABELS[robot]}")
            box.setStyleSheet(f"""
                QCheckBox {{ color: {color}; font-weight: 600; spacing: 5px; }}
                QCheckBox:disabled {{ color: #758C9D; }}
                QCheckBox::indicator {{ width: 15px; height: 15px; }}
                QCheckBox::indicator:unchecked {{
                    border: 1px solid #A4BDCC; border-radius: 3px; background: #0B1721;
                    width: 13px; height: 13px;
                }}
                QCheckBox::indicator:unchecked:hover {{ border-color: {color}; }}
                QCheckBox::indicator:unchecked:disabled {{ border-color: #587080; }}
            """)
            box.toggled.connect(lambda checked, r=robot: self.changed.emit(pid, r, checked))
            layout.addWidget(box, 1)
            self.boxes[robot] = box

    def refresh(self, eligible, robots, editable):
        self.eligible = eligible
        self.robots = robots
        self.setEnabled(eligible and editable)
        self.setToolTip("Uncheck to remove this robot from the entire surface. Linked features follow their parent."
                        if eligible else "Review this surface and choose Paint to assign robots.")
        for robot, box in self.boxes.items():
            with QSignalBlocker(box):
                box.setChecked(robot in robots)
