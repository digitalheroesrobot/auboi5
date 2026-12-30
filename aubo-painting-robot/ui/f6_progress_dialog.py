"""Per-method F6 progress dashboard for concurrent painting-group generation."""
import json
import re
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QProgressBar, QPlainTextEdit, QGroupBox, QScrollArea, QWidget,
)

from core.standard_waypoints import PROGRESS_PREFIX


_GROUP_TITLES = {
    "flange": "Group 1 — Flange",
    "hole": "Group 2 — Hole",
    "large_opening": "Group 3 — Large Opening",
    "visible_side": "Group 4 — Curved Surface",
    "rear_flange": "Group 5 — Rear Flange",
}
_STATUS_LABELS = {
    "queued": "Queued",
    "running": "Running",
    "candidate_ready": "Calculated",
    "retrying": "Retrying",
    "checking": "Checking combined schedule",
    "complete": "Completed",
    "failed": "Failed",
    "cancelled": "Cancelled",
    "not_assigned": "Not assigned",
}


def _clock(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class _GroupPanel:
    def __init__(self, kind, title):
        self.kind = kind
        self.title = title
        self.assigned = False
        self.group_status = "not_assigned"
        self.started = None
        self.running_since = None
        self.elapsed_accum = 0.0
        self.remaining_s = None
        self.remaining_at = None
        self.candidate_count = 0
        self.attempts = 0
        self.target_ids = []
        self.current_candidate = None
        self.last_stage = None

        self.widget = QGroupBox(title)
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.status_label = QLabel("Not assigned")
        self.status_label.setMinimumWidth(150)
        self.status_label.setStyleSheet("font-weight: 600;")
        header.addWidget(self.status_label)
        header.addStretch(1)
        self.elapsed_label = QLabel("Compute time: —")
        self.elapsed_label.setMinimumWidth(145)
        header.addWidget(self.elapsed_label)
        self.remaining_label = QLabel("Remaining: —")
        self.remaining_label.setMinimumWidth(175)
        header.addWidget(self.remaining_label)
        layout.addLayout(header)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("Waiting for assignment")
        layout.addWidget(self.progress)

        self.detail = QLabel("No surfaces assigned to this method.")
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.detail)

        self.asset = ""
        self.targets_label = QLabel("Targets: —    Candidates: 0    Attempts: 0")
        self.targets_label.setWordWrap(True)
        self.targets_label.setStyleSheet("color: palette(mid);")
        layout.addWidget(self.targets_label)

        self.group_log = QPlainTextEdit()
        self.group_log.setReadOnly(True)
        self.group_log.document().setMaximumBlockCount(5)
        self.group_log.setMaximumHeight(58)
        layout.addWidget(self.group_log)

    def _pause(self, now):
        if self.running_since is not None:
            self.elapsed_accum += max(0.0, now - self.running_since)
            self.running_since = None

    def _resume(self, now):
        if self.started is None:
            self.started = now
        if self.running_since is None:
            self.running_since = now

    def elapsed(self, now=None):
        now = time.monotonic() if now is None else now
        value = self.elapsed_accum
        if self.running_since is not None:
            value += max(0.0, now - self.running_since)
        return value

    def apply_event(self, event):
        now = time.monotonic()
        status = event.get("group_status")
        candidate = event.get("candidate")
        if candidate is not None:
            if status == "queued":
                self.current_candidate = candidate
            elif self.current_candidate is not None and candidate != self.current_candidate:
                return
            elif status == "running" and self.group_status in (
                    "candidate_ready", "checking", "complete", "failed", "cancelled"):
                return
            else:
                self.current_candidate = candidate
        if status is None and self.group_status in (
                "queued", "candidate_ready", "retrying", "checking", "complete", "failed", "cancelled"):
            return
        if status == "running":
            self._resume(now)
        elif status in ("candidate_ready", "retrying", "checking", "complete", "failed", "cancelled", "queued"):
            self._pause(now)

        if status:
            self.group_status = status
            self.status_label.setText(_STATUS_LABELS.get(status, status.replace("_", " ").title()))
        if event.get("target_ids") is not None:
            self.target_ids = [int(x) for x in event["target_ids"]]
            self.assigned = bool(self.target_ids)
        if event.get("candidate_count") is not None:
            self.candidate_count = int(event["candidate_count"])
        if event.get("attempt") is not None:
            self.attempts = max(self.attempts, int(event["attempt"]))
        if event.get("attempts") is not None:
            self.attempts = max(self.attempts, int(event["attempts"]))

        message = str(event.get("message", ""))
        self.detail.setText(message or "Working…")
        if message:
            self.group_log.appendPlainText(message)
        self.last_stage = event.get("stage", self.last_stage)

        if "remaining_s" in event:
            value = event.get("remaining_s")
            self.remaining_s = float(value) if value is not None else None
            self.remaining_at = now if self.remaining_s is not None else None

        done, total = event.get("done"), event.get("total")
        moveit = re.search(r"MoveIt\s+(\d+)\s*/\s*(\d+)", message, re.IGNORECASE)
        if moveit:
            done, total = map(int, moveit.groups())
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(min(max(0, done), max(1, total)))
            self.progress.setFormat("MoveIt collision checks · %p%")
        elif done is not None and total is not None and int(total) > 0:
            total = int(total)
            self.progress.setRange(0, total)
            self.progress.setValue(min(max(0, int(done)), total))
            stage = str(event.get("stage", "Current stage")).replace("_", " ").title()
            self.progress.setFormat(stage + " · %p%")
        elif status == "complete":
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            self.progress.setFormat("Final group result accepted · 100%")
        elif status == "candidate_ready":
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            self.progress.setFormat("Group calculation complete · final merge pending")
        elif status == "checking":
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            self.progress.setFormat("Calculated · checking combined schedule")
        elif status == "queued":
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setFormat("Waiting for worker")
        elif status == "failed":
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setFormat("No accepted final result")
        elif status == "cancelled":
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setFormat("Cancelled")
        elif status == "retrying":
            self.progress.setRange(0, 0)
            self.progress.setFormat("Searching another candidate")
        elif self.group_status == "running" and self.last_stage != "log":
            self.progress.setRange(0, 0)
            self.progress.setFormat(str(self.last_stage or "Working").replace("_", " ").title())
        elif self.group_status == "running" and not moveit:
            self.progress.setRange(0, 0)
            self.progress.setFormat("Working · stage progress not reported")

        self.asset = event.get("asset", self.asset)
        targets = ", ".join(map(str, self.target_ids)) if self.target_ids else "—"
        self.targets_label.setText(
            f"Targets: {targets}    Candidates: {self.candidate_count}    Attempts: {self.attempts}  {self.asset}"
        )
        self.tick(now)

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        self.elapsed_label.setText("Compute time: " + (_clock(self.elapsed(now)) if self.started is not None else "—"))
        if self.group_status == "complete":
            self.remaining_label.setText("Remaining: 00:00")
        elif self.group_status == "candidate_ready":
            self.remaining_label.setText("Remaining: awaiting merge")
        elif self.group_status == "checking":
            self.remaining_label.setText("Remaining: final validation")
        elif self.group_status in ("failed", "cancelled", "not_assigned"):
            self.remaining_label.setText("Remaining: —")
        elif self.remaining_s is not None and self.remaining_at is not None:
            left = max(0.0, self.remaining_s - (now - self.remaining_at))
            self.remaining_label.setText("Remaining: ~" + _clock(left) if left >= 1. else "Remaining: estimating")
        elif self.group_status in ("queued", "running", "retrying"):
            self.remaining_label.setText("Remaining: estimating")
        else:
            self.remaining_label.setText("Remaining: —")

    def summary(self):
        if not self.assigned:
            return None
        status = _STATUS_LABELS.get(self.group_status, self.group_status)
        return (f"{self.title}: {status} · compute {_clock(self.elapsed())} · "
                f"{self.candidate_count} candidate(s) · {self.attempts} attempt(s)")


class F6ParallelProgressDialog(QDialog):
    """One window with independent live status and compute time for each F6 method."""
    def __init__(self, cancel, parent=None, *, robot="robot1", integrated=False):
        super().__init__(parent)
        self.setWindowTitle(f"{robot.upper()} · F6 · Parallel Simulation")
        self.setWindowModality(Qt.WindowModal)
        self.resize(1180, 790)
        self._cancel = cancel
        self._finished = False
        self._start = time.monotonic()
        self.panels = {}
        self.integrated = integrated
        if integrated:
            self.setWindowTitle(f"{robot.upper()} · Integrated F6 · Simulation")

        root = QVBoxLayout(self)
        heading = QLabel(f"{robot.upper()} · F6 parallel generation")
        heading.setStyleSheet("font-size: 18px; font-weight: 700;")
        root.addWidget(heading)

        self.global_stage = QLabel("Preparing independent painting groups…")
        self.global_stage.setWordWrap(True)
        root.addWidget(self.global_stage)

        self.time_label = QLabel("Overall elapsed 00:00")
        root.addWidget(self.time_label)

        self.groups_layout = QVBoxLayout()
        self.groups_layout.setSpacing(8)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        panels = QWidget()
        panels.setLayout(self.groups_layout)
        scroll.setWidget(panels)
        root.addWidget(scroll, 1)

        log_title = QLabel("Combined log")
        log_title.setStyleSheet("font-weight: 600;")
        root.addWidget(log_title)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(250)
        self.log.setMaximumHeight(72)
        root.addWidget(self.log, 1)

        self.cancel_button = QPushButton("Cancel generation")
        root.addWidget(self.cancel_button)
        self.cancel_button.clicked.connect(self.request_cancel)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(500)
        self.tick()

    def _add_panel(self, kind):
        title = _GROUP_TITLES.get(kind, "Additional group — " + kind.replace("_", " ").title())
        panel = _GroupPanel(kind, title)
        self.panels[kind] = panel
        self.groups_layout.addWidget(panel.widget)
        return panel

    def _append_log(self, message):
        if message:
            self.log.appendPlainText(str(message))

    def update_progress(self, line):
        line = str(line)
        offset = line.find(PROGRESS_PREFIX)
        if offset >= 0:
            raw = line[offset + len(PROGRESS_PREFIX):]
            try:
                event = json.loads(raw)
            except (ValueError, TypeError):
                self._append_log(line)
                return
            group = event.get("group")
            message = str(event.get("message", ""))
            if group:
                panel = self.panels.get(group)
                if panel is None:
                    # Only the station planner knows the final groups after
                    # opening-shell resolution. Logs cannot create extra work.
                    if event.get("stage") != "group_queued" or not event.get("target_ids"):
                        return
                    panel = self._add_panel(group)
                panel.apply_event(event)
                self._append_log(f"[{panel.title}] {message}")
            else:
                if message:
                    self.global_stage.setText(message)
                    self._append_log(message)
        else:
            self.global_stage.setText(line)
            self._append_log(line)
        self.tick()

    def tick(self):
        now = time.monotonic()
        self.time_label.setText("Overall elapsed " + _clock(now - self._start))
        for panel in self.panels.values():
            panel.tick(now)

    def group_summary(self):
        rows = [panel.summary() for panel in self.panels.values()]
        return "\n".join(row for row in rows if row)

    def request_cancel(self):
        if not self._finished and self.cancel_button.isEnabled():
            self.cancel_button.setEnabled(False)
            self.global_stage.setText("Cancellation requested; waiting for active group workers to stop.")
            self._append_log("Cancellation requested; waiting for active group workers to stop.")
            self._cancel()

    def reject(self):
        if self._finished:
            super().reject()
        else:
            self.request_cancel()

    def finish(self):
        self._finished = True
        self.timer.stop()
        self.tick()
        super().accept()
