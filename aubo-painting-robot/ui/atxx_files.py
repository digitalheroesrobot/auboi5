"""Optional fixed inspection for each selected ATXX method."""
from pathlib import Path
from functools import partial
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout,
                               QLabel, QPushButton)
from core.f6_groups import GROUP
from core.atxx_saved import OPENING_SET, opening_conflict
from core.f6_surfaces import SURFACES


class InspectionFiles(QDialog):
    def __init__(self, kinds, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ATXX · Group trajectories")
        self.files = {}
        self.opening_set = kinds == OPENING_SET
        grid = QGridLayout(self)
        policy = "ATXX rechecks saved paths, then plans the other groups in free intervals."
        if "visible_side" in kinds and kinds.intersection({"hole","flange"}):
            policy = ("Search before the side start toward X = 0. Hole first, then flange in free gaps.\n"
                      "AT5 checks transfers in execution order.")
        if kinds == {"visible_side","hole","flange"}:
            policy = ("Leave all groups on Calculate for parallel F6 and automatic placement.\n"
                      "Preserve hole and side mean speeds, target the requested flange speed.\n"
                      "Side runs last. AT5 validates both transfers.")
        if "visible_side" in kinds:
            policy += "\nA changed Side selection triggers a fresh Side F6. Preview joints are checked before new IK."
        if self.opening_set:
            policy = ("Big Hole stays fixed. Load all three NPZ files to detect overlapping windows.\n"
                      "ATXX suggests repositioning Hole and Flange when needed. AT5 checks both transfers.")
        if not self.opening_set:
            policy = "Optional NPZ per group. Loaded paths stay fixed by default.\n" + policy
        grid.addWidget(QLabel(policy),0,0,1,4)
        for row, kind in enumerate(GROUP, 1):
            if kind not in kinds:
                continue
            grid.addWidget(QLabel(f"{row} · {SURFACES[kind]}"), row, 0)
            label = QLabel("Calculate")
            label.setMinimumWidth(175)
            grid.addWidget(label,row,1)
            choose = QPushButton("Load NPZ…")
            clear = QPushButton("Clear")
            clear.setEnabled(False)
            choose.clicked.connect(partial(self.choose,kind,label,clear))
            clear.clicked.connect(partial(self.update_file,kind,label,clear,None))
            grid.addWidget(choose,row,2)
            grid.addWidget(clear,row,3)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Run ATXX")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.relocate = QCheckBox("Allow automatic repositioning of loaded Hole and Flange NPZ files",self)
        if self.opening_set:
            self.relocate.setEnabled(False)
            self.conflict = QLabel("")
            grid.addWidget(self.conflict,7,0,1,4)
            self.relocate.setToolTip("Load all three inspections. Big Hole stays fixed. Hole and Flange are checked at new positions.")
        if kinds in ({"visible_side","hole","flange"}, {"large_opening","hole","flange"}):
            grid.addWidget(self.relocate,5,0,1,4)
        else:
            self.relocate.hide()
        grid.addWidget(buttons,6,0,1,4)

    def choose(self,kind,label,clear,*_):
        path, _ = QFileDialog.getOpenFileName(self,SURFACES[kind]+" inspection",
                                               self.files.get(kind,""),"Inspection (*.npz)")
        if path:
            self.update_file(kind,label,clear,path)

    def update_file(self,kind,label,clear,path,*_):
        if path:
            self.files[kind] = path
        else:
            self.files.pop(kind,None)
        label.setText(Path(path).name if path else "Calculate")
        label.setToolTip(path or "")
        clear.setEnabled(bool(path))
        if self.opening_set:
            self.relocate.setEnabled(set(self.files) == OPENING_SET)
            try:
                conflict = opening_conflict(self.files)
            except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                self.relocate.setChecked(False)
                self.conflict.setText(f"Cannot read saved windows · {exc}")
                return
            self.relocate.setChecked(bool(conflict))
            self.conflict.setText(f"Overlapping windows · {conflict}" if conflict else "")
