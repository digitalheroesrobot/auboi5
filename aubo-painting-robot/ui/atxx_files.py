"""Optional fixed inspection for each selected ATXX method."""
from pathlib import Path
from functools import partial
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout,
                               QLabel, QPushButton)
from core.f6_groups import GROUP

from core.f6_surfaces import SURFACES as METHODS

SURFACES = dict(METHODS, rear_flange="Rear Flange")


class InspectionFiles(QDialog):
    def __init__(self, kinds, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ATXX · Group trajectories")
        self.files = {}
        grid = QGridLayout(self)
        policy = ("ATXX checks saved paths and calculates missing groups.\n"
                  "Saved trajectories are checked at their original X first.\n"
                  "Disable automatic placement to lock remaining NPZ positions. AT5 checks transfers.")
        if "visible_side" in kinds:
            policy += "\nCurved Surface is planned first. Execution follows conveyor X."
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
        self.relocate = QCheckBox("Automatic placement of remaining groups", self)
        self.relocate.setChecked(True)
        grid.addWidget(self.relocate,6,0,1,4)
        self.move_side = QCheckBox("Allow Curved Surface repositioning if scheduling fails", self)
        self.move_side.setEnabled("visible_side" in kinds)
        grid.addWidget(self.move_side,7,0,1,4)
        grid.addWidget(buttons,8,0,1,4)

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
