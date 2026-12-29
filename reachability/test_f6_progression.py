import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import unittest
from unittest.mock import MagicMock,patch
from PySide6.QtWidgets import QApplication,QWidget
import numpy as np
from test_f6_regions import region,P,Q,V,F,PROFILE,VTKSurface
from ui.flange_result_dashboard import FlangeResultDashboard

class Views(unittest.TestCase):
    def test_layers(self):
        app=QApplication.instance() or QApplication([])
        ctx=dict(vertices=V,faces=F,product=np.eye(4))
        a=region()
        a.selection=dict(original_faces=np.array([0,1]),original_mm2=7250.,robot="robot2")
        path=dict(display_mm=P+[0.,0.,50.],world_quat_xyzw=Q,flange_standoff_mm=50.,
                  origin_x_mm=np.arange(3.),time_s=np.arange(3.))
        path["display_mm"][1]=[15.,10.,50.]
        surface=VTKSurface(V,F,PROFILE,1.,solid_gun=True)
        a.check(path,np.eye(4),surface,lambda:None)
        for kind in ("visible_side","hole","large_opening","flange"):
            a.kind=kind
            data=dict(trajectory=path,six=dict(passed=True,stages={"6-9":True}),
                      at4=dict(region_hits=np.array([True,False,False]),
                               region_display=dict(path,display_mm=path["display_mm"]+2)))
            data["phase2"]=a.summary(data)
            np.testing.assert_array_equal(data["phase2"]["candidate_hits"],a.ok)
            for d in (data,dict(phase2=a.summary({}))):
                plot=MagicMock()
                plot.interactor=QWidget()
                with patch("ui.flange_result_dashboard.QtInteractor",return_value=plot):
                    w=FlangeResultDashboard(ctx,d)
                    self.assertIn("original selection",w.legend.text())
                    w.selector.setCurrentIndex(1)
                    self.assertIn("5,200.0",w.legend.text())
                    w.selector.setCurrentIndex(2)
                    self.assertIn("estimate",w.legend.text())
                    w.selector.setCurrentIndex(3)
                    if "at4" in d:
                        self.assertIn("2,000.0",w.legend.text())
                        np.testing.assert_equal(w.path["display_mm"],path["display_mm"]+2)
                    else:
                        self.assertIn("Unchecked",w.legend.text())
                        self.assertFalse(w.at4_passed)
                    w.close()
                    w.deleteLater()
                    app.processEvents()
