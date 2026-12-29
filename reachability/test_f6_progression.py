import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import unittest
from unittest.mock import MagicMock,patch
from PySide6.QtWidgets import QApplication,QWidget
import numpy as np
from ui.flange_result_dashboard import FlangeResultDashboard


class Views(unittest.TestCase):
    def test_dashboard_uses_the_reimported_at4_path_without_region_tabs(self):
        app=QApplication.instance() or QApplication([])
        ctx=dict(vertices=np.array([[0.,0,0],[20,0,0],[0,20,0]]),
                 faces=np.array([[0,1,2]]),product=np.eye(4))
        candidate=dict(display_mm=np.array([[0.,0,50],[10,0,50],[20,0,50]]),
                       world_quat_xyzw=np.tile([0.,0.,0.,1.],(3,1)),
                       origin_x_mm=np.array([0.,30.,60.]),time_s=np.array([0.,1.,2.]),
                       spray_mm=np.array([50.,50.,50.]))
        replay=dict(candidate,display_mm=candidate["display_mm"]+np.array([0.,2.,0.]))
        data=dict(trajectory=candidate,
                  six=dict(passed=True,stages={f"6-{i}":True for i in range(1,10)},conveyor_mm_s=30.),
                  at4=dict(at4_display=replay),
                  selected_area_mm2=100.,represented_area_mm2=75.,
                  coverage_surface_mm=np.empty((0,3)),coverage_owner_index=np.empty(0,int))
        plot=MagicMock()
        plot.interactor=QWidget()
        with patch("ui.flange_result_dashboard.QtInteractor",return_value=plot):
            widget=FlangeResultDashboard(ctx,data)
            self.assertTrue(widget.at4_passed)
            np.testing.assert_array_equal(widget.path["display_mm"],replay["display_mm"])
            self.assertFalse(hasattr(widget,"selector"))
            self.assertFalse(hasattr(widget,"area"))
            widget.close()
            widget.deleteLater()
            app.processEvents()
