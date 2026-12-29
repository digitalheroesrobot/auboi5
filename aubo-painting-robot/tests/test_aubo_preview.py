import os
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT.parent/"src/auboi5_painting_moveit"
sys.path.insert(0,str(PACKAGE))
from core.aubo_preview import link_transforms
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP


class PreviewTests(unittest.TestCase):
    def test_vendor_fk_and_tcp(self):
        path=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not path:
            self.skipTest("Set AUBO_TEST_MODEL_DIR to the pinned vendor model fixture.")
        p=Path(path)
        bare=prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text())
        model=prepare_model(*attach_tcp(bare,DEFAULT_TCP))
        for q in (np.zeros(6),np.array([.1,.2,-.3,.4,-.5,.6])):
            t=link_transforms(model,q)
            local=np.linalg.inv(t[bare["tip"]])@t["sprayer_tcp"]
            np.testing.assert_allclose(local[:3,3], [.2,0,.145], atol=1e-10)
            np.testing.assert_allclose(local[:3,:3],[[0,0,1],[0,1,0],[-1,0,0]],atol=1e-10)
            np.testing.assert_allclose(t[model["base"]],np.eye(4),atol=1e-10)
        with self.assertRaises(ValueError):
            link_transforms(model,[0]*7)
        with self.assertRaises(ValueError):
            link_transforms(model,[0,0,0,0,0,100])

    def test_no_legacy_startup(self):
        self.assertIn("-m app.aubo_main", (ROOT/"run.sh").read_text())
        source=(ROOT/"app/aubo_main.py").read_text()
        self.assertNotIn("Robot1ReachabilityRuntime", source)
        self.assertIn("--require-sprayer", source)
