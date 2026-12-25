import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from AT2_Side_Diagnostics import save_failure, load_numerical_inputs
from Axial_IK import AxialIK
from Painting_Plan import model_signature


class CaptureTests(unittest.TestCase):
    def test_private_exact_numerical_capture_round_trip(self):
        vendor=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not vendor:self.skipTest("Pinned vendor fixture unavailable")
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
        p=Path(vendor)
        record=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),
                            (p/"model.srdf").read_text()),DEFAULT_TCP))
        model=AxialIK(record["urdf"],record["base"],record["tip"],record["joints"])
        n=389
        poses=np.zeros((n,7));poses[:,0]=np.linspace(0.,.3,n);poses[:,6]=1.
        clock=np.linspace(0.,10.,n)
        request=dict(robot="robot2",x=.935,settings=dict(axis=np.array([1.,0.,0.]),conveyor=.03),
                     transform=np.eye(4),tilt=10.,roll=180.,
                     rows=[dict(group_id=11,stroke_id=1,nozzle_point_product=pose[:3]) for pose in poses],
                     stop_marker="/private/temporary/stop",unrelated="not saved")
        with tempfile.TemporaryDirectory() as tmp:
            path=save_failure(request,record["urdf"],record["base"],record["tip"],
                        model.names,model_signature(model),poses,clock,np.zeros(6),
                        np.ones(6),np.ones(6),"0 complete IK branches",destination=tmp)
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            self.assertEqual(list(Path(tmp).iterdir()),[path])
            saved,live,ps,ts,axis,conveyor,initial,v,a=load_numerical_inputs(path)
            self.assertEqual(saved["robot"],"robot2")
            self.assertEqual(saved["world_x_m"],.935)
            self.assertEqual(len(saved["rows"]),389)
            self.assertFalse(saved["executable"])
            self.assertNotIn("stop_marker",saved)
            self.assertNotIn("unrelated",saved)
            np.testing.assert_array_equal(ps,poses)
            np.testing.assert_array_equal(ts,clock)
            self.assertEqual(model_signature(live),model_signature(model))
            saved["model_signature"]="invalid"
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError,"signature mismatch"):
                load_numerical_inputs(path)


if __name__=="__main__":unittest.main()
