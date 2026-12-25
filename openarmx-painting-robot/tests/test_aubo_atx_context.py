import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from core.atx_catalogue import load_catalogue
from core.atx_side_timing import joint_timing_weights


class AuboContextTests(unittest.TestCase):
    def test_old_openarmx_catalogue_rejected_before_geometry(self):
        payload={"status":"ATX_POSE_FEASIBILITY_ONLY","executable":False,
                 "robot_name":"robot1","joint_names":["j"]*7}
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"old.json"
            file.write_text(json.dumps(payload))
            with patch.dict(os.environ,{"AUBO_PAINTING_MODE":"1"}), \
                    patch("core.aubo_atx.identity",return_value=(["j"]*6,"new")), \
                    patch("core.aubo_atx.validate_profile"):
                with self.assertRaisesRegex(ValueError,"different AUBO model/TCP"):
                    load_catalogue(file,None,None,None,None,None,5,None,None,{},threading.Event(),
                                   tilt_deg=45,progress_callback=lambda _:None)

    def test_six_and_seven_joint_timing_same_relative_difficulty(self):
        poses=[dict(pose_id=i+1,nozzle_mm=[0,0,i%3*10.]) for i in range(9)]
        parts=[dict(pose_ids=list(range(i+1,i+4)),checked_bracket_x_m=[.96,.97])
               for i in (0,3,6)]
        weights=[]
        for n in (6,7):
            stations=[dict(x_m=.96,solutions=[dict(pose_index=i,
                joints_rad=[(i%3)*(.3 if 3<=i<6 else .02)]+[0.]*(n-1)) for i in range(9)])]
            weights.append(joint_timing_weights(parts,dict(poses=poses,stations=stations,joint_names=[str(i) for i in range(n)])))
        self.assertEqual(weights[0],weights[1])
        self.assertGreater(weights[0][1],weights[0][0])
