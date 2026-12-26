import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"src/auboi5_painting_moveit"))
sys.path.insert(0,str(ROOT.parent/"reachability"))
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP, model_identity
from Axial_IK import AxialIK
from Painting_Plan import model_signature
from core.aubo_replay import load_track, clock
from core.aubo_workplace import signature
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS


class ReplayTests(unittest.TestCase):
    def setUp(self):
        fixture=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not fixture:
            self.skipTest("Set AUBO_TEST_MODEL_DIR to pinned vendor model fixture")
        p=Path(fixture)
        self.model=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text()),DEFAULT_TCP))
        self.ik=AxialIK(self.model["urdf"],self.model["base"],self.model["tip"],self.model["joints"])
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def pair(self, station="robot1", start=.5):
        path=Path(self.tmp.name)/(station+".csv")
        groups=[]
        with path.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(AT4_WAYPOINT_COLUMNS)
            for i,times in enumerate(([0.,1.],[3.,4.])):
                q=np.array([[0,.1,0,0,0,0],[.1,.2,0,0,0,0]])
                xs=[start+.03*t for t in times]
                for t,x,j in zip(times,xs,q):
                    p,r,*_=self.ik.fk(j)
                    w.writerow([t,x,*p,*Rotation.from_matrix(r).as_quat(),str(i)])
                groups.append(dict(group_id=str(i),robot_name=station,robot_family="aubo_i5_proxy",
                                   joint_names=self.model["joints"],robot_model_sha256=model_identity(self.model),
                                   model_signature=model_signature(self.ik),workplace_sha256=signature(station,np.eye(4)),validation_scope="PAINT_ONLY_SIMULATION",
                                   executable=False,execution_preflight_required=True,velocity=".1",
                                   joints=q.tolist(),time_s=times,world_x_m=xs))
        Path(str(path)+".joints.json").write_text(json.dumps(groups))
        return path

    def test_three_stations_aligned_by_world_x(self):
        tracks=[load_track(self.pair(s,.5+i*.03),s,self.model,30,np.eye(4)) for i,s in enumerate(("robot1","robot2","robot3"))]
        for track in tracks:
            self.assertEqual(sum(len(g.target_xyz) for g in track.groups),4)
            for group in track.groups:
                self.assertFalse(group.target_xyz.flags.writeable)
                np.testing.assert_allclose(group.target_xyz,[self.ik.fk(q)[0] for q in group.joints],atol=1e-6)
        origin,duration,speed=clock(tracks)
        self.assertAlmostEqual(origin,.5)
        self.assertAlmostEqual(duration,6.)
        self.assertAlmostEqual(speed,.03)
        q,_,spray=tracks[0].sample(.515)
        np.testing.assert_allclose(q,[.05,.15,0,0,0,0])
        self.assertTrue(spray)
        self.assertIsNone(tracks[0].sample(.56)[0])
        self.assertFalse(tracks[0].sample(.56)[2])
        self.assertIsNone(tracks[2].sample(.515)[0])
        self.assertIsNotNone(tracks[2].sample(.575)[0])
        self.assertFalse(tracks[0].sample(.53)[2])

    def test_reject_wrong_station_speed_missing_json(self):
        path=self.pair()
        for station,speed in (("robot2",30),("robot1",40)):
            with self.assertRaises(ValueError):
                load_track(path,station,self.model,speed,np.eye(4))
        Path(str(path)+".joints.json").unlink()
        with self.assertRaisesRegex(ValueError,"Missing"):
            load_track(path,"robot1",self.model,30,np.eye(4))

    def test_reject_tampered_joint_and_signature(self):
        path=self.pair()
        companion=Path(str(path)+".joints.json")
        original=json.loads(companion.read_text())
        for field,value in (("workplace_sha256","wrong"),("model_signature","wrong"),("robot_model_sha256","wrong"),
                            ("joints",[[.4,.1,0,0,0,0],[.1,.2,0,0,0,0]]),
                            ("time_s",[0,2]),("executable",True)):
            data=json.loads(json.dumps(original))
            data[0][field]=value
            companion.write_text(json.dumps(data))
            with self.subTest(field=field),self.assertRaises(ValueError):
                load_track(path,"robot1",self.model,30,np.eye(4))


if __name__=="__main__":
    unittest.main()

