import os
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"src/auboi5_painting_moveit"))
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
from core.aubo_preview import link_transforms
from core.aubo_replay import PaintGroup, Track
from core.aubo_rviz import STATIONS, station_urdf, station_frame, base_matrix, root_matrix, replay_pose, rviz_config, DOMAIN


class RvizTests(unittest.TestCase):
    def model(self):
        p=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not p:self.skipTest("Pinned vendor model fixture absent")
        p=Path(p)
        return prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text()),DEFAULT_TCP))

    def test_prefixed_urdf_preserves_six_joints_and_geometry(self):
        model=self.model()
        original=ET.fromstring(model["urdf"])
        all_links=set()
        for s in STATIONS:
            robot=ET.fromstring(station_urdf(model,s))
            links={l.get("name") for l in robot.findall("link")}
            self.assertFalse(links & all_links)
            all_links |= links
            self.assertEqual({j.get("name") for j in robot.findall("joint") if j.get("type")=="revolute"},set(model["joints"]))
            for a,b in zip(original.findall("joint"),robot.findall("joint")):
                for tag in ("parent","child"):
                    self.assertEqual(b.find(tag).get("link"), station_frame(s,a.find(tag).get("link")))
                self.assertEqual(ET.tostring(a.find("origin")),ET.tostring(b.find("origin")))
            for a,b in zip(original.findall("link"),robot.findall("link")):
                self.assertEqual([ET.tostring(x) for x in a.findall("collision")],
                                 [ET.tostring(x) for x in b.findall("collision")])

    def test_world_transform_respects_root_offset(self):
        model=self.model()
        q=np.zeros(6)
        world_base=base_matrix({"position":[.94,.655,.8],"rpy_deg":[0,0,180]})
        local=link_transforms(model,q)
        np.testing.assert_allclose(root_matrix(model,world_base)@np.linalg.inv(local[model["root"]]),world_base,atol=1e-12)
        np.testing.assert_allclose(world_base[:3,:3],Rotation.from_euler("z",180,degrees=True).as_matrix(),atol=1e-12)

    def test_gap_is_hold_not_transfer(self):
        a=np.zeros((2,6));a[1]=.1
        b=np.ones((2,6))*.3;b[1]=.4
        track=Track("robot1",Path("r.csv"),(PaintGroup("1",np.array([0,1]),np.array([1.,1.1]),a),
                   PaintGroup("2",np.array([3,4]),np.array([1.3,1.4]),b)),.1)
        q,state,spray=replay_pose(track,1.2,np.zeros(6))
        np.testing.assert_allclose(q,a[-1])
        self.assertIn("Transfer not validated",state)
        self.assertFalse(spray)
        np.testing.assert_allclose(replay_pose(track,1.3,np.zeros(6))[0],b[0])
        self.assertTrue(replay_pose(track,1.3,np.zeros(6))[2])

    def test_rviz_displays_exactly_three_description_topics(self):
        self.assertNotEqual(DOMAIN,85)
        cfg=rviz_config()["Visualization Manager"]
        self.assertEqual(cfg["Global Options"]["Fixed Frame"],"world")
        robots=[d for d in cfg["Displays"] if d["Class"]=="rviz_default_plugins/RobotModel"]
        self.assertEqual([d["Description Topic"]["Value"] for d in robots],
                         [f"/{s}/robot_description" for s in STATIONS])
        self.assertTrue(all(d["Description Topic"]["Durability Policy"]=="Transient Local" for d in robots))


if __name__=="__main__":
    unittest.main()
