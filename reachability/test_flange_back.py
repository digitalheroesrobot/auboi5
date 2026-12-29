import unittest
from threading import Event
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core.flange_back import identify
from core.flange_auto import analyse


class BackFaceTests(unittest.TestCase):
    def setUp(self):
        theta = np.arange(48)*np.pi/24
        ring = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
        v = np.vstack([r*ring+[0, 0, z] for r,z in
                       [(60, 0), (110, 0), (110, -20), (60, -20), (60, 90)]])
        self.v = Rotation.from_rotvec([.6, -.2, .5]).apply(v)+[35, 100, 230]
        faces = []
        for a,b in [(0, 48), (48, 96), (96, 144), (192, 0)]:
            for i in range(48):
                j = (i+1)%48
                faces.extend([[a+i,b+i,b+j], [a+i,b+j,a+j]])
        self.f = np.array(faces)
        self.labels = np.repeat(np.arange(4), 96)
        self.allowed = self.labels >= 0

    def detect(self, selected):
        return identify(self.v, self.f, self.labels, self.allowed, selected)

    def test_rotated_hub_and_front(self):
        back, = self.detect([0])
        self.assertAlmostEqual(back["radius"], 110)
        self.assertAlmostEqual(back["inner"], 60)
        self.assertEqual(self.detect([2]), [])
        with self.assertRaises(ValueError):
            self.detect([0, 2])
        self.allowed[0] = False
        with self.assertRaises(ValueError):
            self.detect([0])

    def test_assigned_front_and_rear(self):
        from core.f6_station import tasks
        ctx=dict(vertices=self.v,faces=self.f,labels=self.labels,product=np.eye(4),
                 bases={"robot1":np.eye(4)},methods={"0":"flange","2":"flange"})
        work=tasks(ctx,"robot1",np.isin(self.labels,[0,2]),lambda:None)
        self.assertEqual(work["flange"][0],{2})
        self.assertEqual(work["visible_side"][0],{0})
        self.assertEqual(set(tasks(ctx,"robot1",self.labels==0,lambda:None)),{"visible_side"})

    def test_saved_flange_type_cannot_restore_rear_arc(self):
        from core.painting_geometry import classify_painting_geometry,inspection_catalogue
        geometry=classify_painting_geometry(self.v,self.f,self.labels,[dict(patch_id=i,classification="planar") for i in (0,2)])
        report=dict(painting_geometry=geometry,painting_group_overrides={"0":{"surface_type":"flange"}})
        by_id={r["patch_id"]:r for r in inspection_catalogue(report)["patches"]}
        self.assertEqual(by_id[0]["surface_type"],"visible_side")
        self.assertEqual(by_id[2]["surface_type"],"flange")

    def test_front_planner_refuses_rear(self):
        with self.assertRaisesRegex(ValueError,"Curved Surface"):
            analyse(self.v,self.f,self.labels,self.allowed,[0],{0:"flange"},
                    dict(standoff_mm=50),3.,Event(),lambda line:None,product=np.eye(4),
                    robot_base=np.eye(4),vertical_config=({},100,100),robot_name="robot1")
