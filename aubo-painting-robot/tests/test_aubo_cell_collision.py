import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from core.aubo_cell_collision import Box,overlap,CellGuard,synchronized_samples,track_digest
from core.aubo_replay import STATIONS,Track,PaintGroup
from core.aubo_workplace import signature

def matrix(x=0,y=0,z=0,yaw=0):
    m=np.eye(4);m[:3,3]=[x,y,z];m[:3,:3]=Rotation.from_euler("z",yaw,degrees=True).as_matrix()
    return m

class CellTests(unittest.TestCase):
    def test_sat_touch_and_rotated_separation(self):
        a=Box("a",matrix(),np.ones(3))
        self.assertTrue(overlap(a,Box("b",matrix(1),np.ones(3))))
        self.assertFalse(overlap(a,Box("b",matrix(1.001),np.ones(3))))
        self.assertTrue(overlap(a,Box("b",matrix(.9,yaw=45),np.ones(3))))
        a=Box("a",matrix(yaw=45),np.array([2.,.1,.1]))
        b=Box("b",matrix(0,.3,yaw=45),np.array([2.,.1,.1]))
        self.assertFalse(overlap(a,b))
    def test_cell_conflict(self):
        guard=CellGuard.__new__(CellGuard)
        guard.wall=SimpleNamespace(conflict=lambda b,q: "ceiling" if b[2,3]>2 else None)
        guard.boxes=lambda b,q:[Box("link",b,np.ones(3)*.2)]
        bases={s:matrix(i) for i,s in enumerate(STATIONS)}
        qs={s:np.zeros(6) for s in STATIONS}
        self.assertIsNone(guard.conflict(bases,qs))
        bases["robot3"]=matrix(1.1)
        self.assertIn("robot2/link overlaps robot3/link",guard.conflict(bases,qs))
        bases["robot3"]=matrix(3,z=2.3)
        self.assertIn("ceiling",guard.conflict(bases,qs))
    def test_clock_witnesses_and_gap(self):
        q=np.zeros((2,6));q[1,0]=.3
        g=PaintGroup("p",np.array([0.,.031]),np.array([0.,.031]),q)
        track=Track("robot1",Path("x"),(g,),1.)
        held={s:np.zeros(6) for s in STATIONS}
        samples=list(synchronized_samples({"robot1":track},held,0.,.031,1.))
        self.assertEqual(samples[-1][0],.031)
        self.assertLessEqual(np.max(np.diff([t for t,_ in samples])),.01)
        self.assertLessEqual(np.max(np.abs(np.diff([p["robot1"] for _,p in samples],axis=0))),np.deg2rad(.25)+1e-12)
        self.assertTrue(all(np.array_equal(p["robot2"],held["robot2"]) for _,p in samples))
        self.assertEqual(track_digest(track),track_digest(track))
        g2=PaintGroup("p2",np.array([.05,.06]),np.array([.05,.06]),q)
        with self.assertRaisesRegex(ValueError,"AT5"):
            list(synchronized_samples({"robot1":Track("robot1",Path("x"),(g,g2),1.)},held,0.,.06,1.))
    def test_installation_proposal_does_not_modify_product_or_settings(self):
        from core.aubo_installation import propose_installation
        import copy
        settings={"workspace_x_min_m":0.,"workspace_x_max_m":5.1,
                  "robots":{s:{"position":p,"rpy_deg":[0.,0.,0.]} for s,p in zip(STATIONS,([1.,.65,.8],[.4,-.5,.5],[1.7,-.45,.8]))}}
        saved=copy.deepcopy(settings)
        model={"initial":dict.fromkeys("abcdef",0.),"joints":list("abcdef"),"urdf":"","base":"base","tip":"tip"}
        vertices=np.array([[-.05,-.05,0.],[.05,-.05,0.],[0.,.05,0.]])
        faces=np.array([[0,1,2]]);product=matrix(1,0,.5)
        before=product.copy()
        guard=SimpleNamespace(wall=SimpleNamespace(conflict=lambda b,q:None),boxes=lambda b,q:[Box("base",b,np.ones(3)*.1)])
        ik=SimpleNamespace(lower=np.full(6,-3.),upper=np.full(6,3.))
        with patch("core.aubo_installation.CellGuard",return_value=guard),patch("Axial_IK.AxialIK",return_value=ik),patch("Aubo_Axial_Analytic.dimensions",return_value=[1.]*7),patch("Aubo_Axial_Analytic.axial_branches",return_value=[np.zeros(6)]):
            proposal=propose_installation(model,None,settings,(vertices,faces,product))
        self.assertEqual(settings,saved)
        np.testing.assert_array_equal(product,before)
        self.assertEqual(set(proposal["robots"]),set(STATIONS))
        self.assertGreaterEqual(proposal["robot1_wall_clearance_m"],.025)
        self.assertEqual(proposal["combined_witnesses"],24)

    def test_installation_expands_when_initial_grid_cannot_clear_wall(self):
        from core.aubo_installation import propose_installation
        settings={"workspace_x_min_m":0.,"workspace_x_max_m":5.1,
                  "robots":{s:{"position":p,"rpy_deg":[0.,0.,0.]} for s,p in zip(STATIONS,([1.,.65,.8],[.4,-.5,.8],[1.7,-.45,.8]))}}
        model={"initial":dict.fromkeys("abcdef",0.),"joints":list("abcdef"),"urdf":"","base":"base","tip":"tip"}
        v=np.array([[-.05,-.05,0.],[.05,-.05,0.],[0.,.05,0.]])
        # Restrict synthetic mounts to a height outside the first-pass
        # +/- 0.15m grid, but inside the expanded grid.
        guard=SimpleNamespace(wall=SimpleNamespace(conflict=lambda b,q:"wall" if b[2,3]<1.01 else None),
                              boxes=lambda b,q:[Box("base",b,np.ones(3)*.1)])
        ik=SimpleNamespace(lower=np.full(6,-3.),upper=np.full(6,3.))
        with patch("core.aubo_installation.CellGuard",return_value=guard),patch("Axial_IK.AxialIK",return_value=ik),patch("Aubo_Axial_Analytic.dimensions",return_value=[1.]*7),patch("Aubo_Axial_Analytic.axial_branches",return_value=[np.zeros(6)]):
            proposal=propose_installation(model,None,settings,(v,[[0,1,2]],matrix(1,0,.5)))
        self.assertTrue(proposal["expanded"])
        self.assertTrue(all(p["position"][2]>1.01 for p in proposal["robots"].values()))
        self.assertTrue(all(n>0 for n in proposal["individual_witnesses"].values()))

    def test_signature_all_stations(self):
        bases={s:matrix(i) for i,s in enumerate(STATIONS)}
        digest=signature("robot1",bases["robot1"],bases)
        bases["robot3"]=matrix(3)
        self.assertNotEqual(digest,signature("robot1",bases["robot1"],bases))

if __name__=="__main__":unittest.main()
