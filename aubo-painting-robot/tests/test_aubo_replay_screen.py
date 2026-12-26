import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from core.aubo_cell_collision import Box
from core.aubo_replay_screen import ReplayScreen,remember_witnesses,known_witnesses,exact_witness

class ReplayScreenTests(unittest.TestCase):
    def screen(self,boxes,padding=0.,scale=1.):
        vertices=np.array([[0.,0.,0.],[0.,.2,0.],[0.,0.,.2]])+np.array([1.,0.,.5])
        guard=SimpleNamespace(local=[(b.link,b.link,None,None) for b in boxes],
                              boxes=lambda base,q:boxes)
        return ReplayScreen(guard,vertices,[[0,1,2]],np.eye(4),{"robot1":np.eye(4)},
                            ((),(),(),(("link",padding),),(("link",scale),),()))
    def box(self,name,pos):
        m=np.eye(4);m[:3,3]=pos
        return Box(name,m,np.array([.1,.1,.1]))
    def test_only_disjoint_state_skips_live(self):
        q=np.zeros(6);base=np.eye(4)
        a=self.box("a",[.5,0.,.5])
        self.assertTrue(self.screen([a]).clear("robot1",base,q,0.))
        # Product moved into the arm, wall crossed, or two links overlap.
        self.assertFalse(self.screen([a]).clear("robot1",base,q,-.5))
        self.assertFalse(self.screen([self.box("a",[.5,.74,.5])]).clear("robot1",base,q,0.))
        self.assertFalse(self.screen([a,self.box("b",[.51,0.,.5])]).clear("robot1",base,q,0.))
        self.assertFalse(self.screen([a],padding=.001).clear("robot1",base,q,0.))
        self.assertFalse(self.screen([a],scale=1.01).clear("robot1",base,q,0.))
    def test_cache_only_exact_scene_and_knot(self):
        q=np.zeros(6);q1=np.ones(6)
        group=SimpleNamespace(world_x=np.array([.5,.6]),joints=np.array([q,q1]))
        track=SimpleNamespace(groups=[group])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"w.sqlite"
            remember_witnesses("scene-a",[(.5,q)],path)
            known=known_witnesses("scene-a",path)
            self.assertTrue(exact_witness(track,.5,q,known))
            self.assertFalse(exact_witness(track,.55,q,known))
            self.assertFalse(exact_witness(track,.5,q1,known))
            self.assertFalse(exact_witness(track,.6,q1,known))
            self.assertFalse(exact_witness(track,.5,q,known_witnesses("scene-b",path)))
            self.assertFalse(exact_witness(None,.5,q,known))
