import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from Vertical_Workspace import study,priority,identity,read,chain_runs
from test_d1_vertical import fixture,Scene


class VerticalTests(unittest.TestCase):
    def test_chain_cache_and_priority(self):
        model=fixture()
        spec=dict(Scene.model,urdf="fixture")
        p,r,*_=model.fk(np.array([.2,-.6,.8,.3,1.1,.7]))
        box=[[p[0],p[0]],[p[1],p[1]],[p[2]-.05,p[2]+.05]]
        axis=r[:,2]
        def run():
            return study(model,spec,np.eye(4),axis,box,[.05,.05,.005],lambda:None,lambda *_:None)
        with tempfile.TemporaryDirectory() as folder,patch("Vertical_Workspace.cache_path",lambda key:Path(folder)/key):
            data=run()
            row=data["rows"][0]
            self.assertAlmostEqual(row["height"],.1)
            self.assertGreater(row["speed"],0)
            for q in row["joints"]:
                xyz,rot,*_=model.fk(q)
                np.testing.assert_allclose(xyz[:2],p[:2],atol=1e-7)
                np.testing.assert_allclose(rot[:,2],axis,atol=1e-7)
            with patch("Vertical_Workspace.line",side_effect=AssertionError):
                self.assertEqual(run(),data)
            self.assertIsNone(read(identity(dict(spec,urdf="other"),np.eye(4))))
            self.assertEqual(priority(data,p[None,:],axis,np.array([-.2,0.,.3])),[1])
            self.assertEqual(priority(data,p[None,:],-axis,np.array([0.])),[])

    def test_no_bridge(self):
        model=fixture()
        q=np.array([0.,0.,.8,0.,.8,0.])
        with patch("Vertical_Workspace.axial_branches",side_effect=[[q],[q],[q],[],[q],[q],[q]]):
            runs=list(chain_runs(model,None,range(7),None,lambda:None))
        self.assertEqual([(node[1],end) for node,end in runs],[(0,3),(4,7)])
