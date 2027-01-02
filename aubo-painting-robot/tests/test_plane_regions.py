import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from core.plane_regions import (edit, refine, restore, planes, restrict, display_regions,
                                plane_equation, incomplete)


def area(v, f):
    a, b, c = v[f].transpose(1,0,2)
    return np.linalg.norm(np.cross(b-a,c-a), axis=1).sum()/2


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[-50,-20,0],[50,-20,0],[50,20,0],[-50,20,0]], float)
        self.f = np.array([[0,1,2],[0,2,3]])
        self.mesh = SimpleNamespace(vertices=self.v,faces=self.f)
        self.labels = np.array([7,7])
        self.owners, self.rules = {}, {}

    def assign(self, robot, sign, overlap=20, remove=False):
        plane = plane_equation(np.eye(4),np.eye(4),0,sign,overlap,1) if sign else None
        self.owners, self.rules, _ = edit(self.v,self.f,self.labels,self.owners,self.rules,
                                          {7},robot,remove,plane)

    def test_two_robots_share_only_overlap(self):
        self.assign('robot1',1)
        self.assertEqual(incomplete(self.mesh,self.labels,self.rules,self.owners), {7})
        self.assign('robot2',-1)
        self.assertFalse(incomplete(self.mesh,self.labels,self.rules,self.owners))
        self.assertEqual(restore(json.loads(json.dumps(self.rules)),self.owners),self.rules)
        v,f,parent = refine(self.v,self.f,planes(self.rules))
        self.assertAlmostEqual(area(v,f),4000)
        a,b = [restrict(np.ones(len(f),bool),v,f,self.labels[parent],self.rules,r)
               for r in ('robot1','robot2')]
        self.assertAlmostEqual(area(v,f[a]),2400)
        self.assertAlmostEqual(area(v,f[b]),2400)
        self.assertAlmostEqual(area(v,f[a&b]),800)
        self.assertTrue((a|b).all())
        self.assertEqual(len(self.f),2)
        self.assertEqual(len(self.v),4)

    def test_zero_overlap_and_repeated_edits(self):
        self.assign('robot1',1,0)
        self.assign('robot1',1,0)
        self.assertEqual(len(self.rules[7]['robot1']),1)
        self.assign('robot1',-1,0)
        self.assertFalse(self.rules)
        self.assign(None,1,0)
        v,f,_,keep,_=display_regions(self.mesh,self.labels,self.owners,self.rules,None,None,None,'robot1',())
        self.assertAlmostEqual(area(v,f[keep]),2000)
        self.assertLessEqual(v[f[keep],0].max(),0)
        self.assign(None,None)
        self.assertEqual((self.owners,self.rules),({},{}))

    def test_world_vs_product_and_units(self):
        pose = np.eye(4)
        pose[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        np.testing.assert_allclose(plane_equation(pose,np.eye(4),0,1,20,1000),(0,-1,0,.01))
        np.testing.assert_allclose(plane_equation(pose,pose,0,-1,20,1000),(-1,0,0,.01))

    def test_split_along_existing_vertices(self):
        v,f,parent=refine(self.v,self.f,[(.4,1.,0.,0.)])
        self.assertAlmostEqual(area(v,f),4000)
        self.assertTrue(np.all(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])[:,2]>0))
        self.assertEqual(set(parent),{0,1})

    def test_automatic_planning_uses_same_geometry_for_all_robots(self):
        self.assign('robot1',1)
        self.assign('robot2',-1)
        path=Path(__file__).resolve().parents[1]/'app/main_window.py'
        tree=ast.parse(path.read_text())
        methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
                 and n.name in ('_planning_regions','_robot_paintable_mask')]
        env=dict(np=np,MM_PER_UNIT={'mm':1},FACE_PAINTABLE_CANDIDATE=1)
        exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),'exec'),env)
        ui=type('Main',(),{m.name:env[m.name] for m in methods})()
        ui._eligible_painting_areas=lambda:{7}
        ui.coordinate_unit='mm'
        ui.current_mesh=self.mesh
        ui.painting_area_assignments=self.owners
        ui.reference_plane=SimpleNamespace(rules=self.rules)
        ui.current_stage1_result={'patch_labels':self.labels}
        ui.current_stage2_result={'face_status_labels':[1,1]}
        v,f,labels,target=ui._planning_regions(combined=True)
        self.assertAlmostEqual(area(v,f[target]),4000)
        for robot in ('robot1','robot2'):
            ui.selected_robot=robot
            vr,fr,lr,mask=ui._planning_regions(f6=True)
            np.testing.assert_array_equal(vr,v)
            np.testing.assert_array_equal(fr,f)
            np.testing.assert_array_equal(lr,labels)
            self.assertAlmostEqual(area(vr,fr[mask]),2400)
