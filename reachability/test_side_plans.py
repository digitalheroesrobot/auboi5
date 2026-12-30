"""Offline wall ranking and product-locked Side planning regressions."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

from core.side_wall import WallScreen, sampled_gap, wall_screen, wall_cost
from core.side_order import optimized
from core.side_fast import compare_plans
from core.side_reschedule import rebuild
from core.aubo_workplace import WorkplaceGuard


def robot(shape):
    names=[f"j{i}" for i in range(6)]
    xml='<robot name="test"><link name="root"/><joint name="mount" type="fixed">' \
        '<parent link="root"/><child link="0"/><origin xyz=".1 .2 .3"/></joint>'
    for i,name in enumerate(names):
        xml+=f'<joint type="revolute" name="{name}"><parent link="{i}"/><child link="{i+1}"/>' \
             '<axis xyz="0 0 1"/><limit lower="-4" upper="4"/></joint>'
    xml+='<link name="6"><collision><origin xyz=".2 0 0" rpy=".4 0 0"/>' \
         f'<geometry>{shape}</geometry></collision></link></robot>'
    return dict(root="root",base="0",joints=names,urdf=xml)


class Walls(TestCase):
    def test_matches_preview_guard_under_base_rotation(self):
        base=np.eye(4)
        base[1,3]=.60
        base[:3,:3]=Rotation.from_euler("z",.21).as_matrix()
        for shape in ('<sphere radius=".04"/>','<cylinder radius=".05" length=".1"/>',
                      '<box size=".1 .2 .1"/>'):
            spec=robot(shape)
            screen=WallScreen(spec,lambda uri:uri,base)
            guard=WorkplaceGuard(spec,None)
            for angle in np.linspace(-3.,3.,21):
                q=np.zeros((1,6))
                q[0,4]=angle
                self.assertEqual(screen.margin(q,lambda:None)<=0, bool(guard.conflict(base,q[0])))

    def test_ceiling_mesh_scale_and_cancellation(self):
        spec=robot('<mesh filename="test" scale="1 1 2"/>')
        base=np.eye(4)
        base[2,3]=2.05
        with patch("core.aubo_workplace._stl_vertices",return_value=np.array(
                [[0,0,0],[.01,0,0],[0,.01,0],[0,0,.1]])):
            screen=WallScreen(spec,lambda uri:uri,base)
        self.assertLess(screen.margin(np.zeros((5,6)),lambda:None),0.)
        with self.assertRaises(InterruptedError):
            screen.margin(np.zeros((5,6)),lambda:(_ for _ in ()).throw(InterruptedError()))

    def test_include_turn_and_no_certificate_from_missing_geometry(self):
        base=np.eye(4)
        base[1,3]=.60
        screen=WallScreen(robot('<sphere radius=".05"/>'),None,base)
        q=np.zeros((101,6))
        q[2,0]=np.pi/2
        self.assertGreater(sampled_gap(screen,q,lambda:None),0.)
        self.assertLess(sampled_gap(screen,q,lambda:None,[2]),0.)
        self.assertGreater(wall_cost(.005),wall_cost(.05))
        logs=[]
        self.assertIsNone(wall_screen({},None,base,logs.append))
        self.assertIn('AT3',logs[0])


def cycle(xs):
    rows=[]
    for i,x in enumerate(xs):
        r=dict(low=10.,high=30.,y=50.,quat=[0,0,0,1],axis=[0.,0.,1.],seconds=.5,
               ends=np.full((2,6),x/1000.))
        rows.append(dict(row=i,section=r,up=True,offset_x=x,transfer_s=float(i>0)))
    return dict(schedule=rows,world_x0=0.,reference_s=(0.,30.),relative_speed=0.,percent=95.,seconds=6.)


class Plans(TestCase):
    def test_reorder_preserves_sections_and_reduces_crossings(self):
        c=cycle([0.,300.,10.,310.])
        before=deepcopy(c)
        options=list(optimized(c,200.,np.ones((2,6)),lambda:None))
        self.assertEqual(len(options),2)
        for option in options:
            plan=rebuild(option,15.,1.)
            rows=plan["schedule"]
            self.assertEqual(sorted(i["row"] for i in rows),list(range(4)))
            self.assertLess(np.abs(np.diff([i["offset_x"] for i in rows])).sum(),610.)
            self.assertEqual(rows[0]["transfer_s"],0.)
            for item in rows:
                self.assertEqual(item["section"]["axis"],[0.,0.,1.])
        self.assertEqual([r["row"] for r in c["schedule"]],[r["row"] for r in before["schedule"]])
        self.assertEqual(list(optimized(dict(c,relative_speed=5.),200.,np.ones((2,6)),lambda:None)),[])

    def test_compare_plans_prefers_later_plan_and_keeps_diversity(self):
        def options(v,c,*args,**kwargs):
            for i in range(2):
                yield c["cost"]+i,(dict(c,order_change="forward"),10.+i,200,np.zeros(6))
        def search(*args,**kwargs):
            yield args[8],dict(_side_joints=np.zeros((3,6)))
        a=dict(cycle([0,10,25]),cost=9.)
        b=dict(cycle([0,10,24]),cost=1.)
        with patch("core.side_initial.proposals",side_effect=options) as calls, \
             patch("core.side_reschedule._search",side_effect=search):
            pairs=list(compare_plans({},[a,a,b],30.,None,None,None,None,lambda:None,
                                     lambda _:None,None,None))
        self.assertEqual(calls.call_count,2)
        self.assertEqual([p["initial_plan"] for p,_ in pairs],[2,1,2,1])

    def test_dense_time_can_overrule_sparse_estimate(self):
        def options(v,c,*args,**kwargs):
            yield c["cost"],(dict(c,order_change="forward"),10.,200,np.zeros(6))
        def search(*args,**kwargs):
            yield args[8],dict(_side_joints=np.zeros((3,6)))
        a=dict(cycle([0,10,25]),cost=1.,seconds=15.)
        b=dict(cycle([0,10,24]),cost=2.,seconds=10.)
        with patch("core.side_initial.proposals",side_effect=options), \
             patch("core.side_reschedule._search",side_effect=search):
            pairs=list(compare_plans({},[a,b],30.,None,None,None,None,lambda:None,
                                     lambda _:None,None,None))
        self.assertEqual([p["initial_plan"] for p,_ in pairs],[2,1])

    def test_wall_removes_only_blocked_family(self):
        from core.side_initial import proposals
        v=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3),max_speed=300.)
        base=np.eye(4)
        base[1,3]=.60
        screen=WallScreen(robot('<sphere radius=".05"/>'),None,base)
        model=SimpleNamespace(chain=[(np.zeros(3),)],lower=np.full(6,-4.),upper=np.full(6,4.))
        def routes(model,xyz,rot,stop):
            q=np.zeros((len(xyz),6))
            q[:,0]=np.pi/2
            yield q
            q=q.copy()
            q[:,0]=-np.pi/2
            yield q
        with patch("core.side_initial.branches",side_effect=routes):
            found=list(proposals(v,cycle([0,10,25]),30.,np.eye(4),base,model,
                                 np.ones((2,6)),lambda:None,walls=screen))
        self.assertTrue(found)
        for _,_,_,seed in found:
            self.assertAlmostEqual(seed[0],-np.pi/2)
