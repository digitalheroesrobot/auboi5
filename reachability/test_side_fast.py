import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_fast import adjusted, offsets, screen_rows, shortlist
from test_d1_vertical import fixture


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.t=np.linspace(1.,2.,101)
        self.model=fixture()
        self.model.chain[-1]=(np.array([.2,0,.145]),Rotation.from_euler("y",90,degrees=True).as_matrix(),None,None)
        point,mat,*_=self.model.fk(np.array([.3,.4,.7,-.5,.6,1.2]))
        self.path=dict(time_s=self.t,origin_x_mm=30*self.t,world_mm=np.tile(point*1000,(101,1)),
                       spray_on=np.ones(101,bool),world_quat_xyzw=np.tile(Rotation.from_matrix(mat).as_quat(),(101,1)))
        self.plan=dict(reference_s=[.8,2.1],relative_speed=0.,schedule=[dict(start_s=1.,end_s=2.)])

    def test_clock_and_axis(self):
        self.assertEqual(list(offsets(self.plan,self.path,30)),[0.,-5.])
        self.assertEqual(list(offsets(dict(self.plan,relative_speed=1),self.path,30)),[0.])
        plan,path=adjusted(self.plan,self.path,30,-5,15,2)
        np.testing.assert_allclose(path["time_s"]*30,path["origin_x_mm"])
        np.testing.assert_allclose(path["world_mm"][:,0]-path["origin_x_mm"],
                                   self.path["world_mm"][:,0]-self.path["origin_x_mm"])
        self.assertEqual(plan["schedule"][0]["start_s"],path["time_s"][0])
        axis=lambda p: Rotation.from_quat(p["world_quat_xyzw"]).as_matrix()[:,:,2]
        np.testing.assert_allclose(axis(path),axis(self.path),atol=1e-12)
        self.assertTrue(path["spray_on"].all())
        self.assertEqual(self.plan["schedule"][0]["start_s"],1.)

    def test_interleaved_blocked_midpoint(self):
        def screen(q,x):
            self.assertTrue(np.all(np.diff(x)>=0))
            return ~((q[:,0]==2)&np.isclose(x,30*1.335-5))
        rows=[(0,dx,0,0,lambda t,i=i: np.full((len(t),6),i)) for i,dx in enumerate([0,5,-5])]
        result=screen_rows(rows,self.path,dict(robot_intervals=[33]),screen)
        self.assertEqual(result.tolist(),[True,True,False])

    def test_nozzle_ik_and_cancellation(self):
        args=(self.model,(np.ones(6),np.ones(6)),self.plan,self.path,30,np.eye(4))
        rows=shortlist(*args,lambda:None)
        self.assertTrue(0<len(rows)<=16)
        self.assertEqual([r[0] for r in rows],sorted(r[0] for r in rows))
        def cancel():
            raise InterruptedError()
        with self.assertRaises(InterruptedError):
            shortlist(*args,cancel)

    def test_stroke_proposal_does_not_import_joints_or_certificate(self):
        from core.side_seed import read_seed
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as folder:
            name=folder+"/preview.npz"
            np.savez(name,product=np.eye(4),side_stroke_proposal_v1=json.dumps(self.plan),
                     passed=True,joints_rad=np.ones((101,6)),world_quat_xyzw=self.path["world_quat_xyzw"])
            frame,source,quat=read_seed(name)
            self.assertEqual(source,self.plan)
            self.assertFalse(quat.size)
            self.assertNotIn("joints_rad",source)

    def test_preview_preserves_samples_only_for_matching_motion(self):
        from core.side_seed import _matching_preview
        path=dict(self.path,transfer=np.zeros(101,bool),executable=False)
        path["display_mm"]=path["world_mm"]-np.column_stack((30*self.t,np.zeros((101,2))))
        raw={k:v for k,v in path.items() if k!="executable"}
        out=_matching_preview(raw,path,np.eye(4),30.,0.)
        self.assertFalse(out["executable"])
        with self.assertRaises(ValueError):
            _matching_preview(raw,path,np.eye(4),31.,0.)
        with self.assertRaises(ValueError):
            _matching_preview(dict(raw,spray_on=~raw["spray_on"]),path,np.eye(4),30.,0.)

    def test_ranked_paths_keep_exact_branch_and_shift_both_clocks(self):
        from core.side_fast import ranked_paths
        from core.side_validation import saved_solution
        plan=dict(self.plan,seed_schedule=self.plan["schedule"])
        rows=shortlist(self.model,(np.ones(6),np.ones(6)),plan,self.path,30,np.eye(4),lambda:None)
        rows=[row for row in rows if row[1]==-5.]
        self.assertTrue(rows)
        trial,path=next(ranked_paths(rows,plan,self.path,30,lambda:None,lambda _:None))
        self.assertEqual(trial["schedule"],trial["seed_schedule"])
        self.assertEqual(trial["schedule"][0]["start_s"],path["time_s"][0])
        self.assertTrue(path["auto_side"])
        np.testing.assert_array_equal(path["_side_joints"],rows[0][-1](self.t))
        self.assertTrue(saved_solution(path["_side_joints"],path,np.eye(4),self.model,lambda:None)["continuous"])
        self.assertNotIn("passed",path)
        self.assertNotIn("_side_joints",self.path)

    def test_early_sweeps_bounded_and_product_locked(self):
        from core.side_fast import early_sweeps
        from unittest.mock import patch
        section=dict(low=0,high=10,y=0,quat=[0,0,0,1])
        rows=[dict(up=True,section=section,offset_x=x,transfer_s=i) for i,x in enumerate((0,10,30))]
        plan=dict(schedule=rows,relative_speed=0.,reference_s=[1.,11.],seconds=4.,percent=94.)
        plans=[dict(plan,percent=89.),dict(plan,relative_speed=5.)]+[plan]*10
        with patch("core.side_reschedule._search",return_value=iter(())) as search:
            self.assertEqual(list(early_sweeps(dict(max_speed=350.),plans,30,None,None,None,None,
                                               lambda:None,lambda _:None)),[])
        self.assertEqual(search.call_count,12)
        first=search.call_args_list[0]
        self.assertEqual(first.args[8]["order_change"],"rotate")
        self.assertEqual(first.args[10],[200])
        self.assertTrue(first.kwargs["retain_joints"])
        self.assertEqual(first.args[9],[8.4])
        self.assertEqual(rows[0]["offset_x"],0)

    def test_no_file_candidates_use_current_geometry_and_keep_spray(self):
        from core.side_fast import first_candidates
        from unittest.mock import patch
        path=dict(self.path,_side_joints=np.zeros((len(self.t),6)))
        with patch("core.side_fast.early_sweeps",return_value=iter([(dict(self.plan,seconds=1.),path)])), \
             patch("core.side_speed.refinements",return_value=iter(())):
            options=list(first_candidates({},[self.plan],30,np.eye(4),np.eye(4),self.model,
                         (np.ones(6),np.ones(6)),{},350,None,lambda:None,lambda _:None))
        self.assertTrue(0<len(options)<=3)
        for plan,candidate in options:
            self.assertTrue(candidate["spray_on"].all())
            self.assertEqual(candidate["_side_joints"].shape,(len(self.t),6))
            self.assertNotIn("passed",candidate)
