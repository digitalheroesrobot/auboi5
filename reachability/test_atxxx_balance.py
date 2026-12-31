"""Three-station balancing regression cases using offline trajectories."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import numpy as np

import test_atxxx_coverage as fixtures
from core import atxxx_balance as bal
from core.atxxx import ROBOTS
from core.aubo_replay import Track, PaintGroup


def block(robot,duration,offset=0.):
    x=offset+np.linspace(0,duration*30,101)
    return bal.Block(robot,0,"visible_side",(1,),x,np.c_[x,x,x],
                     np.tile([0.,0.,0.,1.],(101,1)),np.zeros((101,6)),150.)


def place(piece,receiver,bank,*args):
    start=bank[receiver][-1].x[-1]+60.
    return 15.,replace(piece,x=piece.x-piece.x[0]+start,changed=True)


class Balance(TestCase):
    def setUp(self):
        self.bank={r:[block(r,t)] for r,t in zip(ROBOTS,[12.,6.,3.])}

    def test_partial_conservation(self):
        bank,moves,_,_=bal.distribute(self.bank,30.,place,lambda:None,lambda _:None)
        self.assertTrue(moves)
        loads=bal._loads(bank,30.)
        self.assertLess(max(loads),12.)
        self.assertAlmostEqual(loads.sum(),21.)
        pieces=[b for groups in bank.values() for b in groups if b.source=="robot1"]
        self.assertEqual(sum(len(g.x)-1 for g in pieces),100)
        self.assertEqual(len(pieces),2)

    def test_unreachable_or_locked(self):
        bank,moves,_,_=bal.distribute(self.bank,30.,lambda *a:None,lambda:None,lambda _:None)
        self.assertFalse(moves)
        for group in bank.values():
            group[0].locked=True
        self.assertFalse(list(bal._choices(bank,30.)))

    def test_synchronized_collision_including_held_arms(self):
        tracks={}
        for i,r in enumerate(ROBOTS):
            x=np.array([0.,.0006])+i*.001
            q=np.full((2,6),float(i))
            tracks[r]=Track(r,Path("unused"),(PaintGroup("1",np.array([0.,.02]),x,q),),.03)
        class Guard:
            def conflict(self,bases,joints):
                if joints["robot3"][0]==2 and joints["robot1"][0]==0:
                    return "contact"
        with self.assertRaisesRegex(ValueError,"contact"):
            bal.check_cell(tracks,{},Guard(),lambda:None,lambda _:None)

    def fixture(self):
        from core.aubo_preview import load_model
        from auboi5_painting_moveit.tcp import model_identity
        c=fixtures.ThreeStations()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.prepare_preview()
        for i,path in enumerate(c.paths):
            with np.load(path) as z:
                d=dict(z)
            time=d["ml_time_s"]*(3 if not i else 1)
            d["ml_time_s"]=time
            x=d["ml_origin_x_mm"]=890+time*30.
            d.update(ml_robot_model=model_identity(load_model(bal.ROOT)[0]),
                     world_x_m=x[[0,1,4,5]]/1000,group_id=[2,2,1,1],
                     labels=c.labels,assigned=c.target,schedule_json=json.dumps([
                         dict(method="hole",key="a",patches=[0]),
                         dict(method="flange",key="b",patches=[1])]))
            for k in "ab":
                for suffix in ("csv","csv_joints_json"):
                    d["candidate_"+k+"_"+suffix]=np.array([1],np.uint8)
            np.savez(path,**d)
        return c

    def test_analysis_and_panel(self):
        from PySide6.QtWidgets import QApplication,QWidget
        from ui.atxxx import Results,Comparison
        c=self.fixture()
        app=QApplication.instance() or QApplication([])
        inputs=Comparison(None,c.v,c.f,c.target,c.labels,{})
        inputs.balance.setChecked(True)
        self.assertFalse(inputs.film.isChecked())
        self.assertFalse(inputs.optimize.isEnabled())
        with patch.object(bal,"_place",side_effect=place):
            out=c.run_analysis(balance=True)
        job=out["balance"]
        self.assertIsNone(out["film"])
        self.assertTrue(job["report"]["moves"])
        self.assertEqual(job["report"]["before"]["robot1"],3.)
        np.testing.assert_array_equal(out["bits"]!=0,job["before_bits"]!=0)
        with patch("pyvistaqt.QtInteractor") as viewer:
            viewer.return_value.interactor=QWidget()
            dialog=Results(inputs,out,c.v,c.f,c.target)
            for i in range(dialog.mode.count()):
                dialog.mode.setCurrentIndex(i)
            for i in range(dialog.filter.count()):
                dialog.filter.setCurrentIndex(i)
            dialog.close()
        inputs.close()
        app.processEvents()

    def test_no_files_after_collision(self):
        c=self.fixture()
        with patch.object(bal,"_place",side_effect=place):
            out=c.run_analysis(balance=True)
        bases={r:s["base"] for r,s in out["balance"]["stations"].items()}
        with TemporaryDirectory() as folder, patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.aubo_workplace.saved_bases",return_value=bases), \
                patch.object(bal,"_station_replay",return_value=(None,[])), \
                patch.object(bal,"check_cell",side_effect=ValueError("joint collision")):
            with self.assertRaisesRegex(ValueError,"joint collision"):
                bal.publish(out,c.v,c.f,folder,c.cancel,lambda _:None)
            self.assertFalse(list(Path(folder).iterdir()))


    def test_no_time_for_transfer(self):
        b=self.bank["robot1"][0]
        self.assertFalse(bal._transfer_possible([b],np.array([361.,362.]),np.ones((2,6)),30.,np.ones(6)))
        self.assertTrue(bal._transfer_possible([b],np.array([400.,401.]),np.ones((2,6)),30.,np.ones(6)))

    def test_translated_mount_with_native_ik(self):
        from core import atxxx_balance as m
        import numpy as np
        from core.aubo_preview import load_model
        from core.aubo_cell_collision import CellGuard
        from Axial_IK import AxialIK
        from Compute_Backend import batch_poses_cpu
        from scipy.spatial.transform import Rotation
        spec,mesh=load_model(m.ROOT);model=AxialIK(spec['urdf'],spec['base'],spec['tip'],spec['joints'])
        guard=CellGuard(spec,mesh)
        frame=np.eye(4); base=np.eye(4);base[:3,3]=[.94,.1,.8]
        base2=base.copy();base2[0,3]+=1.
        st=dict(motion=dict(workspace_conveyor_speed_mm_s=30.,workspace_x_min_m=0.,workspace_x_max_m=5.1),frame=frame,base=base2,maximum=350.)
        x=np.linspace(900.,906.,21)
        q=np.tile([.4,-.8,1.25,-.45,1.2,.3],(21,1))
        xyz,rot=batch_poses_cpu(model,q,lambda:None)
        points=1000*(xyz+base[:3,3]);points[:,0]-=x
        b=m.Block("robot1",0,"visible_side",(1,),x,points,Rotation.from_matrix(rot).as_quat(),q,150.)
        bank={"robot1":[],"robot2":[m.replace(b,x=x+200)]}
        res=m._place(b,"robot2",bank,{"robot2":st},model,spec,guard,{"robot1":base,"robot2":base2},lambda:None)
        self.assertIsNotNone(res)
        margin,moved=res
        self.assertGreaterEqual(margin,1.)
        np.testing.assert_allclose(moved.x,x+1000)
        np.testing.assert_array_equal(moved.points,b.points)
        fk,_=batch_poses_cpu(model,moved.q,lambda:None)
        world,_=bal._world(moved,st,moved.x)
        np.testing.assert_allclose(fk+base2[:3,3],world/1000,atol=1e-6)
