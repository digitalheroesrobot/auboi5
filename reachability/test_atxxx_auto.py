"""Automatic export tests with synthetic replay witnesses, no robot controller."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import test_atxxx_balance as fixtures
from core import atxxx_balance as bal
from core.atxxx import ROBOTS, _load
from core.atxxx_archive import write_station
from core.atxxx_merge import _pair
from core.aubo_replay import Track, PaintGroup


class Automatic(TestCase):
    def test_deadline_and_clock(self):
        cfg=dict(workspace_x_min_m=0.,workspace_x_max_m=.3,workspace_conveyor_speed_mm_s=30.)
        def run(speed,end):
            group=PaintGroup("a",None,np.array([.03,end]),None)
            return bal.exit_margin(Track("robot1",None,[group],speed),cfg)
        self.assertAlmostEqual(run(.03,.21),3.)
        self.assertEqual(run(.03,.3),0.)
        with self.assertRaises(ValueError):
            run(.03,.301)
        with self.assertRaises(ValueError):
            run(.04,.21)

    def test_reject_late_move(self):
        bank={r:[fixtures.block(r,t)] for r,t in zip(ROBOTS,(12,6,3))}
        def late(piece,r,candidate):
            margin,b=fixtures.place(piece,r,candidate)
            b.x+=400
            return margin,b
        self.assertFalse(bal.distribute(bank,30,late,lambda:None,lambda _:None,True)[1])

    def test_gap_filled_using_native_ik(self):
        c=fixtures.Balance.fixture(self)
        with patch.object(bal,"_place",return_value=None):
            out=c.run_analysis(balance=True,auto_finish=True)
        job=out["balance"]
        self.assertTrue(np.any(job["before_bits"]==0))
        self.assertTrue(np.all(out["bits"]!=0))
        self.assertGreater(job["report"]["added_passes"],0)
        for r,blocks in job["bank"].items():
            self.assertLessEqual(blocks[-1].x[-1],job["stations"][r]["motion"]["workspace_x_max_m"]*1000)

    def test_auto_export_without_move(self):
        from ui.atxxx import Analysis
        c=fixtures.Balance.fixture(self)
        bases={r:np.load(p)["ml_robot_base"] for r,p in zip(ROBOTS,c.paths)}
        def replay(job,r,v,f,folder,out,*_):
            blocks=job["bank"][r]
            groups=[]
            phases=[]
            paths=[]
            for i,b in enumerate(blocks):
                b.method="visible_side"
                b.depth=50. if i else 150.
                b.touchup=bool(i)
                if i:
                    a=blocks[i-1].x[-1]
                    groups.append((np.linspace(a,b.x[0],4)[1:-1],False))
                groups.append((b.x,True))
                paths.append(_pair(folder/f"{i}.csv",b"paint",b"[]"))
            witnesses=[]
            for x,on in groups:
                t=(x-groups[0][0][0])/30
                q=np.zeros((len(x),6))
                pose=np.tile([0.,0.,0.,0.,0.,0.,1.],(len(x),1))
                witnesses.append(PaintGroup("g",t,x/1000,q,pose[:,:3],pose[:,3:],on))
                phases.append(dict(time_s=t.tolist(),world_x_m=(x/1000).tolist(),poses=pose.tolist(),
                    joints=q.tolist(),spray_on=[on]*len(x),joint_names=list("abcdef"),
                    robot_model_sha256=job["stations"][r]["identity"],
                    joint_velocity_rad_s=q.tolist(),joint_acceleration_rad_s2=q.tolist()))
            final=_pair(out/(r+".csv"),b"csv",json.dumps(phases).encode())
            tr=Track(r,final,witnesses,.03)
            write_station(job,r,v,f,paths,final,tr)
            return tr,[]
        def coverage(data,v,f,local,out,*args):
            np.savez(out/"combined_coverage.npz",bits=data["bits"])
            return dict(missed_mm2=float(data["area"][data["bits"]==0].sum()))
        args=(c.paths,c.v,c.f,c.target,c.labels)
        with TemporaryDirectory() as tmp, patch("ui.atxxx.final_directory",return_value=Path(tmp)/"robot1"/"final"), \
                patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.aubo_workplace.saved_bases",return_value=bases), \
                patch.object(bal,"_place",return_value=None),patch.object(bal,"_fill",return_value=(0,3.)), \
                patch.object(bal,"_station_replay",side_effect=replay),patch.object(bal,"check_cell",return_value={}), \
                patch("core.atxxx_merge._coverage",side_effect=coverage):
            worker=Analysis(None,args,None,balance=True)
            worker.run()
            self.assertIsNone(worker.error)
            self.assertNotIn("export_error",worker.result,worker.result.get("export_error"))
            dest=Path(worker.result["export_folder"])
            self.assertEqual(worker.result["export_report"]["status"],"partial")
            for r in ROBOTS:
                path=dest/(r+".npz")
                name,(tr,_,_,profile),_=_load(path,c.v,c.f,balance=True)
                self.assertEqual(r,name)
                st=bal._station(tr,profile,c.v,c.f)
                blocks,_=bal._blocks(r,st,tr["_station"],30.)
                self.assertEqual([b.depth for b in blocks],[150.,50.])
                with np.load(path) as z:
                    for suffix in ("csv","csv.joints.json"):
                        self.assertEqual(z["output_"+suffix.replace(".","_")].tobytes(),
                                         (dest/(r+"."+suffix)).read_bytes())
