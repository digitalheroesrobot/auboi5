import csv
from itertools import combinations
from math import factorial
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from core import integrated_f6 as flow
from core.aubo_replay import load_track, _chain
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
from core.trajectory_5 import load_at5_groups
from core.aubo_workplace import signature
from auboi5_painting_moveit.tcp import model_identity
import test_f_replay as fixture


def item(kind,i,quality=1.):
    return dict(method=kind,start_mm=i*30.,end_mm=i*30.+15.,payload_id=kind+str(i),
                q=np.zeros((2,6)),coverage={"1":quality})


class Integrated(unittest.TestCase):
    def test_all_orders_and_edge_cache(self):
        bank={k:[item(k,i) for i in range(3)] for k in ("flange","hole","visible_side")}
        edges={}
        options=flow.ranked(bank,30.,np.ones(6),set(),edges)
        self.assertEqual(len({tuple(c["method"] for c in p) for _,p in options}),6)
        count=len(edges)
        self.assertEqual(len(flow.ranked(bank,30.,np.ones(6),{options[0][0][-1]},edges)),5)
        self.assertEqual(len(edges),count)

    def test_no_coverage_trade_or_unreachable_gap(self):
        bank={k:[item(k,i)] for i,k in enumerate(("flange","hole","visible_side"))}
        bank["visible_side"]=[item("visible_side",2,.92),item("visible_side",4)]
        result=flow.ranked(bank,30.,np.ones(6),set(),{})
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][1][-1]["start_mm"],120)
        bank["hole"][0]["q"][0,0]=2.
        self.assertFalse(flow.ranked(bank,30.,np.ones(6),set(),{}))

    def test_cached_windows_still_schedule(self):
        bank={k:[dict(item(k,i),key=k)] for i,k in enumerate(("flange","hole","visible_side"))}
        waves=flow.windows(bank,0.,90.)
        self.assertEqual(len([next(waves) for _ in range(4)]),4)
        self.assertEqual(len(flow.ranked(bank,30.,np.ones(6),set(),{})),1)

    def test_all_subsets(self):
        for n in range(1,5):
            for kinds in combinations(flow.IDS,n):
                bank={k:[dict(item(k,i),key=k+str(i)) for i in range(n)] for k in kinds}
                waves=list(flow.windows(bank,0.,150.))
                self.assertEqual(set(waves[0]),set(kinds))
                self.assertTrue(all(set(w)<=set(kinds) for w in waves))
                self.assertEqual(len(flow.ranked(bank,30.,np.ones(6),set(),{})),factorial(n))

    def test_opening_requests_checked_orbit(self):
        view={"shell_rows":[3]}
        with patch("core.f6_cell.analyse_method") as run:
            flow.opening_method({},"robot1",None,"large_opening",{1},view,None,None)
            self.assertTrue(run.call_args.args[5]["atx_open_orbit"])
            self.assertNotIn("atx_open_orbit",view)

    def test_replay(self):
        for ids in (("4",),("4","2"),("3","1","2"),("4","3","1","2")):
            with self.subTest(ids=ids):
                self.check_replay(ids)

    def check_replay(self,ids):
        fx=fixture.ReplayTest()
        fx.setUp()
        spec=fx.spec
        pose=np.r_[fx.p[0],Rotation.from_matrix(fx.r[0]).as_quat()].tolist()
        q=fx.q[0].tolist()
        metadata=dict(robot_name="robot1",robot_family="aubo_i5_proxy",joint_names=list(spec["joints"]),
                      robot_model_sha256=model_identity(spec),model_signature=_chain(spec)[1],
                      workplace_sha256=signature("robot1",fx.base,fx.bases),executable=False,
                      execution_preflight_required=True)
        with tempfile.TemporaryDirectory() as d, patch("core.aubo_motion.export_identity",
                return_value=(list(spec["joints"]),model_identity(spec))),patch(
                "core.aubo_workplace.saved_bases",return_value=fx.bases):
            path=Path(d)/"robot1.csv"
            companion=Path(str(path)+".joints.json")
            groups=[]
            with path.open("w") as f:
                writer=csv.writer(f)
                writer.writerow(AT4_WAYPOINT_COLUMNS)
                for i,gid in enumerate(ids):
                    t=[2*i,2*i+1]
                    x=[.03*j for j in t]
                    for a,b in zip(t,x):
                        writer.writerow([a,b,*pose,gid])
                    groups.append(dict(metadata,group_id=gid,time_s=t,world_x_m=x,joints=[q,q],
                                   velocity="0.03",validation_scope="PAINT_ONLY_SIMULATION"))
            companion.write_text(json.dumps(groups))
            def check_export(payload):
                from core.at4_merge import _read_pair
                from decimal import Decimal
                pair=_read_pair(path,Decimal("0.03"),"robot1")
                methods={str(v):k for k,v in flow.IDS.items()}
                plan=[dict(method=methods[x]) for x in ids]
                def replay(ctx,robot,file):
                    return load_track(file,robot,spec,30.,fx.base,fx.bases,product=np.eye(4))
                with patch.object(flow,"replay",side_effect=replay),patch.object(flow.station,"archive"):
                    flow.package({},"robot1",None,None,None,[],plan,pair,payload,path.parent,path.parent)
                track=replay(None,"robot1",path)
                self.assertEqual([g.name for g in track.groups],[str(i+1) for i in range(2*len(ids)-1)])
                if payload:
                    self.assertEqual(path.read_bytes(),payload["csv"])
                    self.assertEqual(companion.read_bytes(),payload["joints"])
                    self.assertFalse(track.sample(.045)[2])
            if len(ids)==1:
                track=load_track(path,"robot1",spec,30.,fx.base,fx.bases,product=np.eye(4))
                self.assertEqual([g.name for g in track.groups],list(ids))
                check_export(None)
                return
            source=load_at5_groups([path],30.,"robot1")
            phases=[]
            for i in range(2*len(ids)-1):
                paint=i%2==0
                g=source[i//2].copy() if paint else dict(group_id=f"T{i}",time_s=[i+.5],
                    world_x_m=[(i+.5)*.03],joints=[q],poses=[pose],before_group_id=str(i//2+1),
                    after_group_id=str(i//2+2),start_s=i,end_s=i+1,velocity="0",
                    live_acceleration_limit_rad_s2=[2]*6,transfer_acceleration_limit_rad_s2=[2]*6,
                    transfer_acceleration_simulation_only=False)
                g.update(metadata)
                g.update(phase="PAINT" if paint else "TRANSFER",spray_on=[1,0] if paint else [0],
                    robot_base_frame=spec["base"],live_dynamics_passed=True,conveyor_mm_s=30.,
                    interpolation="QUINTIC_HERMITE_Q_V_A",spray_state_semantics="FOLLOWING_INTERVAL",
                    approach_and_final_stop_validated=False,multi_robot_collisions_validated=False,
                    validation_scope="PAINT_AND_TRANSFER_SIMULATION",sampled_collision_validation_only=True,
                    joint_velocity_rad_s=[[0.]*6]*len(g["time_s"]),
                    joint_acceleration_rad_s2=[[0.]*6]*len(g["time_s"]))
                phases.append(g)
            from core.trajectory_5 import build_at5_payload
            original=path.read_bytes()
            check_export(build_at5_payload(phases,"robot1",source))
            path.write_bytes(original)
            groups[0]["integrated_f6_phases"]=phases
            def read():
                companion.write_text(json.dumps(groups))
                return load_track(path,"robot1",spec,30.,fx.base,fx.bases,product=np.eye(4))
            track=read()
            self.assertEqual([g.name for g in track.groups if g.paint],list(ids))
            self.assertTrue(track.sample(.015)[2])
            self.assertFalse(track.sample(.045)[2])
            phases[1]["joint_velocity_rad_s"][0][0]=30.
            with self.assertRaises(ValueError):read()
            phases[1]["joint_velocity_rad_s"][0][0]=0.
            phases[2]["poses"][0][0]+=1.
            with self.assertRaises(ValueError):read()
