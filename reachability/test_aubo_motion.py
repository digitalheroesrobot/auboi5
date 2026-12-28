"""Six-axis offline regressions; no ROS simulation or physical execution."""
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from Painting_Timing import clean_positions, retime_transfer_exact, PlanRejected, validate_bounds
from AT4_Planner import prepare, schedule_paint_only, export_csv
from AT5_Planner import build_schedule, export_schedule
from Compute_Backend import get_backend, optimizer_fk_batch
from Axial_IK import AxialIK
from Joint_Dimensions import joint_count


NAMES=["shoulder_joint","upperArm_joint","foreArm_joint","wrist1_joint","wrist2_joint","wrist3_joint"]
CONTEXT=dict(joints=NAMES,base="base_link",tip="sprayer_tcp",group="manipulator_i5",sha256="a"*64)


class Linear:
    lower=np.full(6,-3.);upper=np.full(6,3.);names=NAMES
    def fk(self,q):
        return np.asarray(q[:3]),np.eye(3),np.eye(3,6),np.zeros((3,6))


def environment(station):
    return dict(AUBO_ANALYSIS_STATION=station,AUBO_MOTION_CONTEXT=json.dumps(CONTEXT),
                ROS_DOMAIN_ID="85",ROS_LOCALHOST_ONLY="1")


def group(gid,x):
    q=np.zeros((16,6));q[:,0]=np.linspace(0.,.06,len(q));q[:,1]=gid*.01;q[:,2]=.2
    poses=np.c_[q[:,:3],np.tile([0.,0.,0.,1.],(len(q),1))]
    speed=60.;duration=1.
    source=[dict(nozzle_point_product=p[:3],quaternion_product_xyzw=p[3:],
        surface_point_product=p[:3]+[0,0,.05],_atx_target_speed_mm_s=speed,
        _atx_end_x_m=x+.03*duration,_atx_window_s=duration,_atx_painting_time_s=duration) for p in poses]
    section=dict(poses=poses,source_rows=list(range(1,len(q)+1)),section=1,internal_bore=False,
        painting_speed_mm_s=speed,segments=[dict(kind="paint",positions=q)])
    return dict(group_id=gid,selected_x_m=x,validated_job=dict(
        source_records=source,approved_tilt_deg=10.,robot_product_transform=np.eye(4),
        plan=dict(world_x_m=x,sections=[section],at2_speed_range_mm_s=[speed,speed])))


class AuboMotionTests(unittest.TestCase):
    def test_isolated_joint_width_and_retime(self):
        m=Linear();v=np.full(6,2.);a=np.full(6,10.);j=np.full(6,100.)
        for station in ("robot1","robot2","robot3"):
            with patch.dict(os.environ,environment(station)):
                self.assertEqual(joint_count(),6)
                with self.assertRaises(PlanRejected):clean_positions(np.zeros((2,7)))
                q=np.zeros((3,6));q[:,0]=[0.,.05,.1]
                plan=retime_transfer_exact(q,m,v,a,jerk=j)
                validate_bounds(plan["spline"],m.lower,m.upper,v,a,j)
                self.assertEqual(plan["spline"](0).shape,(6,))
        self.assertEqual(joint_count(),7)

    def test_six_axis_moving_paint_and_transfer_exports(self):
        from core.trajectory_4 import build_at4_export_payload
        from core.trajectory_5 import load_at5_groups,build_at5_payload
        m=Linear();limits=(np.full(6,2.),np.full(6,10.),np.full(6,np.inf))
        settings=dict(conveyor=.03,current_x=.4,axis=[1.,0.,0.],x_min=.4,x_max=2.,
                      resolution=.005,paint_speed=.35,nominal_mm=50.,scale=1.)
        def ik(model,p,r,seed):
            q=seed.copy();q[:3]=p;return q
        # Give the synthetic export fixture a deterministic three-station
        # workplace certificate. Never depend on the developer's local
        # world_robot_settings.json or its migration state in a unit test.
        from core.aubo_workplace import signature as workplace_signature
        bases={}
        for index,name in enumerate(("robot1","robot2","robot3")):
            base=np.eye(4);base[0,3]=float(index)
            bases[name]=base
        for station in ("robot1","robot2","robot3"):
            with self.subTest(station=station),patch.dict(os.environ,environment(station)),tempfile.TemporaryDirectory() as d:
                groups=[group(1,.4),group(2,.52)]
                prepared=prepare(groups,m,limits,settings,lambda:None)
                checked=[]
                phases,selected=schedule_paint_only(prepared,m,limits,settings,
                    lambda x,q:checked.append((x,q.copy())) is None,ik=ik)
                self.assertTrue(checked)
                report=[]
                for start,plan,item in phases:
                    report.append(dict(phase="PAINT",group=item["group"],stroke=item["stroke"],
                        start_s=start,end_s=start+plan["duration"],start_x_m=.4+.03*start,
                        end_x_m=.4+.03*(start+plan["duration"]),target_mm_s=item["speed"]*1000,
                        validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True,
                        robot_model_sha256=CONTEXT["sha256"],model_signature="fixture",joint_names=NAMES,
                        workplace_sha256=workplace_signature(station,bases[station],bases)))
                root=Path(d);diagnostic=root/"diagnostic.csv";export_csv(diagnostic,phases,m,selected)
                context=(NAMES,CONTEXT["sha256"])
                with patch("core.aubo_motion.export_identity",return_value=context), \
                     patch("core.aubo_workplace.saved_bases",return_value=bases):
                    payload=build_at4_export_payload(dict(phases=report,csv=diagnostic.read_bytes(),robot_name=station))
                    path=root/"paint.csv";path.write_bytes(payload[0]);Path(str(path)+".joints.json").write_bytes(payload[1])
                    source=load_at5_groups([path],30.,station)
                    result=build_schedule(source,settings,m,limits,lambda x,q:True)
                    exported=export_schedule(result,m,settings,station)
                    # Mirror AT5_Simulation's post-export identity envelope.
                    for phase in exported:
                        phase.update(robot_model_sha256=CONTEXT["sha256"],model_signature="fixture",
                                     workplace_sha256=workplace_signature(station,bases[station],bases))
                    complete=build_at5_payload(exported,station,source)
                    self.assertEqual(complete["transfers"],1)
                    self.assertTrue(all(len(q)==6 for p in exported for q in p["joints"]))
                    self.assertEqual(exported[0]["joints"],source[0]["joints"])
                    self.assertEqual(exported[2]["joints"],source[1]["joints"])
                    self.assertTrue(all(not on for on in exported[1]["spray_on"]))
                    rows=list(csv.DictReader(io.StringIO(complete["csv"].decode())))
                    self.assertEqual(len(rows),complete["samples"])
                    with self.assertRaises(ValueError):
                        with patch("core.aubo_motion.export_identity",return_value=(NAMES,"b"*64)):
                            load_at5_groups([path],30.,station)

    def test_six_axis_fk_batch_actual_vendor_model(self):
        dir=os.getenv("AUBO_TEST_MODEL_DIR")
        if not dir:self.skipTest("Set AUBO_TEST_MODEL_DIR to pinned vendor fixture")
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp,DEFAULT_TCP
        root=Path(dir)
        bare=prepare_model((root/"model.urdf").read_text(),(root/"model.srdf").read_text())
        m=prepare_model(*attach_tcp(bare,DEFAULT_TCP))
        model=AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])
        q=np.tile(model.center,(20,1))
        p,rot,jp,jr=optimizer_fk_batch(model,q,get_backend("cpu"),full_orientation=True)
        self.assertEqual(jp.shape,(20,3,6));self.assertEqual(jr.shape,(20,9,6))
        np.testing.assert_allclose(jp[0],model.fk(q[0])[2],atol=1e-10)


if __name__=="__main__":unittest.main()
