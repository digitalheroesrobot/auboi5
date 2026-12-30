"""Round trips of simulation examples and original inspection records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core import f6_station, flange_auto, hole_auto
from core.atxx_saved import read_path, clock_conflicts
from core.side_seed import read_seed
from core.trajectory_dataset import load_example, station_fields, training_pair
from core.trajectory_export_naming import save_side_inspection


class Dataset(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        motion = dict(workspace_x_min_m=.1,workspace_x_max_m=.6,workspace_conveyor_speed_mm_s=30.)
        frame = np.eye(4)
        frame[:3,:3] = Rotation.from_euler("z",90,degrees=True).as_matrix()
        frame[:3,3] = [.1,.2,.3]
        self.ctx = dict(robot="robot1",vertices=np.eye(3),faces=np.array([[0,1,2]]),
                        product=frame,robot_base=np.eye(4),bases={"robot1":np.eye(4)},
                        labels=np.array([3]),profile=dict(spray_cone_angle_deg=70.),
                        vertical_config=(motion,100.,350.),allowed=np.array([True]),selected=[3])
        self.raw = dict(met=True,spray_on=[True,True],transfer=[False,False],
                        time_s=[4.,4.01],origin_x_mm=[120.,120.3],
                        world_mm=[[120.,200,300],[120.3,201,300]],display_mm=[[100,200,300],[100,201,300]],
                        world_quat_xyzw=[[0,0,0,1],[0,0,0,-1]])
        self.data = dict(trajectory=self.raw,at4={"paint_summary":"ok"},selected_surface_ids=[3],
                         six=dict(passed=True,stages={f"6-{i}":True for i in range(1,10)},
                                  joints_rad=np.zeros((2,6))),
                         coverage_surface_mm=np.eye(3),coverage_face_ids=[0]*3,
                         coverage_weights_mm2=np.ones(3),coverage_owner_index=[0]*3)

    def test_all_inspection_types(self):
        side = dict(self.data,cycle=dict(cone_deg=70.,mask=[True]),points_mm=np.zeros((1,3)),
                    face_ids=[0],visible=[True],classes=[0],weights_mm2=[2.],eligible=[True],
                    side_sign=1,auto=dict(covered=[True],excluded=np.zeros(1,bool),settings={}),
                    multi=dict(owner=[1]))
        ids = set()
        for kind,number,save,data in [
                ("visible_side",4,save_side_inspection,side),
                ("hole",2,hole_auto.save_inspection,dict(self.data,holes=[dict(surface_id=3)])),
                ("large_opening",3,flange_auto.save_inspection,dict(self.data,open_orbit=True,entrance_label=3)),
                ("flange",1,flange_auto.save_inspection,self.data)]:
            path = save(self.root/(kind+".npz"),self.ctx,data)
            with np.load(path,allow_pickle=False) as z:
                self.assertEqual(json.loads(z["trajectory_json"].item()),self.raw)
                for k in z.files:
                    self.assertFalse(z[k].dtype.hasobject)
            a = load_example(path,require_joints=True)
            ids.add(a["ml_mesh_id"].item())
            np.testing.assert_array_equal(a["ml_face_method"],[number])
            np.testing.assert_allclose(a["ml_product_mm"],[[0,0,0],[1,0,0]],atol=1e-10)
            np.testing.assert_allclose(*a["ml_product_quat_xyzw"])
            self.assertFalse(a["ml_condition_known"][-1])
            loaded = read_path(path,kind,self.ctx,self.ctx["allowed"],{3})
            np.testing.assert_allclose(loaded["world_mm"],self.raw["world_mm"])
            self.assertEqual(clock_conflicts({kind:path}),"")
            if kind=="visible_side":
                self.assertIn("_preview",read_seed(path)[1])
        self.assertEqual(len(ids),1)

    def test_unverified_orbit_can_be_rechecked_but_is_not_a_positive_example(self):
        data = dict(self.data,open_orbit=True,entrance_label=3,coverage_verified=False)
        path = flange_auto.save_inspection(self.root/"orbit.npz",self.ctx,data)
        with self.assertRaisesRegex(ValueError,"Unverified opening"):
            load_example(path)
        self.assertTrue(load_example(path,include_failed=True)["ml_motion_validated"])
        read_path(path,"large_opening",self.ctx,None,{3})

    def test_failed_and_corrupt(self):
        data = dict(self.data,six=dict(passed=False),trajectory=None)
        path = hole_auto.save_inspection(self.root/"hole.npz",self.ctx,data)
        self.assertTrue(path.name.endswith("_failed.npz"))
        with self.assertRaises(ValueError):
            load_example(path)
        self.assertFalse(load_example(path,include_failed=True)["ml_validated"])
        with patch("numpy.savez_compressed",side_effect=OSError("disk full")),self.assertRaises(OSError):
            hole_auto.save_inspection(self.root/"hole.npz",self.ctx,data)
        self.assertEqual(list(self.root.iterdir()),[path])
        path = flange_auto.save_inspection(self.root/"f.npz",self.ctx,self.data)
        with np.load(path,allow_pickle=False) as z:
            fields = dict(z)
        fields["ml_time_s"][1] += .1
        np.savez(path,**fields)
        with self.assertRaisesRegex(ValueError,"disagree"):
            read_path(path,"flange",self.ctx,None,{3})

    def test_at5_final_phases_preserve_at4_sources(self):
        work = dict(hole=({3},{}),flange=({8},{}))
        plan = [dict(method=k,key=k) for k in work]
        for k in work:
            (self.root/(k+".summary")).write_text("{}")
            (self.root/(k+".analysis")).write_bytes(b"original")
        groups = []
        for i,ts in enumerate(([0,.01],[.02],[.03,.04])):
            zeros = np.zeros((len(ts),6)).tolist()
            groups.append(dict(time_s=ts,world_x_m=[.12+.03*t for t in ts],
                               poses=[[.12+.03*t,.2,.3,0,0,0,1] for t in ts],
                               joints=zeros,joint_velocity_rad_s=zeros,joint_acceleration_rad_s2=zeros,
                               spray_on=[0] if i==1 else [1,0],joint_names=list("abcdef")))
        transfers = dict(joints=json.dumps(groups).encode(),csv=b"final")
        pair = dict(groups=[groups[0],groups[2]],positions=[.12,.1203,.1209,.1212],
                    times=[0,.01,.03,.04],by_group={"2":None,"1":None},
                    rows=[dict(group_id=i,x=0,y=0,z=0,qx=0,qy=0,qz=0,qw=1) for i in [2,2,1,1]])
        (self.root/"robot1.csv").write_bytes(transfers["csv"])
        (self.root/"robot1.csv.joints.json").write_bytes(transfers["joints"])
        f6_station.archive(self.ctx,"robot1",self.ctx["allowed"],work,{},[],plan,pair,
                           transfers,self.root,self.root)
        path = self.root/"robot1.npz"
        with np.load(path,allow_pickle=False) as z:
            np.testing.assert_equal(z["time_s"],pair["times"])
            self.assertEqual(z["output_csv_joints_json"].tobytes(),transfers["joints"])
            self.assertEqual(z["hole_analysis_csv"].tobytes(),b"original")
            paint = station_fields(self.ctx,"robot1",self.ctx["allowed"],work,z)
            np.testing.assert_equal(paint["ml_interval_spray_on"],[True,False,True,False])
        a = load_example(path,require_joints=True)
        inputs, labels, meta = training_pair(path,joints=True)
        self.assertEqual(meta["ml_sample_source"].item(),"AT5")
        self.assertNotIn("ml_time_s",inputs)
        self.assertNotIn("ml_joints_rad",inputs)
        self.assertEqual(labels["ml_joints_rad"].shape,(5,6))
        np.testing.assert_equal(a["ml_method"],[2,2,0,1,1])
        np.testing.assert_equal(a["ml_phase"],[1,1,2,3,3])
        np.testing.assert_equal(a["ml_interval_spray_on"],[True,False,False,True,False])
        np.testing.assert_allclose(a["ml_product_mm"],0,atol=1e-9)
        self.assertEqual(a["ml_joint_velocity_rad_s"].shape,(5,6))
