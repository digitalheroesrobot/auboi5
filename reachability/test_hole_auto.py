"""F6 Hole regression with the actual CAD guide and a synthetic AUBO chain."""
import ast
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from test_standard_special_patterns import bore_mesh,PROFILE
from test_d1_vertical import fixture,Scene,AxialIK
from core.hole_auto import analyse,hole_curve,sample_holes,save_inspection
from core.flange_auto import schedules
from core.side_motion import conveyor
from core.side_validation import clearance,gun_test,kinematics
from core.fast_paint_coverage import VTKSurface
from core.side_replay import job
from core.aubo_workplace import signature,STATIONS
from core.trajectory_4 import at4_source_records
from auboi5_painting_moveit.tcp import model_identity
from AT4_Planner import prepare,schedule_paint_only,PlanRejected


class HoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v,cls.f,cls.labels=bore_mesh(radius=42.,depth=100.)
        cls.pose=np.eye(4)
        cls.pose[:3,3]=[.1,.45,.25]
        cls.base=np.eye(4)
        cls.base[0,3]=.9
        cls.motion=dict(workspace_x_min_m=0.,workspace_x_max_m=2.,workspace_conveyor_speed_mm_s=30.)
        cls.config=cls.motion,80.,250.
        cls.results=[]
        for sign in (1,-1):
            view=dict(position_mm=[0.,0.,500.*sign],direction=[0.,0.,-sign],parallel=False)
            with patch("core.aubo_preview.load_model",side_effect=OSError("offline")):
                cls.results.append(analyse(cls.v,cls.f,cls.labels,cls.labels==1,{1},{1:"hole"},
                    PROFILE,5.,Event(),lambda _:None,product=cls.pose,robot_base=cls.base,
                    vertical_config=cls.config,robot_name="robot1",entry_views={1:view}))

    def test_atxx_hole_product_mean(self):
        curve=hole_curve(self.results[0]["holes"])
        config=dict(self.motion,atxx_descending=True),150.,350.
        # Isolate clock generation from robot feasibility.
        with patch("core.flange_auto.ranked",return_value=[(None,[1.])]), \
             patch("core.flange_auto.spline_bounds",return_value=(None,dict(position_ok=True,dynamics_ok=True))):
            path=next(schedules(curve,self.pose,self.base,config,None,None,
                                lambda:None,lambda _:None,hole=True))
        length=np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1).sum()
        self.assertAlmostEqual(length/np.ptp(path["time_s"]),150.,places=6)
        self.assertTrue(path["spray_on"].all())

    def test_both_views_and_inspection(self):
        for data,z in zip(self.results,[100.,0.]):
            self.assertNotIn("at4",data)
            self.assertEqual(data["reason"],"offline")
            self.assertFalse(data["coverage_evaluated"])
            g=data["holes"][0]
            self.assertAlmostEqual(g["entrance_mm"][2],z)
            t,p,r=sample_holes(hole_curve([g]),np.eye(4),8.)
            err,ids=cKDTree(p).query(g["nozzle_mm"])
            self.assertLess(max(err),1e-8)
            # Repeated seam and centre positions use the same spray direction.
            np.testing.assert_allclose(r[ids,:,2],g["direction"],atol=1e-9)
            ring=np.asarray(g["phases"])=="ring"
            np.testing.assert_allclose((p[ids[ring]]-g["entrance_mm"])@g["axis"],25.)
            np.testing.assert_allclose(r[ids[ring],:,2]@g["axis"],np.cos(np.deg2rad(10.)))
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"hole.npz"
                path=save_inspection(path,dict(vertices=self.v,faces=self.f,product=self.pose),data)
                self.assertEqual(path.name,"hole_failed.npz")
                with np.load(path,allow_pickle=False) as saved:
                    self.assertFalse(json.loads(str(saved["hole_json"]))["executable"])

    def test_two_holes_preserve_guide_order(self):
        g=self.results[0]["holes"][0]
        second=dict(g,nozzle_mm=g["nozzle_mm"]+[140.,0,0])
        t,p,r=sample_holes(hole_curve([g,second]),np.eye(4),20.)
        np.testing.assert_allclose(p[[0,-1]],[g["nozzle_mm"][0],second["nozzle_mm"][-1]])
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertLessEqual(max(np.diff(t)),.010000001)
        self.assertGreater(p[:,2].max(),100.)
        with self.assertRaises(ValueError):
            hole_curve([dict(g,spray_on=[False])])

    def test_moving_hole_at4(self):
        with patch("test_d1_vertical.AxialIK",wraps=AxialIK) as ctor:
            model=fixture()
        xml,root,tip,_=ctor.call_args.args
        spec=dict(Scene.model,urdf=xml,base=root,tip=tip,srdf="")
        bases={s:self.base for s in STATIONS}
        limits=(np.full(6,2.5),np.full(6,3.))
        g=self.results[0]["holes"][0]
        path=next(schedules(hole_curve([g]),self.pose,self.base,self.config,model,limits,
                            lambda:None,lambda _:None,hole=True))
        path["hole_guide"]=True
        self.assertEqual(conveyor(path,self.pose,self.motion),30.)
        surface=VTKSurface(self.v,self.f,PROFILE,1.,solid_gun=True,
            envelope_padding_mm=g["gun_clearance_mm"]+g["interpolation_margin_mm"])
        clearance(path,self.pose,surface,lambda:None)
        self.assertFalse(gun_test(path,self.pose,surface,lambda:None).any())
        self.assertTrue(path["spray_on"].all())
        self.assertNotIn("spray_mm",path)
        sol=kinematics(dict(path,joint_limits=limits),self.base,model,lambda:None,lambda _:None)
        report=dict(sol,passed=True,scene="CLEAR_AT_SAMPLES",conveyor_mm_s=30.,
            stages={f"6-{i}":True for i in range(1,9)},at2_passed=True,at3_samples=2*len(path["time_s"])-1,
            robot_model_sha256=model_identity(spec),workplace_sha256=signature("robot1",self.base,bases))
        args=spec,"robot1",self.base,bases,self.pose,self.motion,250.
        with self.assertRaises(ValueError):
            job(path,dict(report,at3_samples=0),*args)
        group,_,settings=job(path,report,*args)
        handoff=group["validated_job"]
        handoff["source_records"]=at4_source_records(handoff["source_records"])
        bounds=[*limits,np.full(6,np.inf)]
        with patch("AT4_Planner.aubo_context",return_value={"station":"robot1"}):
            prepared=prepare([group],model,bounds,settings,lambda:None)
        phases,selected=schedule_paint_only(prepared,model,bounds,settings,lambda x,q:True)
        self.assertEqual(len(phases),1)
        from AT4_Planner import export_csv
        from core.trajectory_4 import build_at4_export_payload
        from core.side_replay import prepare as finish
        with tempfile.TemporaryDirectory() as directory, \
             patch("AT4_Planner.joint_count",return_value=6), \
             patch("core.aubo_workplace.saved_bases",return_value=bases), \
             patch("core.aubo_motion.export_identity",return_value=(list(spec["joints"]),model_identity(spec))):
            raw=Path(directory)/"result.csv"
            export_csv(raw,phases,model,selected)
            plan=handoff["plan"]
            x=path["origin_x_mm"]/1000
            phase=dict(phase="PAINT",group=1,stroke=1,start_s=0.,end_s=np.ptp(path["time_s"]),
                       start_x_m=x[0],end_x_m=x[-1],target_mm_s=phases[0][2]["speed"]*1000,
                       validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True,
                       **{k:plan[k] for k in ("robot_model_sha256","joint_names","model_signature","workplace_sha256")})
            output=dict(phases=[phase],csv=raw.read_bytes(),robot_name="robot1")
            output["_export_payload"]=build_at4_export_payload(output)
            with patch("core.side_replay.run_at4",return_value=output):
                done=finish(path,report,*args,self.v,self.f,surface,Event(),lambda:None,lambda _:None)
            self.assertIn("Duration",done["paint_summary"])
            from core.trajectory_dataset import load_example
            report["stages"]["6-9"]=True
            archive=save_inspection(Path(directory)/"hole.npz",
                dict(vertices=self.v,faces=self.f,product=self.pose,robot_base=self.base,
                     robot="robot1",vertical_config=self.config,labels=self.labels,allowed=self.labels==1),
                dict(holes=[g],trajectory=path,six=report,at4=done))
            example=load_example(archive,require_joints=True)
            final=json.loads(output["_export_payload"][1])[0]
            self.assertEqual(example["ml_sample_source"].item(),"AT4")
            np.testing.assert_allclose(example["ml_joints_rad"],final["joints"])
            np.testing.assert_allclose(example["ml_time_s"],final["time_s"])
            self.assertFalse(json.loads(output["_export_payload"][1])[0]["executable"])

    def test_contact_retries_verified_smaller_radius(self):
        view=self.results[0]["entry_views"]
        radii=[]
        def inspect(data,routes,*args):
            g=routes[0]
            radii.append(g["radius_mm"])
            np.testing.assert_allclose(g["entrance_mm"],self.results[0]["holes"][0]["entrance_mm"])
            self.assertEqual((g["depth_mm"],g["tilt_from_bore_axis_deg"]),(25.,10.))
            data["trajectory"]=dict(orbit_owner=np.array([1]))
            data["six"]=dict(scene="BLOCKED_BY_CAD",gun_collision=[len(radii)==1])
            return data
        with patch("core.flange_auto._inspect",inspect):
            result=analyse(self.v,self.f,self.labels,self.labels==1,{1},{1:"hole"},PROFILE,5.,
                Event(),lambda _:None,product=self.pose,robot_base=self.base,
                vertical_config=self.config,robot_name="robot1",entry_views=view)
        self.assertEqual(len(radii),2)
        self.assertAlmostEqual(radii[0]-radii[1],.05)
        self.assertEqual(result["radius_history"][0]["surface_id"],1)

    def test_fixed_and_moving_contacts(self):
        from core.hole_auto import blocked_orbits
        path=dict(orbit_owner=[-1,20,20,-1,41,41,-1])
        self.assertEqual(blocked_orbits(path,dict(gun_intervals=[4])),{41})
        self.assertEqual(blocked_orbits(path,dict(gun_collision=[0,1,0,0,0,0,0])),{20})
        self.assertFalse(blocked_orbits(path,dict(gun_intervals=[0,1])))

    def test_hole_result_dialog_imports_all_tab_widgets(self):
        source = (Path(__file__).resolve().parents[1] /
                  "aubo-painting-robot" / "ui" / "side_scope.py").read_text()
        module = ast.parse(source)
        imported = {
            alias.name
            for node in module.body
            if isinstance(node, ast.ImportFrom) and node.module == "PySide6.QtWidgets"
            for alias in node.names
        }
        used = {
            node.id for node in ast.walk(module)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        for name in ("QTabWidget", "QPlainTextEdit"):
            self.assertIn(name, imported, f"{name} must be imported by the F6 result dialog")
            self.assertIn(name, used, f"{name} is required by the F6 result dialog")
