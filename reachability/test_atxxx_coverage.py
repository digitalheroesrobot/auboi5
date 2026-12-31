"""Exercise the actual ATXX schema, conveyor compensation and VTK visibility."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from core.atxxx import analyse, ROBOTS, CoverageCancelled
from core.trajectory_dataset import station_fields


class ThreeStations(TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.paths=[Path(folder.name)/(r+".npz") for r in ROBOTS]
        # Four equal targets. The last target has no owner. A fifth, non-target
        # triangle can be placed above the first to block the spray.
        self.v=np.array([np.array([[-1.,-1,0],[1,-1,0],[0,2,0]])+[x,0,0]
                         for x in (0,30,60,90,150)]).reshape(-1,3)
        self.f=np.arange(15).reshape(-1,3)
        self.target=np.array([1,1,1,1,0],bool)
        self.labels=np.arange(5)
        self.cancel=Event()
        self.write()

    def write(self):
        for i,starts in enumerate(((0,30),(30,60),(30,60))):
            base=np.eye(4)
            base[0,3]=i*.2
            ctx=dict(vertices=self.v,faces=self.f,labels=self.labels,product=np.eye(4),
                     bases={ROBOTS[i]:base},profile=dict(standoff_mm=20.,spray_cone_angle_deg=28.))
            data=dict(joint_names=list("abcdef"))
            phases=[]
            for j,x in enumerate((starts[0],90,starts[1])):
                t=np.array([j,j+.5],float)
                world_x=.03*t
                pose=np.c_[world_x+x/1000-base[0,3],np.tile([0.,.01,1,0,0,0],(2,1))]
                q=np.zeros((2,6)).tolist()
                phases.append(dict(time_s=t.tolist(),world_x_m=world_x.tolist(),poses=pose.tolist(),
                    joints=q,spray_on=[int(j!=1),0],joint_velocity_rad_s=q,joint_acceleration_rad_s2=q))
            assigned=np.arange(5)==i
            fields=station_fields(ctx,ROBOTS[i],assigned,{"hole":({i},{})},data,
                plan=[dict(method="hole"),dict(method="flange")],
                transfers={"joints":json.dumps(phases)})
            np.savez(self.paths[i],robot=ROBOTS[i],vertices_mm=self.v,faces=self.f,**fields)

    def run_analysis(self,**kwargs):
        return analyse(self.paths[::-1],self.v,self.f,self.target,self.labels,
                       self.cancel,lambda _:None,**kwargs)

    def test_combinations_and_off_transfer(self):
        out=self.run_analysis(step=.9)
        np.testing.assert_allclose(out["by_mask"],[3,3,0,0,0,0,3,3])
        self.assertAlmostEqual(out["area"].sum(),12.)
        self.assertIsNone(out["film"])
        for label,code in enumerate((1,7,6,0)):
            self.assertTrue(np.all(out["bits"][out["labels"]==label]==code))

    def test_estimated_thickness_adds_across_robots(self):
        out=self.run_analysis(process={})
        film=out["film"]
        self.assertGreater(film[0],0.)
        np.testing.assert_allclose(film,film[0]*np.array([1,3,2,0]),rtol=1e-6)

    def test_unassigned_geometry_occludes(self):
        self.v[-3:]=self.v[:3]+[0,0,5]
        self.write()
        self.assertAlmostEqual(self.run_analysis()["by_mask"][0],6.)

    def test_reject_wrong_product_or_duplicate(self):
        self.paths[0]=self.paths[1]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.run_analysis()
        self.v[0,0]+=1
        with self.assertRaisesRegex(ValueError,"CAD"):
            self.run_analysis()

    def test_unverified_opening_is_not_motion_failure(self):
        with np.load(self.paths[1]) as z:
            data=dict(z)
        data.update(ml_validated=False,ml_joint_validated=False,ml_reason="Unverified opening coverage",
                    schedule_json=json.dumps([dict(method="large_opening",unverified_openings=[27])]))
        np.savez(self.paths[1],**data)
        result=self.run_analysis()
        self.assertIn("robot2 · Surface 27",result["warnings"][0])
        np.testing.assert_allclose(result["by_mask"],[3,3,0,0,0,0,3,3])
        data["ml_motion_validated"]=False
        np.savez(self.paths[1],**data)
        with self.assertRaisesRegex(ValueError,"motion validation"):
            self.run_analysis()
        data.update(ml_motion_validated=True,ml_reason="Other failure")
        np.savez(self.paths[1],**data)
        with self.assertRaisesRegex(ValueError,"Other failure"):
            self.run_analysis()

    def test_segment_classification_and_no_circular_omissions(self):
        out=self.run_analysis(process={"target_dry_film_thickness_um":.01})
        tracks=out["tracks"]
        for track in tracks:
            self.assertEqual([(s["start"],s["end"]) for s in track["segments"]],[(0,1),(2,3)])
        self.assertEqual([[s["status"] for s in t["segments"]] for t in tracks],
                         [["Keep","Candidate"],["Overlap","Candidate"],["Overlap","Overlap"]])
        self.assertEqual(tracks[0]["segments"][1]["shared"],3.)
        for process in (None,{"target_dry_film_thickness_um":2000.,"fluid_flow_ml_min":.01}):
            result=self.run_analysis(process=process)
            self.assertFalse(any(s["status"]=="Candidate" for t in result["tracks"] for s in t["segments"]))

    def test_partial_and_unknown_footprints(self):
        from core.atxxx import _classify
        segments=[dict(start=0,cells=np.asarray(ids,int)) for ids in ([0,1],[1],[],[1,2])]
        track=dict(segments=segments,method=[3],uncertain=True)
        _classify([track],np.array([1,3,3]),np.array([2.,3.,4.]),
                  np.full((3,3),100.),50.,lambda:None)
        self.assertEqual([s["status"] for s in segments],["Overlap","Overlap","No hit","Overlap"])
        self.assertEqual(segments[0]["shared"],3.)
        self.assertEqual(segments[0]["area"],5.)

    def prepare_preview(self, blocked=False):
        if blocked:
            # Cover angled rays too. A same-size blocker can now be bypassed.
            self.v[-3:]=(self.v[9:12]-[90,0,0])*10+[90,0,5]
            self.write()
        for i,path in enumerate(self.paths):
            with np.load(path) as z:
                data=dict(z)
            base=np.eye(4)
            base[:3,3]=[.94+.2*i,.64,.8]
            frame=np.eye(4)
            frame[:3,3]=[.94,.15,1.]
            data.update(product=frame,ml_robot_base=base,ml_origin_x_mm=data['ml_origin_x_mm']+890)
            data['ml_conditions'][:5]=[30.,100.,350.,0.,5.1]
            data['ml_condition_known'][:5]=True
            np.savez(path,**data)

    def test_regions_and_missing_context(self):
        from core.atxxx_compensation import regions
        tri=self.v[self.f]
        tiles=np.array([tri[0],tri[0][::-1],tri[1],tri[1],tri[2]])
        groups=regions(tiles,np.array([1,1,1,2,1]),np.array([0,0,0,0,2]),np.ones(5))
        self.assertEqual(sorted(map(len,groups)),[1,1,2])
        result=self.run_analysis(compensate=True,step=.9)
        preview=result["compensation"]
        self.assertEqual(set(preview["unavailable"]),set(ROBOTS))
        self.assertEqual(len(preview["regions"]),1)
        self.assertAlmostEqual(preview["regions"][0]["residual_mm2"],3.)
        np.testing.assert_array_equal(result["bits"],preview["before_bits"])

    def test_compensation(self):
        self.prepare_preview()
        original=[path.read_bytes() for path in self.paths]
        result=self.run_analysis(compensate=True,process={"target_dry_film_thickness_um":24.})
        preview=result["compensation"]
        self.assertEqual(preview["regions"][0]["attempts"][0]["accessible"],list(ROBOTS))
        self.assertEqual(len(preview["passes"]),1)
        proposal=preview["passes"][0]
        self.assertFalse(proposal["motion_validated"])
        self.assertEqual(proposal["robot"],"robot2")
        self.assertEqual(proposal["joints_rad"].shape,(len(proposal["time"]),6))
        self.assertTrue(np.all(np.diff(proposal["time"])>0))
        np.testing.assert_array_equal(preview["before_bits"],[1,7,6,0])
        np.testing.assert_array_equal(result["bits"],[1,7,6,2])
        self.assertEqual(preview["before_film"][-1],0.)
        self.assertGreater(result["film"][-1],0.)
        self.assertAlmostEqual(result["by_mask"].sum(),12.)
        self.assertEqual(original,[path.read_bytes() for path in self.paths])

    def test_thin_film_reaim_and_stop(self):
        self.prepare_preview()
        result=self.run_analysis(compensate=True,process={})
        preview=result["compensation"]
        self.assertEqual(len(preview["passes"]),2)
        self.assertGreaterEqual(result["film"][-1],50.)
        self.assertEqual(preview["after_deficit"],0.)
        self.assertEqual(preview["before_deficit"],3.)

    def test_internal_windows(self):
        from core.atxxx_compensation import _starts
        starts=list(_starts([(0,100),(220,300)],0,300,30,1))
        self.assertTrue(starts)
        self.assertTrue(all(115<=start<=175 for start in starts))

    def test_continuous_raster_on_wide_target(self):
        from core.atxxx_compensation import _raster,_sweep
        points=np.array([[x,y,0.] for x in range(0,181,5) for y in range(0,61,5)])
        rows=_raster(np.arange(len(points)),points,np.tile([0.,0.,1.],(len(points),1)),
                     np.ones(len(points)),25.)
        trajectory,duration=_sweep(rows,100.)
        self.assertGreaterEqual(len(rows),3)
        self.assertGreater(np.ptp(trajectory[:,0]),100.)
        self.assertGreater(np.ptp(trajectory[:,1]),25.)
        self.assertLessEqual(duration/(len(trajectory)-1),.010000001)
        self.assertLessEqual(np.linalg.norm(np.diff(trajectory,axis=0),axis=1).max(),1.00001)

    def test_final_coverage_uses_merged_replay(self):
        from core.atxxx_merge import publish
        self.prepare_preview()
        data=self.run_analysis(compensate=True,process={"target_dry_film_thickness_um":24.})
        preview=data["compensation"]
        proposal,=preview["passes"]
        mock_result=dict(replayed=[data["tracks"][1],proposal],csv=b"csv",joints=b"[]",
                         duration_s=1.,transfers=1)
        with TemporaryDirectory() as folder, patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.atxxx_merge._merge_station",return_value=mock_result):
            dest=publish(data,self.v,self.f,folder,self.cancel,lambda _:None)
            self.assertTrue((dest/"robot2.csv.joints.json").exists())
            with np.load(dest/"combined_coverage.npz") as replay:
                np.testing.assert_array_equal(replay["bits"],data["bits"])
                np.testing.assert_allclose(replay["dry_film_um"],data["film"])
                self.assertFalse(replay["executable"].item())

    def test_thin_only_region(self):
        from core.atxxx_compensation import preview
        bits=np.ones(4,np.uint8)
        film=np.array([22.,24.,25.,26.])
        tri=self.v[self.f[:4]]
        runs={r:({}, {}) for r in ROBOTS}
        report=preview(self.v,self.f,runs,tri,self.labels[:4],tri.mean(axis=1),
                       np.tile([0,0,1.],(4,1)),np.full(4,3.),bits,film,None,lambda:None,lambda _:None,24.)
        self.assertEqual(len(report["regions"]),1)
        self.assertEqual(report["regions"][0]["cells"].tolist(),[0])

    def test_merge_rollback(self):
        from core.atxxx_merge import publish
        data=dict(compensation=dict(passes=[dict(robot=r) for r in ROBOTS],
                  sources={r:({}, {}) for r in ROBOTS}),warnings=[])
        mock_result=dict(replayed=[],csv=b"csv",joints=b"[]",duration_s=1.,transfers=1)
        with TemporaryDirectory() as folder, patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.atxxx_merge._merge_station",side_effect=[mock_result,ValueError("AT5 rejected")]):
            with self.assertRaisesRegex(ValueError,"AT5 rejected"):
                publish(data,self.v,self.f,folder,self.cancel,print)
            self.assertEqual(list(Path(folder).iterdir()),[])

    def test_unreachable_nearest_robot(self):
        self.prepare_preview()
        path=self.paths[1]
        with np.load(path) as z:
            data=dict(z)
        data["ml_robot_base"][1,3]=4.
        np.savez(path,**data)
        result=self.run_analysis(compensate=True)
        attempt=result["compensation"]["regions"][0]["attempts"][0]
        self.assertEqual(attempt["accessible"],["robot1","robot3"])
        self.assertEqual(attempt["selected"],"robot3")
        self.assertEqual(result["bits"][-1],4)

    def test_blocked_compensation(self):
        self.prepare_preview(blocked=True)
        result=self.run_analysis(compensate=True)
        self.assertFalse(result["compensation"]["passes"])
        self.assertEqual(result["bits"][-1],0)

    def test_parallel_film_equivalence(self):
        from core import atxxx
        load=atxxx._load
        def extended(*args,**kwargs):
            robot,(track,dt,depth,profile),warning=load(*args,**kwargs)
            for key in ("points","axes","on","time","depth","method"):
                track[key]=np.concatenate([track[key]]*44)
            track["time"]+=np.repeat(np.arange(44)*3.,4)
            return robot,(track,np.tile(dt,44),np.tile(depth,44),profile),warning
        with patch.object(atxxx,"_load",extended):
            with patch("core.f6_parallel.lanes",return_value=1):
                serial=self.run_analysis(process={})
            with patch("core.f6_parallel.lanes",return_value=2):
                parallel=self.run_analysis(process={})
        for key in ("film","bits","by_mask"):
            np.testing.assert_array_equal(serial[key],parallel[key])
        for a,b in zip(serial["tracks"],parallel["tracks"]):
            self.assertEqual(a["segments"],b["segments"])

    def test_optimization_saves_only_spray_changes(self):
        from core.atxxx_optimization import save_plans
        original=[p.read_bytes() for p in self.paths]
        out=self.run_analysis(process={},optimize_spray=True)
        opt=out["optimization"]
        np.testing.assert_array_equal(opt["before_bits"],[1,7,6,0])
        np.testing.assert_array_equal(out["bits"],[1,6,4,0])
        self.assertEqual(opt["saved_s"],1.)
        self.assertTrue(np.all(out["film"]>=np.minimum(out["target_um"],opt["before_film"])))
        with TemporaryDirectory() as folder:
            dst=save_plans(out,folder)
            for robot,path in zip(ROBOTS,self.paths):
                with np.load(path) as src,np.load(dst/(robot+"_spray.npz")) as plan:
                    for key in ("joints_rad","time_s","world_mm","phase","method","origin_x_mm"):
                        np.testing.assert_array_equal(src["ml_"+key],plan[key])
                    off=plan["disabled"]
                    self.assertFalse(np.any(off & ~src["ml_interval_spray_on"]))
                    np.testing.assert_array_equal(plan["spray_on"],src["ml_spray_on"] & ~off)
                    self.assertFalse(plan["executable"].item())
        self.assertEqual(original,[p.read_bytes() for p in self.paths])

    def test_restore_on_lost_coverage_or_thickness(self):
        from core.atxxx_optimization import _recalculate
        for loss in ("coverage","film"):
            def inject(*args):
                bits,film=_recalculate(*args)
                if loss=="coverage":
                    bits[1]=0
                else:
                    film[1]=1.
                return bits,film
            with patch("core.atxxx_optimization._recalculate",side_effect=inject):
                out=self.run_analysis(process={},optimize_spray=True)
            opt=out["optimization"]
            self.assertEqual(opt["restored"],2)
            self.assertEqual(opt["saved_s"],0.)
            np.testing.assert_array_equal(out["bits"],opt["before_bits"])
            np.testing.assert_array_equal(out["film"],opt["before_film"])

    def test_off_edge_keeps_shared_endpoints(self):
        from core.atxxx_optimization import _recalculate
        t=dict(time=np.array([0.,.1,.4,.6]),depth=np.ones(4),points=np.zeros((4,3)),
               axes=np.zeros((4,3)),cone=30.)
        with patch("core.atxxx._replay") as replay:
            _recalculate([t],[np.array([True,False,True,False])],(None,None,[1.]),
                         lambda:None,print,None,1)
            np.testing.assert_allclose(replay.call_args.args[1],[.05,.05,.1,.1])

    def test_optimization_requires_film_and_original_motion(self):
        for kwargs in ({},{"process":{},"compensate":True}):
            with self.assertRaisesRegex(ValueError,"dry film"):
                self.run_analysis(optimize_spray=True,**kwargs)

    def test_cancel(self):
        self.cancel.set()
        with self.assertRaises(CoverageCancelled):
            self.run_analysis()

    def test_window_modes(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication, QWidget
        from ui.atxxx import Results, Comparison
        app=QApplication.instance() or QApplication([])
        inputs=Comparison(None,self.v,self.f,self.target,self.labels,{})
        self.assertFalse(inputs.start.isEnabled())
        output=self.run_analysis(process={})
        with patch("pyvistaqt.QtInteractor") as viewer:
            viewer.return_value.interactor=QWidget()
            dialog=Results(inputs,output,self.v,self.f,self.target)
            for index in range(dialog.mode.count()):
                dialog.redraw(index)
            self.assertTrue(viewer.return_value.add_mesh.called)
            dialog.cones.setChecked(True)
            dialog.filter.setCurrentIndex(2)
            self.assertEqual(len(dialog.matches),5)
            dialog.segment.setCurrentIndex(1)
            self.assertIn("Shared",dialog.info.text())
            for button in dialog.robots:
                button.setChecked(False)
            self.assertFalse(dialog.route_actors)
            dialog.close()
            self.prepare_preview()
            for process in (None,{}):
                output=self.run_analysis(compensate=True,process=process)
                viewer.return_value.interactor=QWidget()
                dialog=Results(inputs,output,self.v,self.f,self.target)
                dialog.filter.setCurrentText("Touch-ups only")
                self.assertTrue(dialog.matches)
                dialog.mode.setCurrentText("Before compensation")
                self.assertFalse(dialog.matches)
                dialog.mode.setCurrentText("Newly covered only")
                self.assertTrue(dialog.matches)
                dialog.close()
            inputs.optimize.setChecked(True)
            self.assertFalse(inputs.compensate.isEnabled())
            output=self.run_analysis(process={},optimize_spray=True)
            viewer.return_value.interactor=QWidget()
            dialog=Results(inputs,output,self.v,self.f,self.target)
            dialog.filter.setCurrentText("Spray OFF only")
            self.assertEqual(len(dialog.matches),2)
            for index in range(dialog.mode.count()):
                dialog.mode.setCurrentIndex(index)
            dialog.close()
        inputs.close()
        app.processEvents()
