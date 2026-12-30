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
            dialog.close()
        inputs.close()
        app.processEvents()
