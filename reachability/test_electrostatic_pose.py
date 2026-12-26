import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Electrostatic_Pose import FootprintMesh, footprint_ok, orientations, options, mode, propose_stroke, MODE_FIELD
from unittest.mock import patch

class ElectrostaticTests(unittest.TestCase):
    def setUp(self):
        self.mesh=FootprintMesh([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],[[0,1,2],[0,2,3]])
        self.p=np.array([0.,0.,.05]); self.h=np.zeros(3)
        self.r=Rotation.from_euler("x",180,degrees=True).as_matrix()
    def test_cone_and_incidence(self):
        self.assertTrue(footprint_ok(self.p,[0,0,-1],self.h,[0,0,1],80))
        a=Rotation.from_euler("y",30,degrees=True).apply([0,0,-1])
        self.assertTrue(footprint_ok(self.p,a,self.h,[0,0,1],80))
        self.assertFalse(footprint_ok(self.p,a,self.h,[0,0,1],40))
        a=Rotation.from_euler("y",61,degrees=True).apply([0,0,-1])
        self.assertFalse(footprint_ok(self.p,a,self.h,[0,0,1],178))
        self.assertFalse(footprint_ok([0,0,.049],[0,0,-1],self.h,[0,0,1],80))
    def test_occlusion(self):
        self.assertTrue(self.mesh.witness(self.p,self.h,0))
        mesh=FootprintMesh([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],
                            [-1,-1,.025],[1,-1,.025],[1,1,.025]],[[0,1,2],[0,2,3],[4,5,6]])
        self.assertFalse(mesh.witness(self.p,self.h,0))
        self.assertEqual(options(mesh,self.p,self.h,0,self.r,80),[])
    def test_all_azimuth_and_exact_target(self):
        candidates=options(self.mesh,self.p,self.h,0,self.r,150)
        self.assertGreater(len(candidates),30)
        self.assertTrue(all(footprint_ok(self.p,r[:,2],self.h,[0,0,1],150) for r in candidates))
        self.assertTrue(all(np.linalg.det(r)>0.99999 for r in candidates))
        self.assertTrue(any(r[0,2]>.7 for r in candidates))
        self.assertTrue(any(r[0,2]<-.7 for r in candidates))
    def test_fixed_position_stroke_recovers_unreachable_nominal(self):
        class Model:
            lower=np.full(6,-4.);upper=np.full(6,4.);center=np.zeros(6)
            def solve(self,p,r,seed):
                if abs(r[2,2])>.97:return None
                return (np.r_[p,Rotation.from_matrix(r).as_rotvec()],0.,0.,0.)
            def fk(self,q):
                return q[:3],Rotation.from_rotvec(q[3:]).as_matrix(),None,None
        rows=[dict(nozzle_point_product=[x,0,.05],surface_point_product=[x,0,0],
                   face_index=0,quaternion_product_xyzw=Rotation.from_matrix(self.r).as_quat().tolist(),
                   surface_point_source="PICKED_SURFACE") for x in (0.,.001)]
        with patch("Compute_Backend.axial_gpu_seed_batch",return_value=[]):
            proposal=propose_stroke(Model(),rows,np.eye(4),1.,self.mesh,100.,.05,
                                    np.zeros(6),None,lambda:None)
        self.assertIsNotNone(proposal)
        for a,b in zip(rows,proposal):
            self.assertEqual(a["nozzle_point_product"],b["nozzle_point_product"])
            self.assertEqual(a["surface_point_product"],b[MODE_FIELD]["target_m"])
            self.assertNotEqual(a["quaternion_product_xyzw"],b["quaternion_product_xyzw"])
            self.assertTrue(footprint_ok(b["nozzle_point_product"],Rotation.from_quat(b["quaternion_product_xyzw"]).as_matrix()[:,2],
                                         b[MODE_FIELD]["target_m"],[0,0,1],100))
        rows[0]["_hole_route"]=True
        self.assertIsNone(propose_stroke(Model(),rows,np.eye(4),1.,self.mesh,100.,.05,np.zeros(6),None,lambda:None))

    def test_replay_trace_checks_exported_axis(self):
        from core.aubo_replay import check_footprint_export
        t=np.array([0.,1.]);x=np.array([0.,.03])
        poses=np.c_[[[0,0,.05],[.03,0,.05]],np.tile(Rotation.from_matrix(self.r).as_quat(),(2,1))]
        group={"electrostatic_footprint":{"cone_deg":80.,"sample_times_s":[0.,1.],
                "witnesses":[[0,0,.05,0,0,0,0,0,1]]*2}}
        check_footprint_export(group,t,x,poses,np.eye(4),np.eye(4))
        poses[1,3:]=[0,0,0,1]
        with self.assertRaisesRegex(ValueError,"captured footprint"):
            check_footprint_export(group,t,x,poses,np.eye(4),np.eye(4))

    def test_at4_dense_footprint_gate_preserves_original_witness(self):
        from AT4_Planner import surface_check
        from Painting_Timing import PlanRejected
        from types import SimpleNamespace
        r=Rotation.from_euler("y",20,degrees=True).as_matrix()@self.r
        quat=Rotation.from_matrix(r).as_quat()
        source=[];poses=[]
        for x in (0.,.001):
            p=np.array([x,0,.05]);h=np.array([x,0,0]);center=p+r[:,2]*(.05/-r[2,2])
            source.append(dict(nozzle_point_product=p.tolist(),quaternion_product_xyzw=quat.tolist(),
                surface_point_product=center.tolist(),face_index=0,surface_point_source="PICKED_SURFACE",
                **{MODE_FIELD:dict(original_tcp_m=p.tolist(),target_m=h.tolist(),normal=[0,0,1],cone_deg=80.,face=0)}))
            poses.append(np.r_[p,quat])
        model=SimpleNamespace(lower=np.full(6,-4.),upper=np.full(6,4.))
        check=surface_check(dict(poses=poses),source,np.eye(4),1.,50.,10.,model,lambda:None,footprint_mesh=self.mesh)
        check(0,.5,np.zeros(6),np.array([.0005,0,.05]),r)
        self.assertTrue(hasattr(check,"footprint_witness"))
        with self.assertRaises(PlanRejected):
            check(0,0.,np.zeros(6),np.array([0,0,.051]),r)
        with self.assertRaisesRegex(PlanRejected,"provenance"):
            surface_check(dict(poses=poses),source,np.eye(4),1.,50.,10.,model,lambda:None)

    def test_modes(self):
        with patch.dict("os.environ",{"AUBO_POSE_MODE":"precision"}):self.assertEqual(mode(),"precision")
        with patch.dict("os.environ",{"AUBO_POSE_MODE":"adaptive"}):self.assertEqual(mode(),"adaptive")
        with patch.dict("os.environ",{"AUBO_POSE_MODE":"invalid"}):
            with self.assertRaises(ValueError):mode()

if __name__=="__main__":unittest.main()
