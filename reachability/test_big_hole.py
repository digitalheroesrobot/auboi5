import unittest
from threading import Event
from unittest.mock import patch
import numpy as np
from core.big_hole import inspect,guide,analyse
from core.fast_paint_coverage import VTKSurface
from test_standard_special_patterns import PROFILE

VIEW=dict(direction=np.array([0,0,-1.]))


def cavity(case,n=48):
    t=np.arange(n)*2*np.pi/n
    xy=np.c_[np.cos(t),np.sin(t)]
    if case==1:xy=np.sign(xy)*abs(xy)**.55
    if case==2:xy*=1+.075*np.sin(3*t[:,None])
    z=-(140 if case==3 else 85)*np.ones(n)
    if case==5:z+=9*np.sin(t)
    if case==6:z+=3*np.sin(4*t)
    rings=[]
    for h in np.linspace(0,1,6):
        radius=100-10*h-(5*np.sin(h*np.pi) if case==3 else 0)
        rings.append(np.c_[xy*radius,h*z])
    for r in (.85,.6,.35,.15):
        rings.append(np.c_[90*xy*r,z*r-85*(1-r)-(8*(1-r*r) if case in (4,6) else 0)])
    v=np.vstack([*rings,[0,0,-93 if case in (4,6) else -85]])
    f=[]
    for k in range(len(rings)-1):
        for i in range(n):
            a=k*n+i
            b=k*n+(i+1)%n
            f.extend([[a,a+n,b],[b,a+n,b+n]])
    for i in range(n):f.append([(len(rings)-1)*n+i,len(v)-1,(len(rings)-1)*n+(i+1)%n])
    return v,np.array(f)


def run(case):
    v,f=cavity(case)
    return analyse(v,f,np.ones(len(f),int),np.ones(len(f),bool),{1},{},PROFILE,5.,Event(),print,
        product=np.eye(4),robot_base=np.eye(4),vertical_config=({},180.,300.),robot_name="robot1",view=VIEW)


class CavityTests(unittest.TestCase):
    def test_shapes(self):
        for case in range(7):
            v,f=cavity(case)
            g=inspect(v,f,np.ones(len(f),bool),VIEW,PROFILE)
            self.assertTrue(g["kind"].endswith("cavity"))
            self.assertTrue(g["bottom"].any() and g["wall"].any())
            route=guide(v,f,g,VTKSurface(v,f,PROFILE,1.,solid_gun=True),50.,30.,5.,lambda:None)
            self.assertTrue(route["spray_on"].all())
            self.assertTrue(np.isfinite(route["quat_xyzw"]).all())

    def test_steep_floor_fails_closed(self):
        with patch("core.aubo_atx.validate_profile"),patch("core.flange_auto._inspect") as motion:
            report=run(3)
        motion.assert_not_called()
        self.assertNotIn("at4",report)
        self.assertIn("incidence",report["reason"])

    def test_existing_bores(self):
        from test_standard_special_patterns import bore_mesh
        for depth,name in ((20,"small hole"),(180,"deep hole")):
            v,f,_=bore_mesh(radius=30,depth=depth)
            self.assertEqual(inspect(v,f,np.ones(len(f),bool),dict(direction=np.array([0,0,1.])),PROFILE)["kind"],name)

    def test_rounded_rectangle_coverage_before_motion(self):
        with patch("core.aubo_atx.validate_profile"),patch("core.flange_auto._inspect",side_effect=lambda r,*a,**k:r.update(six=dict(scene="UNAVAILABLE"))) as motion:
            report=run(1)
        motion.assert_called_once()
        self.assertTrue((report["coverage_owner_index"]>=0).all())
        self.assertEqual(report["excess_samples"],0)
        self.assertNotIn("at4",report)

    def test_gun_contact_blocks_motion(self):
        with patch("core.aubo_atx.validate_profile"),patch.object(VTKSurface,"collides",return_value=True),patch("core.flange_auto._inspect") as motion:
            report=run(0)
        motion.assert_not_called()
        self.assertNotIn("at4",report)
        self.assertIn("intersects gun",str(report["attempts"]))

    def test_occlusion(self):
        from core.big_hole import verify_coverage
        result=dict(coverage_surface_mm=np.array([[0.,0.,0.]]),coverage_weights_mm2=np.ones(1),coverage_face_ids=np.array([0]))
        surface=unittest.mock.Mock()
        surface.visible.return_value=np.array([False])
        with self.assertRaisesRegex(ValueError,"1 missed"):
            verify_coverage(result,dict(normals=np.array([[0,0,1.]])),surface,PROFILE,
                            np.array([[0.,0.,50.]]),np.array([[0.,0.,-1.]]),lambda:None)
        self.assertEqual(result["coverage_owner_index"][0],-1)

    def test_continuous_ik_and_at4_handoff(self):
        import test_f_replay
        from core.side_validation import kinematics
        from core.trajectory_4 import at4_source_records
        from AT4_Planner import prepare,schedule_paint_only,PlanRejected
        case=test_f_replay.ReplayTest()
        case.setUp()
        limits=[np.ones(6),2*np.ones(6),np.full(6,np.inf)]
        case.path.update(flange_standoff_mm=110.,joint_limits=limits[:2])
        sol=kinematics(case.path,case.base,case.model,lambda:None,lambda _:None)
        self.assertTrue(sol["continuous"])
        case.report["joints_rad"]=sol["joints_rad"]
        group,transform,settings=case.export()
        job=group["validated_job"]
        job["source_records"]=at4_source_records(job["source_records"])
        with patch("AT4_Planner.aubo_context",return_value={"station":"robot1"}):
            plan=prepare([group],case.model,limits,settings,lambda:None)
        with self.assertRaises(PlanRejected):
            schedule_paint_only(plan,case.model,limits,settings,lambda x,q:False)
        phases,_=schedule_paint_only(plan,case.model,limits,settings,lambda x,q:True)
        self.assertEqual(len(phases),1)
        case.path["spray_on"][1]=False
        with self.assertRaises(ValueError):case.export()

    def test_missing_throat_and_disjoint_shells(self):
        from core.big_hole import connect_selection
        v,f=cavity(1)
        labels=np.arange(len(f))
        allowed=np.ones(len(f),bool)
        selected=allowed.copy()
        selected[96:192]=False
        fixed=connect_selection(v,f,selected,allowed,labels,lambda:None)
        self.assertTrue(fixed.all())
        self.assertFalse(selected.all())
        with self.assertRaisesRegex(ValueError,"Unapproved"):
            connect_selection(v,f,selected,selected,labels,lambda:None)
        with self.assertRaisesRegex(ValueError,"separate patches"):
            connect_selection(np.vstack((v,v+[300,0,0])),np.vstack((f,f+len(v))),
                              np.tile(allowed,2),np.tile(allowed,2),np.tile(labels,2),lambda:None)

    def test_open_port_without_flat_bottom(self):
        from core.big_hole import surface_linker
        v,f=cavity(1)
        f=f[:480]
        mask=np.ones(len(f),bool)
        g=inspect(v,f,mask,VIEW,PROFILE)
        self.assertEqual(g["kind"],"ported cavity")
        self.assertFalse(g["bottom"].any())
        link=surface_linker(v,f,mask)
        for p,i in link(0,47):
            self.assertLess(np.linalg.norm(v[f[i]].mean(0)-p),40.)

    def test_review_open_band_and_retry(self):
        from core.big_hole import connect_selection
        v,f=cavity(1)
        labels=np.arange(len(f))//96
        # An open strip has no enclosing loop: the old band search skips it.
        f=f[:480].reshape(5,96,3)[:,:80].reshape(-1,3)
        labels=np.arange(len(f))//80
        sel=np.isin(labels,[0,4])
        allowed=labels>=0
        info={}
        current=connect_selection(v,f,sel,allowed,labels,lambda:None,review=info)
        np.testing.assert_array_equal(current,sel)
        self.assertEqual(info["part_labels"],[[0],[4]])
        self.assertEqual(info["added_patches"],[1,2,3])
        again={}
        repaired=connect_selection(v,f,sel|np.isin(labels,info["added_patches"]),
                                   allowed,labels,lambda:None,review=again)
        self.assertFalse(again)
        self.assertTrue(repaired.all())
        allowed[labels==2]=False
        blocked={}
        connect_selection(v,f,sel,allowed,labels,lambda:None,review=blocked)
        self.assertEqual(blocked["added_patches"],[])
        self.assertEqual(len(blocked["parts"]),2)
