import unittest
from threading import Event
from unittest.mock import patch
import numpy as np
from test_cavity_contour import box,VIEW,PROFILE
from core.cavity_selection import interior
from core.big_hole import analyse


def pocket():
    v,f=box()
    v=np.vstack([v,[[-40,-40,0],[280,-40,0],[-40,220,0],[280,220,0]]])
    ring=[4,5,7,6]
    top=[t for a,b in zip(ring,ring[1:]+ring[:1]) for t in [(a,b,b+4),(a,b+4,a+4)]]
    return v,np.vstack([f,top]),np.r_[np.arange(10),np.full(8,10)]


class EntranceTests(unittest.TestCase):
    def inner_guide(self,report):
        guide, = report["guides"]
        self.assertAlmostEqual(guide[0,2],PROFILE["standoff_mm"])
        self.assertGreater(report["interior_start_mm"],report["face_length_mm"])
        return guide[np.isclose(guide[:,2],-20,atol=1e-9,rtol=0)]


    def detect(self,v,f,labels,view=VIEW,allowed=None):
        if allowed is None:
            allowed=np.ones(len(f),bool)
        return interior(v,f,labels==10,allowed,view,lambda:None)

    def test_full_analysis(self):
        v,f,labels=pocket()
        with patch("core.aubo_atx.validate_profile"),patch("core.flange_auto._inspect") as motion:
            report=analyse(v,f,labels,np.ones(len(f),bool),{10},{},PROFILE,5.,Event(),lambda msg:None,
                product=np.eye(4),robot_base=np.eye(4),vertical_config=({},180.,300.),
                robot_name="robot1",view=VIEW,cavity_contour=True)
        motion.assert_not_called()
        self.assertEqual(report["entrance_label"],10)
        self.assertTrue(report["preview_only"])
        self.assertIsNone(report["depth_mm"])
        self.assertFalse(report["coverage_face_ids"].size)
        np.testing.assert_allclose(self.inner_guide(report)[:,2],-20)

    def test_duplicate_vertices(self):
        v,f,labels=pocket()
        out=self.detect(v[f].reshape(-1,3),np.arange(f.size).reshape(f.shape),labels)
        np.testing.assert_array_equal(out,labels!=10)

    def test_two_openings(self):
        v,f,labels=pocket()
        points=np.vstack([v,v+[320,0,0]])
        faces=np.vstack([f,f+len(v)])
        labels=np.tile(labels,2)
        with self.assertRaisesRegex(ValueError,"Multiple openings"):
            self.detect(points,faces,labels)
        for x,start in [(-1,0),(319,18)]:
            view=dict(VIEW,entrance_pick_mm=np.array([x,90,0]))
            out=self.detect(points,faces,labels,view)
            np.testing.assert_array_equal(np.flatnonzero(out),np.arange(start,start+10))

    def test_reject_open_or_unapproved(self):
        v,f,labels=pocket()
        with self.assertRaisesRegex(ValueError,"Open or"):
            self.detect(v,f[2:],labels[2:])
        allowed=np.ones(len(f),bool)
        allowed[0]=False
        with self.assertRaisesRegex(ValueError,"unapproved"):
            self.detect(v,f,labels,allowed=allowed)

    def test_floor_only(self):
        v,f,labels=pocket()
        with self.assertRaisesRegex(ValueError,"floor"):
            self.detect(v,f,np.where(labels<2,10,0))

    def test_rotated_entrance(self):
        from scipy.spatial.transform import Rotation
        v,f,labels=pocket()
        R=Rotation.from_euler("xyz",[.4,.5,-.3]).as_matrix()
        out=self.detect(v@R.T+[300,50,60],f,labels,dict(direction=-R[:,2]))
        np.testing.assert_array_equal(out,labels!=10)

    def test_rim_preview_without_closed_interior(self):
        from core.flange_auto import save_inspection
        import tempfile
        from pathlib import Path
        v,f,labels=pocket()
        # Through opening, missing side triangle, non-manifold wall and face alone.
        for indices in (np.arange(2,18),np.delete(np.arange(18),3),
                        np.r_[np.arange(18),2],np.arange(10,18)):
            with self.subTest(indices=indices),patch("core.aubo_atx.validate_profile"), \
                    patch("core.flange_auto._inspect") as motion:
                report=analyse(v,f[indices],labels[indices],np.ones(len(indices),bool),{10},{},
                    PROFILE,5.,Event(),lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
                    vertical_config=({},180.,300.),robot_name="robot1",view=VIEW,cavity_contour=True)
                motion.assert_not_called()
                self.assertTrue(report["preview_only"])
                self.assertFalse(report["executable"])
                self.assertNotIn("at4",report)
                self.assertEqual(len(report["coverage_face_ids"]),0)
                guide=self.inner_guide(report)
                np.testing.assert_allclose(guide[0],guide[-1])
                np.testing.assert_allclose(guide.min(0),[30,30,-20],atol=.01)
                np.testing.assert_allclose(guide.max(0),[210,150,-20],atol=.01)
                with tempfile.TemporaryDirectory() as directory:
                    save_inspection(Path(directory)/"preview.npz",
                        dict(vertices=v,faces=f[indices],product=np.eye(4)),report)

    def test_small_entrance_preview(self):
        for width,radius,inset in [(100,16,30),(80,8,30),(60,6,22.5),(48,4.8,18)]:
            for closed in (False,True):
                v,f,labels=pocket()
                v[:,1]*=width/180
                if not closed:
                    f,labels=f[2:],labels[2:]
                with self.subTest(width=width,closed=closed),patch("core.aubo_atx.validate_profile"), \
                        patch("core.flange_auto._inspect") as motion:
                    report=analyse(v,f,labels,np.ones(len(f),bool),{10},{},PROFILE,5.,Event(),
                        lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
                        vertical_config=({},180.,300.),robot_name="robot1",view=VIEW,cavity_contour=True)
                    motion.assert_not_called()
                    self.assertFalse(report["executable"])
                    self.assertEqual(report["entrance_label"],10)
                    self.assertAlmostEqual(report["corner_radius_mm"],radius)
                    self.assertAlmostEqual(report["contour_insets_mm"][0],inset)
                    guide=self.inner_guide(report)
                    np.testing.assert_allclose(guide[:,2],-20)
                    np.testing.assert_allclose(guide[0],guide[-1])
                    self.assertAlmostEqual(guide[:,1].min(),inset,places=5)
                    if inset<30:
                        self.assertTrue(report["preview_only"])


class FaceFirstTests(unittest.TestCase):
    def setUp(self):
        from core.cavity_selection import opening
        from core.cavity_contour import build, fit_rectangle
        from core.cavity_face import face_first
        from scipy.spatial.transform import Rotation
        v, f, labels = pocket()
        self.rotation = Rotation.from_euler("xyz",[.3,.5,-.8]).as_matrix()
        self.shift = np.array([500.,70.,-120.])
        axis = -self.rotation[:,2]
        mouth = opening(v@self.rotation.T+self.shift,f,labels==10,dict(direction=axis))
        fit = fit_rectangle(mouth,mouth["ring"]-mouth["center"])
        self.original = build(mouth,fit,5.,{10},lambda:None,tilt_deg=10.)
        self.route = face_first(mouth,fit,5.,10,80.,lambda:None)

    def test_face_hits_and_exact_inserted_suffix(self):
        route = self.route
        n = len(self.original["nozzle_mm"])
        for key in ("nozzle_mm","quat_xyzw","direction","spray_on"):
            np.testing.assert_array_equal(route[key][-n:],self.original[key])
        self.assertTrue(route["spray_on"].all())
        self.assertEqual(len(route["phases"]),len(route["nozzle_mm"]))
        self.assertTrue(np.all(np.linalg.norm(np.diff(route["nozzle_mm"],axis=0),axis=1)>0))
        length, evaluate = route["planar_orbit"]
        p,r = evaluate(np.linspace(0,route["face_length_mm"],1200))
        local = (p-self.shift)@self.rotation
        np.testing.assert_allclose(local[:,2],80.,atol=1e-8)
        np.testing.assert_allclose(r.as_matrix()[:,:,2]@self.rotation,
                                   np.tile([0.,0.,-1.],(len(p),1)),atol=1e-8)
        x,y = local[:,:2].T
        self.assertTrue(np.all((x>=-40)&(x<=280)&(y>=-40)&(y<=220)))
        self.assertFalse(np.any((x>0)&(x<240)&(y>0)&(y<180)))
        size, inner = self.original["planar_orbit"]
        s = np.linspace(0.,size,501)
        p,r = evaluate(route["interior_start_mm"]+s)
        np.testing.assert_allclose(p,inner(s)[0],atol=1e-8)
        np.testing.assert_allclose(r.as_matrix(),inner(s)[1].as_matrix(),atol=1e-8)

    def test_continuous_insertion_and_multi_opening_exit(self):
        from core.f6_openings import combine
        route = self.route
        length,evaluate = route["planar_orbit"]
        for join in (route["face_length_mm"],route["interior_start_mm"]):
            p,r = evaluate(join+np.array([-.001,0.,.001]))
            left,right = np.diff(p,axis=0)/.001
            np.testing.assert_allclose(left,right,atol=1e-3)
            self.assertLess(np.max(abs(np.diff(r.as_matrix(),axis=0))),1e-5)
        job = route,-self.rotation[:,2]
        merged = combine([job,job],2.)
        self.assertTrue(merged["spray_on"].all())
        pts,_ = merged["planar_orbit"][1](1.875*length+np.array([-.01,0.,.01]))
        np.testing.assert_allclose(pts,np.tile(route["nozzle_mm"][-1],(3,1)),atol=1e-6)

    def test_face_follows_long_and_narrow_rims_in_either_orientation(self):
        from core.cavity_selection import opening
        from core.cavity_contour import fit_rectangle, build
        from core.cavity_face import face_first
        for width,height,band in [(90,70,10),(1800,130,6),(80,1000,10),(2400,1600,15)]:
            with self.subTest(width=width,height=height):
                v,f,labels = pocket()
                for j,size in enumerate((width,height)):
                    old = (240,180)[j]
                    v[:,j] = np.interp(v[:,j],[-40,0,old,old+40],[-band,0,size,size+band])
                mouth = opening(v,f,labels==10,VIEW)
                fit = fit_rectangle(mouth,mouth["ring"]-mouth["center"])
                route = face_first(mouth,fit,5.,10,50.,lambda:None)
                inner = build(mouth,fit,5.,{10},lambda:None,tilt_deg=10.)
                for key in ("nozzle_mm","direction","quat_xyzw"):
                    np.testing.assert_array_equal(route[key][-len(inner[key]):],inner[key])
                self.assertTrue(route["spray_on"].all())
                length = route["face_length_mm"]
                points,_ = route["planar_orbit"][1](np.linspace(0.,length,int(length*2)+1))
                x,y,z = points.T
                np.testing.assert_allclose(z,50.,atol=1e-8)
                self.assertTrue(np.all((x>=-band)&(x<=width+band)&(y>=-band)&(y<=height+band)))
                self.assertFalse(np.any((x>0)&(x<width)&(y>0)&(y<height)))
                np.testing.assert_allclose(np.ptp(points[:,:2],axis=0),[width+band,height+band],atol=.1)
