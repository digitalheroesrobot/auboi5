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
        np.testing.assert_array_equal(report["selected_face_ids"],np.arange(10))
        self.assertEqual(set(report["coverage_face_ids"]),set(range(10)))
        np.testing.assert_allclose(report["guides"][0][:,2],-20)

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
                guide,=report["guides"]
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
                    guide,=report["guides"]
                    np.testing.assert_allclose(guide[:,2],-20)
                    np.testing.assert_allclose(guide[0],guide[-1])
                    self.assertAlmostEqual(guide[:,1].min(),inset,places=5)
                    if inset<30:
                        self.assertTrue(report["preview_only"])
