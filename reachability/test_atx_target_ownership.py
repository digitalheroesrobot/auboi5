"""Headless target ownership filtering; complete-mesh ray checks are mandatory."""
import unittest
import numpy as np
from core.standard_waypoints import restrict_paint_targets
from core.trajectory_x_pose import standard_controls
from core.painting_geometry import robot_painting_mask


def point(x,face=0):
    return dict(face=face,surface=np.array([x,0.,0.]),nozzle=np.array([x,0.,50.]),
                normal=np.array([0.,0.,1.]),quat=np.array([0.,0.,0.,1.]))


class Surface:
    tol=1e-6
    def __init__(self,foreign=(),blocked=()):
        self.foreign=set(foreign);self.blocked=set(blocked)
    def first_hit(self,nozzle,end):
        x=nozzle[0]
        if x in self.blocked:return None
        return np.array([x,0.,0.]),1 if x in self.foreign else 0
    def clear_to_plane(self,nozzle,target,allowed):
        return nozzle[0] not in self.foreign and bool(allowed[0])


class TargetOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.labels=np.array([10,20])
        self.mask=robot_painting_mask(self.labels,[True,True],{10:"robot1",20:"robot2"},"robot1")

    def run_filter(self,strokes,surface= None,selected=(10,)):
        return restrict_paint_targets(strokes,self.labels,self.mask,selected,surface or Surface(),lambda:None)

    def test_actual_impact_ownership_removes_foreign_and_splits(self):
        stroke=dict(patch_id=10,pattern="contour",points=[point(x) for x in range(5)])
        kept,removed=self.run_filter([stroke],Surface(foreign=[2]))
        self.assertEqual(removed,1)
        self.assertEqual([[p["surface"][0] for p in s["points"]] for s in kept],[[0,1],[3,4]])
        for s in kept:s["control_indices"]=[0,1]
        poses=standard_controls(dict(strokes=kept),{10:7})
        self.assertEqual([p["nozzle_mm"][0] for p in poses],[0,1,3,4])
        self.assertEqual([p["pose_id"] for p in poses],[1,2,3,4])

    def test_foreign_metadata_and_unassigned_stroke(self):
        stroke=dict(patch_id=10,points=[point(0),point(1,1),point(2)])
        foreign=dict(patch_id=20,points=[point(4,1),point(5,1)])
        self.assertEqual(self.run_filter([stroke,foreign],selected=(10,20)),([],5))

    def test_keep_assigned_standoff_and_verified_circle_void(self):
        stroke=dict(patch_id=10,pattern="planar_circle",points=[point(0),point(1,-1),point(2)])
        kept,removed=self.run_filter([stroke])
        self.assertEqual(removed,0)
        self.assertIs(kept[0],stroke)
        self.assertEqual(self.run_filter([stroke],Surface(foreign=[1])),([],3))

    def test_do_not_split_insertion_certified_bore(self):
        stroke=dict(patch_id=10,pattern="internal_circle",points=[point(x) for x in range(5)])
        self.assertEqual(self.run_filter([stroke],Surface(foreign=[2])),([],5))

    def test_shared_targets_are_kept_for_each_assigned_robot(self):
        mask=robot_painting_mask(self.labels,[True,True],{10:("robot1","robot2"),20:"robot3"},"robot2")
        stroke=dict(patch_id=10,points=[point(0),point(1)])
        self.assertEqual(restrict_paint_targets([stroke],self.labels,mask,[10],Surface(),lambda:None),([stroke],0))

    def test_full_mesh_vtk_hit_rejects_other_robot_face(self):
        from core.fast_paint_coverage import VTKSurface
        vertices=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],
                           [3.,0.,0.],[5.,0.,0.],[3.,2.,0.]])
        faces=np.array([[0,1,2],[3,4,5]],int)
        surface=VTKSurface(vertices,faces,{},1.)
        # Deliberately stale face id for the two points on the foreign face.
        def p(x):
            q=point(x)
            q["surface"][1]=q["nozzle"][1]=.5
            return q
        stroke=dict(patch_id=10,pattern="contour",points=[p(.25),p(.5),p(3.25),p(3.5)])
        kept,n=self.run_filter([stroke],surface)
        self.assertEqual(n,2)
        self.assertEqual(len(kept),1)
        self.assertEqual([p["surface"][0] for p in kept[0]["points"]],[.25,.5])


if __name__=="__main__":unittest.main()
