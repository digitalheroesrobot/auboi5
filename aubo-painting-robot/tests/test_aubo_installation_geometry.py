import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.aubo_cell_collision import Box
from core.aubo_installation_geometry import CADMeshGuard,triangles_hit_box

def box(center,size,yaw=0):
    m=np.eye(4);m[:3,3]=center;m[:3,:3]=Rotation.from_euler("z",yaw,degrees=True).as_matrix()
    return Box("robot",m,np.asarray(size,float))

class GeometryTests(unittest.TestCase):
    def test_empty_space_between_cad_faces_is_not_solid(self):
        # Former global AABB would reject the robot in this empty slot.
        v=np.array([[-1,-1,-1],[-1,1,-1],[-1,0,1],[1,-1,-1],[1,1,-1],[1,0,1]],float)
        g=CADMeshGuard(v,[[0,1,2],[3,4,5]])
        self.assertFalse(g.intersects(box([0,0,0],[.4,.4,.4],45)))
        self.assertTrue(g.intersects(box([1,0,0],[.4,.4,.4])))
        self.assertTrue(g.intersects(box([2,0,0],[.4,.4,.4]),dx=1.))
    def test_closed_mesh_inside_and_outside(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        g=CADMeshGuard(v,[[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        self.assertTrue(g.closed)
        self.assertTrue(g.intersects(box([.15,.15,.15],[.05]*3)))
        self.assertFalse(g.intersects(box([.8,.8,.8],[.05]*3)))
        self.assertTrue(g.intersects(box([.4,.3,.3],[.05]*3,45)))
    def test_triangle_sat_rejects_aabb_overlap_not_geometry(self):
        tri=np.array([[[.6,1.6,0],[1.6,.6,0],[1.6,1.6,0]]])
        self.assertFalse(triangles_hit_box(tri,np.ones(3)))
        self.assertTrue(triangles_hit_box(tri-.3,np.ones(3)))

if __name__=="__main__":unittest.main()
