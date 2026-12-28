"""Real VTK gun collision checks on synthetic complete flanges and bores."""
import threading
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_target_preview import build_standard_target_preview
from core.standard_special_patterns import (hole_guide, _mesh_geometry, recognize_flange,
    HOLE_DEPTH_MM, _interpolate_checks, selected_hole_entrance, _hole_orbit,
    hole_preview_guide, HOLE_COLLISION_STEP_MM, HOLE_COLLISION_ANGLE_DEG)
from core.standard_waypoints import product_local_entry_view
from core.fast_paint_coverage import VTKSurface

def flange_mesh(n=96, inner=40., radius=80., thickness=25.):
    t=np.arange(n)*2*np.pi/n
    def ring(r,z):return np.c_[r*np.cos(t),r*np.sin(t),np.full(n,z)]
    v=np.r_[ring(inner,0.),ring(radius,0.),ring(radius,-thickness)]
    faces=[];labels=[]
    for i in range(n):
        j=(i+1)%n
        faces.extend([(i,i+n,j+n),(i,j+n,j),(i+n,i+2*n,j+2*n),(i+n,j+2*n,j+n)])
        labels.extend([1,1,2,2])
    return v,np.asarray(faces),np.asarray(labels)

def bore_mesh(n=96,radius=160.,depth=180.,rotation=None):
    t=np.arange(n)*2*np.pi/n
    v=np.r_[np.c_[radius*np.cos(t),radius*np.sin(t),np.zeros(n)],
            np.c_[radius*np.cos(t),radius*np.sin(t),np.full(n,depth)]]
    f=np.asarray([face for i in range(n) for face in ((i,i+n,(i+1)%n+n),(i,(i+1)%n+n,(i+1)%n))])
    if rotation is not None:v=rotation.apply(v)+[20.,-30.,12.]
    return v,f,np.ones(len(f),int)

PROFILE=dict(standoff_mm=50.,spray_cone_angle_deg=65.,overlap_percent=40.,
             gun_body_diameter_mm=20.,gun_body_length_mm=100.,nozzle_length_mm=20.)

class SpecialPatterns(unittest.TestCase):
    def test_compacted_guides_never_shift_atx_ownership(self):
        from core.atx_special_guides import generate
        for kind,n in (("hole",9),("flange",11)):
            preview=dict(special_paths=[dict(control_indices=np.arange(n+1))],
                         special_control_count=n)
            with self.subTest(kind=kind), patch(
                    "core.standard_target_preview.build_standard_target_preview",return_value=preview):
                with self.assertRaisesRegex(ValueError,"blocked spray rays"):
                    generate(None,None,None,None,[1],PROFILE,5.,{1:4},{1:kind},{},lambda:None,print)

    def test_flange_front_only_continuous_paint(self):
        v,f,labels=flange_mesh()
        result=build_standard_target_preview(v,f,labels,labels==1,[1],PROFILE,5.,
            threading.Event(),surface_groups={1:4},methods={1:"flange"})
        self.assertFalse(result["executable"])
        self.assertEqual(result["selected_surface_ids"],[1])
        self.assertEqual(result["surface_groups"],{1:4})
        self.assertEqual(len(result["special_paths"]),1)
        route=result["special_paths"][0]
        self.assertEqual(result["special_control_count"],len(route["control_indices"]))
        self.assertEqual(route["kind"],"flange")
        self.assertTrue(route["spray_on"].all())
        self.assertEqual(result["footprint_control_count"],0)
        self.assertTrue(route["all_samples_covered"])
        self.assertLess(len(route["control_indices"]),len(route["nozzle_mm"])//3)
        self.assertGreater(route["gun_samples"],len(route["control_indices"]))
        dots=np.sum(route["direction"][1:]*route["direction"][:-1],axis=1)
        self.assertGreater(dots.min(),np.cos(np.deg2rad(5.)))
        self.assertEqual(set(route["phases"]),{"face"})
        self.assertNotIn("side",route["phases"])
        self.assertNotIn("hole",route["phases"])

    def test_flange_front_and_rim_are_independent(self):
        v,f,labels=flange_mesh()
        result=build_standard_target_preview(v,f,labels,np.ones(len(f),bool),[1,2],PROFILE,5.,
            threading.Event(),surface_groups={1:4,2:5},methods={1:"flange",2:"flange_side"})
        self.assertEqual(len(result["special_paths"]),2)
        self.assertEqual(result["surface_groups"],{1:4,2:5})
        front,side=result["special_paths"]
        self.assertEqual(front["surface_ids"],[1])
        self.assertEqual(side["surface_ids"],[2])
        self.assertEqual(front["side_passes"],0)
        self.assertEqual(side["face_passes"],0)
        self.assertNotIn("face",side["phases"])
        self.assertTrue(result["all_samples_covered"])

    def test_hole_preview_draws_without_surface_matching_or_fake_coverage(self):
        rotation=Rotation.from_euler("xy",[21.,39.],degrees=True)
        v,f,labels=bore_mesh(depth=20.,rotation=rotation)
        axis=rotation.apply([0.,0.,1.])
        entry_view=dict(position_mm=np.array([20.,-30.,12.])-500.*axis,direction=axis,parallel=False)
        with patch("core.fast_paint_coverage.VTKSurface.first_hit",side_effect=AssertionError("wall matching")):
            result=build_standard_target_preview(v,f,labels,np.ones(len(f),bool),[1],PROFILE,5.,
                threading.Event(),surface_groups={1:4},methods={1:"hole"},hole_entry_views={1:entry_view})
        route=result["special_paths"][0]
        self.assertTrue(route["spray_on"].all())
        self.assertTrue(result["spray_on"].all())
        self.assertTrue(np.all(np.linalg.norm(np.diff(route["nozzle_mm"],axis=0),axis=1)>1e-6))
        self.assertNotIn("orient",route["phases"])
        self.assertEqual(result["special_control_count"],len(route["control_indices"]))
        self.assertTrue(route["geometry_only"])
        self.assertTrue(route["gun_checked"])
        self.assertTrue(route["radius_verified"])
        self.assertIsNone(route["coverage_percent"])
        self.assertFalse(result["coverage_complete_evaluation"])
        self.assertFalse(result["executable"])
        self.assertFalse(result["all_samples_covered"])
        self.assertTrue(np.all(result["face_ids"]==-1))
        self.assertEqual(result["coverage_sample_count"],0)
        self.assertIsNone(result["sampled_coverage_percent"])
        self.assertEqual(result["footprint_control_count"],0)
        phases=np.array(route["phases"])
        xyz=route["nozzle_mm"]; axis=route["axis"]
        depth=(xyz-route["entrance_mm"])@axis
        np.testing.assert_allclose(depth[phases=="insert"],[0,10,20,25],atol=1e-8)
        np.testing.assert_allclose(depth[phases=="ring"],25.,atol=1e-8)
        np.testing.assert_allclose(depth[phases=="withdraw"],[0],atol=1e-8)
        self.assertGreater(route["radius_mm"],0.)
        self.assertTrue(np.allclose(np.linalg.norm(route["direction"],axis=1),1.))
        # Uniform small wall-directed tilt from the exact fitted bore axis.
        dirs=route["direction"][phases=="ring"]
        np.testing.assert_allclose(dirs@axis,np.cos(np.deg2rad(10.)),atol=1e-10)
        radial=(xyz[phases=="ring"]-route["center_mm"])/route["radius_mm"]
        np.testing.assert_allclose(dirs,np.cos(np.deg2rad(10.))*axis+np.sin(np.deg2rad(10.))*radial,atol=1e-10)
        np.testing.assert_allclose(Rotation.from_quat(route["quat_xyzw"][phases=="ring"]).apply([0.,0.,1.]),dirs,atol=1e-10)
        self.assertEqual(route["tilt_from_bore_axis_deg"],10.)
        self.assertEqual(route["tilt_from_orbit_plane_deg"],80.)
        self.assertGreater(route["radius_mm"],160.-50.*np.cos(np.deg2rad(15.)))
        self.assertEqual(route["diameter_mm"],2*route["radius_mm"])
        self.assertTrue(_interpolate_checks(route,VTKSurface(v,f,PROFILE,1.,solid_gun=True),threading.Event())[0])
        np.testing.assert_allclose(dirs[0],dirs[-1],atol=1e-10)
        self.assertGreater(np.min(np.sum(dirs[1:]*dirs[:-1],axis=1)),np.cos(np.deg2rad(3.)))

    def test_both_entrances_with_world_rotation_and_projection_modes(self):
        rotation=Rotation.from_euler("xy",[21.,39.],degrees=True)
        v,f,labels=bore_mesh(rotation=rotation)
        axis=rotation.apply([0.,0.,1.])
        start=np.array([20.,-30.,12.])
        product=np.eye(4)
        product[:3,:3]=Rotation.from_euler("xyz",[15.,-22.,132.],degrees=True).as_matrix()
        product[:3,3]=[1.2,-.3,1.7]
        routes=[]
        for parallel in (False,True):
            for sign in (1,-1):
                entry=start+(180. if sign==-1 else 0.)*axis
                inward=sign*axis
                eye=entry-500.*inward
                if parallel:
                    # Orthographic camera location need not be on the viewing side.
                    eye=entry+500.*inward
                view=product_local_entry_view(product[:3,:3]@eye+1000.*product[:3,3],
                    product[:3,:3]@inward,parallel,product)
                result=build_standard_target_preview(v,f,labels,np.ones(len(f),bool),[1],PROFILE,5.,
                    threading.Event(),surface_groups={1:4},methods={1:"hole"},hole_entry_views={1:view})
                route=result["special_paths"][0]
                np.testing.assert_allclose(route["entrance_mm"],entry,atol=1e-8)
                np.testing.assert_allclose(route["axis"],inward,atol=1e-8)
                np.testing.assert_allclose(route["center_mm"],entry+25.*inward,atol=1e-8)
                np.testing.assert_allclose(route["nozzle_mm"][[0,-1]],np.tile(entry,(2,1)),atol=1e-8)
                ring=np.asarray(route["phases"])=="ring"
                radial=(route["nozzle_mm"][ring]-route["center_mm"])/route["radius_mm"]
                np.testing.assert_allclose(route["direction"][ring],np.cos(np.deg2rad(10.))*inward+
                    np.sin(np.deg2rad(10.))*radial,atol=1e-10)
                self.assertEqual(route["entrance_selection"],"selected_view")
                self.assertFalse(result["executable"])
                routes.append(route)
        self.assertAlmostEqual(routes[0]["radius_mm"],routes[1]["radius_mm"])

    def test_hole_radius_rejects_larger_full_gun_candidate(self):
        v,f,l=bore_mesh(radius=53.)
        profile={**PROFILE,"gun_body_diameter_mm":45.,"gun_body_length_mm":220.,"nozzle_length_mm":25.}
        route=hole_preview_guide(v,f,l,l==1,1,*_mesh_geometry(v,f),profile,5.,threading.Event(),
            entry_view=dict(position_mm=[0.,0.,-500.],direction=[0.,0.,1.],parallel=False))
        self.assertGreater(route["diameter_mm"],45.)
        padded=VTKSurface(v,f,profile,1.,solid_gun=True,
            envelope_padding_mm=route["gun_clearance_mm"]+route["interpolation_margin_mm"])
        self.assertTrue(_interpolate_checks(route,padded,threading.Event(),spatial=HOLE_COLLISION_STEP_MM,
            angle_deg=HOLE_COLLISION_ANGLE_DEG)[0])
        # Scale the complete radial path, including approach and return,
        # rather than merely testing whether the nozzle tip fits.
        larger={**route,"nozzle_mm":route["nozzle_mm"].copy()}
        delta=larger["nozzle_mm"]-route["center_mm"]
        radial=delta-np.outer(delta@route["axis"],route["axis"])
        larger["nozzle_mm"]+=radial/route["radius_mm"]*.5
        self.assertFalse(_interpolate_checks(larger,padded,threading.Event(),spatial=HOLE_COLLISION_STEP_MM,
            angle_deg=HOLE_COLLISION_ANGLE_DEG)[0])

    def test_new_hole_search_rejects_blocked_insertion(self):
        v,f,l=bore_mesh(radius=53.)
        n=len(v)
        v=np.r_[v,[[-8.,-8.,10.],[8.,-8.,10.],[8.,8.,10.],[-8.,8.,10.]]]
        f=np.r_[f,[[n,n+1,n+2],[n,n+2,n+3]]]
        l=np.r_[l,[2,2]]
        with self.assertRaisesRegex(ValueError,"blocked even on the centered"):
            hole_preview_guide(v,f,l,l==1,1,*_mesh_geometry(v,f),PROFILE,5.,threading.Event(),
                entry_view=dict(position_mm=[0.,0.,-500.],direction=[0.,0.,1.],parallel=False))

    def test_side_on_or_missing_entry_is_not_silently_guessed(self):
        bore=dict(origin=np.zeros(3),axis=np.array([0.,0.,1.]),lo=0.,hi=180.)
        for view in (None,dict(position_mm=[500.,0.,90.],direction=[-1.,0.,0.],parallel=False),
                     dict(position_mm=[0.,0.,500.],direction=[-1.,0.,0.],parallel=True)):
            with self.assertRaisesRegex(ValueError,"entry side is ambiguous"):
                selected_hole_entrance(bore,view,1)

    def test_flange_never_reassigns_excluded_rim(self):
        v,f,l=flange_mesh()
        with self.assertRaisesRegex(ValueError,"robot-owned"):
            recognize_flange(v,f,l,l==1,1,*_mesh_geometry(v,f))

    def test_hole_exact_depth_plane_and_spacing_with_real_mesh(self):
        v,f,l=bore_mesh(rotation=Rotation.from_euler("xy",[21.,39.],degrees=True))
        surf=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        route=hole_guide(v,f,l,np.ones(len(f),bool),1,*_mesh_geometry(v,f),PROFILE,5.,surf,threading.Event())
        xyz=route["nozzle_mm"];axis=route["axis"];center=route["center_mm"];entrance=route["entrance_mm"]
        phases=np.array(route["phases"])
        depth=(xyz-entrance)@axis
        np.testing.assert_allclose(depth[phases=="insert"],[0,10,20,25],atol=1e-8)
        np.testing.assert_allclose(depth[phases=="withdraw"],[0],atol=1e-8)
        ring=xyz[phases=="ring"]
        np.testing.assert_allclose((ring-center)@axis,0.,atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(ring-center,axis=1),route["radius_mm"],atol=1e-8)
        np.testing.assert_allclose(ring[0],ring[-1],atol=1e-8)
        np.testing.assert_allclose(xyz[phases=="recenter"][0],center,atol=1e-8)
        np.testing.assert_array_equal(route["spray_on"],phases=="ring")
        self.assertGreater(route["radius_mm"],110.)
        self.assertTrue(_interpolate_checks(route,surf,threading.Event())[0])

    def test_hole_short_depth_rejected_instead_of_reduced(self):
        v,f,l=bore_mesh(depth=20.)
        surf=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        with self.assertRaisesRegex(ValueError,"shallower than 25"):
            hole_guide(v,f,l,np.ones(len(f),bool),1,*_mesh_geometry(v,f),PROFILE,5.,surf,threading.Event())

    def test_collision_in_spray_off_motion_rejects_whole_route(self):
        v,f,l=bore_mesh()
        # Real mesh includes block across bore center at 10 mm: entry
        # cannot reach the exact depth from either end of a 180 mm bore
        # if another block is put near the opposite end.
        blocks=[]
        for z in (10.,170.):
            n=len(v)+len(blocks)*4
            blocks.append(np.array([[-8.,-8.,z],[8.,-8.,z],[8.,8.,z],[-8.,8.,z]]))
            f=np.r_[f,[[n,n+1,n+2],[n,n+2,n+3]]]
            l=np.r_[l,[2,2]]
        v=np.r_[v,*blocks]
        surf=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        with self.assertRaisesRegex(ValueError,"no complete collision-checked|no unobstructed"):
            hole_guide(v,f,l,l==1,1,*_mesh_geometry(v,f),PROFILE,5.,surf,threading.Event())

if __name__=="__main__":unittest.main()
