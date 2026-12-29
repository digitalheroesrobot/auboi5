import tempfile
import unittest
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from auboi5_painting_moveit.model import prepare_model, planning_parameters
from auboi5_painting_moveit.tcp import (attach_tcp, load_tcp, save_tcp, DEFAULT_TCP, LEGACY_DEFAULT_TCP, PREVIOUS_TCP,
                                         SPRAYER_MESH_URI, SPRAYER_MESH_SCALE, TCP_LINK)
from test_model import fixture, prepare


class TCPTests(unittest.TestCase):
    def test_fixed_nozzle_exit_and_collision(self):
        original = prepare(*fixture())
        urdf, srdf = attach_tcp(original, DEFAULT_TCP)
        model = prepare_model(urdf, srdf)
        self.assertEqual(model["joints"], original["joints"])
        self.assertEqual(model["tip"], TCP_LINK)
        joint = ET.fromstring(urdf).find("joint[@name='sprayer_tcp_fixed']")
        self.assertEqual(joint.get("type"), "fixed")
        np.testing.assert_allclose([float(v) for v in joint.find("origin").get("xyz").split()], [.2, 0., .145])
        np.testing.assert_allclose([float(v) for v in joint.find("origin").get("rpy").split()], [0., 1.5707963267948966, 0.])
        link = ET.fromstring(urdf).find("link[@name='sprayer_tcp']")
        self.assertIsNotNone(link)
        for tag in ("visual", "collision"):
            shape = link.find(tag)
            mesh = shape.find("geometry/mesh")
            self.assertEqual(mesh.get("filename"), SPRAYER_MESH_URI)
            self.assertEqual(mesh.get("scale"), SPRAYER_MESH_SCALE)
            np.testing.assert_allclose([float(v) for v in shape.find("origin").get("xyz").split()], [.145, 0., -.2])
        self.assertEqual(ET.fromstring(srdf).find("disable_collisions").get("link1"), original["tip"])
        self.assertFalse(planning_parameters(model)["allow_trajectory_execution"])

    def test_insert_model_frame(self):
        from scipy.spatial.transform import Rotation
        pkg = Path(__file__).resolve().parents[1]
        source = pkg.parents[1]/"aubo-painting-robot/spray_nozzle/insert_model"
        mesh = pkg/"meshes/spray_nozzle/spray.STL"
        self.assertEqual(mesh.read_bytes(), (source/"spray.STL").read_bytes())
        vertices = np.fromfile(mesh, dtype="3f4,(3,3)f4,u2", offset=84)["f1"].reshape(-1,3)
        np.testing.assert_allclose(np.ptp(vertices,axis=0), [335,63,180], atol=.001)
        def transform(origin):
            m = np.eye(4)
            m[:3,:3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"),sep=" ")).as_matrix()
            m[:3,3] = np.fromstring(origin.get("xyz"),sep=" ")
            return m
        macro = ET.parse(source/"aubo_ros2_macro.xacro")
        mount = transform(macro.find(".//joint[@name='spray_fixed_joint']/origin"))
        outlet = transform(macro.find(".//joint[@name='spray_nozzle_tcp_joint']/origin"))
        robot = ET.fromstring(attach_tcp(prepare(*fixture()), DEFAULT_TCP)[0])
        tcp = transform(robot.find("joint[@name='sprayer_tcp_fixed']/origin"))
        np.testing.assert_allclose(tcp, mount @ outlet, atol=1e-10)
        for tag in ("visual", "collision"):
            shape = robot.find("link[@name='sprayer_tcp']/"+tag)
            np.testing.assert_allclose(tcp @ transform(shape.find("origin")), mount, atol=1e-10)

    def test_file_roundtrip_and_bad_values(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"tcp.json"
            save_tcp(DEFAULT_TCP, p)
            self.assertEqual(load_tcp(p), DEFAULT_TCP)
            save_tcp(LEGACY_DEFAULT_TCP, p)
            self.assertEqual(load_tcp(p), DEFAULT_TCP)
            save_tcp(PREVIOUS_TCP,p)
            self.assertEqual(load_tcp(p), DEFAULT_TCP)
            custom = DEFAULT_TCP | {"xyz_mm":[205.0, 0.0, 150.0]}
            save_tcp(custom, p)
            self.assertEqual(load_tcp(p), custom)
            for change in ({"xyz_mm":[0,0,float("nan")]}, {"rpy_deg":[0,0]}, {"body_diameter_mm":0}):
                with self.assertRaises(ValueError):
                    save_tcp(DEFAULT_TCP | change, p)
            self.assertEqual(load_tcp(p), custom)

    def test_running_model_tcp_identity(self):
        from auboi5_painting_moveit.tcp import assert_tcp_matches
        bare = prepare(*fixture())
        with self.assertRaisesRegex(ValueError, "does not have"):
            assert_tcp_matches(bare, DEFAULT_TCP)
        attached = prepare_model(*attach_tcp(bare, DEFAULT_TCP))
        assert_tcp_matches(attached, DEFAULT_TCP)
        with self.assertRaisesRegex(ValueError, "differs"):
            assert_tcp_matches(attached, DEFAULT_TCP | {"xyz_mm":[0,0,221]})
