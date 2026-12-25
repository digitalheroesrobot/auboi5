import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from auboi5_painting_moveit.model import prepare_model, planning_parameters
from auboi5_painting_moveit.tcp import attach_tcp, load_tcp, save_tcp, DEFAULT_TCP, TCP_LINK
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
        self.assertEqual([float(v) for v in joint.find("origin").get("xyz").split()], [0., 0., .22])
        self.assertEqual(ET.fromstring(srdf).find("disable_collisions").get("link1"), original["tip"])
        self.assertFalse(planning_parameters(model)["allow_trajectory_execution"])

    def test_file_roundtrip_and_bad_values(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"tcp.json"
            save_tcp(DEFAULT_TCP, p)
            self.assertEqual(load_tcp(p), DEFAULT_TCP)
            for change in ({"xyz_mm":[0,0,float("nan")]}, {"rpy_deg":[0,0]}, {"body_diameter_mm":0}):
                with self.assertRaises(ValueError):
                    save_tcp(DEFAULT_TCP | change, p)
            self.assertEqual(load_tcp(p), DEFAULT_TCP)

    def test_running_model_tcp_identity(self):
        from auboi5_painting_moveit.tcp import assert_tcp_matches
        bare = prepare(*fixture())
        with self.assertRaisesRegex(ValueError, "does not have"):
            assert_tcp_matches(bare, DEFAULT_TCP)
        attached = prepare_model(*attach_tcp(bare, DEFAULT_TCP))
        assert_tcp_matches(attached, DEFAULT_TCP)
        with self.assertRaisesRegex(ValueError, "differs"):
            assert_tcp_matches(attached, DEFAULT_TCP | {"xyz_mm":[0,0,221]})
