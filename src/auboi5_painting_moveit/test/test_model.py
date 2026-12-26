"""Headless tests for the six-joint model and planning-only configuration."""
import math
from pathlib import Path
import os
import unittest
import xml.etree.ElementTree as ET
from auboi5_painting_moveit.model import (prepare_model, planning_parameters,
    expected_limit_parameters, verify_limit_profile)
from types import SimpleNamespace


def fixture():
    robot = ET.Element("robot", name="test_i5")
    for i in range(7):
        link = ET.SubElement(robot, "link", name=f"link{i}")
        if i:
            ET.SubElement(ET.SubElement(ET.SubElement(link, "collision"), "geometry"), "box", size="0.1 0.1 0.1")
            j = ET.SubElement(robot, "joint", name=f"j{i}", type="revolute")
            ET.SubElement(j, "parent", link=f"link{i-1}")
            ET.SubElement(j, "child", link=f"link{i}")
            ET.SubElement(j, "limit", lower="-1", upper="2", velocity="0.3" if i==1 else "2", effort="1")
    semantic = ET.Element("robot", name="test_i5")
    ET.SubElement(ET.SubElement(semantic, "group", name="arm"), "chain", base_link="link0", tip_link="link6")
    return robot, semantic


def prepare(robot, semantic, **kw):
    return prepare_model(ET.tostring(robot), ET.tostring(semantic), **kw)


class ModelTests(unittest.TestCase):
    def test_parameters_are_six_axis_and_no_execution(self):
        m = prepare(*fixture())
        p = planning_parameters(m)
        self.assertEqual(m["joints"], [f"j{i}" for i in range(1,7)])
        self.assertEqual(m["limits"]["j1"]["max_velocity"], 0.3)
        self.assertEqual(m["limits"]["j2"]["max_velocity"], 0.5)
        self.assertFalse(p["allow_trajectory_execution"])
        self.assertFalse(p["moveit_manage_controllers"])
        self.assertNotIn("moveit_simple_controller_manager", p)
        self.assertIn("MoveGroupExecuteTrajectoryAction", p["disable_capabilities"])
        self.assertIn("MoveGroupMoveAction", p["disable_capabilities"])
        self.assertIn("arm", p["robot_description_kinematics"])

    def test_wrong_joint_count_or_chain_rejected(self):
        r,s = fixture()
        r.find("joint").set("type","fixed")
        with self.assertRaisesRegex(ValueError,"six actuated"): prepare(r,s)
        r,s = fixture()
        s.find("group/chain").set("tip_link","link5")
        with self.assertRaisesRegex(ValueError,"all six"): prepare(r,s)

    def test_missing_collision_and_model_mismatch_rejected(self):
        r,s = fixture()
        s.set("name","wrong")
        with self.assertRaisesRegex(ValueError,"names"): prepare(r,s)
        r,s = fixture()
        link = r.findall("link")[2]
        link.remove(link.find("collision"))
        with self.assertRaisesRegex(ValueError,"Missing collision"): prepare(r,s)

    def test_reject_live_control_tags(self):
        for tag in ("ros2_control","hardware","transmission","gazebo","plugin"):
            r,s = fixture()
            ET.SubElement(r,tag)
            with self.assertRaisesRegex(ValueError,"without control plugins"): prepare(r,s)

    def test_mesh_validation(self):
        r,s = fixture()
        ET.SubElement(r.findall("link")[1].find("collision/geometry"),
                      "mesh", filename="package://test/mesh.stl")
        with self.assertRaisesRegex(ValueError,"Missing robot mesh"):
            prepare(r,s,mesh_exists=lambda _:False)

    def test_nonfinite_joint_limits(self):
        r,s = fixture()
        r.find("joint/limit").set("velocity","nan")
        with self.assertRaisesRegex(ValueError,"finite"): prepare(r,s)

    def test_duplicate_fixed_virtual_joint_removed(self):
        r,s = fixture()
        ET.SubElement(r,"link",name="world")
        j=ET.SubElement(r,"joint",name="world_joint",type="fixed")
        ET.SubElement(j,"parent",link="world")
        ET.SubElement(j,"child",link="link0")
        ET.SubElement(s,"virtual_joint",name="FixedBase",type="fixed",parent_frame="world",child_link="link0")
        m=prepare(r,s)
        self.assertEqual(m["root"],"world")
        self.assertIsNone(ET.fromstring(m["srdf"]).find("virtual_joint"))

    def test_vendor_97_percent_limits_and_stale_profile_rejection(self):
        r,s = fixture()
        r.set("name","aubo_i5")
        s.set("name","aubo_i5")
        names=("shoulder_joint","upperArm_joint","foreArm_joint",
               "wrist1_joint","wrist2_joint","wrist3_joint")
        # Both lower-URDF and lower-vendor cases; no limit may be widened.
        urdf_speeds=(2.5964,2.5964,2.5964,3.1105,3.1105,5.0)
        for joint,name,speed in zip(r.findall("joint"),names,urdf_speeds):
            joint.set("name",name)
            joint.find("limit").set("velocity",str(speed))
        m=prepare(r,s)
        self.assertEqual(m["limit_profile"],"vendor_i5_97")
        for i,j in enumerate(names):
            vendor=3.15 if i<3 else 3.2
            self.assertAlmostEqual(m["limits"][j]["max_velocity"],.97*min(urdf_speeds[i],vendor))
            self.assertAlmostEqual(m["limits"][j]["max_acceleration"],.97*vendor)
        p=planning_parameters(m)
        self.assertEqual(p["robot_description_planning"]["default_velocity_scaling_factor"],1.)
        self.assertEqual(p["robot_description_planning"]["default_acceleration_scaling_factor"],1.)
        self.assertFalse(p["allow_trajectory_execution"])
        self.assertFalse(p["moveit_manage_controllers"])
        expected=expected_limit_parameters(m)
        def params(margin):
            return [SimpleNamespace(type=1,bool_value=v) if isinstance(v,bool)
                    else SimpleNamespace(type=3,double_value=v*margin/.97)
                    for _,v in expected]
        verify_limit_profile(expected,params(.97))
        with self.assertRaisesRegex(RuntimeError,"joint-limit profile differs"):
            verify_limit_profile(expected,params(.95))

    def test_pinned_vendor_model(self):
        vendor = os.environ.get("AUBO_TEST_MODEL_DIR")
        if not vendor:
            self.skipTest("Set AUBO_TEST_MODEL_DIR to directory containing model.urdf and model.srdf.")
        p=Path(vendor)
        m=prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text())
        self.assertEqual(m["name"],"aubo_i5")
        self.assertEqual(m["group"],"manipulator_i5")
        self.assertEqual(m["tip"],"wrist3_Link")
        self.assertEqual(len(m["joints"]),6)
        self.assertEqual(m["limit_profile"],"vendor_i5_97")
        for i,j in enumerate(m["joints"]):
            self.assertAlmostEqual(m["limits"][j]["max_velocity"],.97*(2.5964 if i<3 else 3.1105))
            self.assertAlmostEqual(m["limits"][j]["max_acceleration"],.97*(3.15 if i<3 else 3.2))
        self.assertEqual(len(ET.fromstring(m["srdf"]).findall("disable_collisions")),9)


if __name__ == "__main__":
    unittest.main()
