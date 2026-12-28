import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from core.atx_catalogue import load_catalogue
from core.atx_side_timing import joint_timing_weights
from ui import sprayer_settings


class AuboContextTests(unittest.TestCase):
    def test_old_legacy7_catalogue_rejected_before_geometry(self):
        payload={"status":"ATX_POSE_FEASIBILITY_ONLY","executable":False,
                 "robot_name":"robot1","joint_names":["j"]*7}
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/"old.json"
            file.write_text(json.dumps(payload))
            with patch.dict(os.environ,{"AUBO_PAINTING_MODE":"1"}), \
                    patch("core.aubo_atx.identity",return_value=(["j"]*6,"new")), \
                    patch("core.aubo_atx.validate_profile"):
                with self.assertRaisesRegex(ValueError,"different AUBO model/TCP"):
                    load_catalogue(file,None,None,None,None,None,5,None,None,{},threading.Event(),
                                   tilt_deg=45,progress_callback=lambda _:None)

    def test_six_and_seven_joint_timing_same_relative_difficulty(self):
        poses=[dict(pose_id=i+1,nozzle_mm=[0,0,i%3*10.]) for i in range(9)]
        parts=[dict(pose_ids=list(range(i+1,i+4)),checked_bracket_x_m=[.96,.97])
               for i in (0,3,6)]
        weights=[]
        for n in (6,7):
            stations=[dict(x_m=.96,solutions=[dict(pose_index=i,
                joints_rad=[(i%3)*(.3 if 3<=i<6 else .02)]+[0.]*(n-1)) for i in range(9)])]
            weights.append(joint_timing_weights(parts,dict(poses=poses,stations=stations,joint_names=[str(i) for i in range(n)])))
        self.assertEqual(weights[0],weights[1])
        self.assertGreater(weights[0][1],weights[0][0])

class AuboSprayerProfileTests(unittest.TestCase):
    def test_default_profile_uses_aubo_tcp_collision_dimensions(self):
        from auboi5_painting_moveit.tcp import DEFAULT_TCP
        profile = sprayer_settings.DEFAULT_SPRAYER_PROFILE
        self.assertEqual(profile["gun_body_length_mm"], DEFAULT_TCP["body_length_mm"])
        self.assertEqual(profile["gun_body_diameter_mm"], DEFAULT_TCP["body_diameter_mm"])
        self.assertEqual(profile["gun_collision_clearance_mm"], DEFAULT_TCP["clearance_mm"])
        self.assertEqual(profile["technology"], "Electrostatic")
        self.assertEqual(profile["atomizing_air_pressure_bar"], 0.0)
        self.assertEqual(profile["tcp_to_nozzle_tip_mm"], 0.0)

    def test_legacy_generic_profile_migrates_to_active_aubo_tcp(self):
        tcp = {
            "body_length_mm": 315.0,
            "body_diameter_mm": 50.0,
            "clearance_mm": 3.0,
        }
        legacy = {
            "schema_version": 1,
            "active_profile": "default sprayer",
            "profiles": [{
                "name": "default sprayer",
                "model": "Generic HVLP starting profile",
                "technology": "HVLP air spray",
                "gun_body_length_mm": 220.0,
                "gun_body_diameter_mm": 45.0,
                "gun_collision_clearance_mm": 2.0,
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sprayer_profiles.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with patch("ui.sprayer_settings.load_tcp", return_value=tcp):
                profiles = sprayer_settings.load_sprayer_profiles(path)
            profile = next(p for p in profiles if p["name"] == "default sprayer")
            self.assertEqual(profile["gun_body_length_mm"], 315.0)
            self.assertEqual(profile["gun_body_diameter_mm"], 50.0)
            self.assertEqual(profile["gun_collision_clearance_mm"], 3.0)
            self.assertEqual(profile["technology"], "Electrostatic")
            self.assertEqual(profile["atomizing_air_pressure_bar"], 0.0)
            self.assertEqual(profile["tcp_to_nozzle_tip_mm"], 0.0)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["profiles"][0]["gun_body_length_mm"], 315.0)

    def test_custom_measured_profile_dimensions_are_preserved(self):
        tcp = {
            "body_length_mm": 315.0,
            "body_diameter_mm": 50.0,
            "clearance_mm": 3.0,
        }
        custom = {
            "schema_version": 1,
            "active_profile": "custom powder gun",
            "profiles": [{
                "name": "custom powder gun",
                "model": "Measured custom gun",
                "technology": "Electrostatic",
                "gun_body_length_mm": 260.0,
                "gun_body_diameter_mm": 58.0,
                "gun_collision_clearance_mm": 4.0,
            }],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sprayer_profiles.json"
            path.write_text(json.dumps(custom), encoding="utf-8")
            with patch("ui.sprayer_settings.load_tcp", return_value=tcp):
                profiles = sprayer_settings.load_sprayer_profiles(path)
            profile = next(p for p in profiles if p["name"] == "custom powder gun")
            self.assertEqual(profile["gun_body_length_mm"], 260.0)
            self.assertEqual(profile["gun_body_diameter_mm"], 58.0)
            self.assertEqual(profile["gun_collision_clearance_mm"], 4.0)

