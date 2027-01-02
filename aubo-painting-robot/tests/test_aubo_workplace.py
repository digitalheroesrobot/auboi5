import unittest
import numpy as np
from types import SimpleNamespace
import tempfile
from pathlib import Path
import struct
import os
from core.aubo_workplace import (migrate_settings,station_matrix,local_boxes,world_boxes,
    visual_boxes,signature,require_signature,WorkplaceGuard,verify_conveyor_context,_stl_vertices)
from core.aubo_rviz import workplace_markers,rviz_config,WORKPLACE_TOPIC

class WorkplaceTests(unittest.TestCase):
    def settings(self):
        return {"robots":{
            "robot1":{"position":[.94,.655,.8],"rpy_deg":[0,0,180.]},
            "robot2":{"position":[.395,-.5,.5],"rpy_deg":[0,0,60.]},
            "robot3":{"position":[1.7,-.45,.8],"rpy_deg":[0,0,90.]}}}

    def test_migrate_default_mount_and_preserve_operator_edits(self):
        old=self.settings();new=migrate_settings(old)
        for name,yaw in (("robot1",0),("robot2",180),("robot3",180)):
            b=new["robots"][name]
            expected={"robot1":[.94,.64,.8],"robot2":[.395,-.5,.6],"robot3":[1.7,-.55,.8]}
            self.assertEqual(expected[name],b["position"])
            self.assertEqual(b["rpy_deg"],[0,0,yaw])
            # Actual AUBO nominal nozzle local -Y points toward conveyor Y=0.
            direction=station_matrix(b)[:3,:3]@[0.,-1.,0.]
            self.assertLess(direction[1]*b["position"][1],0)
        new["robots"]["robot2"]["rpy_deg"]=[0,0,170]
        self.assertEqual(migrate_settings(new),new)

    def test_v3_only_changes_second_mount_height(self):
        from copy import deepcopy
        saved = migrate_settings(self.settings())
        saved["aubo_workplace_version"] = 3
        saved["robots"]["robot1"]["position"][1] = .631
        saved["robots"]["robot2"] = dict(position=[.417,-.48,.5], rpy_deg=[1,2,177])
        saved["robots"]["robot3"]["position"][1] = -.49
        expected = deepcopy(saved)
        expected["aubo_workplace_version"] = 4
        expected["robots"]["robot2"]["position"][2] = .6
        self.assertEqual(migrate_settings(saved), expected)
        self.assertEqual(saved["robots"]["robot2"]["position"][2], .5)
        self.assertEqual(migrate_settings(expected), expected)

    def test_robot2_mount_from_installed_settings(self):
        import xml.etree.ElementTree as ET
        from core.aubo_rviz import station_urdf
        from core.aubo_workplace import saved_bases
        workspace = Path(__file__).resolve().parents[2]
        base = saved_bases(workspace)["robot2"]
        model = dict(root="base_link", urdf='<robot name="test"><link name="base_link"/></robot>',
                     joints=[], initial={}, base="base_link")
        from unittest.mock import patch
        with patch("core.aubo_rviz.root_matrix", side_effect=lambda model,b:b):
            xml = station_urdf(model, "robot2", world_base=base)
        joint = ET.fromstring(xml).find("joint[@name='robot2_cell_mount']")
        self.assertEqual(joint.get("type"), "fixed")
        self.assertAlmostEqual(float(joint.find("origin").get("xyz").split()[2]), .6)

    def test_read_only_station_fields_preserve_calibration(self):
        import json
        from copy import deepcopy
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("Qt unavailable")
        from ui.world_robot_settings import (WorldRobotSettingsDialog,
            load_world_robot_settings, save_world_robot_settings)
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"world_robot_settings.json"
            config = migrate_settings(self.settings())
            config["robots"]["robot1"]["position"][0] = .94001234
            path.write_text(json.dumps(config))
            saved = load_world_robot_settings(path)
            dialog = WorldRobotSettingsDialog(saved)
            for name in config["robots"]:
                fields = dialog._input_fields["robot",name]
                self.assertEqual(len(fields),6)
                self.assertTrue(all(field.isReadOnly() for field in fields))
            self.assertEqual(dialog._input_fields["robot","robot2"][2].value(),.6)
            dialog._input_fields["robot","robot2"][2].setValue(.9)
            product = dialog._input_fields["product","world"][2]
            self.assertFalse(product.isReadOnly())
            product.setValue(1.25)
            dialog._workspace_motion_fields["workspace_conveyor_speed_mm_s"].setValue(35.)
            dialog._save()
            save_world_robot_settings(path,dialog.settings)
            loaded = load_world_robot_settings(path)
            self.assertEqual(loaded["robots"],config["robots"])
            self.assertEqual(loaded["product_world"]["position"][2],1.25)
            self.assertEqual(loaded["workspace_conveyor_speed_mm_s"],35.)
            changed = deepcopy(loaded)
            changed["robots"]["robot3"]["rpy_deg"][2] = 10.
            with self.assertRaisesRegex(ValueError,"read-only"):
                save_world_robot_settings(path,changed)
            self.assertEqual(load_world_robot_settings(path),loaded)

    def test_robot3_v2_upgrade_and_urdf_mount(self):
        import xml.etree.ElementTree as ET
        from unittest.mock import patch
        from core.aubo_rviz import station_urdf
        saved=migrate_settings(self.settings())
        saved["aubo_workplace_version"]=2
        pose=saved["robots"]["robot3"]
        pose["position"][1]=-.45
        new=migrate_settings(saved)
        base=station_matrix(new["robots"]["robot3"])
        model=dict(root="base",urdf='<robot name="test"><link name="base"/></robot>')
        with patch("core.aubo_rviz.root_matrix",side_effect=lambda model,b:b):
            xml=station_urdf(model,"robot3",world_base=base)
        origin=ET.fromstring(xml).find("joint[@name='robot3_cell_mount']/origin")
        self.assertEqual(list(map(float,origin.get("xyz").split())),[1.7,-.55,.8])
        pose["position"][1]=-.48
        self.assertEqual(migrate_settings(saved)["robots"],saved["robots"])
        new["robots"]["robot3"]["position"][1]=-.45
        self.assertEqual(migrate_settings(new),new)

    def test_existing_station_upgrade_once(self):
        from copy import deepcopy
        saved=migrate_settings(self.settings())
        saved["aubo_workplace_version"]=1
        saved["robots"]["robot1"]["position"][1]=.655
        saved["robots"]["robot2"]["rpy_deg"][2]=127.
        saved["product_world"]={"position":[.59,.005,1.2]}
        expected=deepcopy(saved)
        expected["aubo_workplace_version"]=4
        expected["robots"]["robot1"]["position"][1]=.640
        self.assertEqual(migrate_settings(saved),expected)
        saved["robots"]["robot1"]["rpy_deg"][2]=20.
        custom=migrate_settings(saved)
        self.assertEqual(custom["robots"],saved["robots"])
        custom["robots"]["robot1"]["rpy_deg"][2]=0.
        self.assertEqual(migrate_settings(custom),custom)

    def test_archived_aubo_initial_tcp_faces_inward_below_ceiling(self):
        fixture=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not fixture:self.skipTest("Pinned AUBO URDF fixture unavailable")
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp,DEFAULT_TCP
        from core.aubo_preview import link_transforms
        p=Path(fixture)
        model=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text()),DEFAULT_TCP))
        tcp=link_transforms(model,np.zeros(6))[model["tip"]]
        poses=migrate_settings(self.settings())["robots"]
        for station,pose in poses.items():
            world=station_matrix(pose)@tcp
            self.assertLess(world[2,3],2.2)
            self.assertLess(world[1,2]*pose["position"][1],0.)
            self.assertLess(abs(world[1,3]),abs(pose["position"][1]))

    def test_transformed_walls_have_exact_world_faces_all_stations(self):
        for name,pose in migrate_settings(self.settings())["robots"].items():
            b=station_matrix(pose)
            for key,(local,size) in local_boxes(b).items():
                world=b@local
                expected,expected_size=world_boxes([b])[key]
                np.testing.assert_allclose(world,expected,atol=1e-12)
                np.testing.assert_allclose(size,expected_size)
                low=world[:3,3]-size/2;high=world[:3,3]+size/2
                if key=="side_wall":
                    self.assertAlmostEqual(low[1],.75)
                    self.assertAlmostEqual(low[0],0)
                    self.assertAlmostEqual(high[0],5.1)
                else:self.assertAlmostEqual(low[2],2.2)
            token=signature(name,b)
            require_signature({"workplace_sha256":token},name,b)
            changed=b.copy();changed[0,3]+=.01
            with self.assertRaisesRegex(ValueError,"Workplace"):
                require_signature({"workplace_sha256":token},name,changed)
            with self.assertRaises(ValueError):require_signature({},name,b)
            local=np.linalg.inv(b)@np.eye(4)
            verify_conveyor_context(b,local,{"axis":b[:3,:3].T@[1.,0.,0.],"current_x":0.})
            with self.assertRaises(ValueError):verify_conveyor_context(b,local,{"axis":[0,0,1],"current_x":0.})

    def test_guard_checks_body_not_only_tcp(self):
        # Isolated dummy model with six revolute links and collision box
        # protruding from base; no vendor mesh needed for this guard test.
        joints=[f"j{i}" for i in range(6)]
        xml='<robot name="test"><link name="base"><collision><geometry><box size=".1 .1 .1"/></geometry></collision></link>'
        parent="base"
        for i,j in enumerate(joints):
            child=f"l{i}"
            xml+=f'<link name="{child}"/><joint name="{j}" type="revolute"><parent link="{parent}"/><child link="{child}"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
            parent=child
        xml+='</robot>'
        model=dict(urdf=xml,base="base",root="base",tip="l5",joints=joints)
        guard=WorkplaceGuard(model,lambda _:None)
        b=np.eye(4);b[:3,3]=[1,.65,.8]
        self.assertIsNone(guard.conflict(b,np.zeros(6)))
        b[1,3]=.72
        self.assertIn("+Y wall",guard.conflict(b,np.zeros(6)))
        b[:3,3]=[1,-.3,2.18]
        self.assertIn("ceiling",guard.conflict(b,np.zeros(6)))
        b[:3,3]=[5.3,.8,.8]
        self.assertIsNone(guard.conflict(b,np.zeros(6)))

    def test_visual_panels_use_same_boundary_faces(self):
        class Marker:
            CUBE=1;ADD=0
            def __init__(self):
                self.header=SimpleNamespace();self.pose=SimpleNamespace(position=SimpleNamespace(),orientation=SimpleNamespace())
                self.color=SimpleNamespace();self.scale=SimpleNamespace()
        wall,ceiling=workplace_markers(Marker)
        self.assertAlmostEqual(wall.pose.position.y-wall.scale.y/2,.75)
        self.assertAlmostEqual(ceiling.pose.position.z-ceiling.scale.z/2,2.2)
        self.assertEqual(sum(d.get("Topic",{}).get("Value")==WORKPLACE_TOPIC for d in rviz_config()["Visualization Manager"]["Displays"]),1)

    def test_binary_stl_collision_vertices(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"mesh.stl"
            p.write_bytes(bytes(80)+struct.pack("<I",1)+struct.pack("<12fH",0,0,1,0,0,0,1,0,0,0,1,0,0))
            self.assertEqual(_stl_vertices(p).shape,(3,3))


class ReplayWallTests(unittest.TestCase):
    def test_robot1_fixed_base_wall_recovery(self):
        from core.aubo_cell_collision import replay_wall_proposal
        from copy import deepcopy
        joints=[f"j{i}" for i in range(6)]
        xml='<robot name="test"><link name="base_link"><collision><geometry><box size=".1 .1948 .1"/></geometry></collision></link>'
        parent="base_link"
        for j in joints:
            xml+=f'<link name="{j}"/><joint name="{j}" type="revolute"><parent link="{parent}"/><child link="{j}"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>'
            parent=j
        model=dict(urdf=xml+'</robot>',root="base_link",base="base_link",joints=joints,
                   initial=dict.fromkeys(joints,0.))
        settings=migrate_settings(WorkplaceTests().settings())
        settings["robots"]["robot1"]["position"][1]=.655
        original=deepcopy(settings)
        new,why,gap=replay_wall_proposal(model,None,settings,None)
        self.assertIn("0.7524",why)
        self.assertEqual(settings,original)
        self.assertGreaterEqual(gap,.010)
        original["robots"]["robot1"]["position"][1]=.64
        self.assertEqual(new,original)
        self.assertIsNone(replay_wall_proposal(model,None,new,None))
        cad=(np.array([[.9,.59,.8],[.97,.59,.8],[.94,.60,.81]]),np.array([[0,1,2]]),np.eye(4))
        with self.assertRaisesRegex(ValueError,"No parked solution"):
            replay_wall_proposal(model,None,settings,cad)
        settings["robots"]["robot2"]["position"]=[.94,.50,.8]
        with self.assertRaisesRegex(ValueError,"No parked solution"):
            replay_wall_proposal(model,None,settings,None)
