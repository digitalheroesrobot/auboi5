import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"src/auboi5_painting_moveit"))
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
from core.aubo_preview import link_transforms
from core.aubo_replay import PaintGroup, Track
from core.aubo_rviz import STATIONS, station_urdf, station_frame, base_matrix, root_matrix, replay_pose, rviz_config, DOMAIN, ExactReplayTF, tcp_residual, WORLD_AXES_TOPIC, world_axes_markers, TARGET_TOPIC, TRACE_TOPIC, ActualTrace, target_world_points, trajectory_markers, target_pose_lines


class RvizTests(unittest.TestCase):
    def model(self):
        p=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not p:self.skipTest("Pinned vendor model fixture absent")
        p=Path(p)
        return prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text()),DEFAULT_TCP))

    def test_prefixed_urdf_preserves_six_joints_and_geometry(self):
        model=self.model()
        original=ET.fromstring(model["urdf"])
        all_links=set()
        for s in STATIONS:
            robot=ET.fromstring(station_urdf(model,s))
            links={l.get("name") for l in robot.findall("link")}
            self.assertFalse(links & all_links)
            all_links |= links
            self.assertEqual({j.get("name") for j in robot.findall("joint") if j.get("type")=="revolute"},set(model["joints"]))
            for a,b in zip(original.findall("joint"),robot.findall("joint")):
                for tag in ("parent","child"):
                    self.assertEqual(b.find(tag).get("link"), station_frame(s,a.find(tag).get("link")))
                self.assertEqual(ET.tostring(a.find("origin")),ET.tostring(b.find("origin")))
            for a,b in zip(original.findall("link"),robot.findall("link")):
                self.assertEqual([ET.tostring(x) for x in a.findall("collision")],
                                 [ET.tostring(x) for x in b.findall("collision")])

    def test_world_transform_respects_root_offset(self):
        model=self.model()
        q=np.zeros(6)
        world_base=base_matrix({"position":[.94,.655,.8],"rpy_deg":[0,0,180]})
        local=link_transforms(model,q)
        np.testing.assert_allclose(root_matrix(model,world_base)@np.linalg.inv(local[model["root"]]),world_base,atol=1e-12)
        np.testing.assert_allclose(world_base[:3,:3],Rotation.from_euler("z",180,degrees=True).as_matrix(),atol=1e-12)

    def test_gap_is_hold_not_transfer(self):
        a=np.zeros((2,6));a[1]=.1
        b=np.ones((2,6))*.3;b[1]=.4
        track=Track("robot1",Path("r.csv"),(PaintGroup("1",np.array([0,1]),np.array([1.,1.1]),a),
                   PaintGroup("2",np.array([3,4]),np.array([1.3,1.4]),b)),.1)
        q,state,spray=replay_pose(track,1.2,np.zeros(6))
        np.testing.assert_allclose(q,a[-1])
        self.assertIn("Transfer not validated",state)
        self.assertFalse(spray)
        np.testing.assert_allclose(replay_pose(track,1.3,np.zeros(6))[0],b[0])
        self.assertTrue(replay_pose(track,1.3,np.zeros(6))[2])

    def exact_messages(self, model, station, joints, base):
        """Build synthetic ROS edge payloads from the vendor URDF fixture."""
        local=link_transforms(model,joints)
        yield True,"world",station_frame(station,model["root"]),root_matrix(model,base)
        for joint in ET.fromstring(model["urdf"]).findall("joint"):
            parent=joint.find("parent").get("link")
            child=joint.find("child").get("link")
            yield (joint.get("type")=="fixed",station_frame(station,parent),
                   station_frame(station,child),np.linalg.inv(local[parent])@local[child])

    def inject(self, collector, stamp, message):
        static,parent,child,mat=message
        collector.observe(stamp,parent,child,mat[:3,3],
                          Rotation.from_matrix(mat[:3,:3]).as_quat(),static=static)

    def test_exact_tf_ignores_stale_and_future_frames(self):
        model=self.model()
        collector=ExactReplayTF(model)
        stamp=(123,456)
        collector.reset(stamp)
        for i,station in enumerate(STATIONS):
            base=base_matrix({"position":[i,.2*i,.8],"rpy_deg":[0,0,i*60]})
            before=self.exact_messages(model,station,np.zeros(6),base)
            target=np.array([.2,-.3,.1,.4,-.2,.5])
            messages=list(self.exact_messages(model,station,target,base))
            for msg in before:self.inject(collector,(123,455),msg)
            for msg in messages:self.inject(collector,(123,457),msg)
            self.assertIsNone(collector.tcp(station))
            for msg in reversed(messages):self.inject(collector,stamp,msg)
            expected=base@link_transforms(model,target)[model["tip"]]
            distance,angle=tcp_residual(expected,collector.tcp(station))
            self.assertLess(distance,1e-10)
            self.assertLess(angle,1e-10)
        collector.reset((123,458))
        self.assertTrue(all(collector.tcp(s) is None for s in STATIONS))

    def test_exact_tf_detects_real_mismatch_and_incomplete_chain(self):
        model=self.model()
        collector=ExactReplayTF(model)
        stamp=(5,10)
        collector.reset(stamp)
        base=base_matrix({"position":[1.,2.,.8],"rpy_deg":[0,0,60]})
        target=np.array([.2,-.3,.1,.4,-.2,.5])
        messages=list(self.exact_messages(model,"robot2",target,base))
        idx=next(i for i,m in enumerate(messages) if not m[0])
        for i,msg in enumerate(messages):
            if i!=idx:self.inject(collector,stamp,msg)
        self.assertIsNone(collector.tcp("robot2"))
        static,parent,child,mat=messages[idx]
        wrong=mat.copy()
        wrong[:3,3]+=[.001,0,0]
        self.inject(collector,stamp,(static,parent,child,wrong))
        expected=base@link_transforms(model,target)[model["tip"]]
        distance,angle=tcp_residual(expected,collector.tcp("robot2"))
        self.assertAlmostEqual(distance,.001)
        self.assertLess(angle,1e-10)
        with self.assertRaisesRegex(RuntimeError,"Conflicting"):
            self.inject(collector,stamp,messages[idx])

    def test_single_world_origin_axes_and_labeled_positive_directions(self):
        class Marker:
            ADD=0
            ARROW=0
            TEXT_VIEW_FACING=9
            def __init__(self):
                self.header=SimpleNamespace()
                self.pose=SimpleNamespace(position=SimpleNamespace(),orientation=SimpleNamespace(w=0.))
                self.scale=SimpleNamespace()
                self.color=SimpleNamespace()
        markers=world_axes_markers(Marker,SimpleNamespace)
        self.assertEqual(len(markers),7)
        self.assertEqual(len({m.id for m in markers}),7)
        self.assertTrue(all(m.header.frame_id=="world" and m.frame_locked for m in markers))
        arrows=[m for m in markers if m.type==Marker.ARROW]
        for i,m in enumerate(arrows):
            self.assertEqual(vars(m.points[0]),dict(x=0.,y=0.,z=0.))
            end=[m.points[1].x,m.points[1].y,m.points[1].z]
            np.testing.assert_allclose(end,np.eye(3)[i]*.65)
            self.assertEqual(np.argmax([m.color.r,m.color.g,m.color.b]),i)
        labels=[m.text for m in markers if m.type==Marker.TEXT_VIEW_FACING]
        self.assertEqual(labels,["X","Y","Z","(0, 0, 0)"])
        cfg=rviz_config()["Visualization Manager"]["Displays"]
        axes=[d for d in cfg if d.get("Topic",{}).get("Value")==WORLD_AXES_TOPIC]
        self.assertEqual(len(axes),1)
        self.assertEqual(axes[0]["Topic"]["Durability Policy"],"Transient Local")
        self.assertFalse(any(d["Class"] in ("rviz_default_plugins/TF","rviz_default_plugins/Axes") for d in cfg))

    def test_target_waypoints_and_trace_only_use_world_coordinates(self):
        a=PaintGroup("a",np.array([0.,1.]),np.array([1.,1.1]),np.zeros((2,6)),
                     np.array([[.1,.2,.3],[.2,.3,.4]]))
        b=PaintGroup("b",np.array([3.,4.]),np.array([1.3,1.4]),np.zeros((2,6)),
                     np.array([[.4,.5,.6],[.5,.6,.7]]))
        track=Track("robot2",Path("r.csv"),(a,b),.1)
        base=base_matrix(dict(position=[2.,3.,.8],rpy_deg=[0,0,90]))
        targets=target_world_points(track,base)
        np.testing.assert_allclose(targets,np.array([[1.8,3.1,1.1],[1.7,3.2,1.2],[1.5,3.4,1.4],[1.4,3.5,1.5]]))
        trace=ActualTrace()
        def record(x,t,point):
            actual=np.eye(4);actual[:3,3]=point
            return trace.record({"robot2":track},x,t,{"robot2":actual})
        self.assertFalse(record(1.01,.1,[9,0,0]))
        self.assertTrue(record(1.02,.2,[9,1,0]))
        self.assertFalse(record(1.2,2.,[9,2,0])) # transfer gap
        self.assertFalse(record(1.31,3.1,[9,3,0]))
        self.assertTrue(record(1.32,3.2,[9,4,0]))
        trace.break_segment() # seek or missed exact probe
        self.assertFalse(record(1.33,3.3,[9,5,0]))
        self.assertEqual(trace.segments["robot2"],[(9.,0.,0.),(9.,1.,0.),(9.,3.,0.),(9.,4.,0.)])
        self.assertFalse(trace.segments["robot1"])
        trace.clear()
        self.assertFalse(trace.segments["robot2"])
        displays=rviz_config()["Visualization Manager"]["Displays"]
        for topic in (TARGET_TOPIC,TRACE_TOPIC):
            self.assertEqual(sum(d.get("Topic",{}).get("Value")==topic for d in displays),1)

    def test_pose_arrows_follow_csv_quaternion_not_path_tangent(self):
        xyz=np.array([[.1,.2,.3],[.1,.2,.4]])
        quat=np.tile(Rotation.from_euler("x",90,degrees=True).as_quat(),(2,1))
        a=PaintGroup("a",np.array([0.,1.]),np.array([1.,1.1]),np.zeros((2,6)),xyz,quat)
        b=PaintGroup("b",np.array([3.,4.]),np.array([1.3,1.4]),np.zeros((2,6)),xyz+1,quat)
        track=Track("robot2",Path("r.csv"),(a,b),.1)
        base=base_matrix(dict(position=[2.,3.,.8],rpy_deg=[0,0,90]))
        lines,arrows=target_pose_lines(track,base)
        self.assertEqual(len(lines),4)
        self.assertEqual(len(arrows),4)
        for start,end in arrows:
            np.testing.assert_allclose(end-start,[.04,0,0],atol=1e-12)

    def test_dense_target_keeps_entire_path_but_spaced_native_arrows(self):
        n=389
        xyz=np.column_stack((np.linspace(0,.3,n),np.zeros((n,2))))
        quat=np.tile([0.,0.,0.,1.],(n,1))
        group=PaintGroup("a",np.linspace(0,10,n),np.linspace(1,1.3,n),np.zeros((n,6)),xyz,quat)
        track=Track("robot1",Path("r.csv"),(group,),.03)
        lines,arrows=target_pose_lines(track,np.eye(4))
        self.assertEqual(len(lines),2*(n-1))
        self.assertGreaterEqual(len(arrows),5)
        self.assertLessEqual(len(arrows),7)
        for start,end in arrows:np.testing.assert_allclose(end-start,[0,0,.04])
        class Marker:
            ADD=0;DELETE=2;DELETEALL=3;ARROW=0;LINE_LIST=5
            def __init__(self):
                self.header=SimpleNamespace();self.pose=SimpleNamespace(orientation=SimpleNamespace())
                self.scale=SimpleNamespace();self.color=SimpleNamespace()
        bases={s:np.eye(4) for s in STATIONS}
        markers=trajectory_markers(Marker,SimpleNamespace,{"robot1":track},bases,ActualTrace(),targets=True)
        self.assertEqual(markers[0].action,Marker.DELETEALL)
        native=[m for m in markers if getattr(m,"type",None)==Marker.ARROW]
        self.assertEqual(len(native),len(arrows))
        self.assertTrue(all(m.scale.y>m.scale.x and len(m.points)==2 for m in native))

    def test_rviz_displays_exactly_three_description_topics(self):
        self.assertNotEqual(DOMAIN,85)
        cfg=rviz_config()["Visualization Manager"]
        self.assertEqual(cfg["Global Options"]["Fixed Frame"],"world")
        robots=[d for d in cfg["Displays"] if d["Class"]=="rviz_default_plugins/RobotModel"]
        self.assertEqual([d["Description Topic"]["Value"] for d in robots],
                         [f"/{s}/robot_description" for s in STATIONS])
        self.assertTrue(all(d["Description Topic"]["Durability Policy"]=="Transient Local" for d in robots))


if __name__=="__main__":
    unittest.main()



class NozzleReplayTests(unittest.TestCase):
    def test_replay_resolves_both_nozzle_meshes_without_mutating_model(self):
        from auboi5_painting_moveit.tcp import SPRAYER_MESH_URI
        mesh=ROOT.parent/"src"/SPRAYER_MESH_URI.removeprefix("package://")
        bare=dict(urdf='<robot name="test"><link name="wrist"/></robot>',
                  srdf='<robot name="test"><group name="arm"><chain tip_link="wrist"/></group></robot>',
                  group="arm",tip="wrist")
        model=dict(urdf=attach_tcp(bare,DEFAULT_TCP)[0])
        for station in STATIONS:
            xml=ET.fromstring(station_urdf(model,station,mesh_path=lambda _:mesh))
            self.assertEqual([m.get("filename") for m in xml.iter("mesh")],[mesh.as_uri()]*2)
            self.assertEqual(xml.find("joint/child").get("link"),station+"_sprayer_tcp")
        self.assertEqual(model["urdf"].count(SPRAYER_MESH_URI),2)
        with self.assertRaises(FileNotFoundError):
            station_urdf(model,STATIONS[0],mesh_path=lambda _:mesh.with_suffix(".missing"))

    def test_description_mount_includes_vendor_root_offset_once(self):
        from core.aubo_workplace import migrate_settings,station_matrix
        import json
        settings=migrate_settings(json.loads((ROOT/"config/world_robot_settings.json").read_text()))
        xml='<robot name="i5"><link name="world"/><link name="base_link"/><joint name="vendor" type="fixed"><parent link="world"/><child link="base_link"/><origin xyz=".01 -.04 .2" rpy="0 0 .4"/></joint>'
        names=[f"j{i}" for i in range(6)]
        parent="base_link"
        for name in names:
            xml+=f'<link name="{name}"/><joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{name}"/><limit lower="-3" upper="3"/></joint>'
            parent=name
        model=dict(root="world",base="base_link",urdf=xml+"</robot>",joints=names,initial=dict.fromkeys(names,0.))
        for station in STATIONS:
            mount=station_matrix(settings["robots"][station])
            description=station_urdf(model,station,world_base=mount)
            frames=link_transforms(dict(model,urdf=description,base="world"),np.zeros(6))
            np.testing.assert_allclose(frames[station+"_base_link"],mount,atol=1e-12)
            self.assertEqual(description.count('<parent link="world"'),1)
