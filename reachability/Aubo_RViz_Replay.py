#!/usr/bin/env python3
"""Own a localhost-only ROS 2/RViz replay session. No hardware drivers or commands.

JSON line control over stdin; JSON event lines prefixed AUBO_REPLAY for the GUI.
The worker loads and verifies the original AT4 CSV/joint pair itself.
"""
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE/"aubo-painting-robot"), str(WORKSPACE/"src/auboi5_painting_moveit")]

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from core.aubo_preview import load_model, link_transforms
from core.aubo_replay import STATIONS, load_track, clock
from core.aubo_rviz import DOMAIN, station_frame, station_urdf, base_matrix, root_matrix, replay_pose, rviz_config


def event(kind, **data):
    print("AUBO_REPLAY "+json.dumps(dict(kind=kind,**data),allow_nan=False),flush=True)


def set_pose(pose, matrix):
    p = matrix[:3,3]
    r = Rotation.from_matrix(matrix[:3,:3]).as_quat()
    pose.position.x,pose.position.y,pose.position.z = map(float,p)
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w = map(float,r)


def run(directory):
    if os.environ.get("ROS_DOMAIN_ID") != str(DOMAIN) or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError(f"Replay requires localhost-only ROS domain {DOMAIN}.")
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from rclpy.time import Time
    from ament_index_python.packages import get_package_prefix
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import TransformStamped
    from visualization_msgs.msg import Marker, MarkerArray
    from tf2_ros import StaticTransformBroadcaster, Buffer, TransformListener
    from tf2_msgs.msg import TFMessage

    directory = Path(directory)
    settings = json.loads((directory/"settings.json").read_text())
    model,_ = load_model(WORKSPACE)
    from auboi5_painting_moveit.tcp import model_identity
    if settings["model_sha256"] != model_identity(model):
        raise ValueError("Robot/TCP changed before ROS replay started.")
    bases = {s:base_matrix(settings["robots"][s]) for s in STATIONS}
    nominal = [model["initial"][j] for j in model["joints"]]
    commands = queue.Queue()
    stopping = threading.Event()
    def read_commands():
        try:
            for line in sys.stdin:
                commands.put(json.loads(line))
        except Exception:
            traceback.print_exc()
        finally:
            stopping.set()
    threading.Thread(target=read_commands,daemon=True).start()
    lockpath = Path.home()/".cache/auboi5/simulation/domain-86.lock"
    lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another RViz replay owns domain 86; close it first.")
        rclpy.init()
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_: stopping.set())
        node = None
        children = []
        try:
            node = rclpy.create_node("aubo_replay")
            # Never publish on a pre-existing unrelated ROS graph.
            deadline = time.monotonic()+2.5
            while time.monotonic()<deadline and not stopping.is_set():
                rclpy.spin_once(node,timeout_sec=.1)
                peers=[(n,ns) for n,ns in node.get_node_names_and_namespaces()
                       if (n,ns)!=("aubo_replay","/") and not
                       (ns=="/" and re.fullmatch(r"_ros2cli_daemon(?:_86(?:_[0-9a-fA-F]{32})?)?",n))]
                if peers:
                    raise RuntimeError(f"Domain 86 is occupied: {peers}")
            if stopping.is_set():
                return
            def launch(package,executable,args):
                binary = Path(get_package_prefix(package))/"lib"/package/executable
                # Ensure child nodes also exit if their owning worker is killed.
                bootstrap = ("import ctypes,os,signal,sys; "
                             "libc=ctypes.CDLL(None,use_errno=True); "
                             "assert libc.prctl(1,signal.SIGTERM,0,0,0)==0; "
                             "assert os.getppid()==int(sys.argv[1]); "
                             "os.execv(sys.argv[2],sys.argv[2:])")
                proc = subprocess.Popen([sys.executable,"-c",bootstrap,str(os.getpid()),str(binary),*args],
                                        stdin=subprocess.DEVNULL)
                children.append(proc)
                return proc
            pubs = {}
            for s in STATIONS:
                params = directory/f"{s}.yaml"
                params.write_text(yaml.safe_dump({f"/{s}/robot_state_publisher":{"ros__parameters":{
                    "robot_description":station_urdf(model,s),"publish_frequency":100.,
                    "use_sim_time":False}}}))
                launch("robot_state_publisher","robot_state_publisher",
                       ["--ros-args","-r",f"__ns:=/{s}","--params-file",str(params)])
                pubs[s]=node.create_publisher(JointState,f"/{s}/joint_states",10)
            static = StaticTransformBroadcaster(node)
            transforms = []
            for s in STATIONS:
                mat = root_matrix(model,bases[s])
                tf = TransformStamped()
                tf.header.frame_id = "world"
                tf.child_frame_id = station_frame(s,model["root"])
                tf.header.stamp = node.get_clock().now().to_msg()
                tf.transform.translation.x,tf.transform.translation.y,tf.transform.translation.z = map(float,mat[:3,3])
                tf.transform.rotation.x,tf.transform.rotation.y,tf.transform.rotation.z,tf.transform.rotation.w = map(float,Rotation.from_matrix(mat[:3,:3]).as_quat())
                transforms.append(tf)
            static.sendTransform(transforms)
            buffer=Buffer()
            listener=TransformListener(buffer,node)
            # Track actual dynamic TF stamps, so the live monitor never
            # mistakes interpolation across an AT4 discontinuity for a sample.
            dynamic_links={j.find("child").get("link") for j in ET.fromstring(model["urdf"]).findall("joint")
                           if j.get("type")=="revolute"}
            expected_children={s:{station_frame(s,l) for l in dynamic_links} for s in STATIONS}
            seen_stamps={s:deque(maxlen=512) for s in STATIONS}
            def receive_tf(msg):
                by_stamp={}
                for tf in msg.transforms:
                    key=(tf.header.stamp.sec,tf.header.stamp.nanosec)
                    by_stamp.setdefault(key,set()).add(tf.child_frame_id)
                for key,frames in by_stamp.items():
                    for s in STATIONS:
                        if expected_children[s].issubset(frames):
                            seen_stamps[s].append(key)
            tf_subscription=node.create_subscription(TFMessage,"/tf",receive_tf,100)
            marker_pub = node.create_publisher(MarkerArray,"/aubo_replay/markers",
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            product = settings.get("product_matrix")
            if product is not None:
                product = np.asarray(product,float)
                if product.shape!=(4,4) or not np.isfinite(product).all():
                    raise ValueError("Invalid CAD product transform.")
            tracks = {}
            origin=duration=speed=elapsed=0.
            started=None
            def check_children():
                for proc in children:
                    if proc.poll() is not None:
                        raise RuntimeError(f"ROS/RViz process exited ({proc.returncode}).")
            def publish():
                x=origin+elapsed*speed
                stamp=node.get_clock().now().to_msg()
                markers=[]
                states={}
                sample_joints={}
                for i,s in enumerate(STATIONS):
                    track=tracks.get(s)
                    q,state,spray=replay_pose(track,x,nominal)
                    msg=JointState()
                    msg.header.stamp=stamp
                    msg.name=list(model["joints"])
                    msg.position=list(map(float,q))
                    pubs[s].publish(msg)
                    sample_joints[s]=np.asarray(q,float)
                    states[s]=dict(state=state,path=track.path.name if track else "",spray=bool(spray))
                    label=Marker()
                    label.header.frame_id="world"
                    label.header.stamp=stamp
                    label.ns="station";label.id=i
                    label.type=Marker.TEXT_VIEW_FACING;label.action=Marker.ADD
                    label.pose.orientation.w=1.
                    label.pose.position.x,label.pose.position.y,label.pose.position.z=map(float,bases[s][:3,3]+[0,0,1.15])
                    label.scale.z=.075
                    label.color.r,label.color.g,label.color.b,label.color.a=(.2,1.,.5,1.) if spray else (1.,.8,.3,1.)
                    label.text=s.upper()+"\n"+state
                    markers.append(label)
                    arrow=Marker()
                    arrow.header.frame_id=station_frame(s,model["tip"])
                    arrow.frame_locked=True
                    arrow.ns="spray";arrow.id=i
                    arrow.type=Marker.ARROW
                    arrow.action=Marker.ADD if spray else Marker.DELETE
                    # Marker arrow default +X; nozzle spray axis +Z.
                    arrow.pose.orientation.y=-.7071067811865476
                    arrow.pose.orientation.w=.7071067811865476
                    arrow.scale.x=.15;arrow.scale.y=.012;arrow.scale.z=.012
                    arrow.color.r=1.;arrow.color.g=.55;arrow.color.b=.1;arrow.color.a=1.
                    markers.append(arrow)
                if product is not None:
                    mat=product.copy()
                    if tracks:mat[0,3]=x
                    marker=Marker()
                    marker.header.frame_id="world";marker.header.stamp=stamp
                    marker.ns="product";marker.id=0;marker.type=Marker.MESH_RESOURCE;marker.action=Marker.ADD
                    marker.mesh_resource=(directory/"product.stl").resolve().as_uri()
                    marker.scale.x=marker.scale.y=marker.scale.z=1.
                    marker.color.r=.65;marker.color.g=.75;marker.color.b=.85;marker.color.a=.9
                    set_pose(marker.pose,mat)
                    markers.append(marker)
                marker_pub.publish(MarkerArray(markers=markers))
                return states,x,stamp,sample_joints
            # Verify actual TF from every RSP (not merely expected local FK).
            deadline=time.monotonic()+15.
            verified=False
            expected={s:bases[s]@link_transforms(model,nominal)[model["tip"]] for s in STATIONS}
            while time.monotonic()<deadline and not stopping.is_set():
                check_children()
                publish()
                rclpy.spin_once(node,timeout_sec=.05)
                valid=True
                for s in STATIONS:
                    frame=station_frame(s,model["tip"])
                    try:
                        tf=buffer.lookup_transform("world",frame,Time()).transform
                        p=np.array([tf.translation.x,tf.translation.y,tf.translation.z])
                        q=[tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w]
                        angle=(Rotation.from_matrix(expected[s][:3,:3]).inv()*Rotation.from_quat(q)).magnitude()
                        valid &= np.linalg.norm(p-expected[s][:3,3])<1e-6 and angle<1e-6
                    except Exception:
                        valid=False
                if valid:
                    verified=True
                    break
            if stopping.is_set():return
            if not verified:raise RuntimeError("Three-robot ROS TF verification timed out.")
            config=directory/"three_robots.rviz"
            config.write_text(yaml.safe_dump(rviz_config(),sort_keys=False))
            rviz=launch("rviz2","rviz2",["-d",str(config),"-f","world"])
            # RViz must actually subscribe to all three descriptions, not merely
            # have an alive process. The isolated graph has no other consumers.
            deadline=time.monotonic()+25.
            while time.monotonic()<deadline and not stopping.is_set():
                check_children()
                publish()
                rclpy.spin_once(node,timeout_sec=.05)
                if all(node.count_subscribers(f"/{s}/robot_description")>0 for s in STATIONS):
                    break
            else:
                if stopping.is_set():return
                raise RuntimeError("RViz did not subscribe to all three robot descriptions.")
            event("ready",domain=DOMAIN,stations=list(STATIONS))
            last_state=0.
            last_probe=0.
            pending=None
            verified_frames=0
            missing_probes=0
            while rclpy.ok() and not stopping.is_set():
                if rviz.poll() is not None:
                    event("closed")
                    break
                check_children()
                while True:
                    try:cmd=commands.get_nowait()
                    except queue.Empty:break
                    try:
                        action=cmd["action"]
                        if action=="close":
                            stopping.set();break
                        if action in ("load","clear"):
                            pending=None
                            last_probe=time.monotonic()
                            started=None
                            station=cmd["station"]
                            if station not in STATIONS:raise ValueError("Unknown station.")
                            candidate=dict(tracks)
                            if action=="load":
                                candidate[station]=load_track(cmd["path"],station,model,settings["workspace_conveyor_speed_mm_s"])
                            else:candidate.pop(station,None)
                            origin,duration,speed=clock(candidate.values())
                            tracks=candidate;elapsed=0.
                        elif action=="play" and duration>0:
                            if elapsed>=duration:
                                elapsed=0.;pending=None;last_probe=time.monotonic()
                            started=time.monotonic()-elapsed
                        elif action=="pause":
                            started=None
                        elif action=="reset":
                            pending=None;last_probe=time.monotonic()
                            started=None;elapsed=0.
                        elif action=="seek":
                            pending=None;last_probe=time.monotonic()
                            fraction=float(cmd["fraction"])
                            if not np.isfinite(fraction):raise ValueError("Invalid seek.")
                            elapsed=duration*min(1.,max(0.,fraction))
                            if started is not None:started=time.monotonic()-elapsed
                    except Exception as exc:
                        event("error",message=str(exc))
                if started is not None:
                    elapsed=min(duration,time.monotonic()-started)
                    if elapsed>=duration:started=None
                states,x,stamp,sample_joints=publish()
                now=time.monotonic()
                if pending is None and now-last_probe>=.5:
                    wanted={s:bases[s]@link_transforms(model,q)[model["tip"]]
                            for s,q in sample_joints.items()}
                    pending=(Time.from_msg(stamp),(stamp.sec,stamp.nanosec),wanted,now)
                    last_probe=now
                if pending is not None:
                    probe_time,stamp_key,wanted,begin=pending
                    received={}
                    for s in STATIONS:
                        if stamp_key not in seen_stamps[s]:continue
                        try:
                            received[s]=buffer.lookup_transform("world",station_frame(s,model["tip"]),probe_time).transform
                        except Exception:
                            pass
                    if len(received)==len(STATIONS):
                        for s,tf in received.items():
                            p=np.array([tf.translation.x,tf.translation.y,tf.translation.z])
                            q=[tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w]
                            angle=(Rotation.from_matrix(wanted[s][:3,:3]).inv()*Rotation.from_quat(q)).magnitude()
                            if np.linalg.norm(p-wanted[s][:3,3])>1e-6 or angle>1e-6:
                                raise RuntimeError(f"{s}: live RViz TCP differs from replay sample.")
                        verified_frames+=1
                        missing_probes=0
                        pending=None
                    elif now-begin>2.:
                        pending=None
                        missing_probes+=1
                        if missing_probes>=3:
                            raise RuntimeError("Live three-robot TF replay stalled.")
                if time.monotonic()-last_state>=.1:
                    event("state",elapsed=elapsed,duration=duration,x=x,playing=started is not None,stations=states,verified_frames=verified_frames)
                    last_state=time.monotonic()
                # Drain pending TF callbacks from all three state publishers.
                for _ in range(8):
                    rclpy.spin_once(node,timeout_sec=0.)
                time.sleep(.025)
        finally:
            for proc in reversed(children):
                if proc.poll() is None:proc.terminate()
            for proc in children:
                try:proc.wait(timeout=3.)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if node is not None:node.destroy_node()
            if rclpy.ok():rclpy.shutdown()


if __name__=="__main__":
    try:run(sys.argv[1])
    except Exception as exc:
        event("fatal",message=str(exc))
        traceback.print_exc()
        sys.exit(1)
