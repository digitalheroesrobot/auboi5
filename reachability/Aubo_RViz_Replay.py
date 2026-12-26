#!/usr/bin/env python3
"""Own a localhost-only ROS 2/RViz replay session. No hardware drivers or commands.

JSON line control over stdin; JSON event lines prefixed AUBO_REPLAY for the GUI.
The worker loads and verifies the original AT4 CSV/joint pair itself.
"""
import fcntl
import hashlib
import shutil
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

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE/"aubo-painting-robot"), str(WORKSPACE/"src/auboi5_painting_moveit")]

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from core.aubo_preview import load_model, link_transforms
from core.aubo_replay import STATIONS, load_track, clock
from core.aubo_rviz import DOMAIN, station_frame, station_urdf, base_matrix, root_matrix, replay_pose, rviz_config, ExactReplayTF, tcp_residual, WORLD_AXES_TOPIC, world_axes_markers, TARGET_TOPIC, TRACE_TOPIC, ActualTrace, trajectory_markers


def event(kind, **data):
    print("AUBO_REPLAY "+json.dumps(dict(kind=kind,**data),allow_nan=False),flush=True)


def set_pose(pose, matrix):
    p = matrix[:3,3]
    r = Rotation.from_matrix(matrix[:3,:3]).as_quat()
    pose.position.x,pose.position.y,pose.position.z = map(float,p)
    pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w = map(float,r)


def renderer_binary(stopping):
    """Build the host once per source revision in an isolated user cache."""
    source=WORKSPACE/"src/auboi5_rviz_renderpanel_host"
    digest=hashlib.sha256()
    for path in sorted(source.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(source)).encode())
            digest.update(path.read_bytes())
    digest.update(os.environ.get("ROS_DISTRO","humble").encode())
    build=Path.home()/".cache/auboi5/rviz-renderpanel"/digest.hexdigest()[:24]
    binary=build/"rviz_renderpanel_host"
    marker=build/"build-complete"
    if marker.is_file() and binary.is_file() and os.access(binary,os.X_OK):
        return binary
    if shutil.which("cmake") is None:
        raise RuntimeError("Install cmake, build-essential and qtbase5-dev to build the native RViz host.")
    event("building_renderer")
    build.mkdir(parents=True,exist_ok=True)
    for command in (["cmake","-S",str(source),"-B",str(build),"-DCMAKE_BUILD_TYPE=Release"],
                    ["cmake","--build",str(build),"--parallel","2"]):
        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,start_new_session=True)
        deadline=time.monotonic()+300.
        try:
            while proc.poll() is None:
                if stopping.wait(.1):return None
                if time.monotonic()>deadline:raise RuntimeError("Native RViz host build timed out.")
            if proc.returncode:
                raise RuntimeError("Native RViz host build failed. Install build-essential cmake qtbase5-dev ros-humble-rviz-common ros-humble-rviz-rendering ros-humble-rviz-default-plugins. Check build output.")
        finally:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    proc.wait()
    if not binary.is_file():raise RuntimeError("Native RViz host build did not produce an executable.")
    marker.touch()
    return binary


def run(directory):
    if os.environ.get("ROS_DOMAIN_ID") != str(DOMAIN) or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError(f"Replay requires localhost-only ROS domain {DOMAIN}.")
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from ament_index_python.packages import get_package_prefix
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import TransformStamped, Point
    from visualization_msgs.msg import Marker, MarkerArray
    from tf2_ros import StaticTransformBroadcaster
    from tf2_msgs.msg import TFMessage

    event("progress",percent=8,message="Checking installed AUBO model and replay settings")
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
            event("progress",percent=15,message="Checking isolated ROS domain 86")
            node = rclpy.create_node("aubo_replay")
            # Never publish on a pre-existing unrelated ROS graph. A just-
            # closed replay may remain in DDS discovery briefly; wait only for
            # its known node names to disappear, never kill or reuse them.
            begun=time.monotonic()
            empty_since=None
            old_names={("robot_state_publisher",f"/{station}") for station in STATIONS}
            old_names.update({("aubo_rviz_renderpanel","/"),("rviz2","/")})
            last_report=0.
            while not stopping.is_set():
                rclpy.spin_once(node,timeout_sec=.1)
                now=time.monotonic()
                nodes=[tuple(n) for n in node.get_node_names_and_namespaces()]
                peers=[(n,ns) for n,ns in nodes
                       if (n,ns)!=("aubo_replay","/") and not
                       (ns=="/" and re.fullmatch(r"_ros2cli_daemon(?:_86(?:_[0-9a-fA-F]{32})?)?",n))]
                if nodes.count(("aubo_replay","/"))>1:peers.append(("aubo_replay","/"))
                if any(peer not in old_names for peer in peers):
                    raise RuntimeError(f"Domain 86 is occupied by unrelated ROS nodes: {peers}")
                if peers:
                    empty_since=None
                    if now-last_report>1.:
                        event("progress",percent=15,message="Waiting for earlier replay nodes to leave DDS discovery")
                        last_report=now
                    if now-begun>8.:
                        raise RuntimeError(f"Domain 86 is still occupied: {peers}. Close the previous replay.")
                else:
                    if empty_since is None:empty_since=now
                    if now-empty_since>=2.5:break
                    if now-begun>12.:
                        raise RuntimeError("Domain 86 did not become stably empty. Check replay.log.")
            if stopping.is_set():
                return
            event("progress",percent=25,message="Preparing native RViz renderer")
            def launch(package,executable,args,*,binary=None):
                if binary is None:binary = Path(get_package_prefix(package))/"lib"/package/executable
                # Ensure child nodes also exit if their owning worker is killed.
                bootstrap = ("import ctypes,os,signal,sys; "
                             "libc=ctypes.CDLL(None,use_errno=True); "
                             "assert libc.prctl(1,signal.SIGTERM,0,0,0)==0; "
                             "assert os.getppid()==int(sys.argv[1]); "
                             "os.execv(sys.argv[2],sys.argv[2:])")
                proc = subprocess.Popen([sys.executable,"-c",bootstrap,str(os.getpid()),str(binary),*args],
                                        stdin=subprocess.DEVNULL)
                proc.replay_role=package or "RViz RenderPanel"
                children.append(proc)
                return proc
            embed=settings.get("embed_rviz") is True
            if embed:
                from core.aubo_rviz_window import requirements,owned_window_id
                requirements()
                host_binary=renderer_binary(stopping)
                if host_binary is None or stopping.is_set():return
            event("progress",percent=35,message="Launching all three robot state publishers")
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
            # A single TF collector avoids duplicate subscription backlog.
            # Every probe arms its exact timestamp before sending joint states.
            exact_tf=ExactReplayTF(model)
            def receive_tf(msg, static=False):
                for tf in msg.transforms:
                    stamp=(tf.header.stamp.sec,tf.header.stamp.nanosec)
                    t,r=tf.transform.translation,tf.transform.rotation
                    exact_tf.observe(stamp,tf.header.frame_id,tf.child_frame_id,
                                     (t.x,t.y,t.z),(r.x,r.y,r.z,r.w),static=static)
            tf_subscription=node.create_subscription(TFMessage,"/tf",receive_tf,100)
            static_subscription=node.create_subscription(TFMessage,"/tf_static",
                lambda msg:receive_tf(msg,True),
                QoSProfile(depth=100,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            marker_pub = node.create_publisher(MarkerArray,"/aubo_replay/markers",
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            # Publish the fixed world triad once, latched for the later RViz subscriber.
            axes_pub=node.create_publisher(MarkerArray,WORLD_AXES_TOPIC,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            axes_pub.publish(MarkerArray(markers=world_axes_markers(Marker,Point)))
            product = settings.get("product_matrix")
            if product is not None:
                product = np.asarray(product,float)
                if product.shape!=(4,4) or not np.isfinite(product).all():
                    raise ValueError("Invalid CAD product transform.")
            target_pub=node.create_publisher(MarkerArray,TARGET_TOPIC,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            trace_pub=node.create_publisher(MarkerArray,TRACE_TOPIC,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            trace=ActualTrace()
            tracks = {}
            def publish_paths(targets=False):
                publisher=target_pub if targets else trace_pub
                publisher.publish(MarkerArray(markers=trajectory_markers(Marker,Point,tracks,bases,trace,targets=targets)))
            publish_paths(True);publish_paths()
            origin=duration=speed=elapsed=0.
            started=None
            def check_children():
                for proc in children:
                    if proc.poll() is not None:
                        raise RuntimeError(f"{proc.replay_role} process exited ({proc.returncode}). Check replay.log.")
            def publish():
                x=origin+elapsed*speed
                stamp=node.get_clock().now().to_msg()
                stamp_key=(stamp.sec,stamp.nanosec)
                # Arm before publishing, then do not supersede this sample until
                # all three exact TF trees have arrived or the probe times out.
                exact_tf.reset(stamp_key)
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
            def spin_callbacks():
                # One bounded executor pump services all TF packets. No second
                # Buffer/TransformListener consuming the same DDS traffic.
                until=time.monotonic()+.012
                while time.monotonic()<until and not stopping.is_set():
                    rclpy.spin_once(node,timeout_sec=.003)

            def result_for(wanted,probe_elapsed,probe_x,stamp_key):
                received={s:exact_tf.tcp(s) for s in STATIONS}
                if any(mat is None for mat in received.values()):return None,received
                for s,actual in received.items():
                    distance,angle=tcp_residual(wanted[s],actual)
                    if distance>1e-6 or angle>1e-6:
                        raise RuntimeError(
                            f"{s}: exact ROS TCP differs from replay sample at "
                            f"t={probe_elapsed:.3f}s, X={probe_x:.6f}m, stamp={stamp_key}: "
                            f"position error={distance*1000:.6f}mm, "
                            f"orientation error={np.degrees(angle):.6f}deg; "
                            f"expected XYZ={wanted[s][:3,3].tolist()}, actual XYZ={actual[:3,3].tolist()}")
                return received,received

            # Launch renderer immediately, in parallel with exact nominal TF
            # discovery. Readiness still requires both independent gates.
            config=directory/"three_robots.rviz"
            config.write_text(yaml.safe_dump(rviz_config(),sort_keys=False))
            event("progress",percent=45,message="Starting RViz and verifying three live TF trees")
            if embed:
                xid_file=directory/"rviz-window-id"
                attached_file=directory/"rviz-attached"
                rviz=launch(None,None,[str(config),str(xid_file),str(attached_file)],binary=host_binary)
                event("rviz_process",pid=rviz.pid)
            else:
                rviz=launch("rviz2","rviz2",["-d",str(config),"-f","world"])
            begun=time.monotonic()
            deadline=begun+75.
            window_id=None
            last_window_probe=0.
            last_report=0.
            startup_probe=None
            tf_verified=False
            received={s:None for s in STATIONS}
            expected={s:bases[s]@link_transforms(model,nominal)[model["tip"]] for s in STATIONS}
            while time.monotonic()<deadline and not stopping.is_set():
                check_children()
                now=time.monotonic()
                if startup_probe is None or now-startup_probe[1]>.6:
                    _,_,stamp,_=publish()
                    startup_probe=((stamp.sec,stamp.nanosec),now)
                spin_callbacks()
                if not tf_verified:
                    result,received=result_for(expected,0.,0.,startup_probe[0])
                    tf_verified=result is not None
                    if not tf_verified and now-begun>15.:
                        missing=[s for s,mat in received.items() if mat is None]
                        raise RuntimeError(f"Three-robot exact TF startup timed out; missing {missing}. Check replay.log.")
                if embed and window_id is None and now-last_window_probe>.15:
                    last_window_probe=now
                    try:candidate=int(xid_file.read_text().strip())
                    except (OSError,ValueError):candidate=0
                    if owned_window_id(candidate,rviz.pid):
                        window_id=candidate
                        event("rviz_window",pid=rviz.pid,xid=window_id)
                attached=not embed or (window_id is not None and attached_file.is_file())
                subscribed=sum(node.count_subscribers(f"/{s}/robot_description")>0 for s in STATIONS)
                if now-last_report>.5:
                    last_report=now
                    count=3 if tf_verified else sum(m is not None for m in received.values())
                    percent=45+count*8+(12 if attached else 0)+subscribed*4
                    event("progress",percent=min(95,percent),message=f"TF {count}/3 · RViz {'embedded' if attached else 'attaching'} · models {subscribed}/3")
                if tf_verified and attached and subscribed==3:break
            else:
                if stopping.is_set():return
                if embed and not attached:
                    raise RuntimeError("Owned RViz RenderPanel window could not be attached. Check X11 and replay.log.")
                raise RuntimeError(f"RViz model discovery timed out ({subscribed}/3 descriptions). Check replay.log.")
            exact_tf.reset()
            event("ready",domain=DOMAIN,stations=list(STATIONS))
            last_state=0.
            next_sample=0.
            pending=None
            verified_frames=1
            missing_probes=0
            last_trace_publish=0.
            trace_dirty=False
            states={s:dict(state="No CSV loaded — nominal",path="",spray=False) for s in STATIONS}
            x=0.
            while rclpy.ok() and not stopping.is_set():
                check_children()
                while True:
                    try:cmd=commands.get_nowait()
                    except queue.Empty:break
                    try:
                        action=cmd["action"]
                        if action=="close":
                            stopping.set();break
                        if action in ("load","clear","clear_all"):
                            candidate=dict(tracks)
                            if action=="clear_all":
                                candidate.clear()
                            else:
                                station=cmd["station"]
                                if station not in STATIONS:raise ValueError("Unknown station.")
                                if action=="load":
                                    candidate[station]=load_track(cmd["path"],station,model,settings["workspace_conveyor_speed_mm_s"])
                                else:candidate.pop(station,None)
                            origin,duration,speed=clock(candidate.values())
                            tracks=candidate;elapsed=0.;started=None
                            pending=None;exact_tf.reset();next_sample=0.
                            trace.clear();publish_paths(True);publish_paths();trace_dirty=False
                        elif action=="play" and duration>0:
                            if elapsed>=duration:
                                elapsed=0.;trace.clear();publish_paths();trace_dirty=False
                            pending=None;exact_tf.reset();next_sample=0.
                            started=time.monotonic()-elapsed
                        elif action=="pause":
                            started=None
                        elif action=="reset":
                            pending=None;exact_tf.reset();next_sample=0.
                            started=None;elapsed=0.
                            trace.clear();publish_paths();trace_dirty=False
                        elif action=="seek":
                            fraction=float(cmd["fraction"])
                            if not np.isfinite(fraction):raise ValueError("Invalid seek.")
                            pending=None;exact_tf.reset();next_sample=0.
                            trace.break_segment()
                            elapsed=duration*min(1.,max(0.,fraction))
                            if started is not None:started=time.monotonic()-elapsed
                    except Exception as exc:
                        event("error",message=str(exc))
                if stopping.is_set():break
                now=time.monotonic()
                if pending is None and now>=next_sample:
                    recording=started is not None
                    if recording:
                        elapsed=min(duration,now-started)
                        if elapsed>=duration:started=None
                    states,x,stamp,sample_joints=publish()
                    wanted={s:bases[s]@link_transforms(model,q)[model["tip"]] for s,q in sample_joints.items()}
                    pending=((stamp.sec,stamp.nanosec),wanted,now,elapsed,x,recording)
                    next_sample=now+(.04 if recording else .5)
                spin_callbacks()
                now=time.monotonic()
                if pending is not None:
                    stamp_key,wanted,begin,probe_elapsed,probe_x,recording=pending
                    result,received=result_for(wanted,probe_elapsed,probe_x,stamp_key)
                    if result is not None:
                        if recording:trace_dirty|=trace.record(tracks,probe_x,probe_elapsed,result)
                        verified_frames+=1;missing_probes=0
                        pending=None;exact_tf.reset()
                    elif now-begin>2.:
                        pending=None;exact_tf.reset();next_sample=now
                        trace.break_segment();missing_probes+=1
                        if missing_probes>=3:
                            missing=[s for s,mat in received.items() if mat is None]
                            raise RuntimeError(f"Live three-robot TF replay stalled: incomplete exact TF for {missing}. Check replay.log.")
                if trace_dirty and (now-last_trace_publish>=.2 or started is None):
                    publish_paths();trace_dirty=False;last_trace_publish=now
                if now-last_state>=.1:
                    event("state",elapsed=elapsed,duration=duration,x=x,playing=started is not None,stations=states,verified_frames=verified_frames)
                    last_state=now
        except Exception as exc:
            event("fatal",message=str(exc))
            raise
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
