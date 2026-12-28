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
import uuid

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE/"aubo-painting-robot"), str(WORKSPACE/"src/auboi5_painting_moveit")]

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
from core.aubo_preview import load_model, link_transforms
from core.aubo_replay import STATIONS, load_track, clock, preview_clock, preview_boundaries, preview_time
from core.aubo_replay_approach import approach_key,accept_prepared_approach
from core.aubo_rviz import DOMAIN, station_frame, station_urdf, base_matrix, root_matrix, replay_pose, rviz_config, ExactReplayTF, tcp_residual, WORLD_AXES_TOPIC, world_axes_markers, TARGET_TOPIC, TRACE_TOPIC, ActualTrace, trajectory_markers, WORKPLACE_TOPIC, workplace_markers
from core.aubo_cell_collision import CellGuard,track_digest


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
        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=sys.stderr,stderr=sys.stderr,start_new_session=True)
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
    model,mesh_path = load_model(WORKSPACE)
    from auboi5_painting_moveit.tcp import model_identity, SPRAYER_MESH_URI
    print(f"[AUBO RVIZ MODEL] base={mesh_path('package://aubo_description/urdf/aubo_i5.urdf')} | "
          f"sprayer={mesh_path(SPRAYER_MESH_URI)} | model={model['name']} | TCP={model['tip']}",
          file=sys.stderr, flush=True)
    if settings["model_sha256"] != model_identity(model):
        raise ValueError("Robot/TCP changed before ROS replay started.")
    bases = {s:base_matrix(settings["robots"][s]) for s in STATIONS}
    nominal = [model["initial"][j] for j in model["joints"]]
    guard=CellGuard(model,mesh_path)
    conflict=guard.conflict(bases,{s:nominal for s in STATIONS})
    if conflict:raise RuntimeError(f"Initial three-robot cell collision: {conflict}. Verify installation; no replay started.")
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
        planner=None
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
                                        stdin=subprocess.DEVNULL,stdout=sys.stderr,stderr=sys.stderr)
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
                    "robot_description":station_urdf(model,s,mesh_path=mesh_path),"publish_frequency":100.,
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
            walls_pub=node.create_publisher(MarkerArray,WORKPLACE_TOPIC,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            walls_pub.publish(MarkerArray(markers=workplace_markers(Marker)))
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
            product_x=float(product[0,3]) if product is not None else None
            origin,duration,speed=preview_clock(tracks.values(),product_x)
            elapsed=0.
            checked_mode=False
            boundaries=preview_boundaries(tracks.values(),origin,duration,speed)
            first_preview_frame=False
            started=None
            phase="idle"
            current_q={s:np.asarray(nominal,float).copy() for s in STATIONS}
            schedule=None;approach_started=None;approach_elapsed=0.
            planner_request=None
            planner_key=None
            prepared_cache={}
            prepare_at=None
            superseded=False
            prepare_error=""
            certified_times=None
            def certified_at(t):
                if certified_times is None:raise RuntimeError("Missing combined clock preflight")
                return float(certified_times[max(0,np.searchsorted(certified_times,t,side="right")-1)])
            def start_planner(*,combined=False):
                nonlocal planner,phase,planner_request,planner_key,superseded,prepare_error
                if planner is not None:raise RuntimeError("Previous planning worker has not stopped")
                planner_key=approach_key(tracks,current_q,origin)
                superseded=False;prepare_error=""
                for name in ("approach-stop","approach-result.json","approach-error.txt","approach-progress.txt"):
                    (directory/name).unlink(missing_ok=True)
                planner_request=dict(scope="combined" if combined else "approach_only",request_id=uuid.uuid4().hex,
                    starts={s:q.tolist() for s,q in current_q.items()},
                    goals={s:t.groups[0].joints[0].tolist() for s,t in tracks.items()},origin=origin,
                    duration=duration,speed=speed,tracks={s:dict(path=str(t.path.resolve()),digest=track_digest(t)) for s,t in tracks.items()})
                (directory/"approach-request.json").write_text(json.dumps(planner_request,allow_nan=False))
                env=dict(os.environ,ROS_DOMAIN_ID="85",ROS_LOCALHOST_ONLY="1",AUBO_MANAGED_SIMULATION="1")
                bootstrap=("import ctypes,os,signal,sys; libc=ctypes.CDLL(None,use_errno=True); "
                           "assert libc.prctl(1,signal.SIGTERM,0,0,0)==0; "
                           "assert os.getppid()==int(sys.argv[1]); os.execv(sys.argv[2],sys.argv[2:])")
                planner=subprocess.Popen([sys.executable,"-c",bootstrap,str(os.getpid()),sys.executable,"-u",
                    str(WORKSPACE/"reachability/Aubo_Replay_Approach.py"),str(directory)],
                    env=env,stdin=subprocess.DEVNULL,stdout=sys.stderr,stderr=sys.stderr)
                phase="planning" if combined else "preparing"
                event("approach",message="Checking synchronized three-robot paths and MoveGroup approaches…" if combined else "Preparing initial MoveGroup approaches…")
            def queue_preparation():
                """Cancel stale inputs and debounce rapid multiple-file loads."""
                nonlocal prepare_at,superseded,phase,schedule,prepare_error
                prepare_error="";schedule=None
                if planner is not None:
                    superseded=True;(directory/"approach-stop").touch()
                prepare_at=time.monotonic()+.25 if tracks else None
                if not tracks:
                    phase="idle"
                else:
                    key=approach_key(tracks,current_q,origin)
                    if key in prepared_cache:
                        schedule=prepared_cache[key];phase="prepared";prepare_at=None
                    else:
                        phase="preparing"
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
                proposed={}
                for s in STATIONS:
                    track=tracks.get(s)
                    if phase=="painting":
                        q,state,spray=replay_pose(track,x,nominal)
                        if track is None:q=current_q[s]
                    else:
                        q=current_q[s];spray=False
                        state=("MoveGroup approach" if phase=="approach" else "Preparing initial approach" if phase in ("preparing","planning","cancelling") else "Approach ready — waiting for Play" if phase=="prepared" else "Approach unavailable" if phase=="prepare_failed" else "CSV loaded") if track else "No CSV loaded — holding"
                    proposed[s]=(track,q,state,spray)
                # New initial approaches keep the full-cell runtime guard.
                # Normal CSV painting preview does not rerun collision checks;
                # the optional checked mode retains its original guard.
                if phase=="approach" or (checked_mode and phase=="painting"):
                    conflict=guard.conflict(bases,{s:proposed[s][1] for s in STATIONS})
                    if conflict:
                        raise RuntimeError(f"Checked replay blocked at X={x:.6f}m: {conflict}. Reanalyse the combined schedule.")
                for i,s in enumerate(STATIONS):
                    track,q,state,spray=proposed[s]
                    current_q[s]=np.asarray(q,float).copy()
                    msg=JointState()
                    msg.header.stamp=stamp
                    msg.name=list(model["joints"])
                    msg.position=list(map(float,q))
                    pubs[s].publish(msg)
                    sample_joints[s]=np.asarray(q,float)
                    states[s]=dict(state=state,path=track.path.name if track else "",spray=bool(spray))
                    # Robot status remains in the HUD track rows; no 3D text overlays.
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
                    marker.color.r=.65;marker.color.g=.75;marker.color.b=.85;marker.color.a=1.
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
            last_window_event=0.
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
                attached=not embed or (window_id is not None and attached_file.is_file())
                # Repeat the owned-window offer until the GUI acknowledges the
                # native parent. A missed notification must not block startup.
                if embed and window_id is not None and not attached and now-last_window_event>.5:
                    event("rviz_window",pid=rviz.pid,xid=window_id)
                    last_window_event=now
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
                                    candidate[station]=load_track(cmd["path"],station,model,settings["workspace_conveyor_speed_mm_s"],bases[station],bases,product=settings.get("product_matrix"))
                                else:candidate.pop(station,None)
                            origin,duration,speed=preview_clock(candidate.values(),product_x)
                            tracks=candidate;elapsed=0.;started=None
                            # A new CSV set is a fresh simulation, not a motion
                            # from the previous run's stopped/painting pose.
                            current_q={s:np.asarray(nominal,float).copy() for s in STATIONS}
                            boundaries=preview_boundaries(tracks.values(),origin,duration,speed)
                            checked_mode=False;first_preview_frame=False
                            phase="idle";schedule=None;approach_started=None;approach_elapsed=0.;certified_times=None
                            pending=None;exact_tf.reset();next_sample=0.
                            trace.clear();publish_paths(True);publish_paths();trace_dirty=False
                            queue_preparation()
                        elif action=="play" and duration>0:
                            if phase=="approach":
                                approach_started=time.monotonic()-approach_elapsed
                            elif phase=="painting" and elapsed<duration:
                                started=time.monotonic()-elapsed
                            elif phase=="prepared" and schedule is not None:
                                # The request was planned and checked at import.
                                # Play never launches a MoveGroup process.
                                if not all(np.array_equal(current_q[s],schedule.starts[s]) for s in STATIONS):
                                    raise RuntimeError("Initial pose changed; Reset to prepare another approach.")
                                elapsed=0.;started=None
                                checked_mode=False;first_preview_frame=True
                                phase="approach";approach_elapsed=0.;approach_started=time.monotonic()
                                trace.clear();publish_paths();trace_dirty=False
                                event("approach",message=f"Using prepared MoveGroup approach · {schedule.duration:.2f}s · conveyor held")
                            else:
                                raise RuntimeError("Prepare the initial approach first, or Reset after playback.")
                            pending=None;exact_tf.reset();next_sample=0.
                        elif action=="check_play" and duration>0:
                            # Opt-in only. The original combined MoveIt
                            # preflight and initial approach remain available.
                            if planner is not None or prepare_at is not None:raise RuntimeError("Wait for initial approach preparation to finish.")
                            origin,duration,speed=clock(tracks.values())
                            elapsed=0.;started=None;checked_mode=True;first_preview_frame=False
                            phase="idle";schedule=None;approach_started=None;approach_elapsed=0.;certified_times=None
                            trace.clear();publish_paths();trace_dirty=False
                            pending=None;exact_tf.reset();next_sample=0.
                            start_planner(combined=True)
                        elif action=="prepare" and duration>0:
                            if phase not in ("idle","prepare_failed","prepared"):raise RuntimeError("Reset or stop playback before preparing.")
                            origin,duration,speed=preview_clock(tracks.values(),product_x)
                            boundaries=preview_boundaries(tracks.values(),origin,duration,speed)
                            elapsed=0.;checked_mode=False
                            queue_preparation()
                        elif action=="pause":
                            started=None;approach_started=None
                            if phase in ("preparing","planning","cancelling"):
                                prepare_at=None;superseded=True
                                if planner is not None:
                                    (directory/"approach-stop").touch();phase="cancelling"
                                else:phase="prepare_failed";prepare_error="Approach preparation cancelled. Retry or Reset."
                        elif action=="reset":
                            pending=None;exact_tf.reset();next_sample=0.
                            started=None;elapsed=0.;phase="idle"
                            origin,duration,speed=preview_clock(tracks.values(),product_x)
                            boundaries=preview_boundaries(tracks.values(),origin,duration,speed)
                            checked_mode=False;first_preview_frame=False
                            schedule=None;approach_started=None;approach_elapsed=0.;certified_times=None
                            # Explicit simulation reset, not a planned motion.
                            current_q={s:np.asarray(nominal,float).copy() for s in STATIONS}
                            trace.clear();publish_paths();trace_dirty=False
                            queue_preparation()
                        elif action=="seek":
                            if phase!="painting":raise RuntimeError("Press Play before seeking.")
                            fraction=float(cmd["fraction"])
                            if not np.isfinite(fraction):raise ValueError("Invalid seek.")
                            pending=None;exact_tf.reset();next_sample=0.
                            trace.break_segment()
                            target=duration*min(1.,max(0.,fraction))
                            elapsed=certified_at(target) if checked_mode else target
                            first_preview_frame=False
                            if started is not None:started=time.monotonic()-elapsed
                    except Exception as exc:
                        event("error",message=str(exc))
                if stopping.is_set():break
                now=time.monotonic()
                if planner is not None and planner.poll() is not None:
                    code=planner.returncode;planner=None
                    if superseded:
                        if phase=="cancelling":
                            phase="prepare_failed";prepare_error="Approach preparation cancelled. Retry or Reset."
                        # A newer file selection or Reset owns the next request.
                    elif code:
                        phase="prepare_failed"
                        error=directory/"approach-error.txt"
                        prepare_error=error.read_text() if error.is_file() else f"MoveGroup approach planner exited ({code})"
                        event("error",message=prepare_error)
                    else:
                        try:
                            result=json.loads((directory/"approach-result.json").read_text())
                            candidate=accept_prepared_approach(result,planner_request)
                            if planner_key!=approach_key(tracks,current_q,origin):
                                raise ValueError("Replay inputs changed during approach preparation")
                            if planner_request["scope"]=="combined":
                                certified_times=np.asarray(result["sample_times"],float)
                                if (certified_times.ndim!=1 or len(certified_times)<2 or not np.isfinite(certified_times).all() or np.any(np.diff(certified_times)<=0) or certified_times[0]!=0. or certified_times[-1]!=duration):
                                    raise ValueError("Invalid combined collision clock")
                                schedule=candidate
                                phase="approach";approach_elapsed=0.;approach_started=now
                                event("approach",message=f"Combined cell preflight passed · {schedule.duration:.2f}s approach · conveyor held")
                            else:
                                if len(prepared_cache)>=8:prepared_cache.pop(next(iter(prepared_cache)))
                                prepared_cache[planner_key]=candidate
                                schedule=candidate;phase="prepared";approach_elapsed=0.
                                event("approach",message=f"Initial approaches ready · {schedule.duration:.2f}s · press Play")
                            pending=None;exact_tf.reset();next_sample=0.
                        except (OSError,ValueError,KeyError,TypeError) as exc:
                            schedule=None;phase="prepare_failed";prepare_error=str(exc)
                            event("error",message=prepare_error)
                if planner is None and prepare_at is not None and now>=prepare_at:
                    prepare_at=None
                    try:start_planner()
                    except (OSError,RuntimeError,ValueError) as exc:
                        phase="prepare_failed";prepare_error=str(exc)
                        event("error",message=prepare_error)
                if pending is None and now>=next_sample:
                    recording=started is not None and phase=="painting"
                    approaching=phase=="approach" and approach_started is not None
                    finish_approach=False
                    if approaching:
                        approach_elapsed=min(schedule.duration,now-approach_started)
                        current_q=schedule.sample(approach_elapsed)
                        finish_approach=approach_elapsed>=schedule.duration
                    if recording:
                        requested_elapsed=min(duration,max(elapsed,now-started))
                        if checked_mode:
                            elapsed=certified_at(requested_elapsed)
                        elif first_preview_frame:
                            # Publish the configured conveyor start before the
                            # clock advances, even for a very short CSV.
                            elapsed=0.;started=now;first_preview_frame=False
                        else:
                            elapsed=preview_time(elapsed,requested_elapsed,boundaries)
                        if elapsed>=duration:started=None
                    states,x,stamp,sample_joints=publish()
                    wanted={s:bases[s]@link_transforms(model,q)[model["tip"]] for s,q in sample_joints.items()}
                    pending=((stamp.sec,stamp.nanosec),wanted,now,elapsed,x,recording,finish_approach)
                    next_sample=now+(.04 if recording or approaching else .5)
                spin_callbacks()
                now=time.monotonic()
                if pending is not None:
                    stamp_key,wanted,begin,probe_elapsed,probe_x,recording,finish_approach=pending
                    result,received=result_for(wanted,probe_elapsed,probe_x,stamp_key)
                    if result is not None:
                        if recording:trace_dirty|=trace.record(tracks,probe_x,probe_elapsed,result)
                        verified_frames+=1;missing_probes=0
                        pending=None;exact_tf.reset()
                        if finish_approach and phase=="approach":
                            phase="painting";started=now if approach_started is not None else None
                            approach_started=None;elapsed=0.;next_sample=0.
                            event("approach",message="First CSV poses reached · starting original painting clock")
                    elif now-begin>2.:
                        pending=None;exact_tf.reset();next_sample=now
                        trace.break_segment();missing_probes+=1
                        if missing_probes>=3:
                            missing=[s for s,mat in received.items() if mat is None]
                            raise RuntimeError(f"Live three-robot TF replay stalled: incomplete exact TF for {missing}. Check replay.log.")
                if trace_dirty and (now-last_trace_publish>=.2 or started is None):
                    publish_paths();trace_dirty=False;last_trace_publish=now
                if now-last_state>=.1:
                    event("state",ready=True,domain=DOMAIN,tf_verified=3,models=3,
                          elapsed=elapsed,duration=duration,x=x,playing=started is not None or approach_started is not None,
                          phase=phase,approach_ready=phase=="prepared",planner_active=planner is not None,prepare_error=prepare_error,checked_mode=checked_mode,approach_elapsed=approach_elapsed,approach_duration=schedule.duration if schedule else 0.,
                          planning_detail=(directory/"approach-progress.txt").read_text() if phase in ("planning","preparing") and planner is not None and not superseded and (directory/"approach-progress.txt").is_file() else "",
                          stations=states,verified_frames=verified_frames)
                    last_state=now
        except Exception as exc:
            event("fatal",message=str(exc))
            raise
        finally:
            if planner is not None and planner.poll() is None:
                (directory/"approach-stop").touch()
                try:planner.wait(timeout=20.)
                except subprocess.TimeoutExpired:
                    planner.terminate()
                    try:planner.wait(timeout=15.)
                    except subprocess.TimeoutExpired:planner.kill();planner.wait()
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
