"""ROS-independent layout and replay helpers for the three-station RViz scene."""
import xml.etree.ElementTree as ET
import numpy as np
from core.aubo_preview import link_transforms
from core.aubo_replay import STATIONS
from core.world_pose import world_rpy_to_rotation_matrix
from core.aubo_workplace import TOPIC as WORKPLACE_TOPIC,visual_boxes

DOMAIN = 86
WORLD_AXES_TOPIC = "/aubo_replay/world_axes"
TARGET_TOPIC = "/aubo_replay/target_waypoints"
TRACE_TOPIC = "/aubo_replay/actual_tcp"
STATION_COLORS = ((.15,.85,1.),(1.,.65,.15),(.75,.48,1.))


def station_frame(station, link):
    if station not in STATIONS:
        raise ValueError("Unknown station")
    return f"{station}_{link}"


def station_urdf(model, station, *, mesh_path=None, world_base=None):
    """Prefix link names in the actual URDF so RViz and TF cannot collide.

    Joint names remain the authentic six vendor names in private namespaces.
    The original model identity is checked before this presentation-only change.
    """
    robot = ET.fromstring(model["urdf"])
    if mesh_path is not None:
        # RViz's package resolver may not see a newly added source asset.
        # Reuse exactly the STL selected by the collision model.
        from pathlib import Path
        from auboi5_painting_moveit.tcp import SPRAYER_MESH_URI
        nozzle = Path(mesh_path(SPRAYER_MESH_URI)).resolve(strict=True)
        if not nozzle.is_file() or not nozzle.stat().st_size:
            raise ValueError("Missing or empty RViz sprayer mesh")
        for mesh in robot.iter("mesh"):
            if mesh.get("filename") == SPRAYER_MESH_URI:
                mesh.set("filename", nozzle.as_uri())
    robot.set("name", station_frame(station, robot.get("name")))
    for link in robot.findall("link"):
        link.set("name", station_frame(station, link.get("name")))
    for joint in robot.findall("joint"):
        for tag in ("parent", "child"):
            element = joint.find(tag)
            element.set("link", station_frame(station, element.get("link")))
    if world_base is not None:
        from scipy.spatial.transform import Rotation
        from core.aubo_workplace import validate_base
        # Keep the vendor root-to-base transform intact. Compose its inverse
        # once so that the physical base, not the URDF root, lands at the mount.
        mount = root_matrix(model, validate_base(world_base))
        rpy = Rotation.from_matrix(mount[:3,:3]).as_euler("xyz")
        ET.SubElement(robot, "link", name="world")
        fixed = ET.SubElement(robot, "joint", name=station_frame(station,"cell_mount"), type="fixed")
        ET.SubElement(fixed, "parent", link="world")
        ET.SubElement(fixed, "child", link=station_frame(station,model["root"]))
        ET.SubElement(fixed, "origin", xyz=" ".join(map(str,mount[:3,3])),
                      rpy=" ".join(map(str,rpy)))
    return ET.tostring(robot, encoding="unicode")


def base_matrix(record):
    matrix = np.eye(4)
    matrix[:3,:3] = world_rpy_to_rotation_matrix(record["rpy_deg"])
    position = np.asarray(record["position"],float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("Invalid station world position")
    matrix[:3,3] = position
    return matrix


def root_matrix(model, world_base):
    q = [model["initial"][j] for j in model["joints"]]
    return world_base @ link_transforms(model,q)[model["root"]]


def replay_pose(track, x, nominal):
    """Hold a known endpoint during gaps, never invent a transfer."""
    if track is None:
        return nominal, "No CSV loaded — nominal", False
    q, state, spray = track.sample(x)
    if q is not None:
        return q, state, spray
    for group in reversed(track.groups):
        if x > group.world_x[-1]:
            return group.joints[-1], state+" — holding endpoint", False
    return track.groups[0].joints[0], state+" — holding first sample", False


def world_axes_markers(Marker, Point):
    """One static, labeled triad at the global origin; no robot-local frames."""
    markers=[]
    colors=((1.,.12,.12),(.12,1.,.2),(.2,.5,1.))
    def marker(id,kind,color):
        m=Marker()
        m.header.frame_id="world"
        m.ns="world_origin_axes"
        m.id=id
        m.type=kind
        m.action=Marker.ADD
        m.frame_locked=True
        m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b=color
        m.color.a=1.
        return m
    for i,(axis,color) in enumerate(zip("XYZ",colors)):
        direction=[0.,0.,0.]
        direction[i]=.65
        arrow=marker(i,Marker.ARROW,color)
        arrow.points=[Point(x=0.,y=0.,z=0.),Point(x=direction[0],y=direction[1],z=direction[2])]
        arrow.scale.x,arrow.scale.y,arrow.scale.z=.012,.030,.040
        markers.append(arrow)
        direction[i]=.72
        label=marker(i+3,Marker.TEXT_VIEW_FACING,color)
        label.pose.position.x,label.pose.position.y,label.pose.position.z=direction
        label.scale.z=.07
        label.text=axis
        markers.append(label)
    origin=marker(6,Marker.TEXT_VIEW_FACING,(.85,.90,.93))
    origin.pose.position.x,origin.pose.position.y,origin.pose.position.z=-.12,-.12,.035
    origin.scale.z=.06
    origin.text="(0, 0, 0)"
    markers.append(origin)
    return markers


def workplace_markers(Marker):
    """Static physical boundary panels, transparent only for scene visibility."""
    result=[]
    for i,(name,center,size) in enumerate(visual_boxes()):
        m=Marker();m.header.frame_id="world";m.ns=name;m.id=i
        m.type=Marker.CUBE;m.action=Marker.ADD;m.pose.orientation.w=1.
        m.pose.position.x,m.pose.position.y,m.pose.position.z=center
        m.scale.x,m.scale.y,m.scale.z=size
        m.color.r=.45;m.color.g=.63;m.color.b=.75;m.color.a=.24 if name=="side_wall" else .12
        m.frame_locked=True;result.append(m)
    return result


def target_world_points(track,base):
    """Transform the validated CSV TCP positions from station base to world."""
    if track is None:return np.empty((0,3))
    points=np.concatenate([g.target_xyz for g in track.groups])
    return points@base[:3,:3].T+base[:3,3]


class ActualTrace:
    """Retain only verified live TCP segments, never join gaps or seeks."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.previous={}
        self.segments={s:[] for s in STATIONS}

    def break_segment(self):
        self.previous.clear()

    def record(self,tracks,x,elapsed,actual):
        changed=False
        for s in STATIONS:
            group=tracks[s].group_at(x) if s in tracks else None
            if group is None or not group.paint:
                self.previous.pop(s,None)
                continue
            point=tuple(map(float,actual[s][:3,3]))
            previous=self.previous.get(s)
            if previous is not None:
                name,t,last=previous
                if name==group.name and elapsed>t and point!=last:
                    self.segments[s].extend((last,point))
                    changed=True
            self.previous[s]=(group.name,elapsed,point)
        return changed


def target_pose_lines(track,base):
    """Keep the full target line, with spatially spaced true nozzle poses."""
    from scipy.spatial.transform import Rotation
    lines=[];arrows=[]
    if track is None:return lines,arrows
    for group in track.groups:
        if not group.paint:continue
        points=group.target_xyz@base[:3,:3].T+base[:3,3]
        for a,b in zip(points[:-1],points[1:]):lines.extend((a,b))
        if group.target_quat is None:continue
        frames=base[:3,:3]@Rotation.from_quat(group.target_quat.copy()).as_matrix()
        # Display only a representative subset of actual CSV poses, never
        # decimate the target trajectory or the data used for validation.
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        last=-.05
        for i,(p,r) in enumerate(zip(points,frames)):
            if distance[i]-last<.05 and not (i==len(points)-1 and distance[i]-last>=.035):
                continue
            # Also avoid coincident arrows at path folds and group boundaries.
            if any(np.linalg.norm(p-a)<.035 for a,_ in arrows):continue
            arrows.append((p,p+.04*r[:,2]))
            last=distance[i]
    return lines,arrows


def trajectory_markers(Marker,Point,tracks,bases,trace,*,targets):
    """Thin full paths and spaced native 3D arrows, independent of sample rate."""
    result=[]
    def point(p):return Point(x=float(p[0]),y=float(p[1]),z=float(p[2]))
    def marker(i,ns,points,color,width):
        m=Marker()
        m.header.frame_id="world";m.ns=ns;m.id=i
        m.type=Marker.LINE_LIST
        m.pose.orientation.w=1.
        m.color.r,m.color.g,m.color.b=color;m.color.a=1.
        m.action=Marker.ADD if len(points) else Marker.DELETE
        m.scale.x=width
        m.points=[point(p) for p in points]
        return m
    if targets:
        # This dedicated MarkerArray display owns only target markers;
        # clear old arrow IDs when a shorter CSV replaces a longer one.
        clear=Marker();clear.header.frame_id="world";clear.action=Marker.DELETEALL
        result.append(clear)
    for i,s in enumerate(STATIONS):
        if targets:
            lines,arrows=target_pose_lines(tracks.get(s),bases[s])
            result.append(marker(i,"target_path",lines,STATION_COLORS[i],.001))
            for j,(start,end) in enumerate(arrows):
                m=Marker();m.header.frame_id="world";m.ns=s+"_nozzle_direction";m.id=j
                m.type=Marker.ARROW;m.action=Marker.ADD;m.pose.orientation.w=1.
                m.points=[point(start),point(end)]
                m.scale.x=.0025;m.scale.y=.008;m.scale.z=.012
                m.color.r=1.;m.color.g=.94;m.color.b=.28;m.color.a=1.
                result.append(m)
        else:
            result.append(marker(i,"actual_tcp",trace.segments[s],(.2,1.,.45),.0015))
    return result


def rviz_config():
    displays = [{"Class":"rviz_default_plugins/Grid","Name":"World grid","Enabled":True,
                 "Plane Cell Count":60,"Cell Size":0.1,"Reference Frame":"<Fixed Frame>","Value":True}]
    displays.append({"Class":"rviz_default_plugins/MarkerArray","Name":"World XYZ origin",
                     "Enabled":True,"Topic":{"Value":WORLD_AXES_TOPIC,"Durability Policy":"Transient Local",
                     "Reliability Policy":"Reliable","History Policy":"Keep Last","Depth":1},"Value":True})
    for name,topic in (("Workplace boundaries",WORKPLACE_TOPIC),("CSV target waypoints",TARGET_TOPIC),("Verified live TCP trajectories",TRACE_TOPIC)):
        displays.append({"Class":"rviz_default_plugins/MarkerArray","Name":name,
                         "Enabled":True,"Topic":{"Value":topic,"Durability Policy":"Transient Local",
                         "Reliability Policy":"Reliable","History Policy":"Keep Last","Depth":1},"Value":True})
    for station in STATIONS:
        displays.append({"Class":"rviz_default_plugins/RobotModel","Name":station.upper()+" AUBO i5",
                         "Enabled":True,"Description Source":"Topic",
                         "Description Topic":{"Value":f"/{station}/robot_description",
                         "Durability Policy":"Transient Local","Reliability Policy":"Reliable",
                         "History Policy":"Keep Last","Depth":5},
                         "Visual Enabled":True,"Collision Enabled":False,"Value":True})
    displays.append({"Class":"rviz_default_plugins/MarkerArray","Name":"Product and spray indicators",
                     "Enabled":True,"Topic":{"Value":"/aubo_replay/markers","Durability Policy":"Transient Local",
                     "Reliability Policy":"Reliable","History Policy":"Keep Last","Depth":1},"Value":True})
    return {"Panels":[{"Class":"rviz_common/Displays","Name":"Displays"}],
            "Visualization Manager":{"Class":"","Displays":displays,
              "Global Options":{"Fixed Frame":"world","Background Color":"7; 17; 29"},
              "Tools":[{"Class":"rviz_default_plugins/Interact"},{"Class":"rviz_default_plugins/MoveCamera"}],
              "Views":{"Current":{"Class":"rviz_default_plugins/Orbit","Distance":5.,
                                  "Focal Point":{"X":1.3,"Y":0.,"Z":.65},"Pitch":.6,"Yaw":.8}}},
            "Window Geometry":{"Width":1250,"Height":850}}


class ExactReplayTF:
    """Build the actual ROS TCP from complete, same-stamp TF messages.

    A second TF listener can receive a sample before a TF2 Buffer has ingested
    it, and lookup_transform(t) may then silently interpolate neighboring
    frames. This collector never interpolates or consults an expected FK pose.
    Static edges are taken from real /tf_static messages, dynamic edges only
    from the selected /tf timestamp.
    """
    def __init__(self, model):
        from scipy.spatial.transform import Rotation
        self.rotation = Rotation
        self.edges = {}
        self.tips = {}
        for station in STATIONS:
            self.tips[station] = station_frame(station,model["tip"])
            self.edges[station_frame(station,model["root"])] = ("world",False)
            for joint in ET.fromstring(model["urdf"]).findall("joint"):
                child = station_frame(station,joint.find("child").get("link"))
                parent = station_frame(station,joint.find("parent").get("link"))
                self.edges[child] = (parent,joint.get("type")=="revolute")
        self.static = {}
        self.reset()

    def reset(self, stamp=None):
        self.stamp = stamp
        self.dynamic = {}

    def observe(self, stamp, parent, child, translation, quaternion, *, static):
        if child not in self.edges or (not static and stamp != self.stamp):
            return
        if not static and self.stamp is None:
            return
        expected_parent, dynamic = self.edges[child]
        if parent != expected_parent or static == dynamic:
            raise RuntimeError(f"Unexpected ROS TF edge {parent} -> {child}")
        p = np.asarray(translation,float)
        q = np.asarray(quaternion,float)
        if (p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all()
                or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1e-6):
            raise RuntimeError(f"Invalid ROS TF transform for {child}")
        matrix = np.eye(4)
        matrix[:3,3] = p
        matrix[:3,:3] = self.rotation.from_quat(q).as_matrix()
        destination = self.static if static else self.dynamic
        if child in destination and not np.allclose(destination[child],matrix,atol=1e-9,rtol=0):
            raise RuntimeError(f"Conflicting ROS TF transforms for {child}")
        destination[child] = matrix

    def tcp(self, station):
        """Return world-to-TCP only when the entire actual TF chain is present."""
        link = self.tips[station]
        matrix = np.eye(4)
        while link != "world":
            parent,dynamic = self.edges[link]
            source = self.dynamic if dynamic else self.static
            if link not in source:
                return None
            matrix = source[link] @ matrix
            link = parent
        return matrix


def tcp_residual(expected, actual):
    from scipy.spatial.transform import Rotation
    distance = float(np.linalg.norm(expected[:3,3]-actual[:3,3]))
    angle = float((Rotation.from_matrix(expected[:3,:3]).inv()*
                   Rotation.from_matrix(actual[:3,:3])).magnitude())
    return distance,angle

