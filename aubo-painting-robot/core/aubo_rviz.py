"""ROS-independent layout and replay helpers for the three-station RViz scene."""
import xml.etree.ElementTree as ET
import numpy as np
from core.aubo_preview import link_transforms
from core.aubo_replay import STATIONS
from core.world_pose import world_rpy_to_rotation_matrix

DOMAIN = 86


def station_frame(station, link):
    if station not in STATIONS:
        raise ValueError("Unknown station")
    return f"{station}_{link}"


def station_urdf(model, station):
    """Prefix link names in the actual URDF so RViz and TF cannot collide.

    Joint names remain the authentic six vendor names in private namespaces.
    The original model identity is checked before this presentation-only change.
    """
    robot = ET.fromstring(model["urdf"])
    robot.set("name", station_frame(station, robot.get("name")))
    for link in robot.findall("link"):
        link.set("name", station_frame(station, link.get("name")))
    for joint in robot.findall("joint"):
        for tag in ("parent", "child"):
            element = joint.find(tag)
            element.set("link", station_frame(station, element.get("link")))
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


def rviz_config():
    displays = [{"Class":"rviz_default_plugins/Grid","Name":"World grid","Enabled":True,
                 "Plane Cell Count":60,"Cell Size":0.1,"Reference Frame":"<Fixed Frame>","Value":True}]
    for station in STATIONS:
        displays.append({"Class":"rviz_default_plugins/RobotModel","Name":station.upper()+" AUBO i5",
                         "Enabled":True,"Description Source":"Topic",
                         "Description Topic":{"Value":f"/{station}/robot_description",
                         "Durability Policy":"Transient Local","Reliability Policy":"Reliable",
                         "History Policy":"Keep Last","Depth":5},
                         "Visual Enabled":True,"Collision Enabled":False,"Value":True})
    displays.append({"Class":"rviz_default_plugins/MarkerArray","Name":"Product and station status",
                     "Enabled":True,"Topic":{"Value":"/aubo_replay/markers","Durability Policy":"Transient Local",
                     "Reliability Policy":"Reliable","History Policy":"Keep Last","Depth":1},"Value":True})
    return {"Panels":[{"Class":"rviz_common/Displays","Name":"Displays"}],
            "Visualization Manager":{"Class":"","Displays":displays,
              "Global Options":{"Fixed Frame":"world","Background Color":"24; 35; 49"},
              "Tools":[{"Class":"rviz_default_plugins/Interact"},{"Class":"rviz_default_plugins/MoveCamera"}],
              "Views":{"Current":{"Class":"rviz_default_plugins/Orbit","Distance":5.,
                                  "Focal Point":{"X":1.3,"Y":0.,"Z":.65},"Pitch":.6,"Yaw":.8}}},
            "Window Geometry":{"Width":1250,"Height":850}}
