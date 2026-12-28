"""Six-axis preview geometry; no ROS, motion commands or painting analysis."""
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, load_tcp


def origin_matrix(element):
    mat = np.eye(4)
    if element is not None:
        mat[:3, 3] = [float(x) for x in element.get("xyz", "0 0 0").split()]
        mat[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in element.get("rpy", "0 0 0").split()]).as_matrix()
    return mat


def load_model(workspace, settings=None):
    workspace = Path(workspace)
    description_roots = [
        workspace/"install/aubo_description/share/aubo_description",
        workspace/"install/share/aubo_description",
        workspace/"src/aubo_ros2_driver/aubo_description",
    ]
    description_share = next((p for p in description_roots if (p/"urdf/aubo_i5.urdf").is_file()), None)
    if description_share is None:
        raise FileNotFoundError("AUBO model missing. Initialize the recursive submodules and build the simulation.")
    package_roots = {
        "aubo_description": [description_share],
        "auboi5_painting_moveit": [
            workspace/"install/auboi5_painting_moveit/share/auboi5_painting_moveit",
            workspace/"install/share/auboi5_painting_moveit",
            workspace/"src/auboi5_painting_moveit",
        ],
    }
    def mesh_path(uri):
        prefix = "package://"
        if not uri.startswith(prefix):
            raise ValueError("Unsupported mesh package: "+uri)
        package, separator, relative = uri[len(prefix):].partition("/")
        if not separator or package not in package_roots:
            raise ValueError("Unsupported mesh package: "+uri)
        for root in package_roots[package]:
            candidate = root/relative
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"{package} resource not installed or present in source: {relative}")
    bare = prepare_model((description_share/"urdf/aubo_i5.urdf").read_text(),
        (description_share/"urdf/aubo_i5.srdf").read_text(),
        mesh_exists=lambda uri: mesh_path(uri).stat().st_size>0)
    model = prepare_model(*attach_tcp(bare, load_tcp() if settings is None else settings))
    return model, mesh_path


@lru_cache(maxsize=8)
def _joint_tree(urdf):
    """Private read-only joint elements, keyed by exact description text."""
    return tuple(ET.fromstring(urdf).findall("joint"))


def joint_bounds(model):
    joints = {j.get("name"): j for j in _joint_tree(model["urdf"])}
    return [(float(joints[n].find("limit").get("lower")), float(joints[n].find("limit").get("upper"))) for n in model["joints"]]


def link_transforms(model, positions):
    """Robot-base transforms for links using URDF origin * joint rotation."""
    values = np.asarray(positions, dtype=float)
    bounds = joint_bounds(model)
    if values.shape!=(6,) or not np.all(np.isfinite(values)) or any(v<lo-1e-9 or v>hi+1e-9 for v,(lo,hi) in zip(values,bounds)):
        raise ValueError("Expected six finite in-range joint angles (radians).")
    q = dict(zip(model["joints"], values))
    transforms = {model["root"]: np.eye(4)}
    pending = _joint_tree(model["urdf"])
    while pending:
        remaining = []
        for j in pending:
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            if parent not in transforms:
                remaining.append(j)
                continue
            transform = transforms[parent] @ origin_matrix(j.find("origin"))
            if j.get("type") == "revolute":
                a = j.find("axis")
                axis = np.asarray([float(v) for v in a.get("xyz","1 0 0").split()] if a is not None else [1,0,0])
                rotate = np.eye(4)
                rotate[:3,:3] = Rotation.from_rotvec(axis/np.linalg.norm(axis)*q[j.get("name")]).as_matrix()
                transform = transform @ rotate
            transforms[child] = transform
        if len(remaining)==len(pending):
            raise ValueError("Cannot resolve robot link tree.")
        pending = remaining
    inverse_base = np.linalg.inv(transforms[model["base"]])
    return {name: inverse_base @ t for name,t in transforms.items()}
