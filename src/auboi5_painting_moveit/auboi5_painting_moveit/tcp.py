"""Shared simulation-only nozzle-exit TCP and mesh collision geometry."""
import json
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

TCP_LINK = "sprayer_tcp"
SPRAYER_MESH_URI = "package://auboi5_painting_moveit/meshes/spray_nozzle/spray.STL"
SPRAYER_MESH_SCALE = "0.001 0.001 0.001"
# Inverse of insert_model's spray_link -> spray_nozzle_tcp transform.
MESH_XYZ = (0.145, 0., -0.200)
MESH_RPY = (0., math.pi/2, math.pi)

# Migrate only the previous untouched generic-cylinder default. Preserve
# operator-calibrated TCP settings.
LEGACY_DEFAULT_TCP = {
    "schema_version": 1,
    "xyz_mm": [0.0, 0.0, 220.0],
    "rpy_deg": [0.0, 0.0, 0.0],
    "body_length_mm": 220.0,
    "body_diameter_mm": 45.0,
    "clearance_mm": 2.0,
}
PREVIOUS_TCP = {
    "schema_version": 1,
    "xyz_mm": [200.0, 0.0, 150.0],
    "rpy_deg": [0.0, 90.0, 0.0],
    "body_length_mm": 310.0,
    "body_diameter_mm": 48.0,
    "clearance_mm": 2.0,
}


# Rz(pi) direct wrist mount composed with the supplied outlet joint.
DEFAULT_TCP = dict(PREVIOUS_TCP, xyz_mm=[200., 0., 145.], rpy_deg=[0., 90., 0.],
                   body_length_mm=335., body_diameter_mm=63.)


def config_path():
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home()/".config"))) / "digitalheroesrobot/auboi5/sprayer_tcp.json"


def validate_tcp(raw):
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Unsupported TCP configuration schema.")
    out = {"schema_version": 1}
    for key, limit in (("xyz_mm", 2000.), ("rpy_deg", 360.)):
        values = raw.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"{key} must contain three values.")
        values = [float(v) for v in values]
        if not all(math.isfinite(v) and abs(v)<=limit for v in values):
            raise ValueError(f"Invalid {key}.")
        out[key] = values
    for key, lo, hi in (("body_length_mm", 1., 1000.), ("body_diameter_mm", 1., 1000.),
                        ("clearance_mm", 0., 100.)):
        value = float(raw[key])
        if not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f"Invalid {key}.")
        out[key] = value
    return out


def load_tcp(path=None):
    file = Path(path) if path else config_path()
    if not file.exists() and path is None:
        return validate_tcp(DEFAULT_TCP)
    data = validate_tcp(json.loads(file.read_text(encoding="utf-8")))
    if data in (LEGACY_DEFAULT_TCP, PREVIOUS_TCP):
        return validate_tcp(DEFAULT_TCP)
    return data


def save_tcp(raw, path=None):
    data = validate_tcp(raw)
    file = Path(path) if path else config_path()
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=file.parent, prefix=".tcp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(name, file)
    finally:
        Path(name).unlink(missing_ok=True)
    return file


def attach_tcp(model, settings):
    """Express the complete wrist-mounted assembly in the outlet frame."""
    s = validate_tcp(settings)
    robot, semantic = ET.fromstring(model["urdf"]), ET.fromstring(model["srdf"])
    flange = model["tip"]
    if any(e.get("name") == TCP_LINK for e in robot.findall("link")):
        raise ValueError("Model already defines sprayer_tcp; supply the bare flange model.")
    link = ET.SubElement(robot, "link", name=TCP_LINK)
    mesh_origin = " ".join(map(str, MESH_XYZ))
    mesh_rpy = " ".join(map(str, MESH_RPY))
    # Supplied COM (0.0015, 0, 0.1186) in spray_link, inertia axes unchanged.
    mass = ET.SubElement(link, "inertial")
    ET.SubElement(mass, "origin", xyz="0.0264 0 -0.2015", rpy=mesh_rpy)
    ET.SubElement(mass, "mass", value="0.8")
    ET.SubElement(mass, "inertia", ixx="0.002", ixy="0", ixz="0",
                  iyy="0.002", iyz="0", izz="0.001")
    for tag in ("visual", "collision"):
        shape = ET.SubElement(link, tag)
        ET.SubElement(shape, "origin", xyz=mesh_origin, rpy=mesh_rpy)
        geometry = ET.SubElement(shape, "geometry")
        ET.SubElement(geometry, "mesh", filename=SPRAYER_MESH_URI, scale=SPRAYER_MESH_SCALE)
        if tag == "visual":
            material = ET.SubElement(shape, "material", name="electrostatic_sprayer")
            ET.SubElement(material, "color", rgba="0.22 0.24 0.27 1")
    joint = ET.SubElement(robot, "joint", name="sprayer_tcp_fixed", type="fixed")
    ET.SubElement(joint, "parent", link=flange)
    ET.SubElement(joint, "child", link=TCP_LINK)
    ET.SubElement(joint, "origin",
        xyz=" ".join(str(v/1000.) for v in s["xyz_mm"]),
        rpy=" ".join(str(math.radians(v)) for v in s["rpy_deg"]))
    chain = next(g.find("chain") for g in semantic.findall("group") if g.get("name")==model["group"])
    chain.set("tip_link", TCP_LINK)
    # Only the mounting interface is adjacent; the STL remains in collision
    # checking against every other robot link and the product.
    ET.SubElement(semantic, "disable_collisions", link1=flange, link2=TCP_LINK, reason="Adjacent")
    return ET.tostring(robot, encoding="unicode"), ET.tostring(semantic, encoding="unicode")


def assert_tcp_matches(model, settings):
    """Reject an absent/stale mesh TCP in a running planning model."""
    settings = validate_tcp(settings)
    robot = ET.fromstring(model["urdf"])
    joint = robot.find("joint[@name='sprayer_tcp_fixed']")
    link = robot.find("link[@name='sprayer_tcp']")
    if model["tip"] != TCP_LINK or joint is None or joint.get("type") != "fixed" or link is None:
        raise ValueError("Running MoveIt does not have the sprayer TCP. Restart the simulation.")
    origin = joint.find("origin")
    visual = link.find("visual")
    collision = link.find("collision")
    if origin is None or visual is None or collision is None:
        raise ValueError("Running MoveIt is missing the sprayer mesh geometry.")
    visual_origin, collision_origin = visual.find("origin"), collision.find("origin")
    visual_mesh = visual.find("geometry/mesh")
    collision_mesh = collision.find("geometry/mesh")
    if any(x is None for x in (visual_origin, collision_origin, visual_mesh, collision_mesh)):
        raise ValueError("Running MoveIt is missing the sprayer visual/collision mesh.")
    actual = [float(v) for v in (origin.get("xyz")+" "+origin.get("rpy")).split()]
    expected = [v/1000. for v in settings["xyz_mm"]] + [math.radians(v) for v in settings["rpy_deg"]]
    if len(actual)!=len(expected) or not all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10) for a,b in zip(actual,expected)):
        raise ValueError("Running MoveIt TCP differs from saved settings. Restart the simulation.")
    for mesh in (visual_mesh, collision_mesh):
        if mesh.get("filename") != SPRAYER_MESH_URI or mesh.get("scale") != SPRAYER_MESH_SCALE:
            raise ValueError("Running MoveIt sprayer mesh differs from the installed nozzle asset.")
    expected_mesh_origin = MESH_XYZ + MESH_RPY
    for element in (visual_origin, collision_origin):
        values = [float(v) for v in (element.get("xyz")+" "+element.get("rpy")).split()]
        if len(values)!=6 or not all(math.isclose(a,b,rel_tol=0,abs_tol=1e-10)
                                     for a,b in zip(values,expected_mesh_origin)):
            raise ValueError("Running MoveIt sprayer mesh is not aligned to the nozzle outlet.")


def model_identity(model):
    """Bind saved six-axis catalogues to the exact normalized URDF/SRDF."""
    import hashlib
    payload = json.dumps([model["urdf"], model["srdf"], model["joints"]],
                         separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
