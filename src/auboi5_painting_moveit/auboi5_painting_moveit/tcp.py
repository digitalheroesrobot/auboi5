"""Shared simulation-only nozzle-exit TCP and collision envelope."""
import json
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

TCP_LINK = "sprayer_tcp"
DEFAULT_TCP = {
    "schema_version": 1,
    "xyz_mm": [0.0, 0.0, 220.0],
    "rpy_deg": [0.0, 0.0, 0.0],
    "body_length_mm": 220.0,
    "body_diameter_mm": 45.0,
    "clearance_mm": 2.0,
}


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
    return validate_tcp(json.loads(file.read_text(encoding="utf-8")))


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
    """Return URDF/SRDF with fixed nozzle exit, +Z spray axis, no seventh joint."""
    s = validate_tcp(settings)
    robot, semantic = ET.fromstring(model["urdf"]), ET.fromstring(model["srdf"])
    flange = model["tip"]
    if any(e.get("name") == TCP_LINK for e in robot.findall("link")):
        raise ValueError("Model already defines sprayer_tcp; supply the bare flange model.")
    link = ET.SubElement(robot, "link", name=TCP_LINK)
    length = s["body_length_mm"]/1000.
    clearance = s["clearance_mm"]/1000.
    radius = s["body_diameter_mm"]/2000.
    for tag in ("visual", "collision"):
        shape = ET.SubElement(link, tag)
        ET.SubElement(shape, "origin", xyz=f"0 0 {-length/2:.12g}", rpy="0 0 0")
        geometry = ET.SubElement(shape, "geometry")
        ET.SubElement(geometry, "cylinder", radius=str(radius+(clearance if tag=="collision" else 0)),
                      length=str(length+(2*clearance if tag=="collision" else 0)))
        if tag=="visual":
            mat = ET.SubElement(shape, "material", name="sprayer")
            ET.SubElement(mat, "color", rgba="0.18 0.75 0.8 1")
    joint = ET.SubElement(robot, "joint", name="sprayer_tcp_fixed", type="fixed")
    ET.SubElement(joint, "parent", link=flange)
    ET.SubElement(joint, "child", link=TCP_LINK)
    ET.SubElement(joint, "origin",
        xyz=" ".join(str(v/1000.) for v in s["xyz_mm"]),
        rpy=" ".join(str(math.radians(v)) for v in s["rpy_deg"]))
    chain = next(g.find("chain") for g in semantic.findall("group") if g.get("name")==model["group"])
    chain.set("tip_link", TCP_LINK)
    # Only the mounting interface is adjacent; never suppress collisions
    # with the other links or the product.
    ET.SubElement(semantic, "disable_collisions", link1=flange, link2=TCP_LINK, reason="Adjacent")
    return ET.tostring(robot, encoding="unicode"), ET.tostring(semantic, encoding="unicode")


def assert_tcp_matches(model, settings):
    """Reject an absent/stale TCP in a running planning model."""
    settings = validate_tcp(settings)
    robot = ET.fromstring(model["urdf"])
    joint = robot.find("joint[@name='sprayer_tcp_fixed']")
    if model["tip"] != TCP_LINK or joint is None or joint.get("type") != "fixed":
        raise ValueError("Running MoveIt does not have the sprayer TCP. Restart the simulation.")
    origin = joint.find("origin")
    cylinder = robot.find("link[@name='sprayer_tcp']/collision/geometry/cylinder")
    if origin is None or cylinder is None:
        raise ValueError("Running MoveIt is missing the sprayer collision envelope.")
    actual = [float(v) for v in (origin.get("xyz")+" "+origin.get("rpy")).split()]
    actual += [float(cylinder.get("length")), float(cylinder.get("radius"))]
    expected = [v/1000. for v in settings["xyz_mm"]] + [math.radians(v) for v in settings["rpy_deg"]]
    expected += [(settings["body_length_mm"]+2*settings["clearance_mm"])/1000.,
                 (settings["body_diameter_mm"]/2+settings["clearance_mm"])/1000.]
    if len(actual)!=len(expected) or not all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10) for a,b in zip(actual,expected)):
        raise ValueError("Running MoveIt TCP differs from saved settings. Restart the simulation.")


def model_identity(model):
    """Bind saved six-axis catalogues to the exact normalized URDF/SRDF."""
    import hashlib
    payload = json.dumps([model["urdf"], model["srdf"], model["joints"]],
                         separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
