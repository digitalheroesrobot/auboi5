"""Open saved ATX inspection NPZ files as historical, read-only result dashboards.

This loader never runs IK, MoveIt, collision checking, or trajectory planning.
The archive's saved validation is shown as historical evidence only.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from core.trajectory_dataset import read_inspection


_REQUIRED_STAGES = tuple(f"6-{i}" for i in range(1, 10))
_KIND_STATUS = {
    "visible_side": "F_SIDE_SCOPE_ONLY",
    "flange": "FLANGE_INSPECTION",
    "hole": "HOLE_INSPECTION",
    "large_opening": "CAVITY_INSPECTION",
}
_JSON_KEYS = {
    "visible_side": ("cycle_json", "passage_json", "vertical_json"),
    "flange": ("flange_json",),
    "hole": ("hole_json",),
    "large_opening": ("flange_json",),
}


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON value in ATX inspection: {value}")


def _json_value(archive, key, default=None):
    if key not in archive.files:
        return default
    value = archive[key]
    if value.shape != ():
        raise ValueError(f"Invalid {key} field in ATX inspection archive")
    raw = value.item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError(f"Invalid {key} JSON field in ATX inspection archive")
    parsed = json.loads(raw, parse_constant=_reject_constant)
    return default if parsed is None else parsed


def _scalar(archive, key, default=None):
    if key not in archive.files:
        return default
    value = archive[key]
    if value.shape != ():
        raise ValueError(f"Invalid scalar field: {key}")
    return value.item()


def _array(archive, key, *, dtype=None, required=False):
    if key not in archive.files:
        if required:
            raise ValueError(f"ATX inspection archive is missing {key}")
        return None
    value = np.array(archive[key], copy=True)
    if dtype is not None:
        value = value.astype(dtype, copy=False)
    return value


def _infer_kind(archive, info):
    saved = _scalar(archive, "ml_kind")
    if saved is not None:
        kind = str(saved)
    elif "cycle_json" in archive.files and "side_sign" in archive.files:
        kind = "visible_side"
    elif "hole_json" in archive.files:
        kind = "hole"
    elif "flange_json" in archive.files:
        kind = ("large_opening" if info.get("status") == "CAVITY_INSPECTION"
                or info.get("open_orbit") else "flange")
    else:
        raise ValueError("This NPZ is not a recognized ATX inspection archive")
    if kind not in _KIND_STATUS:
        raise ValueError(f"Unsupported ATX inspection type: {kind}")
    return kind


def _validate_mesh(vertices, faces, product):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError("Invalid CAD vertices in ATX inspection archive")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0
            or faces.max() >= len(vertices)):
        raise ValueError("Invalid CAD triangles in ATX inspection archive")
    if (product.shape != (4, 4) or not np.isfinite(product).all()
            or not np.allclose(product[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)):
        raise ValueError("Invalid saved product transform in ATX inspection archive")


def _validate_success(archive, report, trajectory):
    if not isinstance(report, dict) or report.get("passed") is not True:
        raise ValueError("This NPZ does not contain a successful ATX validation result")
    stages = report.get("stages")
    missing = [name for name in _REQUIRED_STAGES
               if not isinstance(stages, dict) or stages.get(name) is not True]
    if missing:
        raise ValueError("This NPZ is incomplete; validation did not pass: " + ", ".join(missing))
    if "ml_validated" in archive.files and not bool(_scalar(archive, "ml_validated")):
        reason = str(_scalar(archive, "ml_reason", "") or "")
        suffix = f" · {reason}" if reason else ""
        raise ValueError("This NPZ is marked as failed or unverified" + suffix)
    if "ml_motion_validated" in archive.files and not bool(_scalar(archive, "ml_motion_validated")):
        raise ValueError("This NPZ does not contain a validated motion result")
    if not isinstance(trajectory, dict) or trajectory.get("met") is not True:
        raise ValueError("This NPZ does not contain a completed inspection trajectory")
    time_s = np.asarray(trajectory.get("time_s", []), dtype=float)
    x_mm = np.asarray(trajectory.get("origin_x_mm", []), dtype=float)
    display = np.asarray(trajectory.get("display_mm", trajectory.get("world_mm", [])), dtype=float)
    if (time_s.ndim != 1 or len(time_s) < 2 or x_mm.shape != time_s.shape
            or display.shape != (len(time_s), 3) or not np.isfinite(time_s).all()
            or not np.isfinite(x_mm).all() or not np.isfinite(display).all()
            or np.any(np.diff(time_s) <= 0)):
        raise ValueError("The saved ATX trajectory samples are incomplete or inconsistent")
    spray = np.asarray(trajectory.get("spray_on", []), dtype=bool)
    if spray.shape != time_s.shape:
        raise ValueError("The saved ATX spray-state samples do not match the trajectory")


def _motion(archive, info):
    saved = info.get("motion")
    if isinstance(saved, dict) and saved:
        return dict(saved)
    names = _array(archive, "ml_condition_names")
    values = _array(archive, "ml_conditions", dtype=float)
    known = _array(archive, "ml_condition_known", dtype=bool)
    if names is None or values is None or known is None:
        return {}
    result = {}
    for name, value, valid in zip(names.tolist(), values.tolist(), known.tolist()):
        if valid and np.isfinite(value):
            result[str(name)] = float(value)
    mapping = {
        "conveyor_mm_s": "workspace_conveyor_speed_mm_s",
        "x_min_m": "workspace_x_min_m",
        "x_max_m": "workspace_x_max_m",
    }
    return {mapping.get(key, key): value for key, value in result.items()}


def _trajectory_arrays(raw):
    path = dict(raw)
    for key in ("time_s", "origin_x_mm", "display_mm", "world_mm", "world_quat_xyzw"):
        if key in path:
            path[key] = np.asarray(path[key], dtype=float)
    if "display_mm" not in path and "world_mm" in path:
        path["display_mm"] = np.asarray(path["world_mm"], dtype=float)
    if "spray_on" in path:
        path["spray_on"] = np.asarray(path["spray_on"], dtype=bool)
    return path


def _restore_at4_display(archive, product, at4, sample_source):
    if sample_source != "AT4":
        return at4
    required = ("ml_time_s", "ml_origin_x_mm", "ml_product_mm", "ml_product_quat_xyzw")
    if not all(key in archive.files for key in required):
        return at4
    time_s = _array(archive, "ml_time_s", dtype=float)
    x_mm = _array(archive, "ml_origin_x_mm", dtype=float)
    local_mm = _array(archive, "ml_product_mm", dtype=float)
    local_q = _array(archive, "ml_product_quat_xyzw", dtype=float)
    n = len(time_s)
    if (time_s.shape != (n,) or x_mm.shape != (n,) or local_mm.shape != (n, 3)
            or local_q.shape != (n, 4) or n < 2 or not np.isfinite(
                np.c_[time_s, x_mm, local_mm, local_q]).all()):
        raise ValueError("Saved AT4 sample arrays are inconsistent")
    if np.any(np.diff(time_s) <= 0) or not np.allclose(np.linalg.norm(local_q, axis=1), 1.,
                                                       atol=1e-5, rtol=0):
        raise ValueError("Saved AT4 time or orientation samples are invalid")
    display = local_mm @ product[:3, :3].T + 1000. * product[:3, 3]
    world_q = (Rotation.from_matrix(product[:3, :3])
               * Rotation.from_quat(local_q)).as_quat()
    spray = _array(archive, "ml_spray_on", dtype=bool)
    if spray is None or spray.shape != (n,):
        spray = np.ones(n, dtype=bool)
    result = dict(at4 or {})
    if not isinstance(result.get("at4_display"), dict):
        result["at4_display"] = dict(
            time_s=time_s, origin_x_mm=x_mm, display_mm=display,
            world_quat_xyzw=world_q, spray_on=spray,
        )
    return result


def load_inspection_archive(filename):
    """Return (ctx, data) for a previously successful ATX NPZ.

    The returned data is explicitly marked historical. No IK, collision scan,
    CAD regeneration, route reconstruction, or motion execution is performed.
    """
    path = Path(filename)
    if path.suffix.lower() != ".npz":
        raise ValueError("Choose an ATX inspection .npz file")
    with np.load(path, allow_pickle=False) as archive:
        required = ("vertices_mm", "faces", "product", "six_json", "trajectory_json")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError("Not an ATX inspection NPZ; missing " + ", ".join(missing))

        source = _scalar(archive, "ml_source")
        if source is not None and str(source) != "ATX":
            raise ValueError("This NPZ was not generated by ATX")

        vertices = _array(archive, "vertices_mm", dtype=float, required=True)
        faces = _array(archive, "faces", required=True)
        product = _array(archive, "product", dtype=float, required=True)
        _validate_mesh(vertices, faces, product)

        six = _json_value(archive, "six_json")
        raw_trajectory = _json_value(archive, "trajectory_json")
        if not isinstance(six, dict) or not isinstance(raw_trajectory, dict):
            raise ValueError("The ATX NPZ is missing its saved validation or trajectory report")

        flange_info = _json_value(archive, "flange_json", {}) or {}
        hole_info = _json_value(archive, "hole_json", {}) or {}
        if not isinstance(flange_info, dict) or not isinstance(hole_info, dict):
            raise ValueError("Invalid surface metadata in ATX inspection archive")
        info = hole_info if "hole_json" in archive.files else flange_info
        kind = _infer_kind(archive, info)
        if kind not in _JSON_KEYS:
            raise ValueError(f"Unsupported ATX inspection type: {kind}")
        for key in _JSON_KEYS[kind]:
            if key not in archive.files:
                raise ValueError(f"ATX {kind} archive is missing {key}")

        robot = str(_scalar(archive, "ml_robot", info.get("robot_name", "")) or
                    info.get("robot_name", ""))
        if not robot:
            raise ValueError("The robot identity is missing from this ATX NPZ")
        if info.get("robot_name") and str(info["robot_name"]) != robot:
            raise ValueError("Saved robot identity does not match the inspection report")

        raw = read_inspection(archive, kind)
        trajectory = _trajectory_arrays(raw)
        _validate_success(archive, six, trajectory)

        at4 = _json_value(archive, "at4_json")
        if not isinstance(at4, dict):
            at4 = None
        sample_source = str(_scalar(archive, "ml_sample_source", "inspection") or "inspection")
        at4 = _restore_at4_display(archive, product, at4, sample_source)
        if at4 is None and bool(_scalar(archive, "ml_validated", False)):
            at4 = {}
        if at4 is not None and not at4.get("paint_summary"):
            at4["paint_summary"] = (
                "Historical AT4 validation passed; detailed replay payload was not stored in this NPZ."
            )

        profile = _json_value(archive, "ml_profile_json", {}) or {}
        robot_base = _array(archive, "ml_robot_base", dtype=float)
        if robot_base is not None and robot_base.shape != (4, 4):
            robot_base = None

        ctx = dict(
            vertices=vertices, faces=faces, product=product, robot=robot,
            profile=profile, robot_base=robot_base,
        )
        data = dict(info)
        data.update(
            status=_KIND_STATUS[kind],
            robot_name=robot,
            six=six,
            trajectory=trajectory,
            motion=_motion(archive, info),
            historical_npz=True,
            historical_archive_name=path.name,
        )
        if at4 is not None:
            data["at4"] = at4

        if kind == "visible_side":
            points = _array(archive, "points_mm", dtype=float, required=True)
            face_ids = _array(archive, "face_ids", required=True)
            weights = _array(archive, "weights_mm2", dtype=float, required=True)
            owner = _array(archive, "owner", dtype=int, required=True)
            excluded = _array(archive, "excluded", dtype=bool, required=True)
            if (points.ndim != 2 or points.shape[1] != 3 or weights.shape != (len(points),)
                    or owner.shape != (len(points),) or excluded.shape != (len(points),)
                    or face_ids.shape != (len(points),) or not np.isfinite(points).all()
                    or not np.isfinite(weights).all() or np.any(weights < 0)):
                raise ValueError("Saved Side coverage samples are inconsistent")
            cycle = _json_value(archive, "cycle_json", {}) or {}
            passage = _json_value(archive, "passage_json", {}) or {}
            vertical = _json_value(archive, "vertical_json", {}) or {}
            if not all(isinstance(value, dict) for value in (cycle, passage, vertical)):
                raise ValueError("Saved Side stage metadata is invalid")
            # Side exports store one setting per spray position, in display order.
            settings = _json_value(archive, "settings_json", [])
            if settings is None or settings == {}:
                settings = []
            if not isinstance(settings, list):
                raise ValueError("Saved Side settings_json must be a list")
            for index, item in enumerate(settings):
                if (not isinstance(item, dict) or not isinstance(item.get("spray"), list)
                        or len(item["spray"]) != 3
                        or not all(type(v) is int or (type(v) is float and np.isfinite(v))
                                   for v in (item.get("y_mm"), item.get("area_mm2"), *item["spray"]))):
                    raise ValueError(f"Invalid saved Side setting at settings_json[{index}]")
            if "mask" in cycle:
                cycle["mask"] = np.asarray(cycle["mask"], dtype=bool)
            elif "timed_hits" in archive.files:
                cycle["mask"] = _array(archive, "timed_hits", dtype=bool)
            covered = owner >= 0
            eligible = ~excluded
            denominator = float(weights[eligible].sum())
            reached = float(weights[eligible & covered].sum())
            percent = 100. * reached / denominator if denominator > 0 else 0.
            data.update(
                points_mm=points, face_ids=face_ids, weights_mm2=weights,
                owner=owner, excluded=excluded,
                visible=_array(archive, "visible", dtype=bool),
                classes=_array(archive, "classes"),
                eligible=_array(archive, "eligible", dtype=bool),
                side_sign=float(_scalar(archive, "side_sign", 1.)),
                cycle=cycle, passage=passage, vertical=vertical,
                auto=dict(covered=covered, excluded=excluded, percent=percent,
                          area=denominator, reached=reached, passed=percent >= 70.,
                          settings=settings),
                multi=dict(owner=owner),
            )
            saved_percent = _scalar(archive, "ml_side_coverage_percent")
            if saved_percent is not None:
                data["historical_timed_coverage_percent"] = float(saved_percent)
                cycle.setdefault("percent", float(saved_percent))
        else:
            if kind != "hole":
                data["coverage_surface_mm"] = _array(archive, "points_mm", dtype=float)
                data["coverage_face_ids"] = _array(archive, "face_ids")
                data["coverage_weights_mm2"] = _array(archive, "weights_mm2", dtype=float)
                data["coverage_owner_index"] = _array(archive, "owner", dtype=int)
            else:
                data["coverage_evaluated"] = False

        return ctx, data
