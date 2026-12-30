"""Consistent, pose-aware filenames for validated painting trajectory exports."""

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


_METHODS = {
    "F_SIDE_SCOPE_ONLY": "side",
    "FLANGE_INSPECTION": "flange",
    "HOLE_INSPECTION": "hole",
    "CAVITY_INSPECTION": "big_hole",
}


def _number_token(value, precision):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Trajectory export filename values must be finite.")
    if abs(value) < 0.5 * 10 ** (-precision):
        value = 0.0
    token = f"{value:.{precision}f}".rstrip("0").rstrip(".")
    return token or "0"


def trajectory_export_stem(ctx, data):
    """Build robot_method_startX_roll_pitch_yaw from the actual result snapshot."""
    ctx = ctx or {}
    data = data or {}

    robot = (
        ctx.get("robot")
        or data.get("robot_name")
        or (data.get("at4") or {}).get("robot_name")
    )
    if not robot:
        raise ValueError("The selected robot is unavailable for the export filename.")
    robot = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(robot).strip().lower()).strip("_")
    if not robot:
        raise ValueError("Invalid robot name for the export filename.")

    method = _METHODS.get(data.get("status"), data.get("painting_method"))
    if not method:
        raise ValueError("The painting method is unavailable for the export filename.")
    method = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(method).strip().lower()).strip("_")
    if not method:
        raise ValueError("Invalid painting method for the export filename.")

    trajectory = data.get("trajectory") or {}
    x_values = np.asarray(trajectory.get("origin_x_mm", []), dtype=float)
    if x_values.ndim != 1 or not len(x_values) or not np.isfinite(x_values[0]):
        raise ValueError("The trajectory start X is unavailable for the export filename.")
    start_x_m = float(x_values[0]) / 1000.0

    product = np.asarray(ctx.get("product"), dtype=float)
    if (product.shape != (4, 4) or not np.isfinite(product).all()
            or not np.allclose(product[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8)):
        raise ValueError("The current product World pose is unavailable for the export filename.")
    configured_rpy = np.asarray(ctx.get("product_rpy_deg", []), dtype=float)
    if configured_rpy.shape == (3,) and np.isfinite(configured_rpy).all():
        rpy = configured_rpy
    else:
        rpy = Rotation.from_matrix(product[:3, :3]).as_euler("xyz", degrees=True)

    return "_".join((
        robot,
        method,
        _number_token(start_x_m, 4),
        _number_token(rpy[0], 2),
        _number_token(rpy[1], 2),
        _number_token(rpy[2], 2),
    ))


def unique_export_path(path, *, related_paths=None):
    """Return the first unused numbered destination without replacing any file.

    related_paths may be a callable receiving the candidate primary path
    and returning companion paths that must be free as one export set.
    """
    target = Path(path)
    index = 0
    while True:
        candidate = (
            target if index == 0 else
            target.with_name(f"{target.stem}_{index}{target.suffix}")
        )
        companions = related_paths(candidate) if callable(related_paths) else (
            related_paths or ()
        )
        destinations = (candidate, *(Path(item) for item in companions))
        if not any(item.exists() or item.is_symlink() for item in destinations):
            return candidate
        index += 1


def trajectory_export_filename(ctx, data, extension):
    """Return a consistent default filename with the requested extension."""
    extension = str(extension).strip().lower().lstrip(".")
    if not extension or not re.fullmatch(r"[a-z0-9]+", extension):
        raise ValueError("Invalid trajectory export extension.")
    return f"{trajectory_export_stem(ctx, data)}.{extension}"

_VALIDATION_STAGE_KEYS = tuple(f"6-{index}" for index in range(1, 10))


def inspection_validation_passed(data):
    """Require every F6 validation stage and the final AT4 replay payload."""
    data = data if isinstance(data, dict) else {}
    report = data.get("six")
    if not isinstance(report, dict):
        return False
    stages = report.get("stages")
    if not isinstance(stages, dict):
        return False
    return (
        report.get("passed") is True
        and all(stages.get(key) is True for key in _VALIDATION_STAGE_KEYS)
        and isinstance(data.get("at4"), dict)
        and bool(data.get("at4"))
    )


def inspection_npz_path(path, data):
    """Append '_failed' before .npz unless all nine F6 checks passed."""
    target = Path(path)
    if inspection_validation_passed(data):
        return target
    if target.stem.casefold().endswith("_failed"):
        return target
    return target.with_name(f"{target.stem}_failed{target.suffix}")


def inspection_npz_filename(ctx, data, fallback_name):
    """Build the default NPZ filename and mark incomplete validation visibly."""
    try:
        name = trajectory_export_filename(ctx, data, "npz")
    except (KeyError, TypeError, ValueError):
        name = str(fallback_name)
    return inspection_npz_path(name, data).name



def write_inspection(path, ctx, data, kind, **legacy):
    """Publish a fully compressed inspection without replacing an existing file."""
    import os
    from tempfile import NamedTemporaryFile
    from core.trajectory_dataset import inspection_fields

    base = inspection_npz_path(path, data)
    training = inspection_fields(ctx, data, kind)
    temporary = NamedTemporaryFile(dir=base.parent, delete=False)
    try:
        with temporary as out:
            np.savez_compressed(out, vertices_mm=ctx["vertices"], faces=ctx["faces"],
                                product=ctx["product"], **legacy, **training)
        while True:
            target = unique_export_path(base)
            try:
                os.link(temporary.name, target)
                return target
            except FileExistsError:
                base = target
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def save_side_inspection(path, ctx, data):
    import json
    from core.side_coverage import inspection_masks

    auto = data["auto"]
    records = {k+"_json":json.dumps(data.get(k), default=lambda a:a.tolist())
               for k in ("six","trajectory","cycle","passage","vertical")}
    return write_inspection(path,ctx,data,"visible_side",
        owner=np.where(auto["covered"],data["multi"]["owner"],-1),
        excluded=auto["excluded"], **inspection_masks(data), **records,
        settings_json=json.dumps(auto["settings"]),side_sign=data["side_sign"],
        **{k:data[k] for k in ("points_mm","face_ids","visible","classes","weights_mm2","eligible")})
