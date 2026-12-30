"""Consistent, pose-aware filenames for validated painting trajectory exports."""

import re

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


def trajectory_export_filename(ctx, data, extension):
    """Return a consistent default filename with the requested extension."""
    extension = str(extension).strip().lower().lstrip(".")
    if not extension or not re.fullmatch(r"[a-z0-9]+", extension):
        raise ValueError("Invalid trajectory export extension.")
    return f"{trajectory_export_stem(ctx, data)}.{extension}"
