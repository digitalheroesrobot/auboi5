"""Preview-only single-curve side painting geometry.

This module is intentionally isolated from the ATX production generator.
Coordinates are product-local millimetres.
"""
import math
import numpy as np


def generate_reciprocating_preview(vertices, faces, labels, allowed, selected,
                                   groups, profile, spacing, view_config,
                                   surface, event):
    from core.visible_side import visible_components, _sections, _sample, _runs, _guide

    def section_runs(triangles, face_ids, axis, level, tolerance,
                     camera_view, face_normals, sample_step, cancel):
        """Intersect the real mesh section, sample its chains, then visibility-filter."""
        chains = _sections(triangles, face_ids, axis, level, tolerance, cancel)
        result = []
        for chain in chains:
            cancel()
            sampled = _sample(chain, sample_step)
            result.extend(_runs(sampled, camera_view, face_normals, cancel))
        return result

    def cancel():
        if event.is_set():
            raise RuntimeError("Side-surface preview cancelled.")

    scopes, visible, view = visible_components(
        vertices, faces, labels, allowed, selected, groups, profile,
        spacing, view_config, surface, event)
    tri = np.asarray(vertices, float)[np.asarray(faces, int)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-20)
    d = float(profile["standoff_mm"])
    pitch = (2*d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
             *(1-float(profile["overlap_percent"])/100))
    step = min(float(spacing), 2.5)
    tol = max(np.linalg.norm(np.ptp(tri.reshape(-1, 3), axis=0))*1e-9, 1e-7)
    routes = []

    for scope in scopes:
        cancel()
        ids = np.asarray(scope["visible_face_ids"], int)
        witness = np.asarray(scope["_visible_witnesses"][0], float)
        lateral = witness @ view.horizontal
        lo, hi = float(lateral.min()), float(lateral.max())
        if hi - lo <= tol:
            raise ValueError(f"Side Surface {scope['surface_ids']}: visible lateral extent is too small.")

        # A single arbitrary boundary slice is fragile on curved/concave CAD.
        # Test a deterministic set of real mesh sections and retain the longest
        # section that passes the complete nozzle and interpolated-clearance checks.
        candidate_levels = np.linspace(lo + 0.02*(hi-lo), hi - 0.02*(hi-lo), 41)
        valid = []
        failures = []
        for level in candidate_levels:
            cancel()
            runs = section_runs(tri, ids, view.horizontal, float(level), tol,
                                view, normals, step, cancel)
            runs.sort(
                key=lambda r: np.ptp(np.asarray([p for p, _ in r]) @ view.vertical),
                reverse=True)
            for nodes in runs[:4]:
                z = np.asarray([p for p, _ in nodes]) @ view.vertical
                span = float(np.ptp(z))
                if len(nodes) < 2 or span <= tol:
                    continue
                if z[0] > z[-1]:
                    nodes = nodes[::-1]
                phases = ["stroke_1"] * len(nodes)
                route, reason = _guide(
                    nodes, phases, tri, np.asarray(labels), normals,
                    set(scope["surface_ids"]), view, surface, profile, step, cancel)
                if route is not None:
                    valid.append((span, float(level), route))
                    break
                failures.append(reason)
        if not valid:
            reason = failures[0] if failures else "no non-degenerate visible CAD section"
            raise ValueError(
                f"Side Surface {scope['surface_ids']}: no continuous section passed "
                f"nozzle/standoff/visibility validation after {len(candidate_levels)} "
                f"candidate planes ({reason}).")
        valid.sort(key=lambda item: item[0], reverse=True)
        _, level, route = valid[0]

        # The downstroke is the exact reverse of the validated upstroke.
        # Preserve one geometric curve as the canonical path and expose the
        # reciprocal sequence separately for preview rendering.
        for key in ("nozzle_mm", "direction", "quat_xyzw", "spray_on",
                    "impact_mm", "impact_faces"):
            base = np.asarray(route[key])
            route[key + "_reciprocating"] = np.concatenate((base, base[-2::-1]), axis=0)
        route.update(
            preview_only=True,
            executable=False,
            reciprocating=True,
            lateral_fixed=True,
            lateral_axis=view.horizontal.tolist(),
            lateral_coordinate_mm=level,
            curve_plane_axes={"depth": view.depth.tolist(),
                              "vertical": view.vertical.tolist()},
            canonical_curve_count=len(route["nozzle_mm"]),
            reciprocal_waypoint_count=2*len(route["nozzle_mm"])-1,
            side_generator="STANDARD_PREVIEW_SINGLE_CURVE",
            generation_warning="Preview-only trajectory; robot execution and ATX are unchanged.")
        routes.append(route)
    return routes, visible
