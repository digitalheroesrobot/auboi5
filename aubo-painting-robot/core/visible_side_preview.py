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
        # Fix one lateral coordinate at the near edge of the selected visible
        # side. The section plane then spans only depth and height.
        lo = float(lateral.min())
        level = lo + min(max(step, pitch*0.05), max(0., float(lateral.max()-lo))*0.05)
        runs = section_runs(tri, ids, view.horizontal, level, tol,
                             view, normals, step, cancel)
        if not runs:
            # Retry the exact boundary section; never fabricate a bridge.
            runs = section_runs(tri, ids, view.horizontal, lo, tol,
                                 view, normals, step, cancel)
        if not runs:
            raise ValueError(f"Side Surface {scope['surface_ids']}: no continuous CAD section at the fixed lateral coordinate.")
        # Select the real continuous section with the greatest vertical extent.
        runs.sort(key=lambda r: np.ptp(np.asarray([p for p, _ in r]) @ view.vertical),
                  reverse=True)
        nodes = runs[0]
        z = np.asarray([p for p, _ in nodes]) @ view.vertical
        if len(nodes) < 2 or np.ptp(z) <= tol:
            raise ValueError(f"Side Surface {scope['surface_ids']}: selected CAD section has insufficient height.")
        if z[0] > z[-1]:
            nodes = nodes[::-1]
        phases = ["stroke_1"] * len(nodes)
        route, reason = _guide(nodes, phases, tri, np.asarray(labels), normals,
                               set(scope["surface_ids"]), view, surface,
                               profile, step, cancel)
        if route is None:
            raise ValueError(f"Side Surface {scope['surface_ids']}: single curve failed nozzle/standoff/visibility validation ({reason}).")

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
