"""Preview-only full-side serpentine trajectory generation.

Uses real CAD section tracks and the same checked surface-turn logic as the
ATX reference path. This module never changes the production/ATX generator.
Coordinates are product-local millimetres.
"""
import math
import numpy as np


def generate_reciprocating_preview(vertices, faces, labels, allowed, selected,
                                   groups, profile, spacing, view_config,
                                   surface, event):
    from core.visible_side import visible_components
    from core.visible_side_conveyor import _reference_tracks, _connect_tracks
    from core.fast_paint_coverage import cone_hit_indices
    from scipy.spatial import cKDTree

    def cancel():
        if event.is_set():
            raise RuntimeError("Side-surface preview cancelled.")

    scopes, visible, view = visible_components(
        vertices, faces, labels, allowed, selected, groups, profile,
        spacing, view_config, surface, event)
    tri = np.asarray(vertices, float)[np.asarray(faces, int)]
    labels = np.asarray(labels, int)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-20)
    d = float(profile["standoff_mm"])
    cone = math.tan(math.radians(float(profile["spray_cone_angle_deg"]) / 2))
    footprint = 2 * d * cone
    pitch = footprint * (1 - float(profile["overlap_percent"]) / 100)
    step = min(float(spacing), 2.5)
    tol = max(np.linalg.norm(np.ptp(tri.reshape(-1, 3), axis=0)) * 1e-9, 1e-7)
    routes = []

    for scope in scopes:
        cancel()
        ids = np.asarray(scope["visible_face_ids"], int)
        selected_ids = set(scope["surface_ids"])

        # Treat every selected visible CAD patch in this scope as ONE logical
        # surface for guide validation. Preserve the original mesh, face IDs,
        # normals, visibility mask and coverage witnesses; only the temporary
        # label array passed to _guide is unified. This prevents artificial
        # patch-ID seams from triggering the dual-face corner spray test.
        guide_labels = labels.copy()
        merged_label = -1
        guide_labels[ids] = merged_label
        guide_selection = {merged_label}

        tracks = _reference_tracks(scope, tri, view, normals, pitch, step, tol, cancel)
        tracks.sort(key=lambda run: float(np.mean([p @ view.horizontal for p, _ in run])))

        # Try both lateral traversal directions and both initial vertical
        # directions. Every inter-pass transfer must lie on visible CAD.
        candidates = []
        failures = []
        for ordered in (tracks, tracks[::-1]):
            for first_up in (True, False):
                cancel()
                oriented = [
                    run if (i % 2 == 0) == first_up else run[::-1]
                    for i, run in enumerate(ordered)
                ]
                route, reason = _connect_tracks(
                    oriented, tri, ids, guide_labels, normals, guide_selection,
                    view, surface, profile, step, tol, cancel, preview=True)
                if route is not None and route.get("continuous"):
                    length = float(np.linalg.norm(
                        np.diff(route["nozzle_mm"], axis=0), axis=1).sum())
                    candidates.append((length, route, oriented))
                elif reason:
                    failures.append(reason)

        if not candidates:
            reason = failures[0] if failures else "no connected visible CAD serpentine path"
            raise ValueError(
                f"Side Surface {scope['surface_ids']}: cannot connect all "
                f"vertical CAD passes with validated surface turns ({reason}).")

        # Coverage is measured against the frozen camera-visible CAD witnesses.
        # Do not report full coverage if any sampled target remains uncovered.
        pts, fids, weights = scope["_visible_witnesses"]
        tree = cKDTree(pts)
        axial = d * math.sqrt(1 + cone * cone) * 1.15
        best = None
        for _, route, oriented in sorted(candidates, key=lambda item: item[0]):
            cancel()
            covered = np.zeros(len(pts), dtype=bool)
            for nozzle, aim, active in zip(
                    route["nozzle_mm"], route["direction"], route["spray_on"]):
                if not active:
                    continue
                hit = cone_hit_indices(
                    nozzle, aim, pts, fids, normals, tree, covered,
                    cone, axial, axial * math.sqrt(1 + cone * cone),
                    surface, cancel)
                covered[hit] = True
                if covered.all():
                    break
            coverage = 100.0 * float(weights[covered].sum()) / max(
                float(weights.sum()), 1e-12)
            if best is None or coverage > best[0]:
                best = (coverage, route, oriented, covered)
            if covered.all():
                break

        coverage, route, oriented, covered = best
        if not covered.all():
            missing = int((~covered).sum())
            raise ValueError(
                f"Side Surface {scope['surface_ids']}: connected up/down path "
                f"covers {coverage:.2f}% of camera-visible CAD samples; "
                f"{missing} samples remain uncovered. No full-coverage preview accepted.")

        phases = list(route["phases"])
        stroke_count = len({p for p in phases if p.startswith("stroke_")})
        lateral_values = np.asarray([
            p @ view.horizontal for run in oriented for p, _ in run
        ])
        # Restore user-facing surface identity after logical-surface validation.
        route["surface_id"] = min(selected_ids)
        route["surface_ids"] = sorted(selected_ids)
        route.update(
            preview_only=True,
            executable=False,
            reciprocating=True,
            serpentine=True,
            lateral_fixed=False,
            lateral_axis=view.horizontal.tolist(),
            lateral_extent_mm=[float(lateral_values.min()), float(lateral_values.max())],
            curve_plane_axes={"depth": view.depth.tolist(),
                              "vertical": view.vertical.tolist()},
            vertical_strokes=stroke_count,
            visible_face_ids=ids,
            camera_scope=True,
            sampled_coverage_percent=coverage,
            all_samples_covered=True,
            side_generator="STANDARD_PREVIEW_CAD_SERPENTINE",
            generation_warning=(
                "Preview-only CAD-validated serpentine path; ATX and robot execution are unchanged."),
        )
        routes.append(route)
    return routes, visible
