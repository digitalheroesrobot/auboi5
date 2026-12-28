"""Pure worker-side preparation; no Qt, VTK, ROS or motion execution."""
import numpy as np


def _implicit_spray_records(records):
    """Normalize legacy CSV boundary markers without creating in-method OFF.

    A legacy zero-pose marker has stroke_id == -group_id and is not a physical
    waypoint. Drop only that validated marker. A real waypoint with spray_on
    false is invalid inside a method and must be regenerated; group/stroke
    changes never imply spray-off.
    """
    rows = [dict(record) for record in records]
    on = []
    for index, record in enumerate(rows):
        stroke = int(record.get("stroke_id", 0))
        group = int(record.get("group_id", stroke + 1))
        state = record.get("spray_on", stroke >= 0)
        if isinstance(state, str):
            token = state.strip().lower()
            if token in ("0", "false", "off", "no"):
                state = False
            elif token in ("1", "true", "on", "yes"):
                state = True
            else:
                raise ValueError(f"Waypoint {index + 1}: invalid spray state.")
        else:
            state = bool(state)

        if state:
            if stroke < 0:
                raise ValueError(f"Waypoint {index + 1}: spray-ON row has a negative stroke ID.")
            on.append(record)
            continue

        # A real OFF waypoint inside a method is never valid. Only the
        # exact zero-pose marker emitted by the legacy CSV importer may be
        # discarded; the physical paint poses on either side remain ON.
        if group <= 0 or stroke != -group:
            raise ValueError(
                f"Waypoint {index + 1}: this method contains an in-method "
                "SPRAY-OFF waypoint. Hole, flange and side routes must remain "
                "SPRAY ON from start to finish; regenerate the ATX route."
            )

        previous = on[-1] if on else None
        following = next(
            (candidate for candidate in rows[index + 1:]
             if _spray_is_on(candidate)),
            None,
        )
        if previous is None and following is None:
            raise ValueError("Route contains OFF markers but no spray-ON waypoints.")

        previous_group = (
            int(previous.get("group_id", int(previous.get("stroke_id", 0)) + 1))
            if previous is not None else None
        )
        following_group = (
            int(following.get("group_id", int(following.get("stroke_id", 0)) + 1))
            if following is not None else None
        )
        if following is not None:
            if group != following_group:
                raise ValueError(
                    f"Waypoint {index + 1}: OFF marker must identify the following spray group."
                )
            if previous_group is not None and previous_group == following_group:
                raise ValueError(
                    f"Waypoint {index + 1}: OFF marker does not separate two spray groups."
                )
        elif group != previous_group:
            raise ValueError(
                f"Waypoint {index + 1}: trailing OFF marker must identify the preceding spray group."
            )

        # The importer holds the last paint pose during an OFF interval
        # (or the first paint pose for leading OFF markers). Verify that the
        # marker has not smuggled a different physical target into the route.
        reference = previous if previous is not None else following
        for key, shape in (("nozzle_point_product", (3,)),
                           ("quaternion_product_xyzw", (4,))):
            try:
                marker_value = np.asarray(record[key], dtype=float)
                reference_value = np.asarray(reference[key], dtype=float)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Waypoint {index + 1}: OFF transfer marker lacks its held TCP pose."
                ) from exc
            if (marker_value.shape != shape or reference_value.shape != shape
                    or not np.isfinite(marker_value).all()
                    or not np.isfinite(reference_value).all()):
                raise ValueError(
                    f"Waypoint {index + 1}: invalid held TCP pose on OFF transfer marker."
                )
            if key == "quaternion_product_xyzw":
                marker_norm = np.linalg.norm(marker_value)
                reference_norm = np.linalg.norm(reference_value)
                if min(marker_norm, reference_norm) <= 1e-12:
                    raise ValueError(
                        f"Waypoint {index + 1}: invalid held orientation on OFF transfer marker."
                    )
                same = abs(float((marker_value / marker_norm) @
                                 (reference_value / reference_norm))) >= 1.0 - 1e-7
            else:
                same = np.allclose(marker_value, reference_value, atol=1e-7, rtol=0.0)
            if not same:
                raise ValueError(
                    f"Waypoint {index + 1}: OFF row is not a held-pose transfer marker."
                )

    if len(on) < 2:
        raise ValueError("At least two spray-ON waypoints are required after removing transfer markers.")
    return on


def _spray_is_on(record):
    stroke = int(record.get("stroke_id", 0))
    state = record.get("spray_on", stroke >= 0)
    if isinstance(state, str):
        token = state.strip().lower()
        if token in ("0", "false", "off", "no"):
            return False
        if token in ("1", "true", "on", "yes"):
            return True
        raise ValueError("Invalid spray state in route.")
    return bool(state)


def _validate_method_group_semantics(records):
    """Enforce continuous ON and one distinct group ID for Hole and Flange.

    Side routes deliberately retain their existing preparation behavior.
    Method-boundary OFF is implicit; an OFF marker adjacent to Hole/Flange
    records is therefore an invalid trajectory row, not something to delete.
    """
    from core.painting_modes import painting_method_key

    methods = [painting_method_key(record) for record in records]
    method_groups = {}
    for index, (record, method) in enumerate(zip(records, methods)):
        if method not in ("hole", "flange"):
            continue
        if not _spray_is_on(record):
            raise ValueError(
                f"Waypoint {index + 1}: {method.title()} method must remain SPRAY ON "
                "for every waypoint. Remove OFF rows; method changes are implicit boundaries."
            )
        stroke = int(record.get("stroke_id", 0))
        group = int(record.get("group_id", stroke + 1))
        if stroke < 0 or group <= 0:
            raise ValueError(
                f"Waypoint {index + 1}: invalid {method.title()} method group/stroke ID."
            )
        method_groups.setdefault(method, set()).add(group)

    for method, group_ids in method_groups.items():
        if len(group_ids) != 1:
            raise ValueError(
                f"{method.title()} method must use exactly one group_id for its entire trajectory."
            )
    if len(method_groups) > 1:
        ids = [next(iter(group_ids)) for group_ids in method_groups.values()]
        if len(set(ids)) != len(ids):
            raise ValueError("Hole and Flange methods must use different unique group_id values.")

    # Legacy held-pose OFF markers remain supported for the unfinished side
    # workflow, but never at or next to a Hole/Flange method boundary.
    for index, record in enumerate(records):
        if _spray_is_on(record):
            continue
        previous_method = next(
            (methods[j] for j in range(index - 1, -1, -1) if _spray_is_on(records[j])),
            None,
        )
        following_method = next(
            (methods[j] for j in range(index + 1, len(records)) if _spray_is_on(records[j])),
            None,
        )
        if (methods[index] in ("hole", "flange")
                or previous_method in ("hole", "flange")
                or following_method in ("hole", "flange")):
            raise ValueError(
                f"Waypoint {index + 1}: explicit SPRAY-OFF rows are not allowed inside "
                "or between Hole/Flange methods. Separate methods with an implicit boundary."
            )


def prepare_fixed_x_records(records, unit):
    from core.conveyor_group_report import fixed_x_repeat_groups, route_signature
    from core.trajectory_reachability import fixed_x_hole_review
    # Keep the original signature for stale-result detection. Hole and Flange
    # are validated as one all-ON method group before legacy side-only marker
    # normalization is allowed to run.
    source_signature = route_signature(records)
    _validate_method_group_semantics(records)
    paint_records = _implicit_spray_records(records)
    groups = fixed_x_repeat_groups(paint_records)
    return (paint_records, fixed_x_hole_review(paint_records, unit),
            any(count > 1 for count, _ in groups), source_signature)


def prepare_atx_report(operation, context, *args, **kwargs):
    """Compute report-only indexes from validated results, never from file extras."""
    from core.atx_catalogue import context_signature
    from core.atx_group_availability import group_availability, selected_windows
    from core.atx_route_draft import select_sampled_groups
    result = operation(*args, **kwargs)
    kwargs["progress_callback"]("[ATX] Preparing group availability and report…")
    availability = group_availability(result)
    selection = select_sampled_groups(result, availability=availability,
                                      selected_windows=selected_windows(result), optimize_side=False)
    return result, selection, availability, context_signature(*context)

def prepare_side_optimization(result, availability, selected_windows, cancel_event, *, progress_callback, side_context=None):
    """Optimize only from the validated in-memory catalogue, without rerunning IK."""
    from core.atx_route_draft import select_sampled_groups
    from core.atx_side_surface import side_group_ids
    def stop():
        if cancel_event.is_set():
            raise RuntimeError("Side surface optimization cancelled.")
    stop()
    if not side_group_ids(result):
        raise ValueError("No side-surface groups in the ATX result.")
    progress_callback("[ATX] Optimizing the actual fixed world-X nozzle path, continuous spray coverage and conveyor clock…")
    selection = select_sampled_groups(result, availability=availability,
                                      selected_windows=selected_windows, optimize_side=True, stop=stop, side_context=side_context)
    stop()
    return selection
