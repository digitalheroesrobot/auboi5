"""Pure worker-side preparation; no Qt, VTK, ROS or motion execution."""

def prepare_fixed_x_records(records, unit):
    from core.conveyor_group_report import fixed_x_repeat_groups, route_signature
    from core.trajectory_reachability import fixed_x_hole_review
    groups = fixed_x_repeat_groups(records)
    if any(not bool(r.get("spray_on", int(r.get("stroke_id", 0)) >= 0)) for r in records):
        raise ValueError("Use implicit spray-off transfers, not explicit OFF rows.")
    return records, fixed_x_hole_review(records, unit), any(count > 1 for count, _ in groups), route_signature(records)


def prepare_atx_report(operation, context, *args, report_cancel=None, **kwargs):
    """Compute report-only indexes from validated results, never from file extras."""
    from core.atx_catalogue import context_signature
    from core.atx_group_availability import group_availability, selected_windows
    from core.atx_route_draft import select_sampled_groups
    def stop():
        if report_cancel is not None and report_cancel.is_set():
            raise RuntimeError("ATX route preparation cancelled.")

    stop()
    result = operation(*args, **kwargs)
    stop()
    kwargs["progress_callback"]("[ATX] Preparing group availability and report…")
    availability = group_availability(result)
    # Both scans and loaded catalogues use the same CAD context and X windows.
    # Manual controls stay in their original order, with no side conversion.
    if "side_surface" in result.get("surface_methods", {}).values():
        kwargs["progress_callback"]("[ATX] Connecting checked side strokes…")
        result["_side_schedule"].pop("corridor_mm", None)
    selection = select_sampled_groups(result, availability=availability,
                                      selected_windows=selected_windows(result),
                                      stop=stop, side_context=context)
    stop()
    return result, selection, availability, context_signature(*context)
