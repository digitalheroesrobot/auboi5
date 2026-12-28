"""Shared painting-method identity for continuous SPRAY-ON route semantics.

A route within one method is always spray-on, including between strokes and
source groups. Spray-off is represented only as an implicit boundary between
different methods; it is never a waypoint row.
"""


def painting_method_key(record):
    """Return the normalized method owning one paint waypoint."""
    explicit = record.get("_painting_method")
    if isinstance(explicit, str) and explicit.strip():
        value = explicit.strip().lower().replace("-", "_").replace(" ", "_")
    else:
        special = str(record.get("_atx_special_kind", record.get("special_kind", ""))).lower()
        source = str(record.get("surface_point_source", "")).upper()
        if special in ("hole", "internal_bore") or record.get("_hole_route") is True or record.get("hole_route") is True or record.get("_internal_bore_route") is True or source in (
            "HOLE_INSERTION_PLANE", "INTERNAL_BORE_SURFACE"
        ):
            value = "hole"
        elif special in ("flange", "flange_side") or source.startswith("FLANGE_"):
            value = "flange"
        elif (special in ("visible_side", "side", "side_surface")
              or record.get("_atx_side_source_group") is not None
              or source.startswith("SIDE_") or source == "VISIBLE_SIDE_SURFACE"):
            value = "side"
        else:
            value = "exterior"

    if value in ("bore", "internal", "internal_bore", "internal_circular", "hole_method"):
        return "hole"
    if value in ("flange_side", "flange_face", "flange_method"):
        return "flange"
    if value in ("visible_side", "side_surface", "side_method"):
        return "side"
    if value in ("surface", "outer", "exterior_surface", "normal"):
        return "exterior"
    if value not in ("hole", "flange", "side", "exterior"):
        raise ValueError(f"Unknown painting method: {value}")
    return value


def same_painting_method(first, second):
    """True when an interval remains inside one continuously sprayed method."""
    return painting_method_key(first) == painting_method_key(second)
