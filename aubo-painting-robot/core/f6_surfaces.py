"""F6 surface selection shared by Standard Waypoints and ATX."""

SURFACES = {
    "large_opening": "Large Opening",
    "hole": "Circular Bore",
    "flange": "Flange",
    "visible_side": "Curved Surface",
}

DEFAULT_SURFACE = "visible_side"

HINTS = {
    "large_opening": "Select one flat face around the opening. Click near the intended rim.",
    "hole": "Select each bore wall from its entrance. The view is saved for each bore.",
    "visible_side": "Select curved surface patches. The installed robot position determines the painting side.",
    "flange": "Select flange fronts, one back face or two opposing back faces.",
}


def scope_options(kind, selected, *, entry_view, bore_views, pick=None, atx=False):
    """Capture camera-dependent inputs before the selection dialog closes."""
    if kind not in SURFACES or not selected:
        raise ValueError("Choose a surface type and at least one face.")
    if kind == "large_opening":
        if len(selected) != 1:
            raise ValueError(HINTS[kind])
        view = dict(entry_view(), surface_offset=False, atx_open_orbit=atx)
        if pick is not None and pick[0] in selected:
            view["entrance_pick_mm"] = pick[1]
        return {"cavity_view": view}
    if kind == "hole":
        if not set(selected).issubset(bore_views):
            raise ValueError("Select each bore from its entrance view.")
        return {"hole_views": {p: bore_views[p] for p in selected}}
    if kind == "flange":
        return {"flange": True}
    # The default _start_side_scope branch runs F AUTO SIDE.
    return {}
