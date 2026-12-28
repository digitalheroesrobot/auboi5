"""Read multiple original/legacy route files without joining their spray groups."""
import csv

FIELDS = ["t","x","y","z","qx","qy","qz","qw","group_id"]
LEGACY = FIELDS[:-1] + ["on/off","group_id"]


def read_route_files(filenames, hole_files=(), recorded_mm=None, *, methods=None):
    """Read one or more method routes; legacy OFF rows are not waypoints.

    All returned physical rows are SPRAY ON. Consecutive groups of the same
    method remain connected and sprayed. A method change is carried as
    metadata for an implicit OFF transfer boundary outside either route.
    """
    output = []
    next_id = 1
    filenames = list(filenames)
    hole_files = set(hole_files or ())
    methods = dict(methods or {})
    allowed_methods = {"hole", "flange", "side", "exterior"}

    for filename in filenames:
        with open(filename, newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if "surface_point_source" in (reader.fieldnames or []):
                raise ValueError(f"{filename}: internal-bore CSV cannot reconstruct insertion-checked CAD provenance. Regenerate the bore route from the CAD model.")
            if reader.fieldnames not in (FIELDS, LEGACY):
                raise ValueError(f"{filename}: invalid CSV header")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{filename}: empty route")

        method = str(methods.get(filename, "hole" if filename in hole_files else "exterior")).strip().lower()
        if method not in allowed_methods:
            raise ValueError(f"{filename}: unknown painting method {method!r}")
        groups = []
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{filename}: malformed row")
            state = str(row.get("on/off", "1") or "1").strip()
            try:
                group = int(row["group_id"])
            except (TypeError, ValueError):
                raise ValueError(f"{filename}: invalid group_id")
            if state not in ("0", "1") or group < 1:
                raise ValueError(f"{filename}: invalid state or group")
            row["on/off"] = state
            row["group_id"] = group
            if state == "0":
                if any(str(row.get(key, "") or "").strip() for key in FIELDS[1:8]):
                    raise ValueError(f"{filename}: legacy OFF marker must not contain a pose")
                continue
            if not groups or groups[-1] != group:
                if groups and group <= groups[-1]:
                    raise ValueError(f"{filename}: groups must increase in file order")
                groups.append(group)
        if not groups:
            raise ValueError(f"{filename}: no spray poses")

        mapping = {g: next_id+i for i,g in enumerate(groups)}
        next_id += len(groups)
        following = None
        for row in reversed(rows):
            group = row["group_id"]
            if row["on/off"] == "1":
                following = group
            elif (following is not None and following != group) or group not in mapping:
                raise ValueError(f"{filename}: invalid OFF group")

        # Do not publish explicit OFF rows. Group changes within this file
        # remain continuous SPRAY ON; only the method metadata can create an
        # implicit OFF boundary when the next file belongs to another method.
        for row in rows:
            if row["on/off"] == "0":
                continue
            row["group_id"] = str(mapping[row["group_id"]])
            row["_painting_method"] = method
            row["_hole_route"] = method == "hole"
            if recorded_mm is not None and method != "hole":
                row["_recorded_mm"] = recorded_mm[filename]
            output.append(row)
    return output

def append_route_records(existing, imported, *, gap_s):
    """Append compact imported groups with independent group/stroke ID offsets.

    Existing records are untouched, including split native strokes and hole
    metadata. Timing is derived by the caller; the new records' relative
    timestamps are offset so they follow the existing ones.
    """
    existing = list(existing)
    if not existing:
        return list(imported)
    group_offset = max(int(r.get("group_id", int(r["stroke_id"]) + 1))
                       for r in existing)
    on_offset = max((int(r["stroke_id"]) for r in existing), default=-1) + 1
    on_offset = max(0, on_offset)
    off_offset = min(0, min(int(r["stroke_id"]) for r in existing))
    timestamp_offset = max(float(r.get("timestamp", 0.0)) for r in existing) + gap_s
    product_time_offset = max(float(r.get("t_product_s", 0.0)) for r in existing) + gap_s
    result = list(existing)
    for source in imported:
        record = dict(source)
        record["group_id"] = int(source["group_id"]) + group_offset
        stroke = int(source["stroke_id"])
        record["stroke_id"] = stroke + (on_offset if stroke >= 0 else off_offset)
        record["timestamp"] = float(source["timestamp"]) + timestamp_offset
        record["t_product_s"] = float(source["t_product_s"]) + product_time_offset
        result.append(record)
    return result
