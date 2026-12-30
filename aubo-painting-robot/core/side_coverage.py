"""Area-weighted coverage of the complete original Side selection."""
from itertools import chain

import numpy as np

MIN_PERCENT = 70.
PREFERRED_PERCENT = 90.


def accepted(percent):
    return MIN_PERCENT <= percent <= 100.000001


def preference(plan):
    """Sort validated Side options before comparing transfer costs."""
    percent = next((c["side_coverage_percent"] for c in plan if "side_coverage_percent" in c), 0.)
    return -min(PREFERRED_PERCENT, percent)


def partition(weights, covered, rear):
    w = np.asarray(weights, float)
    hit, excluded = np.asarray(covered), np.asarray(rear)
    if (w.ndim != 1 or not np.isfinite(w).all() or (w < 0).any() or not w.sum() > 0
            or any(m.shape != w.shape or m.dtype != bool for m in (hit, excluded))
            or (hit & excluded).any()):
        raise ValueError("Inconsistent Side sample weights or coverage masks")
    return dict(covered=hit, rear_excluded=excluded, unresolved=~(hit | excluded),
                remaining=~hit, percent=100.*float(w[hit].sum())/float(w.sum()))


def inspection_masks(data):
    """Keep tentative hits for diagnosis. Only validated passes earn coverage."""
    rear = data["auto"]["excluded"]
    cycle = data.get("cycle") or {}
    six = data.get("six") or {}
    hits = np.asarray(cycle.get("mask", np.zeros_like(rear)), bool)
    validated = bool(six.get("passed") and six.get("stages",{}).get("6-9"))
    coverage = partition(data["weights_mm2"], hits if validated else np.zeros_like(rear), rear)
    return dict(timed_hits=hits, coverage_validated=validated, **coverage)


def combine(inspections):
    """Union saved NPZ records on one common product-local sample grid.

    Never add percentages. A sample is rear-only if every robot excluded it.
    Require matching mesh and quadrature to avoid guessing sample identities.
    """
    records = iter(inspections)
    first = next(records, None)
    if first is None:
        raise ValueError("No Side inspections")
    w = first["weights_mm2"]
    covered = np.zeros_like(w, bool)
    rear = np.ones_like(w, bool)
    for record in chain((first,), records):
        if any(not np.array_equal(first[k],record[k]) for k in
               ("vertices_mm","faces","face_ids","points_mm","weights_mm2")):
            raise ValueError("Side inspections require the same mesh and original sample grid")
        if not bool(record["coverage_validated"]):
            raise ValueError("Unvalidated Side inspection")
        part = partition(w,record["covered"],record["rear_excluded"])
        covered |= part["covered"]
        rear &= part["rear_excluded"]
    return partition(w, covered, rear)
