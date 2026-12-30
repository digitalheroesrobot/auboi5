"""Method identity for F6 AT4 exports; deliberately contains no reachability logic."""
from contextvars import ContextVar

GROUP = {"flange": 1, "hole": 2, "large_opening": 3, "visible_side": 4, "rear_flange": 5}
_METHOD = ContextVar("f6_method_context", default=None)


def current_method():
    """Return the method metadata scoped to the current F6 analysis call."""
    return _METHOD.get()


def run_method(kind, selected, analyser, *args, **kwargs):
    """Call the existing F6 analyser unchanged while preserving its AT4 group ID."""
    if kind not in GROUP:
        raise ValueError(f"Unknown F6 method {kind!r}")
    context = dict(method=kind, group_id=GROUP[kind],
                   patches=tuple(sorted(set(map(int, selected)))))
    token = _METHOD.set(context)
    try:
        return analyser(*args, **kwargs)
    finally:
        _METHOD.reset(token)
