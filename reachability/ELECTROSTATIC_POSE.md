# Adaptive electrostatic pose (simulation only)

AUBO uses adaptive recovery by default. Set `AUBO_POSE_MODE=precision` in
the environment before launching the existing application to keep the
original strict spray-axis workflow. Set `AUBO_POSE_MODE=adaptive` to restore
adaptive recovery. Regenerate ATX and subsequent results after switching.

Adaptive proposals keep source TCP coordinates (0.01 mm IK knot tolerance)
and search the nozzle direction from 90 to 30 degrees to the local surface,
with eight azimuths and discrete tilt rings. The configured spray cone is
required; only the inner 90% of its angular radius is used as a geometric
coverage proxy. The original CAD witness must be line-of-sight visible.
A wider permitted orientation range does not imply that the actual spray
cone reaches the entire range. The nominal axis is preferred, and candidate
strokes are seeded along consecutive joints.

ATX tries additional orientations only after normal IK fails. AT2/AT3 can
retry a whole failed stroke with alternative poses, without changing its
TCP points or conveyor timing. GPU seed proposals use the existing qualified
FP64 backend and automatic CPU fallback. CPU FK and live collision/dynamic
validation still have the final decision. The central ray must hit the same
local CAD plane, while the original paint target remains independently checked.
AT4 checks original footprint witnesses in its dense geometry validation and
exports per-sample witnesses with the actual optimized TCP quaternion. AT5
preserves those witnesses and validates its reconstruction. RViz validates
the captured footprint coordinates without repeating the original AT4 collision
checks; it renders the actual optimized FK orientation.

Virtual hole insertion points, internal bore routes and virtual side gap
connectors retain their precision contracts: they are not treated as new
exterior-paint witnesses or allowed to change the bore wall arc-length metric.
The new search is bounded and may fail; no row is silently deleted or approved
without existing mechanical checks. This is geometric coverage, not an
electrostatic field, transfer-efficiency or coating thickness model. Actual
process qualification and hardware safety validation remain required.
