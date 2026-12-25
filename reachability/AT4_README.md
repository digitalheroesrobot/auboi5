# AT4 — AUBO moving-conveyor painting validation
Run ATX and apply the desired X area, finish the spray path, then complete
AT2 or AT3. AT4 preserves the assigned painting clock and validates each
painting window under the moving product pose, six-axis robot model, exact
sprayer TCP and configured simulation joint limits. Every dense collision
sample uses the verified MoveIt scene, which is restored at completion.
AT4 exports painting-only compensated CSV, matching six-joint JSON and an
analysis CSV if every source stroke passes. It does not certify approach,
inter-group transfers or stopping. AT5 handles inter-group transfers.
See the [workspace README](../README.md). No controller-ready plan is created.
