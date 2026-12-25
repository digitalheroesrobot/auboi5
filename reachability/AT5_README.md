# AT5 — AUBO conveyor-aware inter-group transfers
Select the AUBO station and intended product CAD/pose. Open the matching
AT4 compensated CSV and joint JSON pairs (or a merged AT4 pair).
AT5 preserves painting samples and the assigned conveyor clock. It
reconstructs and verifies painting splines, searches C2 spray-off transfer
candidates within each fixed gap, and checks configured joint dynamics
and moving-product collision samples in the dedicated simulation.
A failed transfer or incomplete painting validation prevents export.
Successful output includes a complete CSV and matched six-joint JSON with
derivatives and spray state. Robot model/TCP identity must match.
Initial approach, final stop, multi-robot motion and real hardware execution
are outside this simulation certificate. See the [workspace README](../README.md).
