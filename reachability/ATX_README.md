# ATX — AUBO pose feasibility
Select the AUBO station, painting method and CAD surfaces in the painting
application. ATX checks sparse poses at sampled conveyor World X stations
using the dedicated localhost-only simulation, six-axis model and sprayer TCP.
Each passed pose requires the numerical pose checks and live full-robot
collision validation. ATX does not certify continuous motion.
The current AUBO adapter uses CPU for authoritative IK and validation.
Apply the desired X window, finish the spray path and proceed to AT2/AT3.
Reusable JSON files are bound to the robot model and TCP identity.
See the [workspace README](../README.md) for setup and testing.
