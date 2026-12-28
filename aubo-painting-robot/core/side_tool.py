"""Vertical screening with a calibrated six-axis nozzle."""
import numpy as np
from scipy.spatial.transform import Rotation
from Aubo_Full_Pose import solver_frame,wrist_pose


def vertical_paths(model, positions, rotations, times, bounds, stop):
    from D1_Vertical import paths
    from Compute_Backend import batch_fk_cpu
    wrist, tool = solver_frame(model)
    if tool is None:
        yield from paths(model, positions, rotations, times, bounds, stop, center_roll=True)
        return
    # With a bent nozzle wrist roll moves the TCP. Solve a new wrist target
    # for each constant nozzle roll rather than adding roll to joint six.
    for roll in (0., np.pi, np.pi/2, -np.pi/2):
        stop()
        target = rotations @ Rotation.from_rotvec([0., 0., roll]).as_matrix()
        p, r = wrist_pose(positions, target, tool)
        for ratio, margin, q in paths(wrist, p, r, times, bounds, stop):
            xyz, actual, *_ = batch_fk_cpu(model, q, stop)
            if (np.allclose(xyz, positions, atol=1e-6, rtol=0)
                    and np.allclose(actual, target, atol=1e-6, rtol=0)):
                yield ratio, margin, q, roll
