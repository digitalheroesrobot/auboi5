"""F-only conversion from a calibrated nozzle pose to the AUBO wrist frame."""
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation


def solver_frame(model):
    from Aubo_Axial_Analytic import dimensions
    if dimensions(model) is not None:
        return model, None
    if len(model.chain) != 7:
        raise ValueError("F requires six AUBO joints followed by a fixed nozzle")
    p, r, index, axis = model.chain[-1]
    if (index is not None or axis is not None or not np.isfinite(p).all()
            or not np.allclose(r.T@r, np.eye(3), atol=1e-10, rtol=0)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-10, rtol=0)):
        raise ValueError("Invalid fixed nozzle transform")
    wrist = copy(model)
    wrist.chain = list(model.chain[:-1])+[(np.zeros(3), np.eye(3), None, None)]
    if dimensions(wrist) is None:
        raise ValueError("Unsupported AUBO arm geometry")
    return wrist, (p, r)


def wrist_pose(position, rotation, tool):
    if tool is None:
        return position, rotation
    offset, mount = tool
    wrist = rotation @ mount.T
    return position-wrist@offset, wrist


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
