"""Identify body-facing annuli for Curved Surface classification only."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from core.standard_spray_patterns import _fit_circle


def rear_ids(vertices, faces, labels, selected):
    """Use full CAD topology for classification only, without granting ownership."""
    allowed = np.ones(len(faces),bool)
    return {int(i) for i in selected if identify(vertices,faces,labels,allowed,[i])}


def identify(vertices, faces, labels, allowed, selected):
    """Use the outer hull because ribs can split the inside boundary into loops."""
    v, f, labels = np.asarray(vertices, float), np.asarray(faces), np.asarray(labels)
    backs = []
    for patch in sorted(selected):
        mask = labels == patch
        if not mask.any() or not np.all(np.asarray(allowed)[mask]):
            raise ValueError(f"Flange {patch} requires a complete robot-owned face.")
        t = v[f[mask]]
        n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]).sum(axis=0)
        if np.linalg.norm(n) < 1e-8:
            continue
        n /= np.linalg.norm(n)
        q = v[np.unique(f[mask])]
        origin = q.mean(axis=0)
        if np.max(abs((q-origin)@n)) > .05:
            continue
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(n, u)))
        xy = (q-origin)@basis
        try:
            rim = xy[ConvexHull(xy).vertices]
        except QhullError:
            continue
        fit = _fit_circle(rim)
        if fit is None:
            continue
        offset, radius = fit
        center = origin + basis@offset
        angles = np.sort(np.arctan2(*(rim-offset).T[::-1]))
        if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) > np.pi/3:
            continue
        inner = np.linalg.norm(xy-offset, axis=1).min()
        # A hub must extend out of the inner boundary on the spray side.
        delta = v-center
        depth = delta@n
        radial = np.linalg.norm(delta@basis, axis=1)
        edge = np.unique(f[mask])
        hub = edge[radial[edge] < inner+.08*radius]
        adjacent = np.unique(f[np.isin(f, hub).any(axis=1)])
        if inner > .05*radius and np.any(depth[adjacent] > .05) and np.any((depth > .1*radius) &
                (abs(radial-inner) < .12*radius)) and np.any(depth < -.01*radius):
            backs.append(dict(patch=patch, center=center, normal=n, inner=inner, radius=radius))
    if backs and len(backs) != len(selected):
        raise ValueError("Select flange backs separately from front faces.")
    return backs
