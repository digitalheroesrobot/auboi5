"""Run-local URDF wall ranking for Side proposals. Never certifies clearance."""
import numpy as np
from scipy.spatial.transform import Rotation
from core.aubo_workplace import WorkplaceGuard, SIDE_X, SIDE_Y, CEILING_Z, validate_base


class WallScreen:
    def __init__(self, spec, mesh_path, base):
        from core.aubo_preview import origin_matrix, _joint_tree
        self.base = validate_base(base)
        self.geometry = WorkplaceGuard(spec, mesh_path).geometry
        self.root, self.reference = spec["root"], spec["base"]
        self.steps = []
        known = {self.root}
        pending = list(_joint_tree(spec["urdf"]))
        while pending:
            for j in pending:
                parent = j.find("parent").get("link")
                if parent in known:
                    break
            else:
                raise ValueError("Disconnected URDF tree")
            child = j.find("child").get("link")
            idx = axis = None
            if j.get("type") == "revolute":
                idx = list(spec["joints"]).index(j.get("name"))
                a = j.find("axis")
                axis = np.fromstring(a.get("xyz","1 0 0") if a is not None else "1 0 0", sep=" ")
                if axis.shape != (3,) or not np.linalg.norm(axis)>0:
                    raise ValueError("Invalid URDF joint axis")
                axis /= np.linalg.norm(axis)
            elif j.get("type") != "fixed":
                raise ValueError("Unsupported URDF joint")
            self.steps.append((parent,child,origin_matrix(j.find("origin")),idx,axis))
            known.add(child)
            pending.remove(j)

    def margin(self, q, stop):
        """Minimum signed sampled bounding-box gap in metres, in world axes."""
        return float(self.margins(q, stop).min())

    def transforms(self, q):
        """Batched URDF link poses in world coordinates."""
        frames = {self.root: np.eye(4)[None]}
        for parent,child,origin,idx,axis in self.steps:
            pose = frames[parent] @ origin
            if idx is not None:
                pose = np.broadcast_to(pose,(len(q),4,4)).copy()
                pose[:,:3,:3] = pose[:,:3,:3] @ Rotation.from_rotvec(q[:,idx,None]*axis).as_matrix()
            frames[child] = pose
        world = self.base @ np.linalg.inv(frames[self.reference])
        return {k: world @ v for k,v in frames.items()}

    def margins(self, q, stop):
        """Return one wall gap per independent wrist probe."""
        frames = self.transforms(q)
        gap = np.full(len(q), np.inf)
        for link,origin,kind,data in self.geometry:
            stop()
            pose = frames[link] @ origin
            p, r = pose[:,:3,3], pose[:,:3,:3]
            if kind == "vertices":
                # Project the convex support of the actual scaled collision mesh.
                points = np.einsum("nij,vj->niv",r,data)
                lo,hi = p+points.min(axis=2),p+points.max(axis=2)
            else:
                if kind == "sphere":
                    extent = data
                else:
                    radius,half = data
                    axis = np.abs(r[:,:,2])
                    extent = radius*np.sqrt(np.maximum(0.,1-axis**2))+half*axis
                lo,hi = p-extent,p+extent
            gap = np.minimum(gap, CEILING_Z-hi[:,2])
            active = (hi[:,0]>=SIDE_X[0]) & (lo[:,0]<=SIDE_X[1]) & (hi[:,2]>=0) & (lo[:,2]<=CEILING_Z)
            if active.any():
                gap = np.minimum(gap, np.where(active, SIDE_Y-hi[:,1], np.inf))
        if not np.isfinite(gap).all():
            raise ValueError("Invalid Side wall margin")
        return gap


def sampled_gap(walls, q, stop, edges=()):
    if walls is None:
        return np.inf
    ids = np.unique(np.r_[np.linspace(0,len(q)-1,min(len(q),25),dtype=int),
                          np.asarray(edges,dtype=int)])
    return walls.margin(q[ids],stop)


def wall_cost(gap):
    # Seconds-equivalent preference, never a new clearance requirement.
    return 4.*max(0.,1.-gap/.04)**2


def wall_screen(spec, mesh_path, base, progress):
    """An unavailable optional preview must leave the existing validator in charge."""
    try:
        walls = WallScreen(spec, mesh_path, base)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        progress(f"[F6 initial] Wall ranking unavailable · {exc} · full AT3 still required")
        return None
    progress("[F6 initial] URDF wall and ceiling screening active")
    return walls
