"""Resolve a planar entrance patch to just the adjoining blind pocket."""
from collections import defaultdict
import numpy as np
from core.standard_waypoints import _chains


def boundary(v, triangles):
    # Weld coincident STL vertices, without bridging a gap in the CAD model.
    points, index = np.unique(v[triangles].reshape(-1,3),axis=0,return_inverse=True)
    rows = index.reshape(-1,3)
    edges = np.sort(np.vstack([rows[:,[0,1]],rows[:,[1,2]],rows[:,[2,0]]]),axis=1)
    pairs, counts = np.unique(edges,axis=0,return_counts=True)
    if np.any(counts>2):
        raise ValueError("Non-manifold entrance face")
    rim = pairs[counts==1]
    if not len(rim) or np.any(np.unique(rim,return_counts=True)[1]!=2):
        raise ValueError("Select one continuous planar face surrounding the opening")
    return [np.array([a for a,b,_ in chain]) for chain in
            _chains([(points[a],points[b],0) for a,b in rim],1e-6)]


def choose(loops, axis, pick):
    def area(ring):
        p = ring-ring[0]
        return abs(np.cross(p,np.roll(p,-1,axis=0)).sum(0)@axis)
    loops = sorted(loops,key=area,reverse=True)
    if len(loops)<2:
        raise ValueError("Select the flat entrance face surrounding the hole, not its floor")
    outer = loops[0]
    # Each inner loop must be enclosed by the same exterior perimeter.
    x = outer[1]-outer[0]
    basis = np.stack([x,np.cross(axis,x)])
    a,b = (outer@basis.T).T
    c,d = np.roll(a,1),np.roll(b,1)
    for ring in loops[1:]:
        u,w = ring[0]@basis.T
        cut = (b>w)!=(d>w)
        if np.count_nonzero(a[cut]+(w-b[cut])*(c[cut]-a[cut])/(d[cut]-b[cut])>u)%2!=1:
            raise ValueError("Select a single connected entrance face")
    if len(loops)==2:
        return loops[1]
    def distance(ring):
        edge = np.roll(ring,-1,axis=0)-ring
        t = np.clip(((pick-ring)*edge).sum(1)/(edge*edge).sum(1),0,1)
        return np.linalg.norm(ring+t[:,None]*edge-pick,axis=1).min()
    if pick is not None:
        distances = np.array([distance(p) for p in loops[1:]])
        i,j = np.argsort(distances)[:2]
        if distances[j]-distances[i]>1.:
            return loops[1+i]
    raise ValueError("Multiple openings. Click the entrance face near the desired inner edge in 3D.")


class IncompleteShell(ValueError):
    """A usable rim exists but its interior is not a closed coating target."""


def opening(v,f,mask,view):
    """Return None for a manually selected nonplanar cavity."""
    points = v[np.unique(f[mask])]
    center = points.mean(0)
    _,_,basis = np.linalg.svd(points-center,full_matrices=False)
    axis = basis[-1].copy()
    if np.ptp((points-center)@axis)>2.:
        return None
    if axis@view["direction"]<0:
        axis *= -1
    if axis@view["direction"]<1e-6:
        raise ValueError("Look into the cavity from its entrance")
    loops = boundary(v,f[mask])
    ring = choose(loops,axis,view.get("entrance_pick_mm"))
    return dict(axis=axis,center=center,basis=basis,ring=ring,loops=loops)


def interior(v,f,mask,allowed,view,stop,*,mouth=None):
    if mouth is None:
        mouth=opening(v,f,mask,view)
    if mouth is None:
        return None
    axis,center,basis,ring=(mouth[k] for k in ("axis","center","basis","ring"))
    stop()
    # Prefilter the prism before building local edge adjacency. A cut shell
    # cannot pass the closed-boundary check below.
    uv = ring@basis[:2].T
    xy = v@basis[:2].T
    keep = ((xy>=uv.min(0)-1e-6)&(xy<=uv.max(0)+1e-6)).all(1)
    keep &= (v-center)@axis>=-2.
    ids = np.flatnonzero(~mask & keep[f].all(1))
    _,index = np.unique(np.vstack([ring,v[f[ids]].reshape(-1,3)]),axis=0,return_inverse=True)
    index = index.ravel()
    rim = index[:len(ring)]
    rows = index[len(ring):].reshape(-1,3)
    def edges(row):
        a,b,c = map(int,row)
        return ((min(a,b),max(a,b)),(min(b,c),max(b,c)),(min(a,c),max(a,c)))
    border = {tuple(sorted((int(a),int(b)))) for a,b in zip(rim,np.roll(rim,-1))}
    owners = defaultdict(list)
    for k,row in enumerate(rows):
        if k%4096==0:
            stop()
        for edge in edges(row):
            owners[edge].append(k)
    if any(len(owners[e])!=1 for e in border):
        raise IncompleteShell("No unique wall connected to the complete entrance rim")
    stack = [owners[next(iter(border))][0]]
    found = set()
    touched = set()
    while stack:
        k = stack.pop()
        if k in found:
            continue
        if len(found)%4096==0:
            stop()
        found.add(k)
        if not allowed[ids[k]]:
            raise ValueError("Cavity contains unapproved faces")
        for edge in edges(rows[k]):
            if edge in border:
                touched.add(edge)
            elif len(owners[edge])!=2:
                raise IncompleteShell("Open or non-manifold interior")
            else:
                stack.extend(j for j in owners[edge] if j!=k)
    if touched!=border:
        raise IncompleteShell("Disconnected cavity walls")
    result = np.zeros(len(f),bool)
    result[ids[list(found)]]=True
    return result
