"""Big Hole F6 guides on individual selected surfaces, in product mm."""
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from core.big_hole import sections, unit
from core.standard_special_patterns import Guide, _mesh_geometry

INSET_MM = 30.


def charts(v, f, labels, mask, normals, stop):
    """Grow edge-connected charts with a bounded normal cone. Never weld gaps."""
    ids = np.flatnonzero(mask)
    _, index = np.unique(v[f[ids]].reshape(-1, 3), axis=0, return_inverse=True)
    owners = defaultdict(list)
    for i, row in zip(ids, index.reshape(-1, 3)):
        for a, b in zip(row, (row[1], row[2], row[0])):
            owners[min(a,b), max(a,b)].append(i)
    adj = defaultdict(list)
    for pair in owners.values():
        if len(pair) == 2:
            a,b = pair
            if labels[a] == labels[b] and normals[a] @ normals[b] > .80:
                adj[a].append(b)
                adj[b].append(a)
    used = np.zeros(len(f), bool)
    for i in ids:
        if used[i]:
            continue
        stop()
        region = [i]
        used[i] = True
        for j in region:
            for k in adj[j]:
                if not used[k] and normals[i] @ normals[k] >= .5:
                    used[k] = True
                    region.append(k)
        yield np.array(region)


def offset_lines(v, triangles, pitch, stop):
    """Contour a boundary-distance field directly on a refined CAD patch."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersModeling import vtkAdaptiveSubdivisionFilter
    from vtkmodules.vtkFiltersCore import vtkContourFilter, vtkStripper, vtkCleanPolyData
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    pts, idx = np.unique(v[triangles].reshape(-1,3), axis=0, return_inverse=True)
    idx = idx.reshape(-1,3)
    edges = np.sort(np.vstack([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]]),axis=1)
    edges, counts = np.unique(edges,axis=0,return_counts=True)
    boundary = pts[edges[counts==1]]
    if not len(boundary):
        raise ValueError("Select an open surface patch for the 30 mm offset")
    # Half-millimetre boundary discretization. Distances are local 3D
    # chord distances, avoiding flattening the CAD or projecting across holes.
    samples = np.vstack([np.linspace(a,b,1+int(np.ceil(np.linalg.norm(a-b)*2)))
                         for a,b in boundary])
    mesh = vtkPolyData()
    points = vtkPoints()
    points.SetData(numpy_to_vtk(pts,deep=True))
    cells = vtkCellArray()
    cells.SetCells(len(idx),numpy_to_vtkIdTypeArray(np.c_[np.full(len(idx),3),idx].astype(np.int64).ravel(),deep=True))
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    subdiv = vtkAdaptiveSubdivisionFilter()
    subdiv.SetInputData(mesh)
    subdiv.SetMaximumEdgeLength(2.)
    subdiv.SetMaximumNumberOfTriangles(500000)
    subdiv.Update()
    fine = subdiv.GetOutput()
    if not fine.GetNumberOfPoints() or fine.GetNumberOfCells()>=500000:
        raise ValueError("Surface Offset refinement budget exceeded")
    stop()
    xyz = vtk_to_numpy(fine.GetPoints().GetData())
    dist = cKDTree(samples).query(xyz)[0]
    if dist.max() <= INSET_MM:
        return []
    fine.GetPointData().SetScalars(numpy_to_vtk(dist,deep=True))
    cut = vtkContourFilter()
    cut.SetInputData(fine)
    clean = vtkCleanPolyData()
    clean.SetInputConnection(cut.GetOutputPort())
    clean.SetAbsoluteTolerance(1e-6)
    clean.ToleranceIsAbsoluteOn()
    clean.ConvertLinesToPointsOff()
    strip = vtkStripper()
    strip.SetInputConnection(clean.GetOutputPort())
    strip.JoinContiguousSegmentsOn()
    strip.SetMaximumLength(100000)
    lines = []
    # One local perimeter. Fill broad interiors with parallel alternating passes.
    from vtkmodules.vtkFiltersCore import vtkClipPolyData, vtkCutter
    from vtkmodules.vtkCommonDataModel import vtkPlane
    cuts = [(cut, INSET_MM)]
    if dist.max()-INSET_MM > pitch/2:
        clip = vtkClipPolyData()
        clip.SetInputData(fine)
        clip.SetValue(INSET_MM)
        clip.Update()
        interior = clip.GetOutput()
        if interior.GetNumberOfCells():
            along,axis = np.linalg.svd(pts-pts.mean(0),full_matrices=False)[2][:2]
            coord = vtk_to_numpy(interior.GetPoints().GetData()) @ axis
            plane = vtkPlane()
            plane.SetNormal(*axis)
            cutter = vtkCutter()
            cutter.SetCutFunction(plane)
            cutter.SetInputData(interior)
            count = int(np.ceil(np.ptp(coord)/pitch))
            if count>30000:
                raise ValueError("Excessive Surface Offset fill count")
            cuts.extend((cutter,t) for t in np.linspace(coord.min(),coord.max(),count+1)[1:-1])
    for row,(source,level) in enumerate(cuts):
        stop()
        clean.SetInputConnection(source.GetOutputPort())
        source.SetValue(0,float(level))
        strip.Update()
        output = strip.GetOutput()
        for i in range(output.GetNumberOfCells()):
            cell = output.GetCell(i)
            if cell.GetNumberOfPoints()>1:
                line = vtk_to_numpy(cell.GetPoints().GetData()).copy()
                if row and ((line[-1]-line[0])@along < 0) != (row%2==0):
                    line = line[::-1]
                lines.append(line)
    return lines


def centerlines(v, f, ids, pitch, stop):
    """A narrow patch gets medial strokes between opposite section edges."""
    pts = np.unique(v[f[ids]].reshape(-1,3),axis=0)
    axis = np.linalg.svd(pts-pts.mean(0),full_matrices=False)[2][0]
    active = []
    finished = []
    mask = np.zeros(len(f),bool)
    mask[ids] = True
    step = min(3.,pitch/4)
    for chains in sections(v,f,mask,axis,step,stop):
        current = []
        for chain in chains:
            p = np.array([a for a,b,i in chain]+[chain[-1][1]])
            arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            mid = np.array([np.interp(arc[-1]/2,arc,x) for x in p.T])
            k = min(range(len(active)),key=lambda j:np.linalg.norm(active[j][-1]-mid),default=None)
            line = active.pop(k) if k is not None and np.linalg.norm(active[k][-1]-mid)<=3*step else []
            line.append(mid)
            current.append(line)
        finished.extend(active)
        active = current
    return [np.array(line) for line in finished+active if len(line)>1]


def strokes(v, f, labels, mask, surface, pitch, spacing, stop, *, workers=1):
    cross,n = _mesh_geometry(v,f)
    if np.any(n[mask]<1e-10):
        raise ValueError("Degenerate selected CAD triangle")
    normals = np.zeros_like(cross,dtype=float)
    normals[mask] = cross[mask]/n[mask,None]
    surface.cavity_normals = normals
    records = []
    missing = []
    from core.f6_parallel import ordered_map
    def prepare(ids):
        lines = offset_lines(v,f[ids],pitch,stop)
        narrow = not lines
        if narrow:
            lines = centerlines(v,f,ids,pitch,stop)
        return ids,lines,narrow

    # VTK projection and F6 region lookup remain on the owning thread.
    for ids,lines,narrow in ordered_map(prepare,charts(v,f,labels,mask,normals,stop),workers,stop):
        label = int(labels[ids[0]])
        if not lines:
            missing.extend(ids.tolist())
        for line in lines:
            arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
            if arc[-1]<1e-6:
                missing.extend(ids.tolist())
                continue
            t = np.linspace(0,arc[-1],max(3,int(np.ceil(arc[-1]/min(2.,spacing)))+1))
            raw = np.stack([np.interp(t,arc,x) for x in line.T],axis=1)
            closed = np.linalg.norm(raw[0]-raw[-1])<1e-5
            smooth = gaussian_filter1d(raw,1.,axis=0,mode="wrap" if closed else "nearest")
            if closed:
                smooth[-1] = smooth[0]
            else:
                smooth[[0,-1]] = raw[[0,-1]]
            mapped = [surface.closest_point(p) for p in smooth]
            if not np.isin([j for _,j,_ in mapped],ids).all():
                mapped = [surface.closest_point(p) for p in raw]
            if not np.isin([j for _,j,_ in mapped],ids).all():
                missing.extend(ids.tolist())
                continue
            points = np.array([p for p,_,_ in mapped])
            out = normals[[j for _,j,_ in mapped]]
            out = unit(gaussian_filter1d(out,1.,axis=0,mode="wrap" if closed else "nearest"))
            from core.f6_regions import current,runs
            if current.get() is None:
                records.append((label,points,out,narrow))
            else:
                keep=current.get().contains(points,np.array([j for _,j,_ in mapped]))
                for sl in runs(keep):
                    records.append((label,points[sl],out[sl],narrow))
    return records,missing


def ordered(records,d,reverse=False):
    """Choose nearby endpoints with compatible nozzle attitudes."""
    remaining = list(records)
    path = [remaining.pop(-1 if reverse else 0)]
    while remaining:
        _,points,normals,_ = path[-1]
        n = normals[-1]
        tcp = points[-1]+d*n
        def cost(item):
            k,j = item
            _,p,out,_ = remaining[k]
            return np.linalg.norm(p[j]+d*out[j]-tcp)+d*np.arccos(np.clip(n@out[j],-1.,1.))
        k,j = min(((i,end) for i in range(len(remaining)) for end in (0,-1)),key=cost)
        label,p,out,narrow = remaining.pop(k)
        path.append((label,p[::-1],out[::-1],narrow) if j else (label,p,out,narrow))
    return path


def assemble(records,surface,d,stop,reverse=False):
    route = Guide("big_hole",1,[r[0] for r in records])
    for label,points,normals,_ in ordered(records,d,reverse):
        stop()
        for p,n in zip(points,normals):
            tcp = p+d*n
            if route.xyz and np.linalg.norm(route.xyz[-1]-tcp)<1e-8:
                if route.directions[-1]@(-n)<1-1e-8:
                    raise ValueError("Coincident TCP with incompatible spray directions")
                continue
            route.add(tcp,-n,True,"offset",True)
    return route.result(locator=surface,distance=d,stop=stop,offset=True)
