"""Local STL contacts for roll proposals only. Full scene checks remain mandatory."""
from itertools import combinations
import xml.etree.ElementTree as ET

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
from vtkmodules.vtkIOGeometry import vtkSTLReader

from core.aubo_preview import origin_matrix


def product_mesh(vertices, faces):
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, float)/1000., deep=True))
    cells = vtkCellArray()
    indices = np.column_stack((np.full(len(faces), 3), faces)).astype(np.int64)
    cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(indices.ravel(), deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def local_screen(spec, mesh_path, walls, frame, vertices, faces, stop):
    parts = []
    for link in ET.fromstring(spec["urdf"]).findall("link"):
        for collision in link.findall("collision"):
            node = collision.find("geometry/mesh")
            if node is None or not node.get("filename").lower().endswith(".stl"):
                raise ValueError("Local roll search requires STL collision geometry")
            reader = vtkSTLReader()
            reader.SetFileName(str(mesh_path(node.get("filename"))))
            reader.Update()
            mesh = reader.GetOutput()
            if not mesh.GetNumberOfCells():
                raise ValueError("Empty robot collision mesh")
            scale = np.fromstring(node.get("scale", "1 1 1"), sep=" ")
            points = mesh.GetPoints()
            points.SetData(numpy_to_vtk(vtk_to_numpy(points.GetData()) * scale, deep=True))
            parts.append((link.get("name"), origin_matrix(collision.find("origin")), mesh))
    parts.append((None, None, product_mesh(vertices, faces)))
    disabled = [{e.get("link1"), e.get("link2")}
                for e in ET.fromstring(spec["srdf"]).findall("disable_collisions")]
    pairs = []
    for i, j in combinations(range(len(parts)), 2):
        a, b = parts[i][0], parts[j][0]
        if a == b or {a, b} in disabled:
            continue
        check = vtkCollisionDetectionFilter()
        check.SetCollisionModeToFirstContact()
        for k, index in enumerate((i, j)):
            check.SetInputData(k, parts[index][2])
            check.SetMatrix(k, vtkMatrix4x4())
        pairs.append((i, j, check))

    def screen(q, x):
        frames = walls.transforms(q)
        product = np.broadcast_to(frame, (len(q), 4, 4)).copy()
        product[:, 0, 3] = x/1000.
        poses, boxes = [], []
        for name, origin, mesh in parts:
            pose = product if name is None else frames[name] @ origin
            poses.append(pose)
            bounds = np.asarray(mesh.GetBounds()).reshape(3, 2)
            centre = pose[:, :3, :3] @ bounds.mean(axis=1) + pose[:, :3, 3]
            radius = abs(pose[:, :3, :3]) @ (np.ptp(bounds, axis=1)/2)
            boxes.append((centre-radius, centre+radius))
        clear = np.ones(len(q), bool)
        for i, j, check in pairs:
            lo, hi = boxes[i]
            low, high = boxes[j]
            active = clear & np.all((lo <= high) & (low <= hi), axis=1)
            for n, row in enumerate(np.flatnonzero(active)):
                if n % 64 == 0:
                    stop()
                for k, index in enumerate((i, j)):
                    pose = poses[index]
                    check.GetMatrix(k).DeepCopy(pose[row if len(pose)>1 else 0].ravel())
                check.Modified()
                check.Update()
                clear[row] = not check.GetNumberOfContacts()
        return clear
    return screen
