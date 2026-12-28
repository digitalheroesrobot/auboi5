"""Product-local references for continuous circular passes over bolt openings."""
import numpy as np

from core.standard_special_patterns import _mesh_geometry, recognize_flange_face
from core.standard_spray_patterns import _boundary_loops, _fit_circle


def bolt_openings(vertices,faces,labels,allowed,selected):
    v=np.asarray(vertices,float)
    f=np.asarray(faces,int)
    labels=np.asarray(labels)
    geometry=_mesh_geometry(v,f)
    openings=[]
    for patch in selected:
        fit=recognize_flange_face(v,f,labels,np.asarray(allowed,bool),patch,*geometry)
        origin,normal,basis=fit["center"],fit["axis"],fit["basis"]
        # Require a recessed CAD wall on every edge. A partial selection,
        # missing triangles or an isolated sheet is not a verified bore.
        behind=((v-origin)@normal)<-1e-6
        other=f[labels!=patch]
        backed=set()
        for i in range(3):
            edges=other[behind[other[:,i]]][:,[(i+1)%3,(i+2)%3]]
            backed.update(map(tuple,np.sort(edges,axis=1)))
        for loop in _boundary_loops(f[labels==patch]):
            points=v[loop]-origin
            if np.max(abs(points@normal))>.05:
                continue
            polygon=points@basis
            circle=_fit_circle(polygon)
            if circle is None:
                continue
            centre,radius=circle
            offset=np.linalg.norm(centre)
            if offset<=radius or offset+radius>=fit["radius"]:
                continue
            if not all(tuple(sorted(edge)) in backed for edge in zip(loop,np.roll(loop,1))):
                continue
            openings.append((origin,normal,basis,polygon))
    return openings


def opening_depth(openings,point,axis,low,high):
    """Only called after the full CAD ray missed. Never claim a surface hit."""
    for origin,normal,basis,polygon in openings:
        cosine=-axis@normal
        if cosine<.999:
            continue
        depth=(point-origin)@normal/cosine
        if not low<=depth<=high:
            continue
        x,y=(point+depth*axis-origin)@basis
        a,b=polygon.T
        c,d=np.roll(polygon,1,axis=0).T
        edge=(b>y)!=(d>y)
        crossing=a[edge]+(c[edge]-a[edge])*(y-b[edge])/(d[edge]-b[edge])
        if np.count_nonzero(crossing>x)%2:
            return depth
    return None
