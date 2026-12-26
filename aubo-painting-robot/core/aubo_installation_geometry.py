"""Triangle-level CAD screening for installation proposals (not MoveIt certification)."""
import numpy as np
from scipy.spatial import cKDTree

def triangles_hit_box(triangles,half):
    """Triangle/box SAT in the box frame, including touching and degenerate faces."""
    if not len(triangles):return False
    t=np.asarray(triangles,float);half=np.asarray(half,float)
    edges=np.roll(t,-1,axis=1)-t
    normals=np.cross(edges[:,0],edges[:,1])[:,None,:]
    cross=np.cross(edges[:,:,None,:],np.eye(3)[None,None,:,:]).reshape(len(t),9,3)
    axes=np.concatenate((np.broadcast_to(np.eye(3),(len(t),3,3)),normals,cross),axis=1)
    proj=np.einsum("nki,nji->nkj",axes,t)
    radius=np.abs(axes)@half+1e-10*np.linalg.norm(axes,axis=2)
    separates=(proj.min(axis=2)>radius)|(proj.max(axis=2)<-radius)
    return bool(np.any(~np.any(separates,axis=1)))

class CADMeshGuard:
    """Broad phase uses bounded triangles; narrow phase tests the real surface.

    Closed mesh interiors are also rejected. Open CAD is screened as a
    triangle surface, matching the proposal-only nature of the search.
    The existing exact live MoveIt checks remain mandatory.
    """
    def __init__(self,vertices,faces):
        v=np.asarray(vertices,float);f=np.asarray(faces,int)
        if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
            raise ValueError("Invalid CAD triangles")
        self.tri=v[f];self.lo=self.tri.min(axis=1);self.hi=self.tri.max(axis=1)
        self.minimum=self.lo.min(axis=0);self.maximum=self.hi.max(axis=0)
        self.center=(self.lo+self.hi)/2
        self.radius=np.linalg.norm(self.hi-self.center,axis=1)
        # Bucket by triangle size so a rare large triangle does not inflate
        # every local candidate query.
        sizes=np.floor(np.log2(np.maximum(self.radius,1e-12))).astype(int)
        self.buckets=[]
        for size in np.unique(sizes):
            ids=np.flatnonzero(sizes==size)
            self.buckets.append((ids,cKDTree(self.center[ids]),float(self.radius[ids].max())))
        _,inverse=np.unique(v,axis=0,return_inverse=True)
        welded=inverse[f]
        edges=np.sort(np.concatenate((welded[:,[0,1]],welded[:,[1,2]],welded[:,[2,0]])),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        self.closed=bool(np.all(counts==2) and np.all(edges[:,0]!=edges[:,1]))
        self.e1=self.tri[:,1]-self.tri[:,0];self.e2=self.tri[:,2]-self.tri[:,0]

    def _inside(self,p):
        if not self.closed or np.any(p<self.minimum) or np.any(p>self.maximum):return False
        # Three independent directions; an edge/vertex hit is ambiguous and
        # cannot certify clearance. Reject if no unambiguous exterior parity.
        exterior=False
        for d in (np.array([1.,.137,.367]),np.array([.219,1.,.419]),np.array([.311,.171,1.])):
            h=np.cross(d,self.e2);det=np.einsum("ni,ni->n",self.e1,h)
            scale=np.linalg.norm(self.e1,axis=1)*np.linalg.norm(self.e2,axis=1)
            good=np.abs(det)>1e-12*np.maximum(scale,1e-24)
            if not np.any(good):continue
            e1=self.e1[good];e2=self.e2[good];s=p-self.tri[good,0];inv=1/det[good]
            u=np.einsum("ni,ni->n",s,h[good])*inv
            q=np.cross(s,e1);v=(q@d)*inv
            t=np.einsum("ni,ni->n",e2,q)*inv
            hit=(t>1e-10)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
            if np.any(hit&((u<1e-9)|(v<1e-9)|(u+v>1-1e-9))):continue
            if np.count_nonzero(hit)%2:return True
            exterior=True
        return not exterior

    def intersects(self,box,dx=0.):
        offset=np.array([dx,0.,0.])
        lo,hi=box.bounds();lo=lo-offset;hi=hi-offset
        if np.any(hi<self.minimum) or np.any(lo>self.maximum):return False
        center=box.matrix[:3,3]-offset;radius=float(np.linalg.norm(box.size/2))
        for ids,tree,r in self.buckets:
            selected=ids[tree.query_ball_point(center,radius+r+1e-10)]
            if not len(selected):continue
            selected=selected[np.all((self.hi[selected]>=lo-1e-10)&(self.lo[selected]<=hi+1e-10),axis=1)]
            if triangles_hit_box((self.tri[selected]-center)@box.matrix[:3,:3],box.size/2):return True
        return self._inside(center)
