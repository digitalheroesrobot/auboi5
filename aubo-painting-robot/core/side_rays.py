"""Early CAD screening for product-locked strokes and their spray-on links."""
import numpy as np
from scipy.spatial.transform import Rotation


class LockedRays:
    def __init__(self,surface,rotation,offset,stop,base_rotation=None):
        self.surface=surface
        self.rotation=rotation
        self.offset=offset
        self.stop=stop
        self.cache={}
        self.base=np.eye(3) if base_rotation is None else np.asarray(base_rotation)

    def valid(self,points,axes,*,require_all=False):
        local=(points-self.offset)@self.rotation
        ends=local+150.001*(axes@self.rotation)
        ok=np.zeros(len(points),bool)
        # Probe the centre first on links. A single blocked ray rejects the
        # link, while stroke segmentation still needs every sample.
        order=range(len(points))
        if require_all:
            mid=len(points)//2
            order=[mid,*range(mid),*range(mid+1,len(points))]
        # Distance to a fixed mesh is 1-Lipschitz. The local samples are
        # collinear, so a previous nearest-distance query can certify the
        # next 22 mm clearance bound without a new nearest-triangle query.
        witness=None
        budget=0.
        for j,i in enumerate(order):
            if j%64==0:self.stop()
            start,end=local[i],ends[i]
            hit=self.surface.first_hit(start,end)
            if hit is not None:
                gap=np.linalg.norm(hit[0]-start)
                if 80.0001<=gap<=149.9999:
                    if budget>0 and np.linalg.norm(start-witness)<budget:
                        ok[i]=True
                    else:
                        distance=self.surface.closest_point(start)[2]
                        ok[i]=distance>=22.
                        witness=start
                        budget=distance-22.-1e-6
            if require_all and not ok[i]:break
        return ok

    def sections(self,row,x):
        span=row["high"]-row["low"]
        if span<=0:return
        z=np.linspace(row["low"],row["high"],max(3,int(np.ceil(span/3))+1))
        pts=np.column_stack((np.full_like(z,x),np.full_like(z,row["y"]),z))
        ok=self.valid(pts,np.asarray(row["axis"]))
        changes=np.flatnonzero(np.diff(np.r_[False,ok,False]))
        for a,b in changes.reshape(-1,2):
            if b-a<2:continue
            ratio=(z[b-1]-z[a])/span
            # Preserve the screened stroke's peak Cartesian acceleration.
            yield dict(row,low=z[a],high=z[b-1],seconds=row["seconds"]*np.sqrt(ratio))

    def link(self,a,b):
        key=(a,b)
        if key not in self.cache:
            p,r=a
            q,s=b
            start=Rotation.from_quat(r)
            delta=(start.inv()*Rotation.from_quat(s)).as_rotvec()
            length=np.linalg.norm(np.subtract(q,p))+150*np.linalg.norm(delta)
            u=np.linspace(0.,1.,max(3,int(np.ceil(length/2))+1))[:,None]
            turns=start*Rotation.from_rotvec(u*delta)
            axes=turns.apply([0,0,1])@self.base.T
            self.cache[key]=self.cache[b,a]=bool(self.valid(p+u*np.subtract(q,p),axes,require_all=True).all())
        return self.cache[key]
