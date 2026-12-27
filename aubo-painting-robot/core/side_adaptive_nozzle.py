"""Bounded repeatable nozzle-pose proposals for a fixed projected raster.

All candidate fields are cycle-periodic; none depend on the identity, pose
or arrival time of a particular passing product. CAD checks and full moving
coverage must decide which candidate, if any, is acceptable.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def swept_depth(vertices, faces, z, outward, heights, distance, margin):
    """Conservative Y envelope of all CAD triangles swept along conveyor X.

    Analytically maximize the projected outline dilated by the clearance
    radius, including each triangle interior. Smooth the envelope
    without reducing it, then validate complete gun geometry separately.
    """
    tri=vertices[faces]
    tz=tri@z; ty=tri@outward
    # The projected upper outline of a triangle lies on its three edges.
    # Maximise y(z') + sqrt(r^2-(z'-h)^2) analytically on each edge.
    z0=tz.ravel();z1=np.roll(tz,-1,axis=1).ravel()
    y0=ty.ravel();y1=np.roll(ty,-1,axis=1).ravel()
    low=np.minimum(z0,z1);high=np.maximum(z0,z1)
    dz=z1-z0
    slope=np.divide(y1-y0,dz,out=np.zeros_like(dz),where=np.abs(dz)>1e-12)
    flat=np.abs(dz)<=1e-12
    r=distance+margin
    grid=np.linspace(float(heights.min()),float(heights.max()),max(3,int(np.ceil(np.ptp(heights)/2))+1))
    raw=[]
    for h in grid:
        l=np.maximum(low,h-r);u=np.minimum(high,h+r);mask=l<=u
        if not mask.any():
            raw.append(float(ty.max()+r));continue
        opt=np.clip(h+r*slope/np.hypot(1.,slope),l,u)
        y=y0+slope*(opt-z0)
        y[flat]=np.maximum(y0[flat],y1[flat])
        vals=y+np.sqrt(np.maximum(0,r*r-(opt-h)**2))
        raw.append(float(vals[mask].max()))
    raw=np.asarray(raw)
    smooth=gaussian_filter1d(raw,2.,mode="nearest")
    # A single shift preserves smoothness, avoids cutting through the bound.
    smooth+=max(0.,float(np.max(raw-smooth)))+.1
    return np.interp(heights,grid,smooth)


def periodic_quaternions(aim,z):
    """Fixed world-vertical roll reference, no accumulated transport twist."""
    x=z-aim*(aim@z)[:,None]
    x/=np.linalg.norm(x,axis=1)[:,None]
    y=np.cross(aim,x)
    result=Rotation.from_matrix(np.stack((x,y,aim),axis=-1)).as_quat()
    for i in range(1,len(result)):
        if result[i]@result[i-1]<0:result[i]*=-1
    return result


def tilt_field(xyz, starts, paint, axis, z, outward, horizontal, vertical, alternate):
    """Smooth direction fields with a common seam and smooth rounded turns."""
    # Alternate azimuth on successive strokes; blend via cosine on turns.
    sign=np.ones(len(xyz))
    for i,start in enumerate(starts):
        end=starts[i+1] if i+1<len(starts) else len(xyz)-1
        stop=start+np.flatnonzero(~paint[start+1:end+1])[0]
        a=(-1.)**i if alternate else 1.
        b=-a if alternate else a
        sign[start:stop+1]=a
        sign[stop:end+1]=a+(b-a)*.5*(1-np.cos(np.linspace(0,np.pi,end-stop+1)))
    sign[-1]=sign[0]
    h=xyz@z
    # Aim gently toward the middle from the upper and lower boundaries.
    h=(h-.5*(h.min()+h.max()))/max(.5*np.ptp(h),1e-9)
    ax=np.tan(np.deg2rad(horizontal))*sign
    vz=-np.tan(np.deg2rad(vertical))*np.clip(h,-1.,1.)
    aim=-outward+ax[:,None]*axis+vz[:,None]*z
    aim/=np.linalg.norm(aim,axis=1)[:,None]
    aim[-1]=aim[0]
    return aim


def guided_field(xyz,starts,paint,axis,z,outward,points,normals,weights,alternate):
    """Area-weighted surface normals, smoothed in the fixed station height."""
    h=xyz@z;ph=points@z
    grid=np.linspace(h.min(),h.max(),max(5,int(np.ceil(np.ptp(h)/15))+1))
    # Fixed lookup, independent of product phase. Separate opposing surface
    # normals for alternate strokes; use a neutral field if support is absent.
    fields=[]
    for branch in (1.,-1.):
        contrast=np.maximum(0.,.35+branch*(normals@axis)) if alternate else np.ones(len(normals))
        means=[]
        for level in grid:
            w=weights*contrast*np.exp(-.5*((ph-level)/30.)**2)
            n=(w[:,None]*normals).sum(0)
            if np.linalg.norm(n)<1e-12:n=outward
            n=n/np.linalg.norm(n)
            normal=max(float(n@outward),.25)
            means.append(np.clip(np.array([-n@axis,-n@z])/normal,-.75,.75))
        means=np.asarray(means)
        fields.append(np.column_stack([np.interp(h,grid,means[:,i]) for i in range(2)]))
    mix=np.zeros(len(h))
    for i,start in enumerate(starts):
        end=starts[i+1] if i+1<len(starts) else len(h)-1
        stop=start+np.flatnonzero(~paint[start+1:end+1])[0]
        a=float(i%2);b=1.-a
        mix[start:stop+1]=a
        mix[stop:end+1]=a+(b-a)*.5*(1-np.cos(np.linspace(0,np.pi,end-stop+1)))
    if alternate<0:mix=1.-mix
    values=fields[0]*(1.-mix[:,None])+fields[1]*mix[:,None]
    aim=-outward+values[:,0,None]*axis+values[:,1,None]*z
    aim/=np.linalg.norm(aim,axis=1)[:,None]
    aim[-1]=aim[0]
    return aim


def proposals(xyz,starts,paint,vertices,faces,axis,z,outward,d,margin,points=None,normals=None,weights=None):
    original=xyz@outward
    envelope=swept_depth(vertices,faces,z,outward,xyz@z,d,margin)
    envelope=np.minimum(envelope,original)
    # Baseline is always retained. Bounded deterministic bank, including
    # fixed opposing angles and alternating views of both sides of recesses.
    for label,depth,angles in [
        ("planar",original,(0,0,False)),
        ("adaptive distance",envelope,(0,0,False)),
        ("adaptive +X",envelope,(25,0,False)),
        ("adaptive -X",envelope,(-25,0,False)),
        ("alternating +X/-X",envelope,(30,0,True)),
        ("alternating -X/+X",envelope,(-30,0,True)),
        ("vertical tilt",envelope,(0,30,False)),
        ("vertical reverse tilt",envelope,(0,-30,False)),
        ("alternating compound",envelope,(30,25,True)),
        ("reverse compound",envelope,(-30,25,True)),
        ("wide alternating",envelope+15.,(40,15,True)),
        ("wide reverse alternating",envelope+15.,(-40,15,True)),
        ("retracted neutral",envelope+25.,(0,0,False)),
    ]:
        q=xyz+(depth-original)[:,None]*outward
        q[-1]=q[0]
        yield label,q,tilt_field(q,starts,paint,axis,z,outward,*angles)

    if points is not None and len(points):
        for alternate,label in ((0,"surface-normal guided"),(1,"normal-guided alternating"),(-1,"normal-guided reverse")):
            q=xyz+(envelope-original)[:,None]*outward
            q[-1]=q[0]
            yield label,q,guided_field(q,starts,paint,axis,z,outward,points,normals,weights,alternate)
