"""Geometric electrostatic footprint hypotheses, not a film-thickness certificate.

The spray cone is measured from the configured nozzle profile. A target must
be visible on the actual CAD, within the inner 90% of that cone, at its original
TCP distance and at an incidence angle of at least 30 degrees to its surface.
All distances are metres. No robot or collision authority is provided here.
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation

MODE_FIELD="_electrostatic_footprint"
POSITION_TOL=1e-5

def mode():
    value=os.environ.get("AUBO_POSE_MODE","adaptive").lower()
    if value not in ("precision","adaptive"):
        raise ValueError("AUBO_POSE_MODE must be precision or adaptive")
    return value

def exact_stationary_tcp():
    from Joint_Dimensions import aubo_context
    return aubo_context() is not None and mode()=="adaptive"


def tcp_error(expected, actual, row):
    delta=float(np.linalg.norm(np.asarray(actual,float)-np.asarray(expected,float)))
    if not np.isfinite(delta) or delta>POSITION_TOL:
        return (f"Adaptive source TCP row {row}: deviation {delta*1000:.6f} mm "
                f"exceeds {POSITION_TOL*1000:.3f} mm")
    return None


def cone_limit(degrees):
    degrees=float(degrees)
    if not np.isfinite(degrees) or not 0.<degrees<179.:
        raise ValueError("Adaptive electrostatic mode requires a measured spray cone angle")
    return np.cos(np.deg2rad(.45*degrees))

def unit(x):
    x=np.asarray(x,float)
    norm=np.linalg.norm(x)
    if x.shape!=(3,) or not np.isfinite(x).all() or norm<1e-12:
        raise ValueError("Invalid electrostatic direction")
    return x/norm

def footprint_ok(tcp,axis,hit,normal,cone,minimum=.05):
    try:
        delta=np.asarray(hit,float)-np.asarray(tcp,float)
        length=np.linalg.norm(delta)
        a=unit(axis);n=unit(normal)
        return bool(np.isfinite(length) and length>=minimum-1e-8 and
            -a@n>=.5-1e-9 and -unit(delta)@n>.02 and
            a@unit(delta)>=cone_limit(cone)-1e-9)
    except (ValueError,TypeError):
        return False

def orientations(nominal,normal):
    """Bounded all-azimuth search, nominal first, no changes to XYZ."""
    nominal=np.asarray(nominal,float);z=-unit(normal)
    x=nominal[:,0]-z*(z@nominal[:,0])
    if np.linalg.norm(x)<1e-8:
        x=np.eye(3)[np.argmin(abs(z))];x-=z*(z@x)
    x=unit(x);y=np.cross(z,x)
    yield nominal
    for tilt in (0.,10.,20.,30.,40.,50.,59.9):
        for az in np.linspace(0.,2*np.pi,8,endpoint=False) if tilt else (0.,):
            a=np.cos(np.deg2rad(tilt))*z+np.sin(np.deg2rad(tilt))*(np.cos(az)*x+np.sin(az)*y)
            cross=np.cross(nominal[:,2],a)
            magnitude=np.linalg.norm(cross);dot=np.clip(nominal[:,2]@a,-1.,1.)
            if dot<-1+1e-9:continue
            r=nominal if magnitude<1e-12 else Rotation.from_rotvec(cross/magnitude*np.arctan2(magnitude,dot)).as_matrix()@nominal
            if np.linalg.norm(r[:,2]-nominal[:,2])>1e-8:yield r

class FootprintMesh:
    """First-hit segment test against ALL CAD triangles, CPU authoritative."""
    def __init__(self,vertices,faces):
        tri=np.asarray(vertices,float)[np.asarray(faces,int)]
        self.p=tri[:,0];self.e1=tri[:,1]-self.p;self.e2=tri[:,2]-self.p
        normals=np.cross(self.e1,self.e2)
        self.normal=normals/np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-30)
        self.lower=tri.min(axis=1);self.upper=tri.max(axis=1)
    def first_hit(self,origin,direction,max_distance):
        origin=np.asarray(origin,float);direction=unit(direction)
        end=origin+direction*max_distance
        ids=np.flatnonzero(np.all(self.upper>=np.minimum(origin,end)-1e-9,axis=1)&np.all(self.lower<=np.maximum(origin,end)+1e-9,axis=1))
        if not len(ids):return None
        e1,e2=self.e1[ids],self.e2[ids]
        h=np.cross(direction,e2);det=np.einsum("ij,ij->i",e1,h)
        inverse=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-16)
        s=origin-self.p[ids];u=inverse*np.einsum("ij,ij->i",s,h)
        q=np.cross(s,e1);v=inverse*(q@direction);t=inverse*np.einsum("ij,ij->i",e2,q)
        ok=(abs(det)>1e-16)&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>1e-8)&(t<=max_distance+1e-9)
        if not ok.any():return None
        j=int(np.argmin(np.where(ok,t,np.inf)))
        return origin+t[j]*direction,int(ids[j])
    def witness(self,tcp,hit,face):
        if not 0<=face<len(self.p):return False
        d=np.asarray(hit)-tcp;length=np.linalg.norm(d)
        if length<.05-1e-8:return False
        found=self.first_hit(tcp,d,length+1e-4)
        return found is not None and np.linalg.norm(found[0]-hit)<=1e-4 and self.normal[face]@self.normal[found[1]]>.99

def options(mesh,tcp,hit,face,nominal,cone):
    if not mesh.witness(tcp,hit,face):return []
    normal=mesh.normal[face]
    return [r for r in orientations(nominal,normal) if footprint_ok(tcp,r[:,2],hit,normal,cone)]

def solve_options(model,p,rotations,seed,backend,stop):
    """Use GPU DLS proposals and analytic/numerical CPU IK. CPU verifies FK."""
    from Compute_Backend import axial_gpu_seed_batch
    from Aubo_Axial_Analytic import dimensions,axial_branches,TURN
    rotations=list(rotations);seed=np.asarray(seed,float)
    if not rotations:return []
    geometry=dimensions(model)
    gpu=axial_gpu_seed_batch(model,np.broadcast_to(p,(len(rotations),3)),np.asarray(rotations),
                            np.broadcast_to(seed,(len(rotations),len(seed))),backend,stop)
    out=[]
    for i,r in enumerate(rotations):
        stop()
        candidates=[]
        if geometry is not None:
            for q in axial_branches(model,p,r,geometry,float(np.clip(seed[-1],model.lower[-1],model.upper[-1]))):
                lo=np.ceil((model.lower-q)/TURN);hi=np.floor((model.upper-q)/TURN)
                if np.any(lo>hi):continue
                candidates.append(q+TURN*np.clip(np.rint((seed-q)/TURN),lo,hi))
        if not candidates:
            for initial in ([gpu[i],seed] if len(gpu)==len(rotations) else [seed,model.center]):
                sol=model.solve(p,r,initial)
                if sol is not None:candidates.append(sol[0])
        for q in candidates:
            actual,rr,*_=model.fk(q)
            if (np.isfinite(q).all() and np.all(q>=model.lower) and np.all(q<=model.upper)
                and np.linalg.norm(actual-p)<=POSITION_TOL and np.linalg.norm(rr[:,2]-r[:,2])<=1e-4):
                out.append((q,rr,i))
    return out

def propose_stroke(model,rows,transform,scale,mesh,cone,maximum,initial,backend,stop,offsets=None):
    """One coherent fixed-position route hypothesis; ordinary planners recheck it.

    Preserve original CAD target in the footprint witness. The selected centre
    ray must also have a real CAD impact on the same local surface, so legacy
    standoff/continuous geometry checks remain applicable. Virtual points and
    internal-bore arc-length contracts stay precision-only.
    """
    if len(rows)<2 or any(r.get("_hole_route") or r.get("surface_point_source") in
        ("HOLE_INSERTION_PLANE","INTERNAL_BORE_SURFACE","SIDE_SPRAY_ON_CONNECTOR","VISIBLE_SIDE_SURFACE") for r in rows):
        return None
    rot=np.asarray(transform)[:3,:3];trans=np.asarray(transform)[:3,3]
    previous=np.asarray(initial,float);selected=[];changed=False
    for index,row in enumerate(rows):
        stop()
        tcp=np.asarray(row["nozzle_point_product"],float)*scale
        hit=np.asarray(row["surface_point_product"],float)*scale
        face=int(row.get("face_index",-1));nominal=Rotation.from_quat(row["quaternion_product_xyzw"]).as_matrix()
        candidates=options(mesh,tcp,hit,face,nominal,cone)
        viable=[]
        for r in candidates:
            # The original target gap stays fixed. A tilted centre ray may
            # travel farther to that same plane; allow the geometric 30-degree
            # incidence bound, not a change to original target standoff.
            ray=mesh.first_hit(tcp,r[:,2],2*max(maximum,np.linalg.norm(hit-tcp))+1e-7)
            if ray is None:continue
            center,f=ray
            if (np.linalg.norm(center-tcp)<.05-1e-8 or mesh.normal[f]@mesh.normal[face]<.99
                or abs((center-hit)@mesh.normal[face])>1e-4):continue
            viable.append((r,center,f))
        results=solve_options(model,rot@tcp+trans+(0. if offsets is None else offsets[index]),[rot@v[0] for v in viable],previous,backend,stop)
        ranked=[]
        for q,actual,j in results:
            r,center,f=viable[j];local=rot.T@actual
            if not footprint_ok(tcp,local[:,2],hit,mesh.normal[face],cone):continue
            step=np.max(abs(q-previous))
            if selected and step>.26:continue
            tilt=1-float(local[:,2]@nominal[:,2])
            ranked.append((step+.2*tilt,tilt,q,local,center,f))
        if not ranked:return None
        _,tilt,q,r,center,f=min(ranked,key=lambda item:item[:2])
        previous=q
        changed|=tilt>1e-8
        result=dict(row,quaternion_product_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
            surface_point_product=(center/scale).tolist())
        # Do not overwrite the immutable original paint witness.
        result[MODE_FIELD]=dict(target_m=hit.tolist(),normal=mesh.normal[face].tolist(),
                               cone_deg=float(cone),original_tcp_m=tcp.tolist(),face=face)
        selected.append(result)
    return selected if changed else None

def validate_witness(record,tcp,axis,scale,*,tolerance=POSITION_TOL):
    witness=record[MODE_FIELD]
    return (np.linalg.norm(np.asarray(tcp)-np.asarray(witness["original_tcp_m"]))<=tolerance and
            footprint_ok(tcp,axis,witness["target_m"],witness["normal"],witness["cone_deg"]))
