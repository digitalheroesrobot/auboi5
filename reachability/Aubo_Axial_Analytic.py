"""Exact axial IK proposals for the verified six-axis AUBO i5 chain.

The tool must be a coaxial fixed extension of wrist3. Enumerate the shoulder,
wrist and elbow branches using the live dimensions, then join actual in-limit
joint representations over the original source clock. Unsupported geometry,
singular rows and reduced roll limits fall back to the existing numerical IK.
Every proposed knot is independently checked with the actual model FK.
No ROS, collisions, motion commands or dynamics certification.
"""
from Compute_Backend import batch_fk_cpu
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

NAMES=("shoulder_joint","upperArm_joint","foreArm_joint","wrist1_joint","wrist2_joint","wrist3_joint")
TURN=2*np.pi


def dimensions(model):
    if tuple(getattr(model,"names",()))!=NAMES or len(getattr(model,"chain",()))!=7:
        return None
    expected_r=([0,0,np.pi],[-np.pi/2,-np.pi/2,0],[-np.pi,0,0],
                [np.pi,0,np.pi/2],[-np.pi/2,0,0],[np.pi/2,0,0],[0,0,0])
    axes=(2,1,0,0,1,1,2)
    lengths=[]
    for j,((p,r,i,a),rpy,k) in enumerate(zip(model.chain,expected_r,axes)):
        if (not np.allclose(r,Rotation.from_euler("xyz",rpy).as_matrix(),atol=1e-10,rtol=0)
                or not np.allclose(np.delete(p,k),0.,atol=1e-10,rtol=0)
                or (j<6 and (i!=j or not np.allclose(a,[0,0,1],atol=1e-10,rtol=0)))
                or (j==6 and (i is not None or a is not None))):
            return None
        lengths.append(float(p[k]))
    lengths[5]*=-1
    if not np.isfinite(lengths).all() or min(lengths[:6])<=0:return None
    return lengths


def _raw_branches(position,rotation,geometry,final_joint):
    d1,d2,a2,a3,d4,d5,tool=geometry
    axis=rotation[:,2]
    p5=position-(d5+tool)*axis
    radius=np.linalg.norm(p5[:2])
    if radius<d2-1e-10:return []
    alpha=np.arctan2(p5[1],p5[0])
    theta=np.arcsin(np.clip(d2/radius,-1,1))
    result=[]
    for q1 in (alpha+theta,alpha+np.pi-theta):
        radial=np.array([np.cos(q1),np.sin(q1),0.])
        tangent=np.array([np.sin(q1),-np.cos(q1),0.])
        cos5=np.clip(axis@tangent,-1,1)
        for q5 in (np.arccos(cos5),-np.arccos(cos5)):
            if abs(np.sin(q5))<1e-9:continue
            beta=np.arctan2(axis[2]/np.sin(q5),axis@radial/np.sin(q5))
            p4=p5-d4*(-np.sin(beta)*radial+np.cos(beta)*np.array([0.,0.,1.]))
            u=p4@radial;z=p4[2]-d1
            cos3=(u*u+z*z-a2*a2-a3*a3)/(2*a2*a3)
            if abs(cos3)>1+1e-10:continue
            for q3 in (np.arccos(np.clip(cos3,-1,1)),-np.arccos(np.clip(cos3,-1,1))):
                q2=np.arctan2(-u,z)-np.arctan2(-a3*np.sin(q3),a2+a3*np.cos(q3))
                q4=beta-q2+q3
                q=np.array([q1,q2,q3,q4,q5,final_joint])
                q[:5]=(q[:5]+np.pi)%TURN-np.pi
                result.append(q)
    return result


def axial_branches(model,position,rotation,geometry,final_joint):
    axis=rotation[:,2]
    result=_raw_branches(position,rotation,geometry,final_joint)
    if not result:return []
    points,rotations,*_=batch_fk_cpu(model,np.asarray(result))
    checked=[]
    for q,p,r in zip(result,points,rotations):
        if np.linalg.norm(p-position)>1e-6 or np.linalg.norm(r[:,2]-axis)>1e-5:continue
        if not any(np.max(np.abs(q-old))<1e-9 for old in checked):checked.append(q)
    return checked


def _wraps(q,lo,hi):
    ranges=[range(int(np.ceil((l-x)/TURN)),int(np.floor((h-x)/TURN))+1)
            for x,l,h in zip(q[:5],lo[:5],hi[:5])]
    for ks in product(*ranges):
        v=q.copy();v[:5]+=TURN*np.asarray(ks)
        if np.all(v>=lo) and np.all(v<=hi):yield v


def candidates(model,poses,times,initial,velocity,jump_limit,roll_limit,stop,*,max_paths=8,diagnostics=None):
    """Layered exact-IK graph; no interpolation or skipping any source row."""
    geom=dimensions(model)
    if geom is None or not np.isfinite(roll_limit) or roll_limit<180.-1e-9:return
    poses=np.asarray(poses,float);times=np.asarray(times,float)
    if (poses.ndim!=2 or poses.shape[1]!=7 or not 2<=len(poses)<=2048 or times.shape!=(len(poses),)
            or not np.isfinite(poses).all() or not np.isfinite(times).all() or np.any(np.diff(times)<=0)):return
    lower,upper=np.asarray(model.lower,float),np.asarray(model.upper,float)
    initial,velocity=np.asarray(initial,float),np.asarray(velocity,float)
    if (any(a.shape!=(6,) or not np.isfinite(a).all() for a in (lower,upper,initial,velocity))
            or np.any(upper<=lower) or np.any(upper-lower>2*TURN+1e-8)
            or np.any(velocity<=0) or not np.isfinite(jump_limit) or jump_limit<=0):return
    # The sixth wrist rotates only about the spray axis. Preserve its initial
    # angle rather than inventing roll motion, and verify FK at every knot.
    final_joint=float(np.clip(initial[5],lower[5],upper[5]))
    rotations=Rotation.from_quat(poses[:,3:]).as_matrix()
    layers=[];parents=[]
    peak=cost=None
    for i,(p,r) in enumerate(zip(poses[:,:3],rotations)):
        stop()
        canonical=axial_branches(model,p,r,geom,final_joint)
        if not canonical:
            if diagnostics is not None:diagnostics["analytic_blocked_row"]=i+1
            return
        if i==0:
            state=np.asarray([v for q in canonical for v in _wraps(q,lower,upper)])
            if not len(state):return
            peak=np.zeros(len(state));cost=np.sum((state-initial)**2,axis=1)
        else:
            previous=layers[-1];base=np.asarray(canonical)
            near=base[None,:,:]+TURN*np.rint((previous[:,None,:]-base[None,:,:])/TURN)
            delta=near-previous[:,None,:]
            mask=(np.max(np.abs(delta),axis=2)<=jump_limit+1e-9)&np.all(near>=lower,axis=2)&np.all(near<=upper,axis=2)
            a,b=np.where(mask)
            if not len(a):
                if diagnostics is not None:diagnostics["analytic_blocked_row"]=i+1
                return
            new=near[a,b]
            speed=np.max(np.abs(delta[a,b])/(times[i]-times[i-1])/velocity,axis=1)
            newpeak=np.maximum(peak[a],speed)
            newcost=cost[a]+np.sum(delta[a,b]**2,axis=1)
            order=np.lexsort((newcost,newpeak))
            # Keep the least-demanding full-prefix path to each exact joint state.
            _,first=np.unique(np.round(new[order],9),axis=0,return_index=True)
            take=order[np.sort(first)]
            state=new[take];parents.append(a[take]);peak=newpeak[take];cost=newcost[take]
        layers.append(state)
        if diagnostics is not None:diagnostics["analytic_knots"]=i+1
    emitted=[]
    for node in np.lexsort((cost,peak)):
        stop()
        indices=[int(node)]
        for parent in reversed(parents):indices.append(int(parent[indices[-1]]))
        q=np.array([layer[j] for layer,j in zip(layers,reversed(indices))])
        # Equivalent full-turn offsets have identical physical geometry.
        if any(np.max(np.abs((q-old+np.pi)%TURN-np.pi))<1e-7 for old in emitted):continue
        path=[]
        points,actual_rotations,*_=batch_fk_cpu(model,q,stop)
        for values,p,r,actual,orientation in zip(q,poses[:,:3],rotations,points,actual_rotations):
            stop()
            ep=float(np.linalg.norm(actual-p));ea=float(np.linalg.norm(orientation[:,2]-r[:,2]))
            if ep>1e-5 or ea>1e-4 or np.any(values<lower) or np.any(values>upper):break
            roll=float(np.degrees(np.arctan2((r.T@orientation)[1,0],(r.T@orientation)[0,0])))
            if abs(roll)>roll_limit+1e-6:break
            path.append((values,roll,ep,ea))
        if len(path)!=len(poses) or np.any(np.abs(np.diff(q,axis=0))>jump_limit+1e-9):continue
        emitted.append(q)
        if diagnostics is not None:diagnostics["analytic_branches"]=len(emitted)
        yield path
        if len(emitted)>=max_paths:return


def track_branch(model,positions,rotations,guide,stop):
    """Vectorized exact branch continuation for a changed moving clock.

    Match the previous shoulder, elbow and wrist branches, then verify all
    rows using actual FK. Singular or unreachable proposals fail closed.
    """
    geom=dimensions(model)
    if geom is None:return None
    d1,d2,a2,a3,d4,d5,tool=geom
    guide=np.asarray(guide,float);positions=np.asarray(positions,float)
    rotations=np.asarray(rotations,float)
    n=len(guide)
    if (guide.shape!=(n,6) or positions.shape!=(n,3) or rotations.shape!=(n,3,3)
            or not all(np.isfinite(x).all() for x in (guide,positions,rotations))):return None
    axis=rotations[:,:,2];p5=positions-(d5+tool)*axis
    radius=np.linalg.norm(p5[:,:2],axis=1)
    if np.any(radius<d2):return None
    alpha=np.arctan2(p5[:,1],p5[:,0]);theta=np.arcsin(d2/radius)
    options=np.stack([alpha+theta,alpha+np.pi-theta],axis=1)
    options+=TURN*np.rint((guide[:,0,None]-options)/TURN)
    q1=options[np.arange(n),np.argmin(abs(options-guide[:,0,None]),axis=1)]
    radial=np.c_[np.cos(q1),np.sin(q1),np.zeros(n)]
    tangent=np.c_[np.sin(q1),-np.cos(q1),np.zeros(n)]
    q5=np.copysign(np.arccos(np.clip(np.sum(axis*tangent,axis=1),-1,1)),np.sin(guide[:,4]))
    if np.any(abs(np.sin(q5))<1e-9):return None
    beta=np.arctan2(axis[:,2]/np.sin(q5),np.sum(axis*radial,axis=1)/np.sin(q5))
    p4=p5-d4*(-np.sin(beta)[:,None]*radial+np.cos(beta)[:,None]*[0,0,1])
    u=np.sum(p4*radial,axis=1);z=p4[:,2]-d1
    c=(u*u+z*z-a2*a2-a3*a3)/(2*a2*a3)
    if np.any(abs(c)>1.):return None
    q3=np.copysign(np.arccos(c),np.sin(guide[:,2]))
    q2=np.arctan2(-u,z)-np.arctan2(-a3*np.sin(q3),a2+a3*np.cos(q3))
    q=np.c_[q1,q2,q3,beta-q2+q3,q5,guide[:,5]]
    q+=TURN*np.rint((guide-q)/TURN)
    if np.any(q<model.lower) or np.any(q>model.upper):return None
    actual,orientation,*_=batch_fk_cpu(model,q,stop)
    if (np.any(np.linalg.norm(actual-positions,axis=1)>1e-5)
            or np.any(np.linalg.norm(orientation[:,:,2]-axis,axis=1)>1e-4)):
        return None
    return q
