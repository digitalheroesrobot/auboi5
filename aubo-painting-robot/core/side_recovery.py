"""Collision-directed retries on a product-locked spray path, simulation only."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation


def contacts(plan,path,report):
    """Convert MoveIt knot and midpoint indices into continuous stroke/link phases."""
    t=np.asarray(path["time_s"])
    k=np.asarray(report.get("robot_collision",()),int)
    m=np.asarray(report.get("robot_intervals",()),int)
    times=np.sort(np.r_[t[k],(t[m]+t[m+1])/2])
    edges=np.array([(r["start_s"],r["end_s"]) for r in plan["schedule"]]).ravel()
    if not len(times) or np.any(np.diff(edges)<=0):return ()
    phases=np.interp(times,edges,np.arange(len(edges)))
    return tuple(float(x) for x in phases)


def local_roll(frames,t,plan):
    """Smoothly vary axial roll around failed phases, even after local retiming."""
    edges=np.array([(r["start_s"],r["end_s"]) for r in plan["schedule"]]).ravel()
    times=np.interp(plan["contact_phases"],np.arange(len(edges)),edges)
    width=min(2.,max(.6,(t[-1]-t[0])*.04))
    groups=np.split(times,np.flatnonzero(np.diff(times)>2*width)+1)
    offset=np.zeros(len(t))
    for i,g in enumerate(groups):
        u=np.clip(1-np.maximum(g[0]-t,t-g[-1])/width,0.,1.)
        sign=-1 if plan.get("alternate_spin") and i%2 else 1
        offset+=sign*u**3*(10-15*u+6*u*u)
    spin=np.deg2rad(plan["local_roll_deg"])*offset
    return frames@Rotation.from_rotvec(np.column_stack((np.zeros((len(t),2)),spin))).as_matrix()


def detours(plan,phases,rays,cap,stop):
    """Reverse a contiguous run and its stroke directions; preserve every spray witness."""
    items=plan["schedule"]
    n=len(items)
    if n<2 or cap<=0:return
    cuts=Counter(int(p)//2+1 for p in phases if int(p)%2 and p<2*n-1)
    def end(item,start):
        row=item["section"]
        z=row["low" if item["up"]==start else "high"]
        return ((item["offset_x"],row["y"],z),tuple(row["quat"]))
    seen=set()
    for cut,_ in cuts.most_common(3):
        choices=[]
        for other in range(n+1):
            stop()
            a,b=sorted((cut,other))
            if a==b or (a,b) in seen:continue
            seen.add((a,b))
            order=[dict(x) for x in items]
            for j in range(a,b):
                src=items[a+b-1-j]
                gap=items[a+b-j]["transfer_s"] if j>a else 0.
                order[j]=dict(src,up=not src["up"],transfer_s=gap)
            order[0]["transfer_s"]=0.
            for k in (a,b):
                if not 0<k<n:continue
                p,r=end(order[k-1],False)
                q,s=end(order[k],True)
                if not rays.link((p,r),(q,s)):break
                angle=(Rotation.from_quat(r).inv()*Rotation.from_quat(s)).magnitude()
                order[k]["transfer_s"]=max(.03,1.875*max(np.linalg.norm(np.subtract(p,q))/min(250.,cap),angle/2))
            else:
                duration=sum(x["transfer_s"]+x["section"]["seconds"] for x in order)
                if duration<=np.ptp(plan["reference_s"]):
                    choices.append((duration,a,b,order))
        if choices:
            duration,a,b,order=min(choices,key=lambda x:x[0])
            yield dict(plan,schedule=order,seconds=duration,contact_retry=True,
                       order_change=f"reverse strokes {a+1}-{b}")


class CollisionRetries:
    def __init__(self):
        self.seeds={}
        self.high_coverage=None

    def record(self,plan,path,report):
        if (plan.get("relative_speed")!=0 or report.get("scene")!="COLLISION"
                or not report.get("at2_passed") or plan.get("contact_retry")
                or not plan.get("schedule") or plan.get("turn_strength")
                or any("section" not in r or "offset_x" not in r for r in plan["schedule"])):
            return
        phases=contacts(plan,path,report)
        if not phases:return
        cause=report.get("collision_cause","unknown")
        if self.high_coverage is None or plan["percent"]>self.high_coverage[1]["percent"]:
            self.high_coverage=(cause,plan,phases)
        key=(cause,len(plan["schedule"]))
        score=(len(phases)/max(1,report.get("checked_samples",1)),-plan["percent"],plan["seconds"])
        if key not in self.seeds or score<self.seeds[key][0]:
            self.seeds[key]=(score,plan,phases)

    def selected(self):
        ranked=sorted(self.seeds.items(),key=lambda pair:pair[1][0])
        if self.high_coverage is None:return
        yield self.high_coverage
        seen={self.high_coverage[0]}
        deferred=[]
        for (cause,_),(_,plan,phases) in ranked:
            if cause==self.high_coverage[0] and plan is self.high_coverage[1]:continue
            if cause in seen:
                deferred.append((cause,plan,phases))
            else:
                seen.add(cause)
                yield cause,plan,phases
        yield from deferred

    def candidates(self,vertical,speed,frame,base,workspace,stop,progress,surface):
        if not self.seeds:return
        from core.aubo_preview import load_model
        from Axial_IK import AxialIK
        from D1_Vertical import limits
        from core.side_reschedule import _search
        from core.side_rays import LockedRays
        offset=1000.*frame[:3,3]
        offset[0]=0.
        rays=LockedRays(surface,frame[:3,:3],offset,stop,vertical["base_rotation"])
        spec,_=load_model(workspace)
        model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
        bounds=limits(spec)
        for index,(cause,plan,phases) in enumerate(self.selected()):
            if index>=4:return
            stop()
            a,b=plan["reference_s"]
            half=plan["seconds"]/2
            centre=plan["schedule"][0]["start_s"]+half
            angle=plan.get("roll_offset_deg")
            if angle is None:angle=180.
            progress(f"[F AT3] {cause} · retrying {len(phases)} blocked samples with local roll and X shifts")
            for shift,spin,alternate in ((0,20,False),(0,-20,False),(.35,35,True),(-.35,-35,True),
                                         (.7,0,False),(-.7,0,False),(.45,-15,False),(-.45,15,False)):
                stop()
                available=b-half-centre if shift>0 else centre-half-a
                clock=centre+shift*max(0.,available)
                retry=dict(plan,contact_retry=True,order_change="contact roll / X",
                           contact_phases=phases,local_roll_deg=spin,alternate_spin=alternate)
                yield from _search(vertical,speed,frame,base,model,bounds,stop,progress,
                                   retry,[clock],[angle],4,1.04)
            for route in detours(plan,phases,rays,vertical["max_speed"]-speed,stop):
                progress("[F AT3] Checking "+route["order_change"])
                yield from _search(vertical,speed,frame,base,model,bounds,stop,progress,
                                   route,[(a+b)/2],[angle,angle-15,angle+15],5,1.04)
