"""Early full-link wall screening of reconstructed moving CAD guides."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

class WaypointWallScreen:
    """Screen each generated guide at its proposed conveyor position.

    This is a sampled existence check, not a connected IK path certificate.
    AT2 and AT4 retain their independent live collision and continuity gates.
    """
    def __init__(self,catalogue,stop):
        from core.aubo_preview import load_model
        from core.aubo_workplace import WorkplaceGuard,validate_base
        from auboi5_painting_moveit.tcp import model_identity
        root=Path(__file__).resolve().parents[2]
        directory=str(root/"reachability")
        if directory not in sys.path:sys.path.insert(0,directory)
        from Axial_IK import AxialIK
        from Aubo_Axial_Analytic import dimensions
        model,mesh_path=load_model(root)
        if model_identity(model)!=catalogue.get("robot_model_sha256"):
            raise ValueError("Current AUBO model differs from ATX; regenerate the catalogue.")
        self.ik=AxialIK(model["urdf"],model["base"],model["tip"],model["joints"])
        self.geometry=dimensions(self.ik)
        self.initial=np.asarray([model["initial"][j] for j in model["joints"]],float)
        self.base=validate_base(catalogue["robot_world_transform"])
        self.inverse=np.linalg.inv(self.base)
        self.product=validate_base(catalogue["product_world_transform"])
        self.guard=WorkplaceGuard(model,mesh_path)
        self.stop=stop

    def check(self,candidate):
        from Aubo_Axial_Analytic import axial_branches,TURN
        from ATX_Pose_Feasibility import _checked
        ik=self.ik;ref=self.initial.copy()
        for stroke in candidate["strokes"]:
            points=stroke["points"]
            xyz=np.asarray([p["nozzle_mm"] for p in points],float)/1000.
            rotations=Rotation.from_quat([p["quat_xyzw"] for p in points]).as_matrix()
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
            if arc[-1]<=0:raise ValueError("Zero-length waypoint route")
            for i,(point,r,fraction) in enumerate(zip(xyz,rotations,arc/arc[-1])):
                self.stop()
                x=candidate["start_x_m"]+fraction*(candidate["end_x_m"]-candidate["start_x_m"])
                tf=self.product.copy();tf[0,3]=x;tf=self.inverse@tf
                p=tf[:3,:3]@point+tf[:3,3];r=tf[:3,:3]@r
                proposals=[]
                if self.geometry is not None:
                    for q in axial_branches(ik,p,r,self.geometry,float(np.clip(ref[5],ik.lower[5],ik.upper[5]))):
                        lo=np.ceil((ik.lower-q)/TURN);hi=np.floor((ik.upper-q)/TURN)
                        if np.any(lo>hi):continue
                        q=q+TURN*np.clip(np.rint((ref-q)/TURN),lo,hi)
                        proposals.append(q)
                why="No in-limit IK branch"
                def acceptable(q):
                    nonlocal why
                    if _checked(ik,q,p,r) is None:return False
                    conflict=self.guard.conflict(self.base,q)
                    if conflict:why=conflict;return False
                    return True
                selected=next((q for q in sorted(proposals,key=lambda q:np.linalg.norm(q-ref)) if acceptable(q)),None)
                if selected is None:
                    for seed in (ref,self.initial,ik.center):
                        self.stop()
                        result=ik.solve(p,r,seed)
                        if result is not None and acceptable(result[0]):
                            selected=result[0];break
                if selected is None:
                    raise ValueError(f"Waypoint {i+1}/{len(points)}, World X={x:.6f}m: {why}")
                ref=selected
        return True
