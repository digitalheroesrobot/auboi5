"""World-frame AUBO installation and fixed workcell collision boundaries.

The room geometry is shared by MoveIt and RViz. Station defaults feed the generated URDF mounts.
"""
import copy
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from core.world_pose import world_rpy_to_rotation_matrix

VERSION=1  # Geometry signature format. Actual base matrices are signed below.
SETTINGS_VERSION=4
ROBOT2_HEIGHT_M=.6
ROBOT3_POSITION=(1.7,-.55,.8)
STATIONS=("robot1","robot2","robot3")
SIDE_X=(0.,5.1)
SIDE_Y=.75
CEILING_Z=2.2
# These exterior collision slabs extend beyond the full i5 reach plus TCP.
EXTENT=3.
TOPIC="/aubo_replay/workplace"

def station_matrix(pose):
    b=np.eye(4);b[:3,:3]=world_rpy_to_rotation_matrix(pose["rpy_deg"])
    b[:3,3]=np.asarray(pose["position"],float)
    return validate_base(b)

def validate_base(value):
    b=np.asarray(value,float)
    if (b.shape!=(4,4) or not np.isfinite(b).all() or not np.allclose(b[3],[0,0,0,1])
            or not np.allclose(b[:3,:3].T@b[:3,:3],np.eye(3),atol=1e-8)
            or not np.isclose(np.linalg.det(b[:3,:3]),1.,atol=1e-8)):
        raise ValueError("Invalid workplace station transform")
    return b

def migrate_settings(settings):
    """Upgrade legacy station poses without changing existing v3 calibration except Robot 2 Z."""
    result=copy.deepcopy(settings)
    version=result.get("aubo_workplace_version")
    if version not in (None,1,2,3,SETTINGS_VERSION):
        raise ValueError("Unknown AUBO workplace settings version")
    result["robots"]["robot2"]["position"][2]=ROBOT2_HEIGHT_M
    result["aubo_workplace_version"]=SETTINGS_VERSION
    if version in (3,SETTINGS_VERSION):
        return result
    first=result["robots"]["robot1"]
    legacy=(version != 2 and list(first["position"])==[.94,.655,.8] and
            list(first["rpy_deg"])==([0.,0.,180.] if version is None else [0.,0.,0.]))
    if version is None:
        for s in STATIONS:
            pose=result["robots"][s]
            position=np.asarray(pose["position"],float)
            if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError("Invalid station position")
            pose["rpy_deg"]=[0.,0.,0. if position[1]>=0 else 180.]
    if legacy:
        first["position"]=[.94,.640,.8]
    third=result["robots"]["robot3"]
    old_yaw=90. if version is None else 180.
    if (list(settings["robots"]["robot3"]["rpy_deg"])==[0.,0.,old_yaw]
            and list(third["position"])==[1.7,-.45,.8]):
        third["position"]=list(ROBOT3_POSITION)
    return result

def saved_bases(workspace):
    path=Path(workspace)/"aubo-painting-robot/config/world_robot_settings.json"
    settings=json.loads(path.read_text())
    if settings != migrate_settings(settings):
        raise ValueError("Restart AUBO Control Station to initialize the workplace settings")
    return {s:station_matrix(settings["robots"][s]) for s in STATIONS}

def saved_base(workspace,station):
    if station not in STATIONS:raise ValueError("Unknown AUBO station")
    return saved_bases(workspace)[station]

def verify_conveyor_context(base,product_local,settings):
    """Do not transform walls with an inconsistent saved station pose."""
    b=validate_base(base);p=validate_base(product_local)
    if (not np.allclose(settings["axis"],b[:3,:3].T@np.array([1.,0.,0.]),atol=1e-8,rtol=0)
            or not np.isclose((b@p)[0,3],float(settings["current_x"]),atol=1e-8,rtol=0)):
        raise ValueError("Conveyor frame differs from the saved workplace installation; regenerate analysis")

def signature(station,base,bases=None):
    if station not in STATIONS:raise ValueError("Unknown AUBO station")
    # Round only for stable serialization of the same configured RPY.
    b=np.round(validate_base(base),12);b[b==0]=0.
    payload=dict(version=VERSION,station=station,base=b.tolist(),side_x=SIDE_X,side_y=SIDE_Y,ceiling_z=CEILING_Z,extent=EXTENT,cell_schema=2)
    if bases is not None:
        if set(bases)!=set(STATIONS) or not np.allclose(validate_base(bases[station]),b,atol=1e-11,rtol=0):raise ValueError("Inconsistent three-robot installation")
        payload["cell_bases"]={}
        for s in STATIONS:
            mat=np.round(validate_base(bases[s]),12);mat[mat==0]=0.
            payload["cell_bases"][s]=mat.tolist()
    return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()

def require_signature(record,station,base,bases=None):
    if record.get("workplace_sha256")!=signature(station,base,bases):
        raise ValueError("Workplace/robot installation changed or not validated; regenerate from ATX, then AT2/AT3 and AT4.")

def world_boxes(bases=()):
    """Forbidden volumes; interior boundaries exactly y=.75 and z=2.2."""
    pts=np.array([validate_base(b)[:3,3] for b in bases],float).reshape(-1,3)
    lower=np.minimum([-2.,-3.,0.],pts.min(axis=0)-EXTENT) if len(pts) else np.array([-2.,-3.,0.])
    upper=np.maximum([7.1,3.,CEILING_Z+EXTENT],pts.max(axis=0)+EXTENT) if len(pts) else np.array([7.1,3.,CEILING_Z+EXTENT])
    result={}
    for name,lo,hi in (
        ("side_wall",np.array([SIDE_X[0],SIDE_Y,0.]),np.array([SIDE_X[1],upper[1],CEILING_Z])),
        ("ceiling",np.array([lower[0],lower[1],CEILING_Z]),upper)):
        mat=np.eye(4);mat[:3,3]=(lo+hi)/2
        result[name]=(mat,hi-lo)
    return result

def local_boxes(base):
    b=validate_base(base);inv=np.linalg.inv(b)
    return {name:(inv@mat,size) for name,(mat,size) in world_boxes([b]).items()}

def visual_boxes():
    """Show the actual interior faces without a solid ceiling obscuring robots."""
    thick=.025
    return (("side_wall",(2.55,SIDE_Y+thick/2,CEILING_Z/2),(5.1,thick,CEILING_Z)),
            ("ceiling",(2.55,-.625,CEILING_Z+thick/2),(5.1,2.75,thick)))

def _stl_vertices(path):
    raw=Path(path).read_bytes()
    # Vendor collision meshes are STL. Read binary or ASCII without trimesh.
    if len(raw)>=84 and len(raw)==84+50*struct.unpack_from("<I",raw,80)[0]:
        n=struct.unpack_from("<I",raw,80)[0]
        data=np.frombuffer(raw,dtype=np.dtype([("normal","<f4",(3,)),("vertices","<f4",(3,3)),("attribute","<u2")]),count=n,offset=84)
        v=data["vertices"].reshape(-1,3).astype(float)
    else:
        v=np.array([[float(x) for x in line.split()[1:]] for line in raw.decode("ascii").splitlines() if line.strip().startswith("vertex ")],float)
    if v.ndim!=2 or v.shape[1]!=3 or len(v)<3 or not np.isfinite(v).all():raise ValueError("Invalid robot collision STL: "+str(path))
    return np.unique(v,axis=0)

class WorkplaceGuard:
    """Conservative per-link collision extents in world coordinates for RViz.

    Uses actual URDF collision-mesh vertices, not TCP-only limits. Box/cylinder
    support is exact/conservative; rejecting a borderline pose is intentional.
    This independent display guard does not replace MoveIt certification.
    """
    def __init__(self,model,mesh_path):
        from core.aubo_preview import origin_matrix
        from scipy.spatial import ConvexHull
        self.model=model;self.geometry=[];self._cache={}
        for link in ET.fromstring(model["urdf"]).findall("link"):
            for collision in link.findall("collision"):
                origin=origin_matrix(collision.find("origin"))
                geom=collision.find("geometry")
                mesh=geom.find("mesh");box=geom.find("box");cyl=geom.find("cylinder");sphere=geom.find("sphere")
                if mesh is not None:
                    v=_stl_vertices(mesh_path(mesh.get("filename")))*np.array([float(x) for x in mesh.get("scale","1 1 1").split()])
                    try:v=v[ConvexHull(v).vertices]
                    except Exception:pass
                    kind="vertices";data=v
                elif box is not None:
                    size=np.array([float(x) for x in box.get("size").split()])
                    kind="vertices";data=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*size/2
                elif cyl is not None:
                    kind="cylinder";data=(float(cyl.get("radius")),float(cyl.get("length"))/2)
                elif sphere is not None:
                    kind="sphere";data=float(sphere.get("radius"))
                else:raise ValueError("Unsupported collision geometry in workplace guard")
                self.geometry.append((link.get("name"),origin,kind,data))
        if not self.geometry:raise ValueError("No robot collision geometry for workplace guard")

    def conflict(self,base,q):
        from core.aubo_preview import link_transforms
        b=validate_base(base);key=b.tobytes()+np.asarray(q,float).tobytes()
        if key in self._cache:return self._cache[key]
        frames=link_transforms(self.model,q)
        for link,origin,kind,data in self.geometry:
            t=b@frames[link]@origin
            if kind=="vertices":
                v=data@t[:3,:3].T+t[:3,3];lo=v.min(axis=0);hi=v.max(axis=0)
            else:
                if kind=="sphere":r=np.full(3,data)
                else:
                    radius,half=data;axis=np.clip(t[:3,2],-1.,1.)
                    r=radius*np.sqrt(np.maximum(0.,1-axis*axis))+half*np.abs(axis)
                lo=t[:3,3]-r;hi=t[:3,3]+r
            if hi[2]>=CEILING_Z-1e-8:return f"{link} intersects ceiling (Z={hi[2]:.4f} m)"
            if hi[1]>=SIDE_Y-1e-8 and hi[0]>=SIDE_X[0] and lo[0]<=SIDE_X[1] and hi[2]>=0 and lo[2]<=CEILING_Z:
                return f"{link} intersects +Y wall (Y={hi[1]:.4f} m)"
        if len(self._cache)>=32:self._cache.clear()
        self._cache[key]=None
        return None
