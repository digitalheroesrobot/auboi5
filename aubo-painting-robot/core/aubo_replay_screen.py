"""Conservative, local screening of replay samples before live MoveIt fallback."""
import hashlib
import json
import sqlite3
import xml.etree.ElementTree as ET
import numpy as np
from itertools import combinations
from pathlib import Path
from core.aubo_cell_collision import Box,overlap
from core.aubo_installation_geometry import CADMeshGuard
from core.aubo_workplace import world_boxes

def _hash_array(h,data,dtype):
    a=np.ascontiguousarray(data,dtype=dtype)
    h.update(str(a.shape).encode());h.update(a.tobytes())

def scene_digest(vertices,faces,world,model,mesh_path,background,workplace_sha):
    """A scene-specific simulation witness identity, not an execution signature."""
    from auboi5_painting_moveit.tcp import model_identity
    h=hashlib.sha256(b"AUBO_AT4_EXACT_WITNESSES_V1")
    _hash_array(h,vertices,"<f8");_hash_array(h,faces,"<i8")
    transform=np.array(world,float,copy=True);transform[0,3]=0.
    # AT4 converts base-local back to world, so discard numerical noise only.
    _hash_array(h,np.round(transform,12)+0.,"<f8")
    h.update(model_identity(model).encode());h.update(workplace_sha.encode())
    h.update(json.dumps(background,sort_keys=True,allow_nan=False).encode())
    for uri in sorted({m.get("filename") for m in ET.fromstring(model["urdf"]).findall(".//collision/geometry/mesh")}):
        h.update(uri.encode());h.update(Path(mesh_path(uri)).read_bytes())
    return h.hexdigest()

def witness_key(x,q):
    h=hashlib.sha256(b"AUBO_SAMPLE_V1")
    # Same nine-decimal X serialization as the original AT4 exporter.
    _hash_array(h,[float(f"{float(x):.9f}")],"<f8")
    _hash_array(h,q,"<f8")
    return h.hexdigest()

def witness_path():
    return Path.home()/".cache"/"auboi5"/"replay_witnesses.sqlite3"

def remember_witnesses(scene,rows,path=None):
    """Write only after a completed, successfully restored live AT4 scene."""
    path=Path(path) if path is not None else witness_path()
    path.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(path,timeout=3.) as db:
        db.execute("CREATE TABLE IF NOT EXISTS witnesses (scene TEXT, sample TEXT, PRIMARY KEY(scene,sample))")
        db.executemany("INSERT OR IGNORE INTO witnesses VALUES (?,?)",
                       ((scene,witness_key(x,q)) for x,q in rows))
        # Bound the optional cache; eviction only causes a live fallback.
        db.execute("DELETE FROM witnesses WHERE rowid IN (SELECT rowid FROM witnesses ORDER BY rowid DESC LIMIT -1 OFFSET 300000)")

def known_witnesses(scene,path=None):
    path=Path(path) if path is not None else witness_path()
    if not path.is_file():return set()
    try:
        with sqlite3.connect(path,timeout=2.) as db:
            return {r[0] for r in db.execute("SELECT sample FROM witnesses WHERE scene=?",(scene,))}
    except sqlite3.Error:return set()

def exact_witness(track,x,q,known):
    """Only exact AT4 knots, never interpolated, held or out-of-window states."""
    if track is None or not known:return False
    for g in track.groups:
        i=int(np.searchsorted(g.world_x,x))
        for j in (i-1,i):
            if 0<=j<len(g.world_x) and abs(float(g.world_x[j])-x)<=1e-12 and np.allclose(g.joints[j],q,rtol=0,atol=1e-12):
                return witness_key(g.world_x[j],g.joints[j]) in known
    return False

class ReplayScreen:
    """A disjoint conservative proxy proves sampled separation; overlaps
    are ambiguous and require live state validity rather than assumed safe.
    Unknown live padding/scales disable the shortcut.
    """
    def __init__(self,guard,vertices,faces,product,bases,background):
        self.guard=guard
        product=np.asarray(product,float);self.origin=float(product[0,3])
        self.cad=CADMeshGuard(np.asarray(vertices,float)@product[:3,:3].T+product[:3,3],faces)
        self.links={name:link for name,link,_,_ in guard.local}
        self.allowed={frozenset(p) for p in background[1]}
        self.supported=(all(np.isfinite(p) and p==0. for _,p in background[3])
                        and all(np.isfinite(s) and s==1. for _,s in background[4]))
        self.walls={s:tuple(Box(name,m,size) for name,(m,size) in world_boxes([base]).items()) for s,base in bases.items()}
        self.cache={}
    def clear(self,station,base,q,x):
        if not self.supported:return False
        boxes=self.guard.boxes(base,q)
        key=(station,np.asarray(q,dtype="<f8").tobytes())
        static=self.cache.get(key)
        if static is None:
            static=not any(overlap(a,b) for a in boxes for b in self.walls[station])
            if static:
                static=not any(overlap(a,b) for a,b in combinations(boxes,2)
                    if self.links[a.link]!=self.links[b.link] and frozenset((self.links[a.link],self.links[b.link])) not in self.allowed)
            if len(self.cache)>4096:self.cache.clear()
            self.cache[key]=static
        if not static:return False
        dx=x-self.origin
        for b in boxes:
            if self.cad.intersects(b,dx):return False
            # Do not assume solid separation if the box center is within the
            # CAD bounds, even if a non-manifold surface has no intersection.
            center=b.matrix[:3,3]-np.array([dx,0.,0.])
            if np.all(center>=self.cad.minimum) and np.all(center<=self.cad.maximum):return False
        return True
