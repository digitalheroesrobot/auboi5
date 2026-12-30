#!/usr/bin/env python3
"""Six-axis ATX adapter. Reuses the original scan, never invokes execution."""
import argparse
import copy
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import time
import uuid
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"aubo-painting-robot"))
from core.aubo_workplace import local_boxes,signature

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from ATX_Pose_Feasibility import scan, collision_requests
from Axial_IK import AxialIK
from Compute_Backend import get_backend, qualify_six_axis_backend
from auboi5_painting_moveit.model import prepare_model, verify_limit_profile, expected_limit_parameters
from auboi5_painting_moveit.tcp import assert_tcp_matches, load_tcp, model_identity

from Aubo_Simulation import PUBLISHERS, ensure_simulation


def rigid(t):
    a=np.asarray(t,float)
    if (a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1])
            or not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-8)
            or not np.isclose(np.linalg.det(a[:3,:3]),1,atol=1e-8)):
        raise ValueError("Invalid rigid product/robot transform")
    return a


def validate_geometry(vertices, faces):
    v=np.asarray(vertices,float); f=np.asarray(faces)
    if (v.ndim!=2 or v.shape[1]!=3 or len(v)<3 or not np.isfinite(v).all()
            or f.ndim!=2 or f.shape[1]!=3 or len(f)==0 or f.dtype.kind not in "iu"
            or np.any(f<0) or np.any(f>=len(v))
            or np.any(np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)<=0)):
        raise ValueError("Invalid product collision mesh")
    return v,f


def geometry_matches(actual, faces, expected, expected_faces, tolerance=1e-7):
    """Exact CAD within tolerance, independent of mesh vertex/triangle order."""
    actual=np.asarray(actual,float); expected=np.asarray(expected,float)
    faces=np.asarray(faces,int); expected_faces=np.asarray(expected_faces,int)
    if (actual.ndim!=2 or actual.shape[1]!=3 or len(actual)==0 or not np.isfinite(actual).all()
            or faces.shape!=expected_faces.shape or np.any(faces<0) or np.any(faces>=len(actual))):
        return False
    # Common case: MoveIt preserves the verified CAD ordering. Avoid building
    # two KD trees and sorting triangles for identical ordered geometry.
    if actual.shape==expected.shape and np.array_equal(faces,expected_faces) and np.all(
            np.linalg.norm(actual-expected,axis=1)<=tolerance):
        return True
    tree=cKDTree(expected)
    d,ix=tree.query(actual)
    if np.any(d>tolerance) or np.any(cKDTree(actual).query(expected)[0]>tolerance):return False
    # Map duplicate CAD vertices to the same geometric index.
    _,canonical=tree.query(expected)
    triangles=np.sort(ix[faces],axis=1)
    target=np.sort(canonical[expected_faces],axis=1)
    order=lambda a:a[np.lexsort((a[:,2],a[:,1],a[:,0]))]
    return np.array_equal(order(triangles),order(target))


def pose_values(p):
    return (p.position.x,p.position.y,p.position.z,p.orientation.x,
            p.orientation.y,p.orientation.z,p.orientation.w)


@lru_cache(maxsize=256)
def _pose_transform(values):
    # Immutable numeric inputs only. No ROS object or scene validity is cached.
    t=np.eye(4)
    t[:3,3]=values[:3]
    t[:3,:3]=Rotation.from_quat(values[3:]).as_matrix()
    rigid(t)
    t.flags.writeable=False
    return t


def pose_matrix(p):
    return _pose_transform(pose_values(p)).copy()


@lru_cache(maxsize=128)
def _box_geometry(local,parent,dimensions,expected,expected_dimensions):
    actual=_pose_transform(local)
    if parent is not None:actual=_pose_transform(parent)@actual
    if (not np.allclose(actual.ravel(),expected,atol=1e-8,rtol=0) or
            not np.allclose(dimensions,expected_dimensions,atol=1e-8,rtol=0)):
        raise RuntimeError("AUBO workplace collision geometry changed")


class DiscoveryPending(RuntimeError):
    pass


class Scene:
    """Own one unique CAD object in an otherwise empty isolated planning scene."""
    place_verifies_previous=True
    def __init__(self,node,vertices,faces,expected,*,stop=lambda: None,allow_empty_product=False,retry=None):
        from moveit_msgs.srv import GetPlanningScene,ApplyPlanningScene,GetStateValidity
        from rcl_interfaces.srv import GetParameters
        self.node=node
        self.vertices,self.faces=(None,None) if allow_empty_product and vertices is None and faces is None else validate_geometry(vertices,faces)
        self.expected=expected
        self.tcp_settings=load_tcp()
        self.id="auboi5_atx_"+uuid.uuid4().hex
        self.get_client=node.create_client(GetPlanningScene,"/get_planning_scene")
        self.apply_client=node.create_client(ApplyPlanningScene,"/apply_planning_scene")
        self.valid_client=node.create_client(GetStateValidity,"/check_state_validity")
        self.parameters=node.create_client(GetParameters,"/move_group/get_parameters")
        import rclpy
        ensure_simulation(node, stop=stop)
        deadline=time.monotonic()+10.
        while True:
            try:
                self.model=self.verify_runtime()
                break
            except DiscoveryPending:
                stop()
                if time.monotonic()>=deadline:raise
                rclpy.spin_once(node,timeout_sec=.2)
        self.original=self.read()
        if retry is not None and self.original.world.collision_objects:
            self._restore_interrupted(retry,stop)
            self.original=self.read()
        if self.original.world.collision_objects or self.original.robot_state.attached_collision_objects:
            raise RuntimeError("ATX requires an empty dedicated AUBO planning scene. Restart the simulation.")
        if self.original.world.octomap.octomap.data:
            raise RuntimeError("Unexpected octomap in the dedicated AUBO scene.")
        self.background=self.fingerprint(self.original)
        self.arm=self.arm_state(self.original)
        self.target=None
        self.walls={}
        self.workplace_id=None
        self.wall_ids={}
        self.cell_guard=None
        self._fixture_key=None
        self.dirty=False

    def _checkpoint(self,target):
        # Private per-request directory. Record both sides of a possible in-flight
        # MOVE so a killed worker cannot leave an unidentifiable live CAD pose.
        path=self.parallel_checkpoint
        temporary=path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(model=self.expected,owner=self.id,
            background=self.background,arm=self.arm.tolist(),
            walls={k:[m.tolist(),size.tolist()] for k,(m,size) in self.walls.items()},
            targets=[target.tolist(),None if self.target is None else self.target.tolist()]),
            allow_nan=False))
        temporary.replace(path)

    def _restore_interrupted(self,path,stop):
        # Called only after the launcher has reaped the parallel process and
        # this worker has acquired the exclusive domain lock and verified ROS.
        record=json.loads(path.read_text())
        live=self.original
        owner=record["owner"]
        if (record["model"]!=self.expected or not owner.startswith("auboi5_atx_")
                or uuid.UUID(hex=owner[len("auboi5_atx_"):]).hex!=owner[len("auboi5_atx_"):]
                or not record["walls"] or any(not k.startswith(owner+"_") for k in record["walls"])
                or json.loads(json.dumps(self.fingerprint(live)))!=record["background"]
                or not np.allclose(self.arm_state(live),record["arm"],rtol=0,atol=1e-9)):
            raise RuntimeError("Interrupted AT3 scene identity changed. Restart the dedicated simulation.")
        previous=copy.copy(self)
        previous.id=owner
        previous.background=self.fingerprint(live)
        previous.arm=self.arm_state(live)
        previous.walls={k:(rigid(m),np.asarray(size,float)) for k,(m,size) in record["walls"].items()}
        previous.wall_ids={k:k for k in previous.walls}
        previous.dirty=True
        for target in record["targets"]:
            stop()
            previous.target=None if target is None else rigid(target)
            try:
                previous.verify_snapshot(live)
            except RuntimeError:
                continue
            previous.verify()
            stop()
            previous.restore()
            return
        raise RuntimeError("Cannot verify interrupted AT3 geometry. Restart the dedicated simulation.")

    def call(self,client,request):
        import rclpy
        if not client.wait_for_service(timeout_sec=6.):raise RuntimeError("Service unavailable: "+client.srv_name)
        future=client.call_async(request)
        rclpy.spin_until_future_complete(self.node,future,timeout_sec=15.)
        if not future.done() or future.result() is None:raise RuntimeError("Service timeout: "+client.srv_name)
        return future.result()

    def verify_graph(self):
        from rclpy.action.graph import get_action_server_names_and_types_by_node
        nodes=self.node.get_node_names_and_namespaces()
        for name in ("move_group",*PUBLISHERS):
            count=sum(n==name for n,_ in nodes)
            if count==0:raise DiscoveryPending("Start the dedicated AUBO MoveIt simulation: "+name)
            if nodes.count((name,"/"))!=1 or count!=1:
                raise RuntimeError("Duplicate or scoped AUBO planning node: "+name)
        if any(n=="controller_manager" for n,_ in nodes):raise RuntimeError("Controller manager detected; blocked")
        publishers=[(p.node_name,p.node_namespace) for p in self.node.get_publishers_info_by_topic("/joint_states")]
        if not publishers:raise DiscoveryPending("Waiting for AUBO joint-state publisher")
        if publishers!=[(PUBLISHERS[0],"/")]:raise RuntimeError("Unexpected joint state publisher")
        for n,ns in set(nodes):
            for _,types in (*self.node.get_service_names_and_types_by_node(n,ns),
                           *get_action_server_names_and_types_by_node(self.node,n,ns)):
                if any(t.startswith("controller_manager_msgs/") or "FollowJointTrajectory" in t
                       or "ExecuteTrajectory" in t or "MoveGroup" in t for t in types):
                    raise RuntimeError("Unexpected motion/controller server; blocked")

    def verify_runtime(self):
        from rcl_interfaces.srv import GetParameters
        self.verify_graph()
        req=GetParameters.Request()
        req.names=["robot_description","robot_description_semantic","allow_trajectory_execution","disable_capabilities"]
        cached=getattr(self,"_runtime_inputs",None)
        if cached is not None:
            req.names=list(req.names)+[name for name,_ in cached[1]]
        reply=self.call(self.parameters,req).values
        values=reply[:4]
        if len(values)!=4 or values[2].type!=1 or values[2].bool_value or not all(
                s in values[3].string_value for s in ("MoveGroupExecuteTrajectoryAction","MoveGroupMoveAction")):
            raise RuntimeError("AUBO planner is not verified planning-only")
        key=(values[0].string_value,values[1].string_value,self.expected,
             json.dumps(self.tcp_settings,sort_keys=True))
        if cached is not None and key==cached[0]:
            verify_limit_profile(cached[1],reply[4:])
            return self.model
        model=prepare_model(values[0].string_value,values[1].string_value)
        assert_tcp_matches(model,self.tcp_settings)
        if model_identity(model)!=self.expected:raise RuntimeError("Live AUBO model/TCP differs from the selected model. Restart MoveIt.")
        # The old 0.5 rad/s profile has the same URDF hash. Check the
        # explicit live planning limits too, so stale launches cannot silently
        # use the previous profile or wider unverified bounds.
        limit_request=GetParameters.Request()
        expected_limits=expected_limit_parameters(model)
        limit_request.names=[name for name,_ in expected_limits]
        live=self.call(self.parameters,limit_request).values
        verify_limit_profile(expected_limits,live)
        # Validate the fixed base alias; do not silently assume world==base.
        import xml.etree.ElementTree as ET
        identity={model["base"]}
        edges=[]
        for j in ET.fromstring(model["urdf"]).findall("joint"):
            origin=j.find("origin")
            xyz="0 0 0" if origin is None else origin.get("xyz","0 0 0")
            rpy="0 0 0" if origin is None else origin.get("rpy","0 0 0")
            if j.get("type")=="fixed" and all(float(x)==0 for x in (xyz+" "+rpy).split()):
                edges.append((j.find("parent").get("link"),j.find("child").get("link")))
        while True:
            next_set=identity|{b for a,b in edges if a in identity}|{a for a,b in edges if b in identity}
            if next_set==identity:break
            identity=next_set
        self.identity=identity
        self._runtime_inputs=(key,expected_limits)
        return model

    @staticmethod
    def components():
        from moveit_msgs.msg import PlanningSceneComponents as C
        return (C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|C.WORLD_OBJECT_GEOMETRY|
            C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|C.LINK_PADDING_AND_SCALING)

    def read(self):
        from moveit_msgs.srv import GetPlanningScene
        req=GetPlanningScene.Request()
        req.components.components=self.components()
        return self.call(self.get_client,req).scene

    def fingerprint(self,scene):
        import xml.etree.ElementTree as ET
        acm=scene.allowed_collision_matrix
        names=list(acm.entry_names)
        if (len(set(names))!=len(names) or len(acm.entry_values)!=len(names)
                or any(len(row.enabled)!=len(names) for row in acm.entry_values)
                or any(acm.default_entry_values)
                or len(acm.default_entry_names)!=len(acm.default_entry_values)):
            raise RuntimeError("Invalid or permissive planning-scene collision matrix")
        srdf=self.model["srdf"]
        if getattr(self,"_allowed_srdf",None)!=srdf:
            self._allowed_pairs={frozenset((p.get("link1"),p.get("link2")))
                                 for p in ET.fromstring(srdf).findall("disable_collisions")}
            self._allowed_srdf=srdf
        allowed=self._allowed_pairs
        pairs=set()
        for i,row in enumerate(acm.entry_values):
            for j,enabled in enumerate(row.enabled):
                if enabled and i!=j:
                    pair=frozenset((names[i],names[j]))
                    if pair not in allowed:raise RuntimeError("Unexpected collision exemption in AUBO scene")
                    pairs.add(tuple(sorted(pair)))
        if scene.robot_state.attached_collision_objects or scene.world.octomap.octomap.data:
            raise RuntimeError("Unexpected attached object or octomap in AUBO scene")
        md=scene.robot_state.multi_dof_joint_state
        if md.joint_names:raise RuntimeError("Unexpected moving base in AUBO scene")
        # Ignore volatile TF Header stamps, not the transform or its frame.
        tf=tuple(sorted((x.header.frame_id,x.child_frame_id,
                          x.transform.translation.x,x.transform.translation.y,x.transform.translation.z,
                          x.transform.rotation.x,x.transform.rotation.y,x.transform.rotation.z,x.transform.rotation.w)
                         for x in scene.fixed_frame_transforms))
        return (tuple(sorted(names)),tuple(sorted(pairs)),tuple(sorted(acm.default_entry_names)),
                tuple(sorted((x.link_name,x.padding) for x in scene.link_padding)),
                tuple(sorted((x.link_name,x.scale) for x in scene.link_scale)),tf)

    def arm_state(self,scene):
        js=scene.robot_state.joint_state
        if len(js.name)!=len(js.position) or len(set(js.name))!=len(js.name) or set(js.name)!=set(self.model["joints"]):
            raise RuntimeError("Incomplete or unexpected AUBO planning joint state")
        q=np.asarray([js.position[list(js.name).index(n)] for n in self.model["joints"]],float)
        if not np.isfinite(q).all():raise RuntimeError("Invalid AUBO joint state")
        return q

    def check_product(self,obj,target):
        if (obj.id!=self.id or obj.header.frame_id not in self.identity or len(obj.meshes)!=1
                or len(obj.mesh_poses)!=1 or obj.primitives or obj.planes or getattr(obj,"subframe_names",[])):
            raise RuntimeError("Cannot verify AUBO product collision object")
        matrix=pose_matrix(obj.mesh_poses[0])
        if hasattr(obj,"pose"):matrix=pose_matrix(obj.pose)@matrix
        mesh=obj.meshes[0]
        # Read every live coordinate/index. ROS MeshTriangle has exactly
        # three indices. Avoid two nested Python lists per mesh read.
        v=np.fromiter((c for p in mesh.vertices for c in (p.x,p.y,p.z)),
                      dtype=float,count=3*len(mesh.vertices)).reshape(-1,3)
        def triangle_indices():
            for triangle in mesh.triangles:
                a,b,c=triangle.vertex_indices
                yield a
                yield b
                yield c
        f=np.fromiter(triangle_indices(),dtype=int,count=3*len(mesh.triangles)).reshape(-1,3)
        actual=v@matrix[:3,:3].T+matrix[:3,3]
        expected=self.vertices@target[:3,:3].T+target[:3,3]
        if not geometry_matches(actual,f,expected,self.faces):
            raise RuntimeError("Product collision mesh/pose differs from selected CAD")

    def verify(self):
        self.verify_runtime()
        return self.verify_snapshot(self.read())

    def verify_snapshot(self,scene):
        if self.fingerprint(scene)!=self.background or not np.allclose(self.arm_state(scene),self.arm,atol=1e-9,rtol=0):
            raise RuntimeError("AUBO planning background or joint state changed during ATX")
        objects={o.id:o for o in scene.world.collision_objects}
        expected=set(self.walls)
        if self.target is not None:expected.add(self.id)
        if len(objects)!=len(scene.world.collision_objects) or set(objects)!=expected:
            raise RuntimeError("AUBO product/workplace collision scene changed")
        for name,(matrix,size) in self.walls.items():
            self.check_wall(objects[name],matrix,size)
        if self.target is not None:self.check_product(objects[self.id],self.target)
        return scene

    def check_wall(self,obj,matrix,size):
        from shape_msgs.msg import SolidPrimitive
        if (obj.header.frame_id not in self.identity or len(obj.primitives)!=1
                or len(obj.primitive_poses)!=1 or obj.meshes or obj.planes
                or getattr(obj,"subframe_names",[]) or obj.primitives[0].type!=SolidPrimitive.BOX):
            raise RuntimeError("Cannot verify AUBO workplace collision box")
        _box_geometry(pose_values(obj.primitive_poses[0]),
                      pose_values(obj.pose) if hasattr(obj,"pose") else None,
                      tuple(obj.primitives[0].dimensions),tuple(np.asarray(matrix).ravel()),tuple(size))

    def apply_many(self,objects):
        from moveit_msgs.srv import ApplyPlanningScene
        req=ApplyPlanningScene.Request()
        req.scene.is_diff=True
        req.scene.robot_state.is_diff=True
        req.scene.world.collision_objects=list(objects)
        if not self.call(self.apply_client,req).success:raise RuntimeError("MoveIt rejected collision scene update")

    def apply(self,obj):
        self.apply_many([obj])

    def configure_workplace(self,station,base,*,bases,held=None,include_peers=True):
        """Walls + full-link occupancy of the other robots at explicit holds."""
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive
        from geometry_msgs.msg import Pose
        self.verify()
        digest=signature(station,base,bases)
        if held is None:
            held={s:[self.model["initial"][j] for j in self.model["joints"]] for s in bases}
        key=(digest,include_peers,tuple((s,tuple(held[s])) for s in sorted(held)) if include_peers else ())
        if self._fixture_key==key:return
        source=local_boxes(base)
        if include_peers:
            if self.cell_guard is None:
                from core.aubo_preview import load_model
                from core.aubo_cell_collision import CellGuard
                model,mesh_path=load_model(Path(__file__).resolve().parents[1])
                if model_identity(model)!=self.expected:raise RuntimeError("Peer collision geometry model mismatch")
                self.cell_guard=CellGuard(model,mesh_path)
            inv=np.linalg.inv(base)
            for name,(mat,size) in self.cell_guard.peer_boxes(station,bases,held).items():
                source[name]=(inv@mat,size)
        walls={}
        for name,value in source.items():
            oid=self.wall_ids.setdefault(name,self.id+"_"+name)
            walls[oid]=value
        objects=[]
        for name in set(self.walls)-set(walls):
            obj=CollisionObject();obj.id=name;obj.header.frame_id=self.model["base"];obj.operation=CollisionObject.REMOVE
            objects.append(obj)
        for name,(mat,size) in walls.items():
            obj=CollisionObject();obj.id=name;obj.header.frame_id=self.model["base"];obj.operation=CollisionObject.ADD
            primitive=SolidPrimitive();primitive.type=SolidPrimitive.BOX;primitive.dimensions=size.tolist()
            pose=Pose()
            pose.position.x,pose.position.y,pose.position.z=map(float,mat[:3,3])
            pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w=map(float,Rotation.from_matrix(mat[:3,:3]).as_quat())
            if hasattr(obj,"pose"):obj.pose.orientation.w=1.
            obj.primitives=[primitive];obj.primitive_poses=[pose];objects.append(obj)
        self.dirty=True
        self.apply_many(objects)
        self.walls=walls;self.workplace_id=digest;self._fixture_key=key
        self.verify()
        print(f"[AUBO CELL] {station}: walls and {'other two held robot envelopes' if include_peers else 'synchronized peers checked separately'} verified",flush=True)

    def place(self,target):
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import Mesh,MeshTriangle
        from geometry_msgs.msg import Point,Pose
        if self.vertices is None:raise RuntimeError("No CAD geometry supplied to this planning scene")
        target=rigid(target)
        live=self.verify()
        if hasattr(self,"parallel_checkpoint"):
            self._checkpoint(target)
        if getattr(self,"atx_fast_move",False) and self.target is not None:
            previous=next(o for o in live.world.collision_objects if o.id==self.id)
            message=CollisionObject()
            if hasattr(message,"MOVE") and hasattr(message,"pose") and hasattr(previous,"pose"):
                # Header frame was verified as an identity alias of robot base.
                # Keep the live mesh pose and vertices unchanged; move only the object.
                matrix=rigid(target@np.linalg.inv(self.target)@pose_matrix(previous.pose))
                message.id=self.id;message.header.frame_id=self.model["base"];message.operation=message.MOVE
                message.pose.position.x,message.pose.position.y,message.pose.position.z=map(float,matrix[:3,3])
                message.pose.orientation.x,message.pose.orientation.y,message.pose.orientation.z,message.pose.orientation.w=map(
                    float,Rotation.from_matrix(matrix[:3,:3]).as_quat())
                self.dirty=True
                try:
                    self.apply(message)
                except RuntimeError as exc:
                    if str(exc)!="MoveIt rejected collision scene update":raise
                    # Only retry an explicit rejection after verifying old geometry.
                    self.verify()
                    self.atx_fast_move=False
                else:
                    self.target=target.copy()
                    self.verify()
                    return
        # Bake the selected rigid transform into the CAD vertices. This is
        # identical geometry and avoids Humble message-version pose ambiguity.
        obj=CollisionObject()
        obj.id=self.id; obj.header.frame_id=self.model["base"];obj.operation=CollisionObject.ADD
        mesh=Mesh()
        for p in self.vertices@target[:3,:3].T+target[:3,3]:
            mesh.vertices.append(Point(x=float(p[0]),y=float(p[1]),z=float(p[2])))
        for f in self.faces:mesh.triangles.append(MeshTriangle(vertex_indices=list(map(int,f))))
        pose=Pose();pose.orientation.w=1.
        if hasattr(obj,"pose"):obj.pose.orientation.w=1.
        obj.meshes=[mesh];obj.mesh_poses=[pose]
        self.dirty=True
        self.apply(obj)
        self.target=target.copy()
        self.verify()

    def request(self,q):
        from moveit_msgs.srv import GetStateValidity
        req=GetStateValidity.Request()
        req.group_name="" # Entire robot, not just arm group.
        req.robot_state=copy.deepcopy(self.original.robot_state)
        req.robot_state.is_diff=False
        js=req.robot_state.joint_state
        positions=list(js.position)
        for name,value in zip(self.model["joints"],q):positions[list(js.name).index(name)]=float(value)
        js.position=positions
        return req

    def valid(self,q):
        return bool(self.call(self.valid_client,self.request(q)).valid)

    def collision_cause(self,q):
        reply=self.call(self.valid_client,self.request(q))
        if reply.valid:
            raise RuntimeError("Blocked sample disagrees with live MoveIt")
        for contact in getattr(reply,"contacts",()):
            names=(contact.contact_body_1,contact.contact_body_2)
            if self.id in names:
                return "product"
            for key,oid in self.wall_ids.items():
                if oid in names:
                    return "peer" if key.startswith("robot") else "wall"
            if all(name in self.robot_links for name in names):
                return "self"
        return "unknown"

    def restore(self):
        from moveit_msgs.msg import CollisionObject
        if self.dirty:
            self.verify_runtime()
            scene=self.read()
            owned={self.id,*self.wall_ids.values()}
            removals=[]
            for existing in scene.world.collision_objects:
                if existing.id in owned:
                    obj=CollisionObject();obj.id=existing.id;obj.header.frame_id=self.model["base"];obj.operation=CollisionObject.REMOVE
                    removals.append(obj)
            if removals:self.apply_many(removals)
            self.target=None;self.walls={};self.workplace_id=None;self._fixture_key=None
            self.dirty=False
        self.verify()
        print("[AUBO ATX] Original empty planning scene restored.",flush=True)


def main():
    import rclpy
    p=argparse.ArgumentParser()
    for name in ("request","mesh","output","stop"):p.add_argument(name,type=Path)
    args=p.parse_args()
    if os.environ.get("ROS_DOMAIN_ID")!="85" or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("Use the dedicated localhost-only AUBO simulation domain 85")
    request=json.loads(args.request.read_text())
    f_at3="side_six" in request
    if request.get("robot_name") not in ("robot1","robot2","robot3"):raise ValueError("Unknown AUBO station")
    product,robot=rigid(request["product"]),rigid(request["robot"])
    def stop():
        if args.stop.exists():raise RuntimeError("F AT3 cancelled" if f_at3 else "ATX cancelled")
    # Coordinate independent GUI instances sharing the single simulation.
    lockpath=Path(tempfile.gettempdir())/f"auboi5-atx-{os.getuid()}-85.lock"
    with lockpath.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another AUBO analysis owns the planning scene")
        rclpy.init(args=[])
        node=rclpy.create_node("auboi5_atx_"+uuid.uuid4().hex[:8])
        scene=None
        checkpoint=args.request.parent/"parallel-scene.json"
        retry=f_at3 and os.environ.get("AUBO_AT3_RETRY")=="1"
        try:
            electrostatic=None
            with np.load(args.mesh,allow_pickle=False) as mesh:
                scene=Scene(node,mesh["vertices"]/1000.,mesh["faces"],request["model_sha256"],stop=stop,
                            retry=checkpoint if retry else None)
                if request.get("electrostatic_cone_deg") is not None:
                    from Electrostatic_Pose import FootprintMesh,cone_limit
                    cone=float(request["electrostatic_cone_deg"]);cone_limit(cone)
                    electrostatic=(FootprintMesh(mesh["vertices"]/1000.,mesh["faces"]),cone)
            scene.configure_workplace(request["robot_name"],robot,bases=request["cell_bases"])
            import xml.etree.ElementTree as Tree
            scene.robot_links={link.get("name") for link in Tree.fromstring(scene.model["urdf"]).findall("link")}
            scene.waypoint_wall_clear=lambda q: scene.cell_guard.wall.conflict(robot,q) is None
            # Wall clearance is static; defer the exact product placement until
            # a collision query, and use verified pose-only moves when supported.
            scene.atx_fast_move=True
            scene.atx_deferred_placement=True
            m=scene.model
            model=AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])
            scene.valid_many=lambda qs:collision_requests(node,scene,scene.valid_client,scene.request,qs,stop)
            # The existing solver, exact FK checks, pose ordering and grid are
            # unchanged. Qualify the actual live model/device before CUDA.
            if "flange_regions" in request:
                from core.flange_regions import scan_stations
                from Aubo_Batch import connect
                batch=connect(scene,stage="F6 regions")
                if batch is not None:
                    print("[F6 regions] Verified MoveIt batch checks enabled",flush=True)
                result=scan_stations(scene,model,robot,product,request["flange_regions"],
                                     stop,batch,get_backend())
            elif f_at3:
                from core.side_validation import scene_check
                from Aubo_Batch import connect
                scene.f_batch=None if retry else connect(scene)
                if scene.f_batch is not None and "roll_probes" not in request["side_six"]:
                    scene.parallel_checkpoint=checkpoint
                if "roll_probes" in request["side_six"]:
                    from core.side_roll_search import probe_scene
                    result=probe_scene(scene,robot,product,request["side_six"],stop)
                else:
                    result=scene_check(scene,robot,product,request["side_six"],stop)
            else:
                backend=get_backend()
                qualify_six_axis_backend(model,backend,stop)
                result=scan(model,request["poses"],product,robot,request["lo"],request["hi"],request["step"],
                    scene,workers=request["workers"],backend=backend,stop=stop,
                    progress=lambda s:print(s,flush=True),budget_s=request["budget_s"],
                    hole_ik_only=request["hole_ik_only"],joint_names=m["joints"],electrostatic=electrostatic)
        except BaseException:
            if f_at3:
                (args.request.parent/"worker-error").touch()
            raise
        finally:
            try:
                if scene is not None:scene.restore()
            finally:
                node.destroy_node();rclpy.shutdown()
        stop()
        result.update(robot_name=request["robot_name"],robot_family="aubo_i5_proxy",robot_model_sha256=request["model_sha256"],workplace_sha256=signature(request["robot_name"],robot,request["cell_bases"]))
        args.output.write_text(json.dumps(result,allow_nan=False))
        if f_at3:
            print(f"[F AT3] Moving-scene samples checked: {result['checked']}, blocked: {len(result['blocked'])}",flush=True)
        else:
            print("[AUBO ATX] Scan complete; independent poses only.",flush=True)


if __name__=="__main__":
    main()
