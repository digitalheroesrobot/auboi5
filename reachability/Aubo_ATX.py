#!/usr/bin/env python3
"""Six-axis ATX adapter. Reuses the original scan, never invokes execution."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from ATX_Pose_Feasibility import scan, collision_requests
from Axial_IK import AxialIK
from Compute_Backend import get_backend
from auboi5_painting_moveit.model import prepare_model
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
    tree=cKDTree(expected)
    d,ix=tree.query(actual)
    if np.any(d>tolerance) or np.any(cKDTree(actual).query(expected)[0]>tolerance):return False
    # Map duplicate CAD vertices to the same geometric index.
    _,canonical=tree.query(expected)
    triangles=np.sort(ix[faces],axis=1)
    target=np.sort(canonical[expected_faces],axis=1)
    order=lambda a:a[np.lexsort((a[:,2],a[:,1],a[:,0]))]
    return np.array_equal(order(triangles),order(target))


def pose_matrix(p):
    t=np.eye(4)
    t[:3,3]=[p.position.x,p.position.y,p.position.z]
    t[:3,:3]=Rotation.from_quat([p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]).as_matrix()
    return rigid(t)


def verify_limit_profile(expected_limits, live):
    """Reject stale or malformed live dynamics, reporting the actual mismatch."""
    if len(live) != len(expected_limits):
        raise RuntimeError(
            f"Live AUBO joint-limit profile incomplete: {len(live)}/{len(expected_limits)} "
            "parameters returned. Restart the dedicated simulation.")
    mismatches=[]
    for v,(name,expected) in zip(live,expected_limits):
        if isinstance(expected,bool):
            valid=v.type==1 and v.bool_value==expected
            actual=v.bool_value if v.type==1 else None
        else:
            # ROS parameters can represent an exact numeric value as either
            # an integer or a double. Neither changes the approved limit.
            actual=(v.double_value if v.type==3 else
                    v.integer_value if v.type==2 else None)
            valid=actual is not None and np.isclose(actual,expected,rtol=0,atol=1e-9)
        if not valid:
            actual_text=repr(actual) if actual is not None else f"<missing or invalid ROS type {v.type}>"
            mismatches.append(f"{name}: live {actual_text}, expected {expected!r}")
    if mismatches:
        raise RuntimeError(
            "Live AUBO joint-limit profile differs from current configuration. "
            "Restart the dedicated simulation (ROS domain 85). "
            + "; ".join(mismatches))


class DiscoveryPending(RuntimeError):
    pass


class Scene:
    """Own one unique CAD object in an otherwise empty isolated planning scene."""
    def __init__(self,node,vertices,faces,expected,*,stop=lambda: None):
        from moveit_msgs.srv import GetPlanningScene,ApplyPlanningScene,GetStateValidity
        from rcl_interfaces.srv import GetParameters
        self.node=node
        self.vertices,self.faces=validate_geometry(vertices,faces)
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
        if self.original.world.collision_objects or self.original.robot_state.attached_collision_objects:
            raise RuntimeError("ATX requires an empty dedicated AUBO planning scene. Restart the simulation.")
        if self.original.world.octomap.octomap.data:
            raise RuntimeError("Unexpected octomap in the dedicated AUBO scene.")
        self.background=self.fingerprint(self.original)
        self.arm=self.arm_state(self.original)
        self.target=None
        self.dirty=False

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
        values=self.call(self.parameters,req).values
        if len(values)!=4 or values[2].type!=1 or values[2].bool_value or not all(
                s in values[3].string_value for s in ("MoveGroupExecuteTrajectoryAction","MoveGroupMoveAction")):
            raise RuntimeError("AUBO planner is not verified planning-only")
        model=prepare_model(values[0].string_value,values[1].string_value)
        assert_tcp_matches(model,self.tcp_settings)
        if model_identity(model)!=self.expected:raise RuntimeError("Live AUBO model/TCP differs from the selected model. Restart MoveIt.")
        # The old 0.5 rad/s profile has the same URDF hash. Check the
        # explicit live planning limits too, so stale launches cannot silently
        # use the previous profile or wider unverified bounds.
        limit_request=GetParameters.Request()
        expected_limits=[(f"robot_description_planning.joint_limits.{j}.{key}",value)
                         for j in model["joints"] for key,value in model["limits"][j].items()]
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
        return model

    def read(self):
        from moveit_msgs.srv import GetPlanningScene
        from moveit_msgs.msg import PlanningSceneComponents as C
        req=GetPlanningScene.Request()
        req.components.components=(C.ROBOT_STATE|C.ROBOT_STATE_ATTACHED_OBJECTS|C.WORLD_OBJECT_GEOMETRY|
            C.ALLOWED_COLLISION_MATRIX|C.TRANSFORMS|C.OCTOMAP|C.LINK_PADDING_AND_SCALING)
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
        allowed={frozenset((p.get("link1"),p.get("link2")))
                 for p in ET.fromstring(self.model["srdf"]).findall("disable_collisions")}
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
        v=np.asarray([[p.x,p.y,p.z] for p in mesh.vertices],float)
        f=np.asarray([list(t.vertex_indices) for t in mesh.triangles],int)
        actual=v@matrix[:3,:3].T+matrix[:3,3]
        expected=self.vertices@target[:3,:3].T+target[:3,3]
        if not geometry_matches(actual,f,expected,self.faces):
            raise RuntimeError("Product collision mesh/pose differs from selected CAD")

    def verify(self):
        self.verify_runtime()
        scene=self.read()
        if self.fingerprint(scene)!=self.background or not np.allclose(self.arm_state(scene),self.arm,atol=1e-9,rtol=0):
            raise RuntimeError("AUBO planning background or joint state changed during ATX")
        objects=scene.world.collision_objects
        if self.target is None:
            if objects:raise RuntimeError("Unexpected collision object in AUBO scene")
        else:
            if len(objects)!=1:raise RuntimeError("AUBO scene changed during ATX")
            self.check_product(objects[0],self.target)

    def apply(self,obj):
        from moveit_msgs.srv import ApplyPlanningScene
        req=ApplyPlanningScene.Request()
        req.scene.is_diff=True
        req.scene.robot_state.is_diff=True
        req.scene.world.collision_objects=[obj]
        if not self.call(self.apply_client,req).success:raise RuntimeError("MoveIt rejected product scene update")

    def place(self,target):
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import Mesh,MeshTriangle
        from geometry_msgs.msg import Point,Pose
        target=rigid(target)
        self.verify()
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

    def restore(self):
        from moveit_msgs.msg import CollisionObject
        if self.dirty:
            self.verify_runtime()
            scene=self.read()
            if any(o.id==self.id for o in scene.world.collision_objects):
                obj=CollisionObject();obj.id=self.id;obj.header.frame_id=self.model["base"];obj.operation=CollisionObject.REMOVE
                self.apply(obj)
            self.target=None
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
    if request.get("robot_name") not in ("robot1","robot2","robot3"):raise ValueError("Unknown AUBO station")
    product,robot=rigid(request["product"]),rigid(request["robot"])
    def stop():
        if args.stop.exists():raise RuntimeError("ATX cancelled")
    # Coordinate independent GUI instances sharing the single simulation.
    lockpath=Path(tempfile.gettempdir())/f"auboi5-atx-{os.getuid()}-85.lock"
    with lockpath.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another AUBO analysis owns the planning scene")
        rclpy.init(args=[])
        node=rclpy.create_node("auboi5_atx_"+uuid.uuid4().hex[:8])
        scene=None
        try:
            with np.load(args.mesh,allow_pickle=False) as mesh:
                scene=Scene(node,mesh["vertices"]/1000.,mesh["faces"],request["model_sha256"],stop=stop)
            m=scene.model
            model=AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])
            scene.valid_many=lambda qs:collision_requests(node,scene,scene.valid_client,scene.request,qs,stop)
            # The existing solver, exact FK checks, pose ordering and grid are
            # unchanged. CPU only until six-axis CUDA regression tests pass.
            result=scan(model,request["poses"],product,robot,request["lo"],request["hi"],request["step"],
                scene,workers=request["workers"],backend=get_backend("cpu"),stop=stop,
                progress=lambda s:print(s,flush=True),budget_s=request["budget_s"],
                hole_ik_only=request["hole_ik_only"],joint_names=m["joints"])
        finally:
            try:
                if scene is not None:scene.restore()
            finally:
                node.destroy_node();rclpy.shutdown()
        stop()
        result.update(robot_name=request["robot_name"],robot_family="aubo_i5_proxy",robot_model_sha256=request["model_sha256"])
        args.output.write_text(json.dumps(result,allow_nan=False))
        print("[AUBO ATX] Scan complete; independent poses only.",flush=True)


if __name__=="__main__":
    main()
