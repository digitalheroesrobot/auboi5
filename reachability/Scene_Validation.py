"""Pure collision-scene validation shared by the numerical fixtures.

No ROS clients, controller integration, execution or launch behavior.
The AUBO live worker uses its own model-bound scene transaction.
"""
import hashlib
import json
import numpy as np
from Painting_Timing import PlanRejected

JOINTS=[f"legacy7_left_joint{i}" for i in range(1,8)]
MESH_TOL_M=1e-7

def _scene_fields(value):
    """Deterministic ROS field values, not CDR bytes (which include padding).

    Only Header.stamp is ignored. Geometry, frame IDs, object contents and
    unknown message fields are kept; unrecognised types fail closed.
    """
    if hasattr(value, "get_fields_and_field_types"):
        fields=value.get_fields_and_field_types()
        return {name: _scene_fields(getattr(value,name))
                for name in fields
                if not (name=="stamp" and "frame_id" in fields
                        and set(fields)=={"stamp","frame_id"})}
    if isinstance(value,(str,bool,int,float)) or value is None:
        return 0.0 if isinstance(value,float) and value==0.0 else value
    if isinstance(value,(list,tuple)):
        return [_scene_fields(item) for item in value]
    if hasattr(value,"tolist"):
        return _scene_fields(value.tolist())
    if isinstance(value,(bytes,bytearray)):
        return list(value)
    raise PlanRejected(f"Unsupported scene field type: {type(value).__name__}")

def scene_fingerprints(scene):
    """Exact collision-relevant snapshots, individually labelled for diagnostics."""
    parts={}
    def put(label,value):
        if label in parts:
            raise PlanRejected(f"Duplicate planning scene component: {label}")
        try:
            payload=json.dumps(_scene_fields(value),sort_keys=True,
                               separators=(",",":"),allow_nan=False)
        except (ValueError,TypeError) as exc:
            raise PlanRejected(f"Invalid planning scene component: {label}") from exc
        parts[label]=hashlib.sha256(payload.encode()).hexdigest()

    # Keyed entries are independent of publication/iteration order. Never sort
    # vertices, triangles, mesh poses, or other index-associated geometry.
    for obj in scene.world.collision_objects:
        put(f"world object {obj.id}",obj)
    put("octomap",scene.world.octomap)
    for name in scene.world.get_fields_and_field_types():
        if name not in ("collision_objects","octomap"):
            put(f"world {name}",getattr(scene.world,name))
    acm=scene.allowed_collision_matrix
    names=list(acm.entry_names)
    defaults=list(acm.default_entry_names)
    if (len(set(names))!=len(names) or len(acm.entry_values)!=len(names)
            or any(len(row.enabled)!=len(names) for row in acm.entry_values)
            or len(set(defaults))!=len(defaults)
            or len(acm.default_entry_values)!=len(defaults)):
        raise PlanRejected("Malformed planning scene allowed collision matrix")
    idx=sorted(range(len(names)),key=names.__getitem__)
    put("allowed collision matrix",
        [[names[i] for i in idx],
         [[acm.entry_values[i].enabled[j] for j in idx] for i in idx],
         sorted(zip(defaults,acm.default_entry_values))])
    for name in acm.get_fields_and_field_types():
        if name not in ("entry_names","entry_values","default_entry_names","default_entry_values"):
            put(f"allowed collision matrix {name}",getattr(acm,name))
    for tf in scene.fixed_frame_transforms:
        put(f"fixed transform {tf.header.frame_id} -> {tf.child_frame_id}",tf)
    for link in scene.link_padding:
        put(f"link padding {link.link_name}",link)
    for link in scene.link_scale:
        put(f"link scale {link.link_name}",link)
    for obj in scene.robot_state.attached_collision_objects:
        put(f"attached object {obj.object.id}",obj)
    state=scene.robot_state.joint_state
    if len(state.name)!=len(state.position) or len(set(state.name))!=len(state.name):
        raise PlanRejected("Invalid planning scene joint state")
    for name,position in zip(state.name,state.position):
        if name not in JOINTS:
            put(f"other joint {name}",position)
    # Multi-DOF transforms can affect collisions; twist and wrench are not
    # geometry. Retain the coordinate frame and any unknown fields.
    md=scene.robot_state.multi_dof_joint_state
    if len(md.joint_names)!=len(md.transforms) or len(set(md.joint_names))!=len(md.joint_names):
        raise PlanRejected("Invalid planning scene multi-DOF state")
    for name,transform in zip(md.joint_names,md.transforms):
        put(f"multi-DOF joint {name}",transform)
    for name in md.get_fields_and_field_types():
        if name not in ("joint_names","transforms","twist","wrench"):
            put(f"multi-DOF {name}",getattr(md,name))
    return parts

def compare_meshes(actual, actual_faces, expected, expected_faces):
    """Compare every live vertex and face without fragile float sorting.

    MoveIt may reorder vertex indices. Match vertices within the original
    per-coordinate tolerance, then compare integer triangle multisets. A
    non-bijective mapping (including ambiguous coincident vertices) fails.
    """
    from scipy.spatial import cKDTree
    if (actual.shape!=expected.shape or actual_faces.shape!=expected_faces.shape
            or not np.issubdtype(actual_faces.dtype,np.integer)
            or not np.isfinite(actual).all() or np.any(actual_faces<0)
            or np.any(actual_faces>=len(actual))):
        return False,"invalid mesh dimensions, indices or coordinates"
    if np.array_equal(actual_faces,expected_faces) and np.allclose(
            actual,expected,atol=MESH_TOL_M,rtol=0):
        return True,"identical vertex/triangle ordering within tolerance"
    # Chebyshev distance matches the original numpy allclose coordinate test.
    distances,mapping=cKDTree(expected).query(actual,k=1,p=np.inf)
    worst=float(np.max(distances))
    outside=int(np.count_nonzero(distances>MESH_TOL_M))
    if outside:
        return False,(f"{outside}/{len(actual)} vertices outside tolerance; "
                      f"maximum nearest-vertex coordinate error {worst*1000:.6f} mm "
                      f"(limit {MESH_TOL_M*1000:.6f} mm)")
    if len(np.unique(mapping))!=len(expected):
        return False,"non-bijective vertex mapping (duplicate or ambiguous geometry)"
    def canonical_faces(faces):
        ordered=np.sort(faces,axis=1)
        return ordered[np.lexsort(ordered.T[::-1])]
    if not np.array_equal(canonical_faces(mapping[actual_faces]),canonical_faces(expected_faces)):
        return False,"vertices match but triangle connectivity/multiplicity differs"
    return True,f"all vertices and triangles match; max coordinate error {worst*1000:.6f} mm"

def verify_fake_hardware_components(components):
    """Read the actual ROS control service on Humble and later releases.

    Humble exposes the loaded plugin as class_type. Newer releases expose
    plugin_name. Missing or unknown identity must never authorize motion.
    """
    allowed={"fake_components/GenericSystem","mock_components/GenericSystem"}
    if not components:
        raise PlanRejected("Simulation-only: no live hardware components")
    names=set()
    for component in components:
        plugin=getattr(component,"plugin_name",None)
        if not hasattr(component,"plugin_name"):
            plugin=getattr(component,"class_type",None)
        old_type=getattr(component,"class_type",None)
        if (plugin not in allowed
                or (old_type and old_type!=plugin)
                or getattr(getattr(component,"state",None),"label",None)!="active"):
            raise PlanRejected(
                f"Simulation-only: {getattr(component,'name','unknown')} "
                f"has unverified or inactive hardware plugin {plugin!r}")
        names.update(i.name.split("/")[0] for i in component.command_interfaces)
    if not set(JOINTS)<=names:
        raise PlanRejected("Fake hardware does not expose all Robot 1 joints")
