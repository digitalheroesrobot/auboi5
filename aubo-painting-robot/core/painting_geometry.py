"""Production-oriented geometry suggestions; never grant reachability or paint approval."""
from collections import Counter, defaultdict
import numpy as np
from core.standard_spray_patterns import circular_pattern
from core.internal_bore import detect_bore

from core.f6_surfaces import DEFAULT_SURFACE, SURFACES

# Internal catalogue types map one-to-one to the four Geometry Inspection choices.
# "invalid" is retained only for malformed CAD, not as a surface classification.
TYPES={
    "surface":("Large Opening", "#B59AF5"),
    "hole":("Circular Bore", "#F59E42"),
    "circle":("Flange", "#3B9CFF"),
    "side_surface":("Curved Surface", "#2AC5A0"),
    "invalid":("Invalid geometry", "#E65C63"),
}

# F6 surface choice -> internal catalogue type.
F6_TYPES = {
    "large_opening":"surface",
    "hole":"hole",
    "flange":"circle",
    "visible_side":"side_surface",
}
# Internal catalogue type -> Geometry Inspection label and color.
INSPECTION_TYPES = {
    internal_type:(SURFACES[surface_type], TYPES[internal_type][1])
    for surface_type,internal_type in F6_TYPES.items()
}
INSPECTION_TYPES["invalid"] = TYPES["invalid"]

# Stable painting Group IDs: one ID for every surface type, regardless of
# how many disconnected CAD patches carry that type.
SURFACE_TYPE_GROUP_IDS = {
    "surface": 1,       # Large Opening
    "hole": 2,          # Circular Bore
    "circle": 3,        # Flange
    "side_surface": 4,  # Curved Surface
}
INVALID_GROUP_ID = 0


def inspection_catalogue(report, world_vertical=None, *, sprayer_diameter_mm=None):
    """Project every valid patch onto exactly one of the four F6 surface choices."""
    edits = report.get("painting_group_overrides", {})
    result = effective_painting_catalogue(
        report.get("painting_geometry", {}),
        world_vertical,
        edits,
        sprayer_diameter_mm=sprayer_diameter_mm,
    )
    aliases = {
        "internal_circular":"hole",
        "internal_helical":"hole",
        "circular":"flange",
        "circle":"flange",
        "flange_side":"flange",
        "flange":"flange",
        "side_surface":DEFAULT_SURFACE,
        "surface":DEFAULT_SURFACE,
        "auto":DEFAULT_SURFACE,
        "contour":DEFAULT_SURFACE,
    }
    records = result["patches"]
    by_id = {r["patch_id"]:r for r in records}
    for record in records:
        if record["type"] == "invalid" or record.get("attached_to") is not None:
            continue

        explicit = edits.get(str(record["patch_id"]), {}).get("surface_type")
        method = record.get("recommended_method")
        explicit_kind = explicit if explicit in SURFACES else aliases.get(explicit)
        kind = explicit_kind or aliases.get(method, method)
        if kind=="flange" and record.get("rear_flange"):
            kind=DEFAULT_SURFACE
            explicit=None
            record.update(recommended_method=kind,reason="Rear flange · Curved Surface")
        if kind not in SURFACES:
            kind = DEFAULT_SURFACE

        record["surface_type"] = kind
        record["type"] = F6_TYPES[kind]
        if explicit in SURFACES:
            record["reason"] = "Selected in Geometry Inspection: " + SURFACES[kind]
        elif kind == DEFAULT_SURFACE and method not in (DEFAULT_SURFACE, "side_surface"):
            record["reason"] = (
                record.get("reason", "No definitive special geometry detected")
                + "; defaulted to Curved Surface"
            )

    for record in records:
        if record.get("attached_to") is not None:
            parent = by_id[record["attached_to"]]
            record.update(
                type=parent["type"],
                surface_type=parent.get("surface_type"),
            )
    assignments = automatic_painting_groups(records, result.get("neighbors", {}))
    for record in records:
        record["group_id"] = assignments[int(record["patch_id"])]
    result["counts"] = dict(Counter(record["type"] for record in records))
    result["group_count"] = len({gid for gid in assignments.values() if gid > 0})
    return result


def _vertical(value):
    v=np.asarray(value,float)
    if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-12:
        raise ValueError("Invalid product-local World vertical")
    return v/np.linalg.norm(v)


def _surface_method(normal,coherence,vertical):
    """All non-special valid patches use the generic Curved Surface planner."""
    return "side_surface", DEFAULT_SURFACE


def _automatic_method_fallback(record):
    """Normalize unresolved valid geometry to Curved Surface, never invalid CAD."""
    if record.get("type") == "invalid":
        return record
    method = record.get("recommended_method")
    if method in (None, "auto", "contour", "side_surface", "surface"):
        record.update(type="side_surface", recommended_method=DEFAULT_SURFACE)
        reason = record.get("reason") or "No definitive special geometry detected"
        if "defaulted to Curved Surface" not in reason:
            reason += "; defaulted to Curved Surface"
        record["reason"] = reason
    return record


def classify_painting_geometry(vertices_mm,faces,labels,patches,world_vertical=(0.,0.,1.), *, sprayer_diameter_mm=None):
    """Classify each original Stage 1 patch, using the existing ATX detectors.

    Coordinates are a temporary mm view; no source mesh, face IDs, or
    Stage 2 approval flags are changed. Holes must have verified inward
    geometry and complete rims before recommending the bore generator.
    """
    v=np.asarray(vertices_mm,float); f=np.asarray(faces,int); labels=np.asarray(labels,int)
    vertical=_vertical(world_vertical)
    if labels.shape!=(len(f),):raise ValueError("Painting classification labels do not match mesh")
    tri=v[f]; cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); norms=np.linalg.norm(cross,axis=1)
    tol=max(float(np.linalg.norm(np.ptp(v,axis=0)))*1e-9,1e-7)
    report={int(p['patch_id']):p for p in patches}
    records=[]
    valid_order=np.flatnonzero(labels>=0)
    if len(valid_order):
        order=valid_order[np.argsort(labels[valid_order],kind='stable')]
        splits=np.flatnonzero(np.diff(labels[order]))+1
        patch_groups=np.split(order,splits)
    else:
        patch_groups=[]
    for ids in patch_groups:
        if not len(ids):continue
        pid=int(labels[ids[0]]);p=report.get(pid,{})
        record=dict(patch_id=pid,type='side_surface',recommended_method=DEFAULT_SURFACE,face_count=int(len(ids)),reason='Default Curved Surface')
        if pid<0 or p.get('classification')=='invalid' or not np.all(np.isfinite(norms[ids])) or np.any(norms[ids]<=tol**2):
            record.update(type='invalid',reason='Invalid or degenerate triangle in patch')
        elif p.get('classification') in ('planar','curved'):
            try:
                # Compact the temporary patch so planar projection does not scan
                # the entire product mesh for every patch.
                used,local_faces=np.unique(f[ids],return_inverse=True)
                pv=v[used]; pf=local_faces.reshape(-1,3)
                pc=cross[ids]; pn=norms[ids]; pi=np.arange(len(ids))
                bore=detect_bore(pv,pf,pi,pc,pn)
                fit=p.get('cylindrical_fit',{})
                inward=fit.get('status')=='candidate' and fit.get('surface_type')=='internal_cylindrical_surface'
                if bore is not None or inward:
                    complete=bool(bore and bore['complete'])
                    diameter=2*float(bore['radius']) if bore else None
                    method='internal_circular' if complete and diameter is not None and diameter>=50. else None
                    if complete:
                        record.update(type='hole',recommended_method=method,diameter_mm=diameter,
                                      reason='Verified inward circular bore' if method else 'Bore below the generator diameter floor; use Curved Surface unless grouped with a flange')
                    else:
                        record.update(type='side_surface',recommended_method=DEFAULT_SURFACE,diameter_mm=diameter,
                                      reason='Circular bore not fully verified; default Curved Surface')
                elif fit.get('status')=='candidate' and fit.get('surface_type')=='cylindrical_surface_orientation_uncertain':
                    record.update(reason='Cylinder normal orientation uncertain')
                else:
                    circle=circular_pattern(pv,pf,pi,pc,pn)
                    if circle is not None:
                        outward=True
                        if circle['kind']=='cylindrical_circle':
                            radial=(pv[pf].mean(axis=1)-circle['plane_origin'])@circle['basis']
                            radial=radial@circle['basis'].T
                            radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-12)
                            outward=bool(np.all(np.einsum('ij,ij->i',pc/pn[:,None],radial)>=.9))
                        if outward:
                            record.update(type='circle',recommended_method='circular',reason=circle['kind'])
                        else:
                            record.update(type='side_surface',recommended_method=DEFAULT_SURFACE,
                                          reason='Round feature not confirmed as an outward flange; default Curved Surface')
                    else:
                        net=cross[ids].sum(axis=0);coherence=float(np.linalg.norm(net)/norms[ids].sum())
                        normal=net/max(float(np.linalg.norm(net)),1e-30)
                        kind,method=_surface_method(normal,coherence,vertical)
                        record.update(type=kind,recommended_method=method,normal_local=normal.tolist(),normal_coherence=coherence,
                                      reason='Default Curved Surface')
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                record.update(type='side_surface',recommended_method=DEFAULT_SURFACE,reason='Geometric fit inconclusive; default Curved Surface')
        records.append(record)
    from core.flange_back import rear_ids
    rear=rear_ids(v,f,labels,[r["patch_id"] for r in records if r["type"]=="circle"])
    for record in records:
        if record["patch_id"] in rear:
            record.update(type="side_surface",recommended_method=DEFAULT_SURFACE,
                          rear_flange=True,reason="Rear flange · Curved Surface")
    neighbors=geometry_patch_neighbors(v,f,labels)
    attach_small_circular_holes(records,neighbors,sprayer_diameter_mm)
    for r in records:
        _automatic_method_fallback(r)
    assignments=automatic_painting_groups(records,neighbors)
    for r in records:
        r['group_id']=assignments[r['patch_id']]
    return dict(patches=records,counts=dict(Counter(r['type'] for r in records)),world_vertical_local=vertical.tolist(),
                neighbors={str(pid):sorted(adj) for pid,adj in neighbors.items()},
                group_count=len({gid for gid in assignments.values() if gid > 0}),sprayer_diameter_mm=sprayer_diameter_mm,scope='GEOMETRY_SUGGESTIONS_ONLY')


def recommended_methods(catalogue,world_vertical):
    """Return F6 method choices, defaulting generic patches to Curved Surface."""
    vertical=_vertical(world_vertical);result={}
    for r in catalogue.get('patches',[]):
        if r.get('attached_to') is not None:continue
        if r.get('type')=='invalid':continue
        method=r.get('recommended_method') or DEFAULT_SURFACE
        # Special bore/flange recognition is intrinsic; all other surfaces use Curved Surface.
        if r.get('type') in ('surface','side_surface') and 'normal_local' in r:
            _,method=_surface_method(r['normal_local'],r['normal_coherence'],vertical)
        if method is not None:result[int(r['patch_id'])]=method
    return result


def face_type_colors(labels,catalogue):
    """One RGB per unchanged original face, using Curved Surface as the safe fallback."""
    labels=np.asarray(labels,int)
    fallback=TYPES['side_surface'][1]
    colors={int(r['patch_id']):TYPES.get(r['type'],TYPES['side_surface'])[1] for r in catalogue.get('patches',[])}
    unique,inverse=np.unique(labels,return_inverse=True)
    palette=np.empty((len(unique),3),np.uint8)
    for j,k in enumerate(unique):
        if int(k)<0:
            palette[j]=[101,108,115]
            continue
        h=colors.get(int(k),fallback);palette[j]=[int(h[i:i+2],16) for i in (1,3,5)]
    return palette[inverse]


# This is selection metadata, never a path/collision validation.
METHOD_TYPES={
    'flange':'circle','flange_side':'circle','large_opening':'surface',
    'hole':'hole','internal_circular':'hole','internal_helical':'hole',
    'circular':'circle','circle':'circle',
    'side_surface':'side_surface','visible_side':'side_surface',
    'surface':'side_surface','contour':'side_surface','auto':'side_surface',
}


def geometry_patch_neighbors(vertices,faces,labels):
    """Shared manifold edges on exact-coordinate welded topology, without changing CAD."""
    _,inverse=np.unique(np.asarray(vertices),axis=0,return_inverse=True)
    f=inverse.reshape(-1)[np.asarray(faces,int)]
    labels=np.asarray(labels,int)
    edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    owners=np.tile(labels,3)
    unique,idx,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(idx.reshape(-1),kind='stable')
    starts=np.r_[0,np.cumsum(count)[:-1]]
    result=defaultdict(set)
    for i in np.flatnonzero((count==2)&(unique[:,0]!=unique[:,1])):
        a,b=map(int,owners[order[starts[i]:starts[i]+2]])
        if a>=0 and b>=0 and a!=b:
            result[a].add(b);result[b].add(a)
    return dict(result)


def attach_small_circular_holes(records, neighbors, sprayer_diameter_mm):
    """An undersized verified bore is a member, not an insertion target.

    Only shared CAD edges qualify. Prefer a planar circular rim; a through-hole
    must not glue two otherwise separate circular components together.
    The original recognition is retained for a different sprayer profile.
    """
    by_id={int(r['patch_id']):r for r in records}
    for r in records:
        source=r.pop('bore_source',None)
        if source is not None:
            r.update(source)
        r.pop('attached_to',None)
    if sprayer_diameter_mm is None:return
    threshold=float(sprayer_diameter_mm)
    if not np.isfinite(threshold) or threshold<=0:return
    for r in records:
        diameter=r.get('diameter_mm')
        if r['type']!='hole' or diameter is None or not 0<float(diameter)<threshold-1e-8:
            continue
        parents=[int(p) for p in neighbors.get(r['patch_id'],())
                 if p in by_id and by_id[p]['type']=='circle' and
                 by_id[p].get('attached_to') is None and by_id[p].get('recommended_method')=='circular']
        if not parents:continue
        parent=min(parents,key=lambda p:(by_id[p]['reason']!='planar_circle',p))
        r['bore_source']={k:r[k] for k in ('type','recommended_method','reason')}
        r.update(type='circle',recommended_method='circular',attached_to=parent,
                 reason=f"Small hole Ø{diameter:.2f} mm < gun Ø{threshold:.2f} mm; included with Surface {parent}; no independent bore path")


def independent_painting_targets(labels, allowed, catalogue):
    """Exclude attached bore walls from automatic target selection only."""
    attached=[r['patch_id'] for r in catalogue.get('patches',[]) if r.get('attached_to') is not None]
    return np.asarray(allowed,bool) & ~np.isin(labels,attached)


def automatic_painting_groups(records,neighbors=None):
    """Assign one stable Group ID per surface type, independent of adjacency."""
    by_id = {int(record["patch_id"]): record for record in records}
    assignments = {
        patch_id: SURFACE_TYPE_GROUP_IDS.get(record.get("type"), INVALID_GROUP_ID)
        for patch_id, record in by_id.items()
    }
    # A small bore attached to a flange inherits the flange's type group.
    for patch_id, record in by_id.items():
        parent = record.get("attached_to")
        if parent is not None and int(parent) in assignments:
            assignments[patch_id] = assignments[int(parent)]
    return assignments




def filter_painting_catalogue(catalogue, excluded_patch_ids):
    """Prune excluded Stage 1 fragments without repeating geometric recognition."""
    excluded = set(map(int, excluded_patch_ids))
    records = [
        dict(record)
        for record in catalogue.get("patches", [])
        if int(record["patch_id"]) not in excluded
    ]
    retained_ids = {int(record["patch_id"]) for record in records}
    for record in records:
        parent = record.get("attached_to")
        if parent is not None and int(parent) not in retained_ids:
            raise ValueError(
                f"Retained small-feature patch {record['patch_id']} lost its parent surface {parent}."
            )

    neighbors = {}
    for raw_id, adjacent in catalogue.get("neighbors", {}).items():
        patch_id = int(raw_id)
        if patch_id not in retained_ids:
            continue
        neighbors[str(patch_id)] = sorted(
            int(other) for other in adjacent if int(other) in retained_ids
        )
    neighbor_map = {
        int(patch_id): set(adjacent)
        for patch_id, adjacent in neighbors.items()
    }
    assignments = automatic_painting_groups(records, neighbor_map)
    for record in records:
        record["group_id"] = assignments[int(record["patch_id"])]

    return {
        **catalogue,
        "patches": records,
        "neighbors": neighbors,
        "counts": dict(Counter(record["type"] for record in records)),
        "group_count": len({gid for gid in assignments.values() if gid > 0}),
        "excluded_patch_ids": sorted(excluded),
    }


def effective_painting_catalogue(catalogue, world_vertical=None, overrides=None, *, sprayer_diameter_mm=None):
    """Apply surface edits and derive Group IDs exclusively from the four surface types.

    Legacy per-patch Group ID overrides are intentionally ignored. A type change
    automatically moves that patch to its type's fixed group. Robot ownership
    and per-face Paint / No Paint decisions remain independent.
    """
    overrides = overrides or {}
    vertical = _vertical(
        catalogue.get("world_vertical_local", [0., 0., 1.])
        if world_vertical is None else world_vertical
    )
    records = [dict(record) for record in catalogue.get("patches", [])]
    neighbors = {
        int(patch_id): adjacent
        for patch_id, adjacent in catalogue.get("neighbors", {}).items()
    }
    threshold = (
        catalogue.get("sprayer_diameter_mm")
        if sprayer_diameter_mm is None else sprayer_diameter_mm
    )
    attach_small_circular_holes(records, neighbors, threshold)

    for record in records:
        if record["type"] in ("surface", "side_surface") and "normal_local" in record:
            kind, method = _surface_method(
                record["normal_local"], record["normal_coherence"], vertical
            )
            record.update(type=kind, recommended_method=method)

    for record in records:
        if record.get("attached_to") is not None:
            continue
        edit = overrides.get(str(record["patch_id"]), {})
        # "group_id" is a legacy field and is no longer an editable override.
        if "method" in edit:
            method = edit["method"]
            if record["type"] != "invalid" and method is None:
                record.update(type="side_surface", recommended_method=DEFAULT_SURFACE)
            elif method in METHOD_TYPES and record["type"] != "invalid":
                record.update(type=METHOD_TYPES[method], recommended_method=method)

    for record in records:
        _automatic_method_fallback(record)

    by_id = {int(record["patch_id"]): record for record in records}
    for record in records:
        parent_id = record.get("attached_to")
        if parent_id is not None:
            parent = by_id[int(parent_id)]
            record.update(
                type=parent["type"],
                recommended_method=parent["recommended_method"],
            )

    assignments = automatic_painting_groups(records, neighbors)
    for record in records:
        record["group_id"] = assignments[int(record["patch_id"])]

    return {
        **catalogue,
        "sprayer_diameter_mm": threshold,
        "patches": records,
        "counts": dict(Counter(record["type"] for record in records)),
        "group_count": len({gid for gid in assignments.values() if gid > 0}),
        "world_vertical_local": vertical.tolist(),
    }


def mixed_painting_groups(assignments,methods):
    by_group=defaultdict(set)
    for pid,gid in assignments.items():
        by_group[int(gid)].add(METHOD_TYPES.get(methods.get(pid), 'side_surface'))
    return sorted(gid for gid,kinds in by_group.items() if len(kinds)>1)


# The central picker retains the geometry classification under its transient
# selection highlight. These are display-only colors, not approval flags.
SURFACE_BACKGROUND_ALPHA=41  # ~16% opacity, as in the original inspection view
SURFACE_EXCLUDED_RGB=(101,108,115)


def surface_picker_rgba(base_rgb, labels, focused=None, excluded=(), *, opaque_selection=False):
    """Focus original surfaces; assignment mode uses opaque contrast instead of fading CAD."""
    base=np.asarray(base_rgb,dtype=np.uint8)
    labels=np.asarray(labels)
    if base.shape!=(len(labels),3):
        raise ValueError("Surface selection colors must match the original face count")
    result=np.empty((len(labels),4),np.uint8)
    result[:,:3]=base
    result[:,3]=255
    excluded=tuple(excluded)
    if excluded:
        result[np.isin(labels,excluded),:3]=SURFACE_EXCLUDED_RGB
    if focused is not None:
        mask=labels==focused if np.isscalar(focused) else np.isin(labels,tuple(focused))
        if mask.any():
            if opaque_selection:
                # Highlight selected cells without obscuring any other surface.
                # White/shared areas are darkened; darker areas are brightened.
                selected=result[mask,:3].astype(float)
                bright=selected.mean(axis=1,keepdims=True)>=200.
                result[mask,:3]=np.rint(np.where(bright,selected*.65,selected*.45+255*.55)).astype(np.uint8)
            else:
                result[~mask,3]=SURFACE_BACKGROUND_ALPHA
    return result


def surface_click_patch(labels,cell_id):
    """Map a picker cell ID to its original surface, rejecting invalid IDs."""
    if labels is None or not 0<=int(cell_id)<len(labels):
        return None
    patch=int(labels[int(cell_id)])
    return patch if patch>=0 else None

# Robot membership is independent of geometry classification and Group ID.
ROBOT_AREA_COLORS = {"robot1": "#4BA8FF", "robot2": "#2AC5A0", "robot3": "#F59E42"}
SHARED_AREA_COLORS = {
    ("robot1", "robot2"): "#34D9ED",
    ("robot1", "robot3"): "#B78AFF",
    ("robot2", "robot3"): "#C5D85A",
    ("robot1", "robot2", "robot3"): "#F0EFF6",
}


def assigned_robots(value):
    """Canonical membership, including legacy files containing one robot string."""
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (tuple, list, set, frozenset)):
        return ()
    return tuple(robot for robot in ROBOT_AREA_COLORS if robot in value)


def robot_area_color(value):
    robots = assigned_robots(value)
    if len(robots) == 1:
        return ROBOT_AREA_COLORS[robots[0]]
    return SHARED_AREA_COLORS.get(robots, "#848F9B")


# The same membership bits drive whole-patch and split-cell display.
ROBOT_BITS = {name: 1 << i for i, name in enumerate(ROBOT_AREA_COLORS)}
ROBOT_PALETTE = np.array([
    list(bytes.fromhex(robot_area_color([r for r, bit in ROBOT_BITS.items() if code & bit])[1:]))
    for code in range(1 << len(ROBOT_BITS))
], dtype=np.uint8)
ROBOT_PALETTE.setflags(write=False)


def robot_area_colors(labels, assignments):
    labels = np.asarray(labels)
    bits = np.zeros(len(labels), dtype=np.uint8)
    by_membership = defaultdict(list)
    for pid, value in assignments.items():
        code = sum(ROBOT_BITS[r] for r in assigned_robots(value))
        by_membership[code].append(int(pid))
    for code, ids in by_membership.items():
        bits[np.isin(labels, ids)] = code
    return ROBOT_PALETTE[bits]


def patch_view_colors(base, labels, focused, excluded, owners, visible_ids):
    """Return cell RGBA and contour opacity without changing CAD picking indices."""
    if owners is None:
        return surface_picker_rgba(base, labels, focused, excluded), .16 if focused is not None else .92

    rgba = surface_picker_rgba(robot_area_colors(labels, owners), labels, excluded=excluded)
    # An empty match set means the whole product is context. None clears the filter.
    matching = None
    if visible_ids is not None:
        matching = np.isin(labels, tuple(visible_ids))
        # Neutral context prevents overlapping translucent walls from adding
        # other robots' colors to the active robot's surfaces.
        rgba[~matching] = (117, 134, 149, 20)
    if focused is not None:
        selected = np.isin(labels, focused if np.isscalar(focused) else tuple(focused))
        if matching is not None:
            selected &= matching
        if selected.any():
            # In assignment mode focus dims the context, never the ownership RGB.
            rgba[~selected] = (117, 134, 149, 20)
            return rgba, .14
    return rgba, .14 if matching is not None else .92


def robot_painting_mask(labels, allowed, assignments, robot):
    """Allow shared targets; never remove the complete CAD collision mesh."""
    labels, allowed = np.asarray(labels), np.asarray(allowed, dtype=bool)
    if labels.shape != allowed.shape or robot not in ROBOT_AREA_COLORS:
        raise ValueError("Invalid robot painting area context.")
    return allowed & np.isin(labels, [int(p) for p, members in assignments.items()
                                      if robot in assigned_robots(members)])


def surface_ownership(catalogue):
    """Use the displayed F6 method, never a face normal or a numeric group ID."""
    sides, whole = set(), set()
    for record in catalogue.get("patches", ()):
        pid = int(record["patch_id"])
        kind = record.get("surface_type")
        if record.get("attached_to") is not None:
            # Old catalogues may carry only linkage, without a classified method.
            if kind is not None or record.get("type") is not None:
                whole.add(pid)
        elif kind in ("visible_side", "rear_flange") or (kind is None and record.get("type") == "side_surface"):
            sides.add(pid)
        elif kind in ("flange", "hole", "large_opening") or record.get("type") in ("circle", "hole", "surface"):
            whole.add(pid)
    return sides, whole


def _linked_surfaces(selected, catalogue):
    """Include the parent and all siblings regardless of catalogue order."""
    links = defaultdict(set)
    for patch in catalogue.get("patches", ()):
        if patch.get("attached_to") is None:
            continue
        child, parent = int(patch["patch_id"]), int(patch["attached_to"])
        links[parent].add(child)
        links[child].add(parent)
    result = set(map(int, selected))
    pending = list(result)
    while pending:
        new = links[pending.pop()] - result
        result.update(new)
        pending.extend(new)
    return result


def assign_robot_area(assignments, selected, eligible, catalogue, robot, *, remove=False):
    """Transfer whole features or edit one membership on a shareable surface."""
    if robot is not None and robot not in ROBOT_AREA_COLORS:
        raise ValueError("Unknown painting robot.")
    eligible = set(map(int, eligible))
    selected = _linked_surfaces(selected, catalogue) & eligible
    updated = {int(p): assigned_robots(members) for p, members in assignments.items()
               if int(p) in eligible and assigned_robots(members)}
    _, whole = surface_ownership(catalogue)
    for pid in selected:
        if robot is None:
            updated.pop(pid, None)
        elif remove:
            remaining = tuple(r for r in updated.get(pid, ()) if r != robot)
            if remaining:
                updated[pid] = remaining
            else:
                updated.pop(pid, None)
        elif pid in whole:
            updated[pid] = (robot,)
        else:
            updated[pid] = assigned_robots(updated.get(pid, ()) + (robot,))
    return updated, selected


def complete_nearest_painting_areas(vertices, faces, labels, eligible, assignments, catalogue):
    """Fill missing approved patches from the nearest original assigned CAD patch.

    Compare sampled surface points (vertices and triangle centroids); use
    centroid distance and patch ID as deterministic tie-breaks. Never use
    newly assigned patches as seeds, and preserve all existing shared owners.
    """
    from scipy.spatial import cKDTree
    eligible = set(map(int, eligible))
    updated = {int(p): assigned_robots(r) for p,r in assignments.items()
               if int(p) in eligible and assigned_robots(r)}
    missing = eligible - updated.keys()
    if not missing or not updated:
        return updated, set()
    vertices, faces, labels = np.asarray(vertices,float), np.asarray(faces,int), np.asarray(labels,int)
    if labels.shape != (len(faces),):
        raise ValueError("Painting patch labels must match the CAD triangles.")
    # Index samples once per patch; actual boundary samples work better than
    # center-only distance on long or curved CAD faces.
    points, centers = {}, {}
    for pid in sorted(eligible):
        cells = faces[labels == pid]
        if not len(cells):
            raise ValueError(f"No CAD triangles for eligible Surface {pid}.")
        triangles = vertices[cells]
        centroids = triangles.mean(axis=1)
        points[pid] = np.concatenate((vertices[np.unique(cells)], centroids))
        weights = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]),axis=1)
        centers[pid] = np.average(centroids,axis=0,weights=weights) if weights.sum()>0 else centroids.mean(axis=0)
    seeds = sorted(updated)
    trees = {pid:cKDTree(points[pid]) for pid in seeds}
    def nearest(pid):
        # A shared edge gives zero distance; among touching seeds choose
        # the one with the closer area-weighted surface center.
        return min(seeds,key=lambda seed:(
            float(trees[seed].query(points[pid],k=1)[0].min()),
            float(np.linalg.norm(centers[pid]-centers[seed])),seed))
    linked = {int(r["patch_id"]):int(r["attached_to"]) for r in catalogue.get("patches",[])
              if r.get("attached_to") is not None}
    # Keep a small-bore member with its flange when the latter is eligible.
    for pid in sorted(missing):
        if pid in linked and linked[pid] in eligible:
            continue
        children = [c for c,parent in linked.items() if parent==pid and c in updated and c in seeds]
        updated[pid] = updated[min(children)] if children else updated[nearest(pid)]
    for pid in sorted(missing):
        if pid not in updated:
            parent=linked.get(pid)
            updated[pid] = updated[parent] if parent in updated else updated[nearest(pid)]
    return updated, set(missing)


def route_exclusion_rgb(rgb, excluded_mask):
    """Direct opaque color on the original triangle IDs, not an offset overlay."""
    colors = np.asarray(rgb,dtype=np.uint8).copy()
    if excluded_mask is not None:
        mask = np.asarray(excluded_mask,dtype=bool)
        if mask.shape == (len(colors),):
            colors[mask] = (255,48,48)
    return colors


def painting_area_counts(eligible, assignments):
    """Count unique assigned surfaces separately from overlapping robot memberships."""
    eligible = set(eligible)
    members = [assigned_robots(assignments.get(p)) for p in eligible]
    return dict(assigned=sum(bool(r) for r in members),
                overlap=sum(len(r)>1 for r in members),
                unassigned=sum(not r for r in members),
                per_robot={robot:sum(robot in r for r in members) for robot in ROBOT_AREA_COLORS})


def painting_area_fingerprint(vertices, faces, labels, unit):
    """Never reuse surface ownership against a differently indexed mesh."""
    import hashlib
    digest = hashlib.sha256(str(unit).encode("utf-8"))
    for data, dtype in ((vertices, "<f8"), (faces, "<i8"), (labels, "<i8")):
        array = np.ascontiguousarray(data, dtype=dtype)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()
