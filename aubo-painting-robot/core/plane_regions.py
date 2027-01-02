"""Half-space selections in original CAD units. Never mutate the source mesh."""
import numpy as np
from core.painting_geometry import (ROBOT_BITS, ROBOT_PALETTE,
                                    SURFACE_EXCLUDED_RGB, assign_robot_area, assigned_robots)


def plane_equation(axis, sign, width_mm, mm_per_unit):
    """Positive distance is inside. Each side receives half the total overlap."""
    if not np.isfinite([width_mm, mm_per_unit]).all() or width_mm < 0 or mm_per_unit <= 0:
        raise ValueError("Invalid overlap width or CAD units")
    # Picking and planning already use product-local coordinates.
    normal = np.zeros(3)
    normal[axis] = sign
    return (*map(float, normal), float(width_mm / (2 * mm_per_unit)))


def distance(vertices, plane):
    return vertices @ plane[:3] + plane[3]


def refine(vertices, faces, planes, *, splittable=None):
    """Split crossing triangles, sharing edge vertices. Retain both halves and parent IDs."""
    v, f = np.asarray(vertices, float), np.asarray(faces, int)
    parents = np.arange(len(f))
    for plane in sorted(set(planes)):
        d = distance(v, plane)
        d[np.abs(d) < 1e-9] = 0
        df = d[f]
        crossing = (df.min(axis=1) < 0) & (df.max(axis=1) > 0)
        if splittable is not None:
            crossing &= splittable[parents]
        if not crossing.any():
            continue
        edges, points, extra, ids = {}, [], [], []
        for idx in np.flatnonzero(crossing):
            pos, neg = [], []
            for a, b in zip(f[idx], f[idx, [1, 2, 0]]):
                if d[a] >= 0:
                    pos.append(a)
                if d[a] <= 0:
                    neg.append(a)
                if d[a] * d[b] < 0:
                    edge = (min(a, b), max(a, b))
                    if edge not in edges:
                        edges[edge] = len(v) + len(points)
                        points.append(v[a] + (v[b]-v[a]) * (d[a]/(d[a]-d[b])))
                    pos.append(edges[edge])
                    neg.append(edges[edge])
            for polygon in (pos, neg):
                for k in range(1, len(polygon)-1):
                    extra.append((polygon[0], polygon[k], polygon[k+1]))
                    ids.append(parents[idx])
        v = np.vstack((v, points))
        f = np.vstack((f[~crossing], extra))
        parents = np.r_[parents[~crossing], ids]
    return v, f, parents


def reconcile(catalogue, owners, rules):
    """Drop obsolete cuts. Never guess the owner of a previously shared whole feature."""
    from core.painting_geometry import surface_ownership
    sides, whole = surface_ownership(catalogue)
    result = owners.copy()
    conflicts = set()
    groups = {}
    for record in catalogue.get("patches", ()):
        pid = int(record["patch_id"])
        if pid in whole:
            parent = record.get("attached_to")
            groups.setdefault(int(parent) if parent is not None and int(parent) in whole else pid,
                              set()).add(pid)
    for members in groups.values():
        robots = {r for pid in members for r in assigned_robots(owners.get(pid))}
        if len(robots) > 1:
            for pid in members.intersection(owners):
                result.pop(pid)
                conflicts.add(pid)
    return result, {pid:g for pid,g in rules.items() if pid in sides and pid in result}, conflicts


def restore(raw, owners):
    rules = {}
    for key, members in raw.items():
        pid = int(key)
        for robot, sequence in members.items():
            if robot not in assigned_robots(owners.get(pid)):
                continue
            steps = []
            for step in sequence:
                add, *plane = step
                if (type(add) is not bool or len(plane) != 4 or not np.isfinite(plane).all()
                        or not np.isclose(np.linalg.norm(plane[:3]), 1.0)):
                    raise ValueError("Invalid saved plane selection")
                steps.append((add, *plane))
            if not steps:
                raise ValueError("Missing saved plane selection")
            rules.setdefault(pid, {})[robot] = steps
    return rules


def planes(rules):
    return {step[1:] for group in rules.values() for steps in group.values() for step in steps}


def evaluate(points, steps):
    # First subtraction starts from a whole surface. First addition starts empty.
    mask = np.full(len(points), not steps[0][0])
    for step in steps:
        mask[distance(points, step[1:]) >= -1e-9] = step[0]
    return mask


def restrict(mask, vertices, faces, labels, rules, robot, *, whole_cells=False):
    """Original-cell tools may only use cells wholly within the assigned portion."""
    out = mask.copy()
    for pid, group in rules.items():
        if robot not in group:
            continue
        ids = np.flatnonzero(out & (labels == pid))
        if not len(ids):
            continue
        steps = group[robot]
        if whole_cells:
            # Test every subdivided fragment, including exclusion bands inside a cell.
            v, f, parent = refine(vertices, faces[ids], [s[1:] for s in steps])
            good = evaluate(v[f].mean(axis=1), steps)
            out[ids[parent[~good]]] = False
        else:
            out[ids] = evaluate(vertices[faces[ids]].mean(axis=1), steps)
    return out


def edit(vertices, faces, labels, owners, rules, ids, robot, remove, plane):
    """An edit affects only the active half-space. Preserve other assignments."""
    result = owners.copy()
    updated = restore(rules, owners)
    changed = set()
    for pid in ids:
        members = set(assigned_robots(owners.get(pid)))
        group = updated.get(pid, {})
        targets = [robot] if robot else list(members)
        for key in targets:
            add = bool(robot and not remove)
            if plane is None:
                group.pop(key, None)
                (members.add if add else members.discard)(key)
                changed.add(pid)
                continue
            if not add and key not in members:
                continue
            steps = group.get(key, [])
            # Explicitly assigning a plane to a previously whole surface narrows it.
            sequence = steps + [(add, *plane)]
            v, f, _ = refine(vertices, faces[labels == pid], [s[1:] for s in sequence])
            points = v[f].mean(axis=1)
            if not np.any(distance(points, plane) >= -1e-9):
                continue
            changed.add(pid)
            covered = evaluate(points, sequence)
            if covered.any():
                members.add(key)
            else:
                members.discard(key)
            if covered.all() or not covered.any():
                group.pop(key, None)
            elif not steps or steps[-1] != sequence[-1]:
                group[key] = sequence
        if members:
            result[pid] = assigned_robots(members)
        else:
            result.pop(pid, None)
        if group:
            updated[pid] = group
        else:
            updated.pop(pid, None)
    return result, updated, changed


def assign_regions(owners, rules, selected, eligible, catalogue, robot, *,
                   remove, plane, sides, mesh, labels):
    """Return a consistent ownership and plane-rule snapshot without changing the inputs."""
    updated, changed = assign_robot_area(owners, selected, eligible, catalogue, robot, remove=remove)
    scoped = changed & sides
    if remove and plane is None:
        # Whole-surface removal also drops this robot's cuts on linked features.
        return updated, restore(rules, updated), changed
    if not scoped or (plane is None and not rules):
        return updated, rules, changed

    partial, rules, affected = edit(
        np.asarray(mesh.vertices), np.asarray(mesh.faces), np.asarray(labels),
        owners, rules, scoped, robot, remove, plane)
    for pid in scoped:
        if pid in partial:
            updated[pid] = partial[pid]
        else:
            updated.pop(pid, None)
    return updated, rules, (changed - scoped) | affected


def display_regions(mesh, labels, owners, rules, focus, plane, visible, scope, excluded, side_ids=None):
    """Compute a non-pickable opaque subset over the original selectable CAD."""
    side = (np.ones(len(labels), bool) if side_ids is None
            else np.isin(labels, list(side_ids)))
    cuts = planes(rules)
    if focus is not None and plane is not None:
        cuts.add(plane)
    v, f, parent = refine(mesh.vertices, mesh.faces, cuts, splittable=side)
    ids = np.asarray(labels)[parent]
    mask = np.ones(len(f), bool) if visible is None else np.isin(ids, list(visible))
    bits = np.zeros(len(f), np.uint8)
    for robot, bit in ROBOT_BITS.items():
        own = np.isin(ids, [pid for pid, who in owners.items() if robot in assigned_robots(who)])
        bits[restrict(own, v, f, ids, rules, robot)] |= bit
    if scope in ROBOT_BITS:
        mask &= (bits & ROBOT_BITS[scope]) != 0
    elif scope == 'shared':
        mask &= (bits & (bits-1)) != 0
    elif scope == 'unassigned':
        mask &= bits == 0
    if focus is not None:
        mask &= np.isin(ids, focus if np.isscalar(focus) else list(focus))
        if plane is not None:
            mask &= ~side[parent] | (distance(v[f].mean(axis=1), plane) >= -1e-9)
    # Focus and filtering decide visibility only. Keep the ownership of each
    # refined cell visible, including unassigned portions of a split patch.
    rgb = ROBOT_PALETTE[bits]
    rgb[np.isin(ids, list(excluded))] = SURFACE_EXCLUDED_RGB
    return v, f, parent, mask, rgb


def incomplete(mesh, labels, rules, owners):
    """A partly assigned surface must still appear under Unassigned."""
    pending = set()
    labels = np.asarray(labels)
    for pid, group in rules.items():
        members = assigned_robots(owners.get(pid))
        if any(robot not in group for robot in members):
            continue
        if len(members) < 2:
            pending.add(pid)
            continue
        v, f, _ = refine(mesh.vertices, np.asarray(mesh.faces)[labels == pid], planes({pid: group}))
        points = v[f].mean(axis=1)
        if not np.logical_or.reduce([evaluate(points, group[r]) for r in members]).all():
            pending.add(pid)
    return pending


def recording_mesh(source, vertices, faces, parent):
    """Keep planner cell order and CAD units, including STEP surface coordinates."""
    if len(faces) == len(source.faces):
        return source
    import trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
                           metadata=dict(getattr(source, "metadata", {})))
    context = getattr(source, "_step_brep_context", None)
    if context is None:
        return mesh

    # Reuse the live Open CASCADE objects. Only child triangles need new UVs.
    ids = np.asarray(context["triangle_face_ids"])[parent]
    uv = np.asarray(context["triangle_uvs"], float)[parent]
    valid = np.asarray(context["triangle_uv_valid"], bool)[parent]
    original = np.asarray(source.faces)[parent]
    changed = np.flatnonzero(valid & np.any(faces != original, axis=1))
    if len(changed):
        a, b, c = vertices[original[changed]].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        norm2 = np.einsum("ij,ij->i", normal, normal)
        good = norm2 > 0
        valid[changed[~good]] = False
        # Project each new corner onto the two original triangle axes.
        offset = vertices[faces[changed]] - a[:, None, :]
        dual = normal / np.where(good, norm2, 1)[:, None]
        u = np.einsum("ijk,ik->ij", offset, np.cross(c-a, dual))
        v = np.einsum("ijk,ik->ij", offset, np.cross(dual, b-a))
        uv[changed] = np.stack((1-u-v, u, v), axis=-1) @ uv[changed]
    mesh.metadata["triangle_face_ids"] = ids
    mesh._step_brep_context = dict(context, triangle_face_ids=ids,
                                   triangle_uvs=uv, triangle_uv_valid=valid)
    return mesh
