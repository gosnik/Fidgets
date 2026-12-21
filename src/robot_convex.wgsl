// Convex collider stream: vertices, then triangular faces, then edges. ids.w
// is an absolute record index into robot_colliders.
fn robot_convex_vertices(c: ColliderRecord) -> u32 { return u32(c.half_friction.x); }
fn robot_convex_faces(c: ColliderRecord) -> u32 { return u32(c.half_friction.y); }
fn robot_convex_edges(c: ColliderRecord) -> u32 { return u32(c.half_friction.z); }

fn robot_convex_vertex(c: ColliderRecord, g: RobotGeometry, i: u32) -> vec3<f32> {
    return g.center + g.orientation * robot_colliders[c.ids.w + i].center_radius.xyz;
}
fn robot_convex_face(c: ColliderRecord, i: u32) -> ColliderRecord {
    return robot_colliders[c.ids.w + robot_convex_vertices(c) + i];
}
fn robot_convex_edge(c: ColliderRecord, i: u32) -> ColliderRecord {
    return robot_colliders[c.ids.w + robot_convex_vertices(c) + robot_convex_faces(c) + i];
}
fn robot_convex_support(c: ColliderRecord, g: RobotGeometry, direction: vec3<f32>) -> vec3<f32> {
    var result = g.center;
    var best = -1.0e30;
    for (var i = 0u; i < robot_convex_vertices(c); i = i + 1u) {
        let point = robot_convex_vertex(c, g, i);
        let projection = dot(point, direction);
        if (projection > best) { best = projection; result = point; }
    }
    return result;
}
fn robot_capsule_support(capsule: RobotGeometry, direction: vec3<f32>) -> vec3<f32> {
    let axis = capsule.orientation[1];
    let end = select(-capsule.half_length, capsule.half_length, dot(axis, direction) >= 0.0);
    return capsule.center + axis * end + robot_normalize_or(direction, axis) * capsule.radius;
}

fn robot_convex_ray(c: ColliderRecord, g: RobotGeometry, origin: vec3<f32>, direction: vec3<f32>, max_distance: f32) -> vec4<f32> {
    var enter = -1.0e30;
    var exit = 1.0e30;
    var enter_normal = vec3<f32>(0.0, 1.0, 0.0);
    var exit_normal = enter_normal;
    for (var i = 0u; i < robot_convex_faces(c); i = i + 1u) {
        let face = robot_convex_face(c, i);
        let normal = robot_normalize_or(g.orientation * face.center_radius.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let offset = dot(normal, robot_convex_vertex(c, g, face.ids.x) - origin);
        let speed = dot(normal, direction);
        if (abs(speed) <= ROBOT_EPSILON) {
            if (offset < 0.0) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
        } else {
            let t = offset / speed;
            if (speed < 0.0) { if (t > enter) { enter = t; enter_normal = normal; } }
            else if (t < exit) { exit = t; exit_normal = normal; }
        }
        if (enter > exit) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    }
    if (enter >= 0.0 && enter <= max_distance) { return vec4<f32>(enter_normal, enter); }
    if (exit >= 0.0 && exit <= max_distance) { return vec4<f32>(exit_normal, exit); }
    return vec4<f32>(0.0, 0.0, 0.0, -1.0);
}

fn robot_convex_axis_direction(ca: ColliderRecord, a: RobotGeometry, cb: ColliderRecord, b: RobotGeometry, normal: vec3<f32>, best_gap: ptr<function, f32>, best_normal: ptr<function, vec3<f32>>) {
    let pa = robot_convex_support(ca, a, normal);
    var pb = b.center;
    if (b.kind == 4u) { pb = robot_convex_support(cb, b, -normal); }
    else if (b.kind == 1u) { pb = robot_box_support(b, -normal); }
    else if (b.kind == 0u) { pb = robot_capsule_support(b, -normal); }
    else { return; }
    let gap = dot(pb - pa, normal);
    if (gap > (*best_gap)) { *best_gap = gap; *best_normal = normal; }
}
fn robot_convex_axis(ca: ColliderRecord, a: RobotGeometry, cb: ColliderRecord, b: RobotGeometry, raw: vec3<f32>, best_gap: ptr<function, f32>, best_normal: ptr<function, vec3<f32>>) -> f32 {
    let squared = dot(raw, raw);
    if (squared <= 1.0e-16) { return -1.0e30; }
    let normal = raw * inverseSqrt(squared);
    // SAT needs both projected interval directions. Centre-based orientation is
    // wrong for asymmetric/off-centre hulls and can hide a separation.
    robot_convex_axis_direction(ca, a, cb, b, normal, best_gap, best_normal);
    robot_convex_axis_direction(ca, a, cb, b, -normal, best_gap, best_normal);
    return (*best_gap);
}

// Hull/capsule uses hull faces plus hull-edge × capsule-spine axes. Capsule
// support includes its radius, so these are true SAT separations.
fn robot_convex_pair_contact(ca: ColliderRecord, a: RobotGeometry, cb: ColliderRecord, b: RobotGeometry, margin: f32) -> GeometryContact {
    var best_gap = -1.0e30;
    var best_normal = robot_normalize_or(b.center - a.center, a.orientation[0]);
    for (var i = 0u; i < robot_convex_faces(ca); i = i + 1u) {
        if (robot_convex_axis(ca, a, cb, b, a.orientation * robot_convex_face(ca, i).center_radius.xyz, &best_gap, &best_normal) > margin) { break; }
    }
    if (b.kind == 4u) {
        for (var i = 0u; i < robot_convex_faces(cb); i = i + 1u) {
            if (robot_convex_axis(ca, a, cb, b, b.orientation * robot_convex_face(cb, i).center_radius.xyz, &best_gap, &best_normal) > margin) { break; }
        }
    } else if (b.kind == 1u) {
        for (var i = 0u; i < 3u; i = i + 1u) { if (robot_convex_axis(ca, a, cb, b, b.orientation[i], &best_gap, &best_normal) > margin) { break; } }
    }
    for (var i = 0u; i < robot_convex_edges(ca); i = i + 1u) {
        if (best_gap > margin) { break; }
        let edge = robot_convex_edge(ca, i);
        let av_raw = robot_convex_vertex(ca, a, edge.ids.y) - robot_convex_vertex(ca, a, edge.ids.x);
        let av_length2 = dot(av_raw, av_raw);
        if (av_length2 <= 1.0e-16) { continue; }
        let av = av_raw * inverseSqrt(av_length2);
        if (b.kind == 4u) {
            for (var j = 0u; j < robot_convex_edges(cb); j = j + 1u) {
                let other = robot_convex_edge(cb, j);
                let bv_raw = robot_convex_vertex(cb, b, other.ids.y) - robot_convex_vertex(cb, b, other.ids.x);
                let bv_length2 = dot(bv_raw, bv_raw);
                if (bv_length2 <= 1.0e-16) { continue; }
                let bv = bv_raw * inverseSqrt(bv_length2);
                if (robot_convex_axis(ca, a, cb, b, cross(av, bv), &best_gap, &best_normal) > margin) { break; }
            }
        } else if (b.kind == 1u) {
            for (var j = 0u; j < 3u; j = j + 1u) { if (robot_convex_axis(ca, a, cb, b, cross(av, b.orientation[j]), &best_gap, &best_normal) > margin) { break; } }
        } else if (b.kind == 0u) { robot_convex_axis(ca, a, cb, b, cross(av, b.orientation[1]), &best_gap, &best_normal); }
    }
    if (b.kind == 0u) {
        let ends = robot_capsule_ends(b);
        for (var i = 0u; i < robot_convex_vertices(ca); i = i + 1u) {
            let vertex = robot_convex_vertex(ca, a, i);
            let spine = ends[0] + (ends[1] - ends[0]) * clamp(dot(vertex - ends[0], ends[1] - ends[0]) / max(dot(ends[1] - ends[0], ends[1] - ends[0]), ROBOT_EPSILON), 0.0, 1.0);
            robot_convex_axis(ca, a, cb, b, spine - vertex, &best_gap, &best_normal);
        }
        for (var i = 0u; i < robot_convex_edges(ca); i = i + 1u) {
            let edge = robot_convex_edge(ca, i);
            let closest = robot_closest_segments(robot_convex_vertex(ca, a, edge.ids.x), robot_convex_vertex(ca, a, edge.ids.y), ends[0], ends[1]);
            robot_convex_axis(ca, a, cb, b, closest[1] - closest[0], &best_gap, &best_normal);
        }
    }
    let witness_a = robot_convex_support(ca, a, best_normal);
    var witness_b = b.center;
    if (b.kind == 4u) { witness_b = robot_convex_support(cb, b, -best_normal); }
    else if (b.kind == 1u) { witness_b = robot_box_support(b, -best_normal); }
    else { witness_b = robot_capsule_support(b, -best_normal); }
    return GeometryContact((witness_a + witness_b) * 0.5, best_normal, best_gap, true);
}

fn robot_convex_plane_manifold(c: ColliderRecord, hull: RobotGeometry, plane: RobotGeometry, margin: f32) -> GeometryManifold {
    let plane_normal = robot_plane_normal(plane);
    var result = manifold_empty();
    var used: array<u32, 16>;
    for (var output = 0u; output < 8u; output += 1u) {
        var best = robot_no_contact();
        var best_index = 0u;
        var rank = -1.0e30;
        for (var i = 0u; i < robot_convex_vertices(c); i += 1u) {
            if ((used[i / 32u] & (1u << (i % 32u))) != 0u) { continue; }
            let hull_point = robot_convex_vertex(c, hull, i);
            let gap = dot(plane_normal, hull_point - plane.center);
            if (gap > margin) { continue; }
            let point = hull_point - plane_normal * (0.5 * gap);
            let score = select(robot_manifold_distance_squared(&result, point), -gap, output == 0u);
            if (score > rank) {
                best = GeometryContact(point, -plane_normal, gap, true);
                rank = score;
                best_index = i;
            }
        }
        if (!best.valid || (output > 0u && rank < 1.0e-10)) { break; }
        used[best_index / 32u] |= 1u << (best_index % 32u);
        result.samples[output] = best;
        result.count += 1u;
    }
    return result;
}

// Project the hull's leading vertices onto the box face selected by the SAT
// normal.  Keeping the individual witness arms avoids a distant support corner
// turning a broad toe contact into an excessive angular correction.
fn robot_convex_box_manifold(c: ColliderRecord, hull: RobotGeometry, box: RobotGeometry, margin: f32) -> GeometryManifold {
    let axis_contact = robot_convex_pair_contact(c, hull, c, box, margin);
    if (!axis_contact.valid || axis_contact.gap > margin) { return manifold_empty(); }
    let normal = axis_contact.normal;
    let local_normal = transpose(box.orientation) * normal;
    var axis = 0u;
    if (abs(local_normal.y) > abs(local_normal[axis])) { axis = 1u; }
    if (abs(local_normal.z) > abs(local_normal[axis])) { axis = 2u; }
    let face_sign = select(1.0, -1.0, local_normal[axis] >= 0.0);
    let leading = dot(robot_convex_support(c, hull, normal), normal);
    var result = manifold_empty();
    for (var i = 0u; i < robot_convex_vertices(c) && result.count < 8u; i = i + 1u) {
        let hull_point = robot_convex_vertex(c, hull, i);
        if (dot(hull_point, normal) < leading - 0.01 - margin) { continue; }
        var local = clamp(transpose(box.orientation) * (hull_point - box.center), -box.extents, box.extents);
        local[axis] = face_sign * box.extents[axis];
        let box_point = box.center + box.orientation * local;
        let gap = dot(box_point - hull_point, normal);
        if (gap <= margin) {
            robot_manifold_add(&result, GeometryContact((hull_point + box_point) * 0.5, normal, gap, true));
        }
    }
    if (result.count == 0u) { return manifold_single(axis_contact); }
    return result;
}

fn robot_convex_first(ca: ColliderRecord, a: RobotGeometry, cb: ColliderRecord, b: RobotGeometry, margin: f32) -> GeometryManifold {
    if (!finite_scalar(margin) || margin < 0.0) { return manifold_empty(); }
    if (cb.ids.y == 2u) { return robot_convex_plane_manifold(ca, a, b, margin); }
    if (cb.ids.y == 1u) { return robot_convex_box_manifold(ca, a, b, margin); }
    if (cb.ids.y != 0u && cb.ids.y != 1u && cb.ids.y != 4u) { return manifold_empty(); }
    let contact = robot_convex_pair_contact(ca, a, cb, b, margin);
    if (!contact.valid || contact.gap > margin) { return manifold_empty(); }
    return manifold_single(contact);
}

fn robot_convex_manifold(ca: ColliderRecord, a: RobotGeometry, cb: ColliderRecord, b: RobotGeometry, margin: f32) -> GeometryManifold {
    if (ca.ids.y == 4u) { return robot_convex_first(ca, a, cb, b, margin); }
    if (cb.ids.y == 4u) { return manifold_flip(robot_convex_first(cb, b, ca, a, margin)); }
    return manifold_empty();
}
