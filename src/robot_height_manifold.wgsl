// Clip box and convex support vertices to the height field's actual triangles.
fn robot_height_vertex_witness(field: RobotHeightField, vertex: vec3<f32>) -> GeometryContact {
    let position = transpose(field.orientation) * (vertex - field.origin);
    let grid = position.xz / field.spacing;
    let limit = vec2<f32>(f32(field.cols - 1u), f32(field.rows - 1u));
    if (any(grid < vec2<f32>(0.0)) || any(grid > limit)) { return robot_no_contact(); }
    let cell = min(vec2<u32>(floor(grid)), vec2<u32>(field.cols - 2u, field.rows - 2u));
    let fraction = grid - vec2<f32>(cell);
    let v01 = robot_height_vertex(field, cell.x, cell.y + 1u);
    let v10 = robot_height_vertex(field, cell.x + 1u, cell.y);
    var a = robot_height_vertex(field, cell.x, cell.y);
    var b = v01;
    var c = v10;
    if (fraction.x + fraction.y > 1.0) {
        a = v10;
        b = v01;
        c = robot_height_vertex(field, cell.x + 1u, cell.y + 1u);
    }
    let up = normalize(cross(b - a, c - a));
    let gap = dot(up, position - a);
    let outward = field.orientation * up;
    return GeometryContact(vertex - outward * (0.5 * gap), -outward, gap, true);
}

fn robot_height_support_vertex(collider: ColliderRecord, shape: RobotGeometry, index: u32) -> vec3<f32> {
    if (shape.kind == 4u) { return robot_convex_vertex(collider, shape, index); }
    let corner = vec3<f32>(select(-1.0, 1.0, (index & 1u) != 0u),
        select(-1.0, 1.0, (index & 2u) != 0u), select(-1.0, 1.0, (index & 4u) != 0u));
    // Put the ordinary vector first so Metal does not propagate the packed
    // type of the struct member into the matrix multiply.
    return shape.center + shape.orientation * (corner * shape.extents);
}

// A terrain peak can lie beneath a hull face although no hull vertex lies over
// that terrain cell.  Test terrain vertices in the hull's local XZ window by
// clipping their vertical line against every outward hull half-space.
fn robot_height_convex_reverse_witness(collider: ColliderRecord, hull: RobotGeometry,
    field: RobotHeightField, margin: f32) -> GeometryContact {
    var minimum = vec2<f32>(1.0e30);
    var maximum = vec2<f32>(-1.0e30);
    for (var i = 0u; i < robot_convex_vertices(collider); i = i + 1u) {
        let local = transpose(field.orientation) * (robot_convex_vertex(collider, hull, i) - field.origin);
        minimum = min(minimum, local.xz);
        maximum = max(maximum, local.xz);
    }
    let first = max(vec2<i32>(ceil(minimum / field.spacing - vec2<f32>(1.0e-5))), vec2<i32>(0));
    let last = min(vec2<i32>(floor(maximum / field.spacing + vec2<f32>(1.0e-5))), vec2<i32>(i32(field.cols - 1u), i32(field.rows - 1u)));
    if (any(last < first) || any(last - first > vec2<i32>(i32(ROBOT_HEIGHT_MAX_CELLS_PER_AXIS)))) { return robot_no_contact(); }
    let up = field.orientation[1];
    var best = robot_no_contact();
    for (var z = u32(first.y); z <= u32(last.y); z = z + 1u) {
        for (var x = u32(first.x); x <= u32(last.x); x = x + 1u) {
            let q = robot_height_world_vertex(field, x, z);
            var low = -1.0e30;
            var high = 1.0e30;
            var inside = true;
            for (var face_index = 0u; face_index < robot_convex_faces(collider); face_index = face_index + 1u) {
                let face = robot_convex_face(collider, face_index);
                let normal = hull.orientation * face.center_radius.xyz;
                let point = robot_convex_vertex(collider, hull, face.ids.x);
                let distance = dot(normal, q - point);
                let slope = dot(normal, up);
                if (abs(slope) <= ROBOT_EPSILON) {
                    if (distance > 0.0) { inside = false; break; }
                } else {
                    let t = -distance / slope;
                    if (slope > 0.0) { high = min(high, t); }
                    else { low = max(low, t); }
                    if (low > high) { inside = false; break; }
                }
            }
            if (inside && low <= margin && (!best.valid || low < best.gap)) {
                best = GeometryContact(q + up * (0.5 * low), -up, low, true);
            }
        }
    }
    return best;
}

fn robot_height_manifold(collider: ColliderRecord, shape: RobotGeometry, terrain: ColliderRecord,
    reach: f32, margin: f32) -> GeometryManifold {
    if (shape.kind != 1u && shape.kind != 4u) {
        return manifold_single(robot_height_contact(shape, terrain, reach));
    }
    let field = robot_heightfield(terrain);
    if (!robot_height_valid(field)) { return manifold_empty(); }
    var deepest = robot_no_contact();
    if (shape.kind == 1u) { deepest = robot_height_contact(shape, terrain, reach); }
    var reverse = robot_no_contact();
    if (shape.kind == 4u) { reverse = robot_height_convex_reverse_witness(collider, shape, field, margin); }
    if (reverse.valid && (!deepest.valid || reverse.gap < deepest.gap)) { deepest = reverse; }
    let count = select(8u, u32(collider.half_friction.x), shape.kind == 4u);
    var manifold = manifold_empty();
    // Keep the deepest vertex first, then spread retained points over the
    // support patch by their nearest distance to the already selected points.
    // One bit per cooked hull vertex (up to 512).
    var used: array<u32, 16>;
    for (var output = 0u; output < 8u; output += 1u) {
        var best = robot_no_contact();
        var score = -1.0e30;
        var best_index = 0u;
        for (var i = 0u; i < count; i += 1u) {
            if ((used[i / 32u] & (1u << (i % 32u))) != 0u) { continue; }
            let candidate = robot_height_vertex_witness(field, robot_height_support_vertex(collider, shape, i));
            if (!candidate.valid) { continue; }
            if (!deepest.valid || candidate.gap < deepest.gap) { deepest = candidate; }
            if (candidate.gap > margin) { continue; }
            var rank = -candidate.gap;
            if (manifold.count > 0u) {
                rank = robot_manifold_distance_squared(&manifold, candidate.point);
                if (rank < 1.0e-10) { continue; }
            }
            if (rank > score) { score = rank; best = candidate; best_index = i; }
        }
        if (output == 0u && reverse.valid && (!best.valid || reverse.gap + 1.0e-5 < best.gap)) {
            robot_manifold_add(&manifold, reverse);
            continue;
        }
        if (!best.valid) { break; }
        used[best_index / 32u] |= 1u << (best_index % 32u);
        robot_manifold_add(&manifold, best);
    }
    if (manifold.count == 0u) { return manifold_single(deepest); }
    return manifold;
}
