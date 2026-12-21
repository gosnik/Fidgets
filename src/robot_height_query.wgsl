// Traverse XZ grid cells in ray order, using the same triangles as contacts.
fn height_triangle(origin: vec3<f32>, direction: vec3<f32>, limit: f32,
    a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> SurfaceHit {
    let edge_a = b - a;
    let edge_b = c - a;
    let normal = cross(edge_a, edge_b);
    let p = cross(direction, edge_b);
    let determinant = dot(edge_a, p);
    if (abs(determinant) < 1.0e-8 * length(normal)) { return surface_miss(); }
    let inverse = 1.0 / determinant;
    let relative = origin - a;
    let u = dot(relative, p) * inverse;
    let q = cross(relative, edge_a);
    let v = dot(direction, q) * inverse;
    if (u < -1.0e-6 || v < -1.0e-6 || u + v > 1.000001) { return surface_miss(); }
    let distance = dot(edge_b, q) * inverse;
    if (distance < 0.0 || distance > limit) { return surface_miss(); }
    return SurfaceHit(distance, normalize(normal));
}

fn query_heightfield(ray: Ray, field_collider: ColliderRecord) -> SurfaceHit {
    let field = robot_heightfield(field_collider);
    if (!robot_height_valid(field)) { return surface_miss(); }
    let inverse = transpose(field.orientation);
    let origin = inverse * (ray.origin_max.xyz - field.origin);
    let direction = inverse * ray.direction.xyz;
    let grid_origin = origin.xz / field.spacing;
    let grid_direction = direction.xz / field.spacing;
    let cell_count = vec2<i32>(i32(field.cols) - 1, i32(field.rows) - 1);
    var first = 0.0;
    var last = ray.origin_max.w;
    for (var axis = 0u; axis < 2u; axis += 1u) {
        let start = grid_origin[axis];
        let end = f32(cell_count[axis]);
        let speed = grid_direction[axis];
        if (abs(speed) < 1.0e-12) {
            if (start < 0.0 || start > end) { return surface_miss(); }
        } else {
            let a = -start / speed;
            let b = (end - start) / speed;
            first = max(first, min(a, b));
            last = min(last, max(a, b));
        }
    }
    if (first > last) { return surface_miss(); }

    var cell = clamp(vec2<i32>(floor(grid_origin + grid_direction * first)),
        vec2<i32>(0), cell_count - vec2<i32>(1));
    let step = select(vec2<i32>(-1), vec2<i32>(1), grid_direction >= vec2<f32>(0.0));
    let far = vec2<f32>(1.0e30);
    var crossing = far;
    var interval = far;
    for (var axis = 0u; axis < 2u; axis += 1u) {
        if (abs(grid_direction[axis]) >= 1.0e-12) {
            let boundary = f32(cell[axis] + select(0, 1, step[axis] > 0));
            crossing[axis] = (boundary - grid_origin[axis]) / grid_direction[axis];
            interval[axis] = abs(1.0 / grid_direction[axis]);
        }
    }
    var best = surface_miss();
    for (var i = 0; i < cell_count.x + cell_count.y; i += 1) {
        let x = u32(cell.x);
        let z = u32(cell.y);
        let v00 = robot_height_vertex(field, x, z);
        let v01 = robot_height_vertex(field, x, z + 1u);
        let v10 = robot_height_vertex(field, x + 1u, z);
        let v11 = robot_height_vertex(field, x + 1u, z + 1u);
        let hit_a = height_triangle(origin, direction, last, v00, v01, v10);
        let hit_b = height_triangle(origin, direction, last, v10, v01, v11);
        if (hit_a.distance >= 0.0 && (best.distance < 0.0 || hit_a.distance < best.distance)) { best = hit_a; }
        if (hit_b.distance >= 0.0 && (best.distance < 0.0 || hit_b.distance < best.distance)) { best = hit_b; }
        let next = min(crossing.x, crossing.y);
        if (next > last || (best.distance >= 0.0 && best.distance <= next)) { break; }
        let crossed = crossing <= vec2<f32>(next);
        cell += select(vec2<i32>(0), step, crossed);
        crossing += select(vec2<f32>(0.0), interval, crossed);
        if (any(cell < vec2<i32>(0)) || any(cell >= cell_count)) { break; }
    }
    return SurfaceHit(best.distance, field.orientation * best.normal);
}
