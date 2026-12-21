// Localized, discrete heightfield contacts.  This module deliberately has no
// entry point: query dispatches include it after robot_collision.wgsl.

const ROBOT_HEIGHT_MAX_CELLS_PER_AXIS: u32 = 64u;

struct RobotHeightField {
    origin: vec3<f32>,
    orientation: mat3x3<f32>,
    spacing: vec2<f32>,
    rows: u32,
    cols: u32,
    first_sample: u32,
};

fn robot_heightfield(record: ColliderRecord) -> RobotHeightField {
    return RobotHeightField(record.center_radius.xyz, rotation_matrix(record.rotation),
        record.half_friction.xz, u32(record.center_radius.w),
        u32(record.half_friction.y), record.ids.w);
}

fn robot_height_sample(field: RobotHeightField, x: u32, z: u32) -> f32 {
    let sample_index = z * field.cols + x;
    let record = robot_colliders[field.first_sample + sample_index / 16u];
    let lane = sample_index % 16u;
    if (lane < 4u) { return bitcast<f32>(record.ids[lane]); }
    if (lane < 8u) { return record.center_radius[lane - 4u]; }
    if (lane < 12u) { return record.rotation[lane - 8u]; }
    return record.half_friction[lane - 12u];
}

// Returned in the field's local frame.  World space is
// field.origin + field.orientation * robot_height_vertex(...).
fn robot_height_vertex(field: RobotHeightField, x: u32, z: u32) -> vec3<f32> {
    return vec3<f32>(f32(x) * field.spacing.x, robot_height_sample(field, x, z),
        f32(z) * field.spacing.y);
}

fn robot_height_world_vertex(field: RobotHeightField, x: u32, z: u32) -> vec3<f32> {
    return field.origin + field.orientation * robot_height_vertex(field, x, z);
}

fn robot_height_valid(field: RobotHeightField) -> bool {
    if (field.rows < 2u || field.cols < 2u || field.rows > 16384u || field.cols > 16384u ||
        any(field.spacing <= vec2<f32>(0.0))) { return false; }
    let records = (field.rows * field.cols + 15u) / 16u;
    return field.first_sample > robot_colliders[0].ids.x &&
        field.first_sample + records <= arrayLength(&robot_colliders);
}

fn robot_height_inside_triangle(point: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
    normal: vec3<f32>) -> bool {
    let epsilon = -1.0e-5 * length(cross(b - a, c - a));
    return dot(cross(b - a, point - a), normal) >= epsilon &&
        dot(cross(c - b, point - b), normal) >= epsilon &&
        dot(cross(a - c, point - c), normal) >= epsilon;
}

fn robot_height_capsule_triangle(shape: RobotGeometry, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>)
    -> GeometryContact {
    let raw_normal = cross(b - a, c - a);
    let normal_length_squared = dot(raw_normal, raw_normal);
    if (normal_length_squared <= 1.0e-28) { return robot_no_contact(); }
    let up = raw_normal * inverseSqrt(normal_length_squared);
    let ends = robot_capsule_ends(shape);
    let d0 = dot(up, ends[0] - a);
    let d1 = dot(up, ends[1] - a);
    // Clip the projected spine against the triangle before choosing its lowest
    // point. A long capsule can cross a cell with both endpoints outside it.
    let projection_a = ends[0] - up * d0;
    let projection_b = ends[1] - up * d1;
    var vertices = array<vec3<f32>, 3>(a, b, c);
    var first = 0.0;
    var last = 1.0;
    for (var i = 0u; i < 3u; i += 1u) {
        let start = vertices[i];
        let edge = vertices[(i + 1u) % 3u] - start;
        let tolerance = 1.0e-5 * sqrt(normal_length_squared);
        let side_a = dot(cross(edge, projection_a - start), up) + tolerance;
        let side_b = dot(cross(edge, projection_b - start), up) + tolerance;
        if (side_a < 0.0 && side_b < 0.0) { return robot_no_contact(); }
        if (side_a < 0.0) { first = max(first, side_a / (side_a - side_b)); }
        if (side_b < 0.0) { last = min(last, side_a / (side_a - side_b)); }
    }
    if (first > last) { return robot_no_contact(); }
    var t = (first + last) * 0.5;
    if (d0 < d1) { t = first; } else if (d1 < d0) { t = last; }
    let axis_point = ends[0] + (ends[1] - ends[0]) * t;
    let axis_distance = dot(up, axis_point - a);
    let gap = axis_distance - shape.radius;
    let shape_point = axis_point - up * shape.radius;
    let terrain_point = shape_point - up * gap;
    return GeometryContact((shape_point + terrain_point) * 0.5, -up, gap, true);
}

fn robot_height_box_triangle(shape: RobotGeometry, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>)
    -> GeometryContact {
    let raw_normal = cross(b - a, c - a);
    let normal_length_squared = dot(raw_normal, raw_normal);
    if (normal_length_squared <= 1.0e-28) { return robot_no_contact(); }
    let up = raw_normal * inverseSqrt(normal_length_squared);
    let shape_point = robot_box_support(shape, -up);
    let distance = dot(up, shape_point - a);
    let projected = shape_point - up * distance;
    if (!robot_height_inside_triangle(projected, a, b, c, up)) { return robot_no_contact(); }
    let terrain_point = shape_point - up * distance;
    return GeometryContact((shape_point + terrain_point) * 0.5, -up, distance, true);
}

fn robot_height_cell_contact(shape: RobotGeometry, field: RobotHeightField, x: u32, z: u32)
    -> GeometryContact {
    let v00 = robot_height_world_vertex(field, x, z);
    let v01 = robot_height_world_vertex(field, x, z + 1u);
    let v10 = robot_height_world_vertex(field, x + 1u, z);
    let v11 = robot_height_world_vertex(field, x + 1u, z + 1u);
    var first = robot_no_contact();
    var second = robot_no_contact();
    if (shape.kind == 0u) {
        first = robot_height_capsule_triangle(shape, v00, v01, v10);
        second = robot_height_capsule_triangle(shape, v10, v01, v11);
    } else if (shape.kind == 1u) {
        first = robot_height_box_triangle(shape, v00, v01, v10);
        second = robot_height_box_triangle(shape, v10, v01, v11);
    } else {
        return robot_no_contact();
    }
    if (!first.valid) { return second; }
    if (!second.valid || first.gap <= second.gap) { return first; }
    return second;
}

fn robot_height_shape_bounds(shape: RobotGeometry, field: RobotHeightField) -> array<vec2<f32>, 2> {
    let field_inverse = transpose(field.orientation);
    var minimum = vec2<f32>(1.0e30);
    var maximum = vec2<f32>(-1.0e30);
    if (shape.kind == 0u) {
        let ends = robot_capsule_ends(shape);
        for (var i = 0u; i < 2u; i = i + 1u) {
            let local = field_inverse * (ends[i] - field.origin);
            minimum = min(minimum, local.xz - vec2<f32>(shape.radius));
            maximum = max(maximum, local.xz + vec2<f32>(shape.radius));
        }
    } else if (shape.kind == 1u) {
        for (var index = 0u; index < 8u; index = index + 1u) {
            let signs = vec3<f32>(select(-1.0, 1.0, (index & 1u) != 0u),
                select(-1.0, 1.0, (index & 2u) != 0u), select(-1.0, 1.0, (index & 4u) != 0u));
            let world = shape.center + shape.orientation * (signs * shape.extents);
            let local = field_inverse * (world - field.origin);
            minimum = min(minimum, local.xz);
            maximum = max(maximum, local.xz);
        }
    }
    return array<vec2<f32>, 2>(minimum, maximum);
}

fn robot_height_contact(shape: RobotGeometry, field_record: ColliderRecord, reach: f32) -> GeometryContact {
    let field = robot_heightfield(field_record);
    if ((shape.kind != 0u && shape.kind != 1u) || !robot_height_valid(field) ||
        !finite_scalar(reach) || reach < 0.0) { return robot_no_contact(); }

    // Bound grid work to the current shape footprint and contact margin. World
    // construction checks the maximum footprint over all body orientations.
    let bounds = robot_height_shape_bounds(shape, field);
    let margin = vec2<f32>(reach);
    let low = floor((bounds[0] - margin) / field.spacing);
    let high = floor((bounds[1] + margin) / field.spacing);
    if (high.x < 0.0 || high.y < 0.0 || low.x > f32(field.cols - 2u) || low.y > f32(field.rows - 2u)) {
        return robot_no_contact();
    }
    let start_x = u32(clamp(low.x, 0.0, f32(field.cols - 2u)));
    let start_z = u32(clamp(low.y, 0.0, f32(field.rows - 2u)));
    let end_x = u32(clamp(high.x, 0.0, f32(field.cols - 2u)));
    let end_z = u32(clamp(high.y, 0.0, f32(field.rows - 2u)));
    if (end_x - start_x + 1u > ROBOT_HEIGHT_MAX_CELLS_PER_AXIS ||
        end_z - start_z + 1u > ROBOT_HEIGHT_MAX_CELLS_PER_AXIS) {
        atomicStore(&status.fault, 1u);
        return robot_no_contact();
    }

    var best = robot_no_contact();
    for (var z = start_z; z <= end_z; z = z + 1u) {
        for (var x = start_x; x <= end_x; x = x + 1u) {
            let contact = robot_height_cell_contact(shape, field, x, z);
            if (contact.valid && (!best.valid || contact.gap < best.gap)) { best = contact; }
        }
    }
    return best;
}
