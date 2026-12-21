// Discrete narrow phase for the robot slice.  The box SAT portion follows the
// same separating-axis convention as fidgets/shaders/narrowphase.glsl.

const ROBOT_STATIC_BODY: u32 = 0xffffffffu;
const ROBOT_EPSILON: f32 = 1.0e-8;

struct ColliderRecord {
    ids: vec4<u32>,
    center_radius: vec4<f32>,
    rotation: vec4<f32>,
    half_friction: vec4<f32>,
    material: vec4<f32>, // combined-friction cap, restitution, reserved
    terrain: vec4<u32>, // stable material ID, reserved
    soil_a: vec4<f32>, // k_c, k_phi, sinkage exponent, viscous damping
    soil_b: vec4<f32>, // creep speed, firm-layer depth, minimum radius, bulldozing gain
};

@group(1) @binding(0) var<storage, read> robot_colliders: array<ColliderRecord>;

struct RobotGeometry {
    center: vec3<f32>,
    orientation: mat3x3<f32>,
    extents: vec3<f32>,
    half_length: f32,
    radius: f32,
    friction: f32,
    kind: u32,
};

struct GeometryContact {
    point: vec3<f32>,
    normal: vec3<f32>,
    gap: f32,
    valid: bool,
};

fn robot_no_contact() -> GeometryContact {
    return GeometryContact(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, false);
}

fn robot_geometry(collider: ColliderRecord, body: Body) -> RobotGeometry {
    let local_orientation = rotation_matrix(collider.rotation);
    let extents = max(collider.half_friction.xyz, vec3<f32>(0.0));
    let half_length = max(0.0, collider.half_friction.y);
    let radius = max(0.0, collider.center_radius.w);
    let friction = max(0.0, collider.half_friction.w);
    if (collider.ids.x == ROBOT_STATIC_BODY) {
        return RobotGeometry(collider.center_radius.xyz, local_orientation, extents,
            half_length, radius, friction, collider.ids.y);
    }
    let body_orientation = rotation_matrix(body.orientation);
    return RobotGeometry(body.position_radius.xyz + body_orientation * collider.center_radius.xyz,
        body_orientation * local_orientation, extents, half_length, radius, friction, collider.ids.y);
}

fn robot_normalize_or(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(value, value);
    if (length_squared > ROBOT_EPSILON) {
        return value * inverseSqrt(length_squared);
    }
    return fallback;
}

fn robot_capsule_ends(geometry: RobotGeometry) -> array<vec3<f32>, 2> {
    let axis = geometry.orientation[1];
    return array<vec3<f32>, 2>(geometry.center - axis * geometry.half_length,
        geometry.center + axis * geometry.half_length);
}

fn robot_closest_segments(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>)
    -> array<vec3<f32>, 2> {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let offset = a0 - b0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, offset);
    var s = 0.0;
    var t = 0.0;
    if (a <= ROBOT_EPSILON && e <= ROBOT_EPSILON) {
        return array<vec3<f32>, 2>(a0, b0);
    }
    if (a <= ROBOT_EPSILON) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, offset);
        if (e <= ROBOT_EPSILON) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denominator = a * e - b * b;
            if (abs(denominator) > ROBOT_EPSILON * a * e) {
                s = clamp((b * f - c * e) / denominator, 0.0, 1.0);
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return array<vec3<f32>, 2>(a0 + d1 * s, b0 + d2 * t);
}

fn robot_box_support(box: RobotGeometry, direction: vec3<f32>) -> vec3<f32> {
    // sign(0) is zero: a face-normal witness is centered on its face rather
    // than choosing an arbitrary far corner (important for stacked boxes).
    let signs = sign(transpose(box.orientation) * direction);
    return box.center + box.orientation * (signs * box.extents);
}

fn robot_box_point(box: RobotGeometry, point: vec3<f32>) -> vec3<f32> {
    let local = transpose(box.orientation) * (point - box.center);
    return box.center + box.orientation * clamp(local, -box.extents, box.extents);
}

fn robot_box_interior_witness(box: RobotGeometry, point: vec3<f32>) -> array<vec3<f32>, 2> {
    let local = transpose(box.orientation) * (point - box.center);
    var axis = 0u;
    var clearance = box.extents.x - abs(local.x);
    for (var i = 1u; i < 3u; i = i + 1u) {
        let candidate = box.extents[i] - abs(local[i]);
        if (candidate < clearance) {
            axis = i;
            clearance = candidate;
        }
    }
    let sign = select(-1.0, 1.0, local[axis] >= 0.0);
    var surface = local;
    surface[axis] = sign * box.extents[axis];
    return array<vec3<f32>, 2>(box.orientation * surface + box.center,
        box.orientation[axis] * sign);
}

// Convex distance on a segment is minimized by this fixed subdivision.  It is
// deliberately bounded and branch-free enough for a query shader, while the
// inside witness below handles capsule containment rather than reporting zero.
fn robot_segment_box_closest(capsule: RobotGeometry, box: RobotGeometry) -> array<vec3<f32>, 2> {
    let ends = robot_capsule_ends(capsule);
    var low = 0.0;
    var high = 1.0;
    for (var iteration = 0u; iteration < 18u; iteration = iteration + 1u) {
        let third = (high - low) / 3.0;
        let left = low + third;
        let right = high - third;
        let left_point = ends[0] + (ends[1] - ends[0]) * left;
        let right_point = ends[0] + (ends[1] - ends[0]) * right;
        let left_delta = left_point - robot_box_point(box, left_point);
        let right_delta = right_point - robot_box_point(box, right_point);
        if (dot(left_delta, left_delta) < dot(right_delta, right_delta)) {
            high = right;
        } else {
            low = left;
        }
    }
    let point = ends[0] + (ends[1] - ends[0]) * ((low + high) * 0.5);
    return array<vec3<f32>, 2>(point, robot_box_point(box, point));
}

fn robot_capsule_capsule(a: RobotGeometry, b: RobotGeometry) -> GeometryContact {
    let a_ends = robot_capsule_ends(a);
    let b_ends = robot_capsule_ends(b);
    let closest = robot_closest_segments(a_ends[0], a_ends[1], b_ends[0], b_ends[1]);
    let delta = closest[1] - closest[0];
    let distance = length(delta);
    let normal = robot_normalize_or(delta, robot_normalize_or(b.center - a.center, vec3<f32>(1.0, 0.0, 0.0)));
    let gap = distance - a.radius - b.radius;
    let surface_a = closest[0] + normal * a.radius;
    let surface_b = closest[1] - normal * b.radius;
    return GeometryContact((surface_a + surface_b) * 0.5, normal, gap, true);
}

fn robot_capsule_box(capsule: RobotGeometry, box: RobotGeometry) -> GeometryContact {
    let closest = robot_segment_box_closest(capsule, box);
    let delta = closest[1] - closest[0];
    let distance = length(delta);
    if (distance > ROBOT_EPSILON) {
        let normal = delta / distance;
        let surface_a = closest[0] + normal * capsule.radius;
        return GeometryContact((surface_a + closest[1]) * 0.5, normal, distance - capsule.radius, true);
    }
    // The segment intersects/is inside the box.  A face witness gives a stable
    // A-to-B normal and a negative containment gap instead of a zero-distance
    // normal chosen from floating-point noise.
    let witness = robot_box_interior_witness(box, closest[0]);
    // Containment is the exceptional case: the MTD must lead the capsule out
    // through the nearest face.  The solver moves its first endpoint opposite
    // the reported normal, hence this is the opposite of the point-to-face ray.
    let normal = -witness[1];
    let surface_a = closest[0] + normal * capsule.radius;
    let depth = length(witness[0] - closest[0]);
    return GeometryContact((surface_a + witness[0]) * 0.5, normal, -capsule.radius - depth, true);
}

fn robot_plane_normal(plane: RobotGeometry) -> vec3<f32> {
    // A plane is the one-sided solid half-space beneath its rotated local +Y.
    // Its half_friction.xyz are not geometry and must not affect this normal.
    return robot_normalize_or(plane.orientation[1], vec3<f32>(0.0, 1.0, 0.0));
}

fn robot_capsule_plane(capsule: RobotGeometry, plane: RobotGeometry) -> GeometryContact {
    let normal = robot_plane_normal(plane);
    let ends = robot_capsule_ends(capsule);
    let d0 = dot(normal, ends[0] - plane.center);
    let d1 = dot(normal, ends[1] - plane.center);
    // If parallel, centre is a stable representative.  Otherwise use the
    // actual lowest endpoint so the contact arm is physically meaningful.
    var axis_point = capsule.center;
    var axis_distance = dot(normal, axis_point - plane.center);
    if (abs(d1 - d0) > ROBOT_EPSILON) {
        if (d0 < d1) {
            axis_point = ends[0];
            axis_distance = d0;
        } else {
            axis_point = ends[1];
            axis_distance = d1;
        }
    }
    let gap = axis_distance - capsule.radius;
    let capsule_point = axis_point - normal * capsule.radius;
    let plane_point = capsule_point - normal * gap;
    return GeometryContact((capsule_point + plane_point) * 0.5, -normal, gap, true);
}

fn robot_box_plane(box: RobotGeometry, plane: RobotGeometry) -> GeometryContact {
    let plane_normal = robot_plane_normal(plane);
    let distance = dot(plane_normal, box.center - plane.center);
    let extent = dot(box.extents, abs(transpose(box.orientation) * plane_normal));
    let gap = distance - extent;
    let box_point = robot_box_support(box, -plane_normal);
    let plane_point = box_point - plane_normal * gap;
    return GeometryContact((box_point + plane_point) * 0.5, -plane_normal, gap, true);
}

fn robot_box_box(a: RobotGeometry, b: RobotGeometry) -> GeometryContact {
    let delta = b.center - a.center;
    var best_gap = -1.0e30;
    var best_normal = robot_normalize_or(delta, a.orientation[0]);
    for (var source = 0u; source < 2u; source = source + 1u) {
        var source_orientation = a.orientation;
        if (source == 1u) { source_orientation = b.orientation; }
        for (var axis_index = 0u; axis_index < 3u; axis_index = axis_index + 1u) {
            let axis = source_orientation[axis_index];
            let normal = robot_normalize_or(select(-axis, axis, dot(delta, axis) >= 0.0), best_normal);
            let radius_a = dot(a.extents, abs(transpose(a.orientation) * normal));
            let radius_b = dot(b.extents, abs(transpose(b.orientation) * normal));
            let gap = abs(dot(delta, normal)) - radius_a - radius_b;
            if (gap > best_gap) { best_gap = gap; best_normal = normal; }
        }
    }
    for (var a_axis = 0u; a_axis < 3u; a_axis = a_axis + 1u) {
        for (var b_axis = 0u; b_axis < 3u; b_axis = b_axis + 1u) {
            let raw_axis = cross(a.orientation[a_axis], b.orientation[b_axis]);
            let length_squared = dot(raw_axis, raw_axis);
            if (length_squared > ROBOT_EPSILON) {
                var normal = raw_axis * inverseSqrt(length_squared);
                if (dot(normal, delta) < 0.0) { normal = -normal; }
                let radius_a = dot(a.extents, abs(transpose(a.orientation) * normal));
                let radius_b = dot(b.extents, abs(transpose(b.orientation) * normal));
                let gap = abs(dot(delta, normal)) - radius_a - radius_b;
                if (gap > best_gap) { best_gap = gap; best_normal = normal; }
            }
        }
    }
    let witness_a = robot_box_support(a, best_normal);
    let witness_b = robot_box_support(b, -best_normal);
    return GeometryContact((witness_a + witness_b) * 0.5, best_normal, best_gap, true);
}

fn robot_contact(a: RobotGeometry, b: RobotGeometry) -> GeometryContact {
    if (a.kind == 2u && b.kind == 2u) { return robot_no_contact(); }
    if (a.kind == 0u && b.kind == 0u) { return robot_capsule_capsule(a, b); }
    if (a.kind == 0u && b.kind == 1u) { return robot_capsule_box(a, b); }
    if (a.kind == 1u && b.kind == 0u) {
        let contact = robot_capsule_box(b, a);
        return GeometryContact(contact.point, -contact.normal, contact.gap, contact.valid);
    }
    if (a.kind == 1u && b.kind == 1u) { return robot_box_box(a, b); }
    if (a.kind == 0u && b.kind == 2u) { return robot_capsule_plane(a, b); }
    if (a.kind == 2u && b.kind == 0u) {
        let contact = robot_capsule_plane(b, a);
        return GeometryContact(contact.point, -contact.normal, contact.gap, contact.valid);
    }
    if (a.kind == 1u && b.kind == 2u) { return robot_box_plane(a, b); }
    if (a.kind == 2u && b.kind == 1u) {
        let contact = robot_box_plane(b, a);
        return GeometryContact(contact.point, -contact.normal, contact.gap, contact.valid);
    }
    return robot_no_contact();
}
