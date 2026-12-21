// Box manifold clipping adapted from fidgets/shaders/narrowphase.glsl.
// Box SAT/clipping adapted from third_party/avbd/collide.cpp.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software
// and its documentation for any purpose is hereby granted without fee,
// provided that the above copyright notice appear in all copies.
// Chris Giles makes no representations about the suitability
// of this software for any purpose.
// It is provided "as is" without express or implied warranty.

struct GeometryManifold {
    samples: array<GeometryContact, 8>,
    count: u32,
};

struct RobotManifoldAxis {
    normal: vec3<f32>,
    gap: f32,
    kind: u32,
    a_axis: u32,
    b_axis: u32,
};

fn manifold_empty() -> GeometryManifold {
    var result: GeometryManifold;
    result.count = 0u;
    return result;
}

fn manifold_single(sample: GeometryContact) -> GeometryManifold {
    var result = manifold_empty();
    if (sample.valid) {
        result.samples[0] = sample;
        result.count = 1u;
    }
    return result;
}

fn manifold_flip(manifold: GeometryManifold) -> GeometryManifold {
    var result = manifold;
    for (var i = 0u; i < manifold.count; i = i + 1u) {
        var sample = manifold.samples[i];
        sample.normal = -sample.normal;
        result.samples[i] = sample;
    }
    return result;
}

fn robot_manifold_add(manifold: ptr<function, GeometryManifold>, sample: GeometryContact) {
    if (!sample.valid || (*manifold).count >= 8u) { return; }
    // Clipping can produce repeated vertices at parallel boundaries. Keep its
    // first occurrence so insertion order remains stable across calls.
    for (var i = 0u; i < (*manifold).count; i = i + 1u) {
        let old = (*manifold).samples[i];
        if (dot(old.point - sample.point, old.point - sample.point) < 1.0e-10) { return; }
    }
    (*manifold).samples[(*manifold).count] = sample;
    (*manifold).count = (*manifold).count + 1u;
}

fn robot_manifold_distance_squared(manifold: ptr<function, GeometryManifold>, point: vec3<f32>) -> f32 {
    var distance_squared = 1.0e30;
    for (var i = 0u; i < (*manifold).count; i += 1u) {
        let delta = point - (*manifold).samples[i].point;
        distance_squared = min(distance_squared, dot(delta, delta));
    }
    return distance_squared;
}

fn robot_manifold_axis(a: RobotGeometry, b: RobotGeometry, delta: vec3<f32>, raw: vec3<f32>,
    kind: u32, a_axis: u32, b_axis: u32, best: ptr<function, RobotManifoldAxis>) {
    let length_squared = dot(raw, raw);
    if (length_squared <= ROBOT_EPSILON) { return; }
    var normal = raw * inverseSqrt(length_squared);
    if (dot(normal, delta) < 0.0) { normal = -normal; }
    let radius_a = dot(a.extents, abs(transpose(a.orientation) * normal));
    let radius_b = dot(b.extents, abs(transpose(b.orientation) * normal));
    let gap = abs(dot(delta, normal)) - radius_a - radius_b;
    if (gap > (*best).gap) {
        (*best) = RobotManifoldAxis(normal, gap, kind, a_axis, b_axis);
    }
}

fn robot_manifold_support_edge(box: RobotGeometry, axis: u32, direction: vec3<f32>)
    -> array<vec3<f32>, 2> {
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let su = select(-1.0, 1.0, dot(direction, box.orientation[u]) >= 0.0);
    let sv = select(-1.0, 1.0, dot(direction, box.orientation[v]) >= 0.0);
    let center = box.center + box.orientation[u] * box.extents[u] * su +
        box.orientation[v] * box.extents[v] * sv;
    return array<vec3<f32>, 2>(center - box.orientation[axis] * box.extents[axis],
        center + box.orientation[axis] * box.extents[axis]);
}

fn robot_manifold_clip(input: ptr<function, array<vec3<f32>, 8>>, count: u32,
    normal: vec3<f32>, offset: f32, output: ptr<function, array<vec3<f32>, 8>>) -> u32 {
    if (count == 0u) { return 0u; }
    var output_count = 0u;
    var previous = (*input)[count - 1u];
    var previous_distance = dot(normal, previous) - offset;
    for (var i = 0u; i < count; i = i + 1u) {
        let current = (*input)[i];
        let current_distance = dot(normal, current) - offset;
        let previous_inside = previous_distance <= 1.0e-5;
        let current_inside = current_distance <= 1.0e-5;
        if (previous_inside != current_inside && output_count < 8u) {
            let denominator = previous_distance - current_distance;
            let t = select(0.0, clamp(previous_distance / denominator, 0.0, 1.0),
                abs(denominator) > ROBOT_EPSILON);
            (*output)[output_count] = previous + (current - previous) * t;
            output_count = output_count + 1u;
        }
        if (current_inside && output_count < 8u) {
            (*output)[output_count] = current;
            output_count = output_count + 1u;
        }
        previous = current;
        previous_distance = current_distance;
    }
    return output_count;
}

fn robot_manifold_face(a: RobotGeometry, b: RobotGeometry, axis: RobotManifoldAxis,
    margin: f32) -> GeometryManifold {
    let reference_is_a = axis.kind == 0u;
    var reference = a;
    var incident = b;
    var reference_axis = axis.a_axis;
    if (!reference_is_a) {
        reference = b;
        incident = a;
        reference_axis = axis.b_axis;
    }
    let outward = select(-axis.normal, axis.normal, reference_is_a);
    let reference_normal = robot_normalize_or(reference.orientation[reference_axis] *
        select(-1.0, 1.0, dot(outward, reference.orientation[reference_axis]) >= 0.0), outward);
    let reference_center = reference.center + reference_normal * reference.extents[reference_axis];
    let u = (reference_axis + 1u) % 3u;
    let v = (reference_axis + 2u) % 3u;
    let reference_u = reference.orientation[u];
    let reference_v = reference.orientation[v];
    var incident_axis = 0u;
    var best_alignment = -1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let alignment = abs(dot(incident.orientation[i], reference_normal));
        if (alignment > best_alignment) { best_alignment = alignment; incident_axis = i; }
    }
    let incident_sign = select(1.0, -1.0,
        dot(incident.orientation[incident_axis], reference_normal) > 0.0);
    let incident_center = incident.center + incident.orientation[incident_axis] *
        incident.extents[incident_axis] * incident_sign;
    let iu = (incident_axis + 1u) % 3u;
    let iv = (incident_axis + 2u) % 3u;
    var vertices_a: array<vec3<f32>, 8>;
    var vertices_b: array<vec3<f32>, 8>;
    vertices_a[0] = incident_center + incident.orientation[iu] * incident.extents[iu] + incident.orientation[iv] * incident.extents[iv];
    vertices_a[1] = incident_center - incident.orientation[iu] * incident.extents[iu] + incident.orientation[iv] * incident.extents[iv];
    vertices_a[2] = incident_center - incident.orientation[iu] * incident.extents[iu] - incident.orientation[iv] * incident.extents[iv];
    vertices_a[3] = incident_center + incident.orientation[iu] * incident.extents[iu] - incident.orientation[iv] * incident.extents[iv];
    var count = robot_manifold_clip(&vertices_a, 4u, reference_u,
        dot(reference_u, reference_center) + reference.extents[u], &vertices_b);
    count = robot_manifold_clip(&vertices_b, count, -reference_u,
        dot(-reference_u, reference_center) + reference.extents[u], &vertices_a);
    count = robot_manifold_clip(&vertices_a, count, reference_v,
        dot(reference_v, reference_center) + reference.extents[v], &vertices_b);
    count = robot_manifold_clip(&vertices_b, count, -reference_v,
        dot(-reference_v, reference_center) + reference.extents[v], &vertices_a);
    var result = manifold_empty();
    for (var i = 0u; i < count; i = i + 1u) {
        let incident_point = vertices_a[i];
        let face_gap = dot(incident_point - reference_center, reference_normal);
        if (face_gap <= margin) {
            let reference_point = incident_point - reference_normal * face_gap;
            let point = (reference_point + incident_point) * 0.5;
            robot_manifold_add(&result, GeometryContact(point, axis.normal, face_gap, true));
        }
    }
    return result;
}

fn robot_manifold_box_box(a: RobotGeometry, b: RobotGeometry, margin: f32) -> GeometryManifold {
    let delta = b.center - a.center;
    var best = RobotManifoldAxis(robot_normalize_or(delta, a.orientation[0]), -1.0e30, 0u, 0u, 0u);
    for (var i = 0u; i < 3u; i = i + 1u) {
        robot_manifold_axis(a, b, delta, a.orientation[i], 0u, i, 0u, &best);
        robot_manifold_axis(a, b, delta, b.orientation[i], 1u, 0u, i, &best);
    }
    for (var i = 0u; i < 3u; i = i + 1u) {
        for (var j = 0u; j < 3u; j = j + 1u) {
            robot_manifold_axis(a, b, delta, cross(a.orientation[i], b.orientation[j]), 2u, i, j, &best);
        }
    }
    if (best.gap > margin) { return manifold_single(robot_contact(a, b)); }
    if (best.kind != 2u) {
        let face = robot_manifold_face(a, b, best, margin);
        if (face.count > 0u) { return face; }
        return manifold_single(robot_contact(a, b));
    }
    let a_edge = robot_manifold_support_edge(a, best.a_axis, best.normal);
    let b_edge = robot_manifold_support_edge(b, best.b_axis, -best.normal);
    let closest = robot_closest_segments(a_edge[0], a_edge[1], b_edge[0], b_edge[1]);
    return manifold_single(GeometryContact((closest[0] + closest[1]) * 0.5, best.normal, best.gap, true));
}

fn robot_manifold_box_plane(box: RobotGeometry, plane: RobotGeometry, margin: f32) -> GeometryManifold {
    let normal = robot_plane_normal(plane);
    var result = manifold_empty();
    for (var i = 0u; i < 8u; i = i + 1u) {
        let local = vec3<f32>(select(-1.0, 1.0, (i & 1u) != 0u),
            select(-1.0, 1.0, (i & 2u) != 0u), select(-1.0, 1.0, (i & 4u) != 0u));
        let box_point = box.center + box.orientation * (local * box.extents);
        let gap = dot(normal, box_point - plane.center);
        if (gap <= margin) {
            let plane_point = box_point - normal * gap;
            robot_manifold_add(&result, GeometryContact((box_point + plane_point) * 0.5, -normal, gap, true));
        }
    }
    if (result.count == 0u) { return manifold_single(robot_contact(box, plane)); }
    return result;
}

fn robot_manifold_capsule_plane(capsule: RobotGeometry, plane: RobotGeometry, margin: f32) -> GeometryManifold {
    let normal = robot_plane_normal(plane);
    let ends = robot_capsule_ends(capsule);
    var result = manifold_empty();
    for (var i = 0u; i < 2u; i = i + 1u) {
        let capsule_point = ends[i] - normal * capsule.radius;
        let gap = dot(normal, capsule_point - plane.center);
        if (gap <= margin) {
            let plane_point = capsule_point - normal * gap;
            robot_manifold_add(&result, GeometryContact((capsule_point + plane_point) * 0.5, -normal, gap, true));
        }
    }
    if (result.count == 0u) { return manifold_single(robot_contact(capsule, plane)); }
    return result;
}

fn robot_manifold(a: RobotGeometry, b: RobotGeometry, margin: f32) -> GeometryManifold {
    if (!finite_scalar(margin) || margin < 0.0) { return manifold_empty(); }
    if (a.kind == 1u && b.kind == 1u) { return robot_manifold_box_box(a, b, margin); }
    if (a.kind == 1u && b.kind == 2u) { return robot_manifold_box_plane(a, b, margin); }
    if (a.kind == 2u && b.kind == 1u) { return manifold_flip(robot_manifold_box_plane(b, a, margin)); }
    if (a.kind == 0u && b.kind == 2u) { return robot_manifold_capsule_plane(a, b, margin); }
    if (a.kind == 2u && b.kind == 0u) { return manifold_flip(robot_manifold_capsule_plane(b, a, margin)); }
    return manifold_single(robot_contact(a, b));
}
