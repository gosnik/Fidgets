// AVBD equations adapted from Chris Giles, Copyright (c) 2026 Chris Giles.
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
//
// Independent dynamic spheres against static planes. One invocation owns one body.
// Source mapping: rigid_integration.glsl supplies free prediction;
// rigid_primal.glsl supplies the inertial position block; rigid_dual.glsl
// supplies the augmented normal penalty and projected dual convention.
// Rotational helpers are concatenated before this source by the host.

const MAX_PLANES: u32 = 8u;
const MIN_NORMAL_SQUARED: f32 = 1.0e-12;
const MIN_DT: f32 = 1.0e-8;
const MAX_POSITION: f32 = 1073741824.0; // 2^30
const MAX_VELOCITY: f32 = 1048576.0; // 2^20
// Body modes in angular_velocity.w. Zero is an ordinary dynamic or fixed body.
const BODY_KINEMATIC: f32 = 1.0;
const BODY_ASLEEP: f32 = 2.0;

struct Body {
    position_radius: vec4<f32>,
    orientation: vec4<f32>,
    linear_velocity_inv_mass: vec4<f32>,
    angular_velocity: vec4<f32>,
    force: vec4<f32>,
    torque: vec4<f32>,
    principal_inertia: vec4<f32>,
};

struct Params {
    body_count: u32,
    plane_count: u32,
    dt: f32,
    iterations: u32,
    gravity: vec4<f32>,
};

struct Plane {
    normal_offset: vec4<f32>,
    material: vec4<f32>,
};

struct StepStatus {
    fault: atomic<u32>,
    completed_steps: atomic<u32>,
};

@group(0) @binding(0) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> planes: array<Plane>;
@group(0) @binding(3) var<storage, read_write> candidates: array<Body>;
@group(0) @binding(4) var<storage, read_write> status: StepStatus;

fn bounded3(value: vec3<f32>, limit: f32) -> bool {
    return finite3(value) && all(abs(value) <= vec3<f32>(limit));
}

fn valid_body(body: Body) -> bool {
    let radius = body.position_radius.w;
    let inverse_mass = body.linear_velocity_inv_mass.w;
    let inertia = body.principal_inertia.xyz;
    return bounded3(body.position_radius.xyz, MAX_POSITION) && finite_scalar(radius) && radius >= 0.0 &&
        bounded3(body.linear_velocity_inv_mass.xyz, MAX_VELOCITY) && finite_scalar(inverse_mass) &&
        bounded3(body.angular_velocity.xyz, MAX_VELOCITY) && finite3(body.force.xyz) &&
        finite3(body.torque.xyz) && finite3(inertia) && finite4(body.orientation);
}

// Exact rotation about a fixed world axis.
fn turned_orientation(q: vec4<f32>, turn: vec3<f32>) -> vec4<f32> {
    let angle = length(turn);
    if (angle == 0.0) { return q; }
    let v = turn * (sin(0.5 * angle) / angle);
    let w = cos(0.5 * angle);
    return normalize(vec4<f32>(w * q.xyz + q.w * v + cross(v, q.xyz), w * q.w - dot(v, q.xyz)));
}

fn moving_body(body: Body) -> bool {
    return body.linear_velocity_inv_mass.w > 0.0 || body.angular_velocity.w == BODY_KINEMATIC;
}

fn plane_gap(position_radius: vec4<f32>, plane: Plane) -> f32 {
    let normal = plane.normal_offset.xyz;
    return dot(normal, position_radius.xyz) - plane.normal_offset.w -
        position_radius.w * length(normal);
}

fn needs_depenetration(position_radius: vec4<f32>) -> bool {
    for (var i = 0u; i < params.plane_count; i += 1u) {
        if (plane_gap(position_radius, planes[i]) < -1.0e-5) { return true; }
    }
    return false;
}

fn solve_planes(body: ptr<function, Body>, lambda: ptr<function, array<f32, 8>>) -> bool {
    let inverse_mass = (*body).linear_velocity_inv_mass.w;
    let dt2 = params.dt * params.dt;
    let plane_count = min(params.plane_count, MAX_PLANES);
    var iteration = 0u;
    loop {
        if (iteration >= params.iterations) { break; }
        var plane_index = 0u;
        loop {
            if (plane_index >= plane_count) { break; }
            let plane = planes[plane_index];
            let normal = plane.normal_offset.xyz;
            let normal_squared = dot(normal, normal);
            if (!finite3(normal) || !finite_scalar(plane.normal_offset.w) ||
                !finite_scalar(plane.material.x) || normal_squared <= MIN_NORMAL_SQUARED) { return false; }
            // Supports scaled normals: scale the sphere radius and effective mass too.
            let constraint = plane_gap((*body).position_radius, plane);
            if (!finite_scalar(constraint)) { return false; }
            // AVBD penalty equals translational inertial stiffness. Lambda is a
            // compressive force, so its projection is lambda <= 0.
            let penalty = 1.0 / (dt2 * inverse_mass * normal_squared);
            let next_lambda = min(0.0, (*lambda)[plane_index] + penalty * constraint);
            let delta_lambda = next_lambda - (*lambda)[plane_index];
            (*lambda)[plane_index] = next_lambda;
            let updated_position = (*body).position_radius.xyz -
                inverse_mass * dt2 * delta_lambda * normal;
            (*body).position_radius = vec4<f32>(updated_position, (*body).position_radius.w);
            plane_index += 1u;
        }
        iteration += 1u;
    }
    return bounded3((*body).position_radius.xyz, MAX_POSITION);
}

fn apply_plane_friction(body: ptr<function, Body>, lambda: ptr<function, array<f32, 8>>) {
    // No persistent tangential dual exists yet. Use the final normal force as a
    // bounded dynamic-friction impulse; static/rolling friction is deferred.
    let inverse_mass = (*body).linear_velocity_inv_mass.w;
    let plane_count = min(params.plane_count, MAX_PLANES);
    var plane_index = 0u;
    loop {
        if (plane_index >= plane_count) { break; }
        let normal = planes[plane_index].normal_offset.xyz;
        let normal_squared = dot(normal, normal);
        let friction = max(0.0, planes[plane_index].material.x);
        let normal_force = -(*lambda)[plane_index];
        if (finite3(normal) && finite_scalar(friction) && normal_squared > MIN_NORMAL_SQUARED &&
            friction > 0.0 && normal_force > 0.0) {
            let unit_normal = normal * inverseSqrt(normal_squared);
            let radius_arm = -unit_normal * (*body).position_radius.w;
            let velocity = (*body).linear_velocity_inv_mass.xyz;
            let contact_velocity = velocity + cross((*body).angular_velocity.xyz, radius_arm);
            let tangent = contact_velocity - unit_normal * dot(contact_velocity, unit_normal);
            let tangent_speed = length(tangent);
            if (tangent_speed > 0.0) {
                let tangent_direction = tangent / tangent_speed;
                let torque_per_impulse = cross(radius_arm, tangent_direction);
                let angular_per_impulse = apply_inverse_inertia((*body).orientation,
                    (*body).principal_inertia.xyz, torque_per_impulse);
                let inverse_effective_mass = inverse_mass + dot(cross(angular_per_impulse, radius_arm), tangent_direction);
                if (finite3(angular_per_impulse) && inverse_effective_mass > 0.0) {
                    let impulse = min(friction * normal_force * params.dt, tangent_speed / inverse_effective_mass);
                    let next_velocity = velocity - tangent_direction * (inverse_mass * impulse);
                    let next_angular_velocity = (*body).angular_velocity.xyz - angular_per_impulse * impulse;
                    (*body).linear_velocity_inv_mass = vec4<f32>(next_velocity,
                        (*body).linear_velocity_inv_mass.w);
                    (*body).angular_velocity = vec4<f32>(next_angular_velocity,
                        (*body).angular_velocity.w);
                }
            }
        }
        plane_index += 1u;
    }
}

fn predict_body(body_index: u32) {
    if (body_index >= params.body_count || atomicLoad(&status.fault) != 0u) { return; }
    if (params.plane_count > MAX_PLANES || params.dt < MIN_DT || !finite_scalar(params.dt) ||
        body_index >= arrayLength(&bodies) || body_index >= arrayLength(&candidates)) {
        atomicStore(&status.fault, 1u);
        return;
    }
    let source = bodies[body_index];
    if (!valid_body(source)) { atomicStore(&status.fault, 1u); return; }
    let inverse_mass = source.linear_velocity_inv_mass.w;
    // Fixed and sleeping bodies are exactly copied. Negative inverse mass is
    // invalid. A kinematic body follows its prescribed velocity.
    if (inverse_mass == 0.0 || source.angular_velocity.w == BODY_ASLEEP) {
        var held = source;
        if (inverse_mass == 0.0 && source.angular_velocity.w == BODY_KINEMATIC) {
            held.position_radius += vec4<f32>(source.linear_velocity_inv_mass.xyz * params.dt, 0.0);
            held.orientation = turned_orientation(source.orientation, source.angular_velocity.xyz * params.dt);
            if (!valid_body(held)) { atomicStore(&status.fault, 1u); return; }
        }
        candidates[body_index] = held;
        return;
    }
    if (inverse_mass < 0.0 || !finite3(params.gravity.xyz) ||
        any(source.principal_inertia.xyz <= vec3<f32>(0.0))) {
        atomicStore(&status.fault, 1u);
        return;
    }
    let rotation = predict_rotation(source.orientation, source.angular_velocity.xyz,
        source.torque.xyz, source.principal_inertia.xyz, params.dt);
    if (!rotation.valid || !finite3(rotation.angular_velocity) || !finite4(rotation.orientation)) {
        atomicStore(&status.fault, 1u);
        return;
    }
    var candidate = source;
    // Correct an existing overlap in position space before predicting the
    // interval, so the overlap depth contributes no artificial impact speed.
    if (needs_depenetration(candidate.position_radius)) {
        var overlap_dual: array<f32, 8>;
        if (!solve_planes(&candidate, &overlap_dual) || needs_depenetration(candidate.position_radius)) {
            atomicStore(&status.fault, 1u);
            return;
        }
    }
    let free_velocity = source.linear_velocity_inv_mass.xyz +
        (params.gravity.xyz + source.force.xyz * inverse_mass) * params.dt;
    let predicted_position = candidate.position_radius.xyz + free_velocity * params.dt;
    candidate.linear_velocity_inv_mass = vec4<f32>(free_velocity,
        source.linear_velocity_inv_mass.w);
    candidate.position_radius = vec4<f32>(predicted_position, source.position_radius.w);
    candidate.orientation = rotation.orientation;
    candidate.angular_velocity = vec4<f32>(rotation.angular_velocity, source.angular_velocity.w);
    var lambda: array<f32, 8>;
    if (!finite3(candidate.linear_velocity_inv_mass.xyz) || !solve_planes(&candidate, &lambda)) {
        atomicStore(&status.fault, 1u);
        return;
    }
    // This is the BDF1 finalisation used by rigid_integration.glsl: only the
    // solver displacement is added to the free velocity. It prevents gravity
    // from accumulating while a positional normal constraint holds a sphere.
    let solved_velocity = candidate.linear_velocity_inv_mass.xyz +
        (candidate.position_radius.xyz - predicted_position) / params.dt;
    candidate.linear_velocity_inv_mass = vec4<f32>(solved_velocity,
        source.linear_velocity_inv_mass.w);
    // Friction follows BDF1 finalisation so its contact-point slip includes
    // all normal corrections accumulated from the other static planes.
    apply_plane_friction(&candidate, &lambda);
    if (!bounded3(candidate.linear_velocity_inv_mass.xyz, MAX_VELOCITY) ||
        !bounded3(candidate.angular_velocity.xyz, MAX_VELOCITY)) {
        atomicStore(&status.fault, 1u);
        return;
    }
    candidates[body_index] = candidate;
}


@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) global_id: vec3<u32>) {
    predict_body(global_id.x);
}
