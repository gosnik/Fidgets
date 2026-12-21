// AVBD revolute-joint rows adapted from the retained Chris Giles reference.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
//
// This source follows robot_primal.wgsl.
struct JointRecord {
    ids: vec4<u32>,
    anchor_a: vec4<f32>, anchor_b: vec4<f32>,
    axis_a: vec4<f32>, axis_b: vec4<f32>,
    reference_a: vec4<f32>, reference_b: vec4<f32>,
    limits: vec4<f32>, motor: vec4<f32>, feedback: vec4<f32>,
}

struct JointMultipliers {
    anchor_minus: vec3<f32>,
    anchor_plus: vec3<f32>,
    lower: f32,
    upper: f32,
}

const JOINT_HALF_SPAN: f32 = 0.18;
const JOINT_RECOVERY: f32 = 0.8;
const JOINT_MIN_INVERSE_MASS: f32 = 1.0e-4;
const JOINT_MIN_MOTOR_PENALTY: f32 = 1.0e-4;
const JOINT_LIMIT_SLOP: f32 = 1.0e-4;
const JOINT_PI: f32 = 3.141592653589793;

fn robot_joint_fault() { atomicStore(&status.fault, 1u); }
fn robot_joint_unit(v: vec3<f32>) -> bool {
    return finite3(v) && abs(dot(v, v) - 1.0) < 1.0e-3;
}
fn robot_joint_iinv(body: Body, rotation: mat3x3<f32>, v: vec3<f32>) -> vec3<f32> {
    if (body.linear_velocity_inv_mass.w <= 0.0) { return vec3<f32>(0.0); }
    return rotation * (transpose(rotation) * v / body.principal_inertia.xyz);
}
fn robot_joint_valid(j: JointRecord) -> bool {
    return j.ids.x != j.ids.y && j.ids.x < params.body_count && j.ids.y < params.body_count &&
        j.ids.x < arrayLength(&bodies) && j.ids.y < arrayLength(&bodies) &&
        j.ids.x < arrayLength(&candidates) && j.ids.y < arrayLength(&candidates) &&
        finite_scalar(params.dt) && params.dt > 0.0 && finite3(j.anchor_a.xyz) && finite3(j.anchor_b.xyz) &&
        finite3(j.limits.xyz) && finite4(j.motor) && finite4(j.feedback) && robot_joint_unit(j.axis_a.xyz) && robot_joint_unit(j.axis_b.xyz) &&
        robot_joint_unit(j.reference_a.xyz) && robot_joint_unit(j.reference_b.xyz) &&
        abs(dot(j.axis_a.xyz, j.reference_a.xyz)) < 1.0e-3 &&
        abs(dot(j.axis_b.xyz, j.reference_b.xyz)) < 1.0e-3 && j.limits.x <= j.limits.y &&
        (j.limits.z == 0.0 || j.limits.z == 1.0 || j.limits.z == 2.0) &&
        j.motor.y >= 0.0 && j.motor.z >= 0.0 && j.motor.w >= 0.0 &&
        (j.limits.z != 2.0 || (j.feedback.w >= 0.0 && j.feedback.w <= 1.0e6));
}
fn robot_joint_angle(j: JointRecord, qa: mat3x3<f32>, qb: mat3x3<f32>, axis: vec3<f32>) -> f32 {
    let ra = qa * j.reference_a.xyz; let rb = qb * j.reference_b.xyz;
    return atan2(dot(axis, cross(ra, rb)), dot(ra, rb));
}
// Exact packed [-π,+π] denotes a continuous hinge. Keep angular differences
// on the principal branch so motors crossing the representation seam take the
// short path.
fn robot_joint_continuous(j: JointRecord) -> bool {
    return j.limits.x == -JOINT_PI && j.limits.y == JOINT_PI;
}
fn robot_joint_wrap(angle: f32) -> f32 {
    return atan2(sin(angle), cos(angle));
}
fn robot_joint_linear_penalty(a: Body, b: Body, qa: mat3x3<f32>, qb: mat3x3<f32>,
    ra: vec3<f32>, rb: vec3<f32>, n: vec3<f32>) -> f32 {
    let aa = cross(ra, n); let ab = cross(rb, n);
    let w = a.linear_velocity_inv_mass.w + b.linear_velocity_inv_mass.w +
        dot(aa, robot_joint_iinv(a, qa, aa)) + dot(ab, robot_joint_iinv(b, qb, ab));
    // Match the timestep scaling of the inertial block. A constant floor
    // on dt²*w makes a hinge effectively soft at short hardware substeps.
    return 1.0 / (params.dt * params.dt * max(JOINT_MIN_INVERSE_MASS, w));
}
fn robot_joint_angular_penalty(a: Body, b: Body, qa: mat3x3<f32>, qb: mat3x3<f32>,
    axis: vec3<f32>) -> f32 {
    let w = dot(axis, robot_joint_iinv(a, qa, axis) + robot_joint_iinv(b, qb, axis));
    return 1.0 / (params.dt * params.dt * max(JOINT_MIN_INVERSE_MASS, w));
}

// C is pA-pB. For A, J=[n,rA×n]; B is the corresponding negative row.
fn robot_joint_point_rows(block: ptr<function, RobotBlock>, a: Body, b: Body,
    qa: mat3x3<f32>, qb: mat3x3<f32>, row_arm: vec3<f32>,
    ra: vec3<f32>, rb: vec3<f32>, initial_difference: vec3<f32>,
    sign: f32, dual: vec3<f32>) {
    let c = (a.position_radius.xyz + ra) - (b.position_radius.xyz + rb) -
        JOINT_RECOVERY * initial_difference;
    for (var k = 0u; k < 3u; k += 1u) {
        var n = vec3<f32>(0.0); n[k] = 1.0;
        let penalty = robot_joint_linear_penalty(a, b, qa, qb, ra, rb, n);
        robot_add_row(block, sign * n, sign * cross(row_arm, n), dual[k] + penalty * c[k], penalty);
    }
}

fn robot_joint_feedback_effort(j: JointRecord, a: Body, b: Body, axis: vec3<f32>, angle: f32) -> f32 {
    if (j.limits.z != 2.0) { return 0.0; }
    let a_rate = select(vec3<f32>(0.0), a.angular_velocity.xyz,
        a.linear_velocity_inv_mass.w > 0.0);
    let b_rate = select(vec3<f32>(0.0), b.angular_velocity.xyz,
        b.linear_velocity_inv_mass.w > 0.0);
    let rate = dot(axis, b_rate - a_rate);
    let completed = atomicLoad(&status.completed_steps);
    let anchor = bitcast<u32>(j.limits.w);
    let elapsed_steps = completed - min(completed, anchor);
    let reference_angle = j.feedback.x + j.feedback.z * f32(elapsed_steps) * params.dt;
    let angle_error = select(reference_angle - angle, robot_joint_wrap(reference_angle - angle), robot_joint_continuous(j));
    let correction = j.motor.y * angle_error + j.motor.z * (j.feedback.y - rate);
    if (!finite_scalar(angle) || !finite_scalar(rate) || !finite_scalar(reference_angle) || !finite_scalar(correction)) {
        robot_joint_fault();
        return 0.0;
    }
    return clamp(j.motor.x + clamp(correction, -j.feedback.w, j.feedback.w), -j.motor.w, j.motor.w);
}

fn robot_joint_assemble(j: JointRecord, initial: JointInitial, dual: JointMultipliers,
    effort: f32, body_id: u32, block: ptr<function, RobotBlock>) {
    if (initial.plus_valid.w == 0.0) { return; }
    let a = solve_candidate(j.ids.x); let b = solve_candidate(j.ids.y);
    if (!valid_solve_body(j.ids.x, a) || !valid_solve_body(j.ids.y, b)) { robot_joint_fault(); return; }
    let qa = solve_rotation(j.ids.x, a.orientation);
    let qb = solve_rotation(j.ids.y, b.orientation);
    let axis = qa * j.axis_a.xyz;
    if (!robot_joint_unit(axis) || !robot_joint_unit(qb * j.axis_b.xyz)) { robot_joint_fault(); return; }
    let sign = select(-1.0, 1.0, body_id == j.ids.x);
    // d(angle)/dq is -axis on A and +axis on B, opposite the point-row sign.
    let twist_sign = -sign;
    let minus_a = qa * (j.anchor_a.xyz - JOINT_HALF_SPAN * j.axis_a.xyz);
    let minus_b = qb * (j.anchor_b.xyz - JOINT_HALF_SPAN * j.axis_b.xyz);
    let plus_a = qa * (j.anchor_a.xyz + JOINT_HALF_SPAN * j.axis_a.xyz);
    let plus_b = qb * (j.anchor_b.xyz + JOINT_HALF_SPAN * j.axis_b.xyz);
    let is_a = body_id == j.ids.x;
    robot_joint_point_rows(block, a, b, qa, qb, select(minus_b, minus_a, is_a),
        minus_a, minus_b, initial.minus_angle.xyz, sign, dual.anchor_minus);
    robot_joint_point_rows(block, a, b, qa, qb, select(plus_b, plus_a, is_a),
        plus_a, plus_b, initial.plus_valid.xyz, sign, dual.anchor_plus);
    let continuous = robot_joint_continuous(j);
    let position_drive = j.limits.z == 0.0 && j.motor.w > 0.0 && (j.motor.y > 0.0 || j.motor.z > 0.0);
    var angle = 0.0;
    let initial_angle = initial.minus_angle.w;
    if (!continuous || position_drive) {
        angle = robot_joint_angle(j, qa, qb, axis);
    }
    if (!continuous) {
        let lower_c = angle - j.limits.x - JOINT_RECOVERY * min(initial_angle - j.limits.x, 0.0);
        let upper_c = j.limits.y - angle - JOINT_RECOVERY * min(j.limits.y - initial_angle, 0.0);
        let lower_active = lower_c <= JOINT_LIMIT_SLOP || dual.lower < 0.0;
        let upper_active = upper_c <= JOINT_LIMIT_SLOP || dual.upper < 0.0;
        var penalty = 0.0;
        if (lower_active || upper_active) {
            penalty = robot_joint_angular_penalty(a, b, qa, qb, axis);
        }
        if (lower_active) {
            robot_add_row(block, vec3<f32>(0.0), twist_sign * axis,
                min(0.0, dual.lower + penalty * lower_c), penalty);
        }
        if (upper_active) {
            robot_add_row(block, vec3<f32>(0.0), -twist_sign * axis,
                min(0.0, dual.upper + penalty * upper_c), penalty);
        }
    }
    if ((j.limits.z == 1.0 || j.limits.z == 2.0) && j.motor.w > 0.0) {
        let capped_effort = select(clamp(j.motor.x, -j.motor.w, j.motor.w), effort, j.limits.z == 2.0);
        robot_add_row(block, vec3<f32>(0.0), -sign * axis, -capped_effort, 0.0);
    } else if (position_drive) {
        let position_error = select(angle - j.motor.x, robot_joint_wrap(angle - j.motor.x),
            continuous);
        let interval_angle = select(angle - initial_angle, robot_joint_wrap(angle - initial_angle),
            continuous);
        let raw_force = j.motor.y * position_error + j.motor.z * interval_angle / params.dt;
        let stiffness = j.motor.y + j.motor.z / params.dt;
        let motor_penalty = select(max(JOINT_MIN_MOTOR_PENALTY, 0.01 * stiffness), stiffness,
            abs(raw_force) <= j.motor.w);
        robot_add_row(block, vec3<f32>(0.0), twist_sign * axis,
            clamp(raw_force, -j.motor.w, j.motor.w), motor_penalty);
    }
}

fn robot_joint_dual(j: JointRecord, initial: JointInitial, dual: JointMultipliers) -> JointMultipliers {
    var next = dual;
    if (initial.plus_valid.w == 0.0) { return next; }
    let a = solve_candidate(j.ids.x); let b = solve_candidate(j.ids.y);
    if (!valid_solve_body(j.ids.x, a) || !valid_solve_body(j.ids.y, b)) { robot_joint_fault(); return next; }
    let qa = solve_rotation(j.ids.x, a.orientation);
    let qb = solve_rotation(j.ids.y, b.orientation);
    for (var point = 0u; point < 2u; point += 1u) {
        let offset = select(-JOINT_HALF_SPAN, JOINT_HALF_SPAN, point == 1u);
        let ra = qa * (j.anchor_a.xyz + offset * j.axis_a.xyz);
        let rb = qb * (j.anchor_b.xyz + offset * j.axis_b.xyz);
        let c = (a.position_radius.xyz + ra) - (b.position_radius.xyz + rb) -
            JOINT_RECOVERY * select(initial.minus_angle.xyz, initial.plus_valid.xyz, point == 1u);
        var lambda = select(next.anchor_minus, next.anchor_plus, point == 1u);
        for (var k = 0u; k < 3u; k += 1u) {
            var n = vec3<f32>(0.0); n[k] = 1.0;
            lambda[k] += robot_joint_linear_penalty(a, b, qa, qb, ra, rb, n) * c[k];
        }
        if (point == 0u) { next.anchor_minus = lambda; } else { next.anchor_plus = lambda; }
    }
    if (robot_joint_continuous(j)) {
        next.lower = 0.0;
        next.upper = 0.0;
    } else {
        let axis = qa * j.axis_a.xyz;
        let penalty = robot_joint_angular_penalty(a, b, qa, qb, axis);
        let angle = robot_joint_angle(j, qa, qb, axis);
        let angle0 = initial.minus_angle.w;
        let lower_c = angle - j.limits.x - JOINT_RECOVERY * min(angle0 - j.limits.x, 0.0);
        let upper_c = j.limits.y - angle - JOINT_RECOVERY * min(j.limits.y - angle0, 0.0);
        next.lower = min(0.0, next.lower + penalty * lower_c);
        next.upper = min(0.0, next.upper + penalty * upper_c);
    }
    if (!finite3(next.anchor_minus) || !finite3(next.anchor_plus) || !finite_scalar(next.lower) ||
        !finite_scalar(next.upper)) { robot_joint_fault(); }
    return next;
}
