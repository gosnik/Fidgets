// Point, weld, spring and gear rows adapted from the retained Chris Giles
// reference through fidgets' rigid_joints.glsl.
// Copyright (c) 2026 Chris Giles
// Permission to use, copy, modify, distribute and sell this software and its
// documentation for any purpose is hereby granted without fee, provided that
// the above copyright notice appear in all copies. Chris Giles makes no
// representations about the suitability of this software for any purpose.
// It is provided "as is" without express or implied warranty.
//
// These constraints share the joint slots, adjacency and colors with revolute
// joints. Unlike the revolute rows, they keep the reference solver's ramped
// penalties and decayed multipliers between intervals. The interval works on a
// trial copy, and publication replaces the history after acceptance.
const CONSTRAINT_REVOLUTE: u32 = 0u;
const CONSTRAINT_JOINT: u32 = 1u;
const CONSTRAINT_SPRING: u32 = 2u;
const CONSTRAINT_MOUNTED: u32 = 3u;
const CONSTRAINT_GEAR: u32 = 4u;
const CONSTRAINT_HARD_LINEAR: u32 = 1u;
const CONSTRAINT_HARD_ANGULAR: u32 = 2u;
const CONSTRAINT_FRACTURES: u32 = 4u;
const CONSTRAINT_PENALTY_MIN: f32 = 1.0;
const CONSTRAINT_PENALTY_MAX: f32 = 1.0e10;
const CONSTRAINT_DUAL_LIMIT: f32 = 1.0995116e12; // 2^40
const CONSTRAINT_TAU: f32 = 6.28318530718;

struct ConstraintSolver { alpha: f32, beta_linear: f32, beta_angular: f32, gamma: f32, }

fn constraint_solver() -> ConstraintSolver {
    let values = robot_colliders[0].center_radius;
    return ConstraintSolver(values.x, values.y, values.z, values.w);
}

// A constraint may use the world as its first endpoint.
fn constraint_body(id: u32) -> Body {
    if (id == ROBOT_STATIC_BODY) { return robot_body(id, false); }
    return solve_candidate(id);
}
fn constraint_rotation(id: u32, body: Body) -> mat3x3<f32> {
    if (id == ROBOT_STATIC_BODY) { return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0); }
    return solve_rotation(id, body.orientation);
}

fn quaternion_product(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// Shortest rotation from B to A's welded frame, scaled to a length.
fn constraint_angular_error(j: JointRecord, a: Body, b: Body) -> vec3<f32> {
    return robot_primal_error(quaternion_product(a.orientation, j.reference_a), b.orientation) * j.axis_a.x;
}

fn gear_wrap(angle: f32) -> f32 { return angle - CONSTRAINT_TAU * round(angle / CONSTRAINT_TAU); }
fn gear_angle(orientation: vec4<f32>, axis: vec3<f32>) -> f32 {
    return 2.0 * atan2(dot(orientation.xyz, axis), orientation.w);
}
// Whole turns accumulate in the history, so the ratio survives a revolution.
fn gear_error(j: JointRecord, s: ConstraintHistory, a: Body, b: Body) -> f32 {
    return s.lambda_linear.z + gear_wrap(gear_angle(a.orientation, j.reference_a.xyz) - s.lambda_angular.x) +
        j.axis_a.x * (s.lambda_linear.w + gear_wrap(gear_angle(b.orientation, j.reference_b.xyz) - s.lambda_angular.y)) -
        j.axis_a.y;
}

fn stage_constraint(index: u32, j: JointRecord) {
    var initial: JointInitial;
    let solver = constraint_solver();
    let a = robot_body(j.ids.x, false);
    let b = robot_body(j.ids.y, false);
    if ((j.ids.x != ROBOT_STATIC_BODY && !valid_body(a)) || !valid_body(b)) { robot_joint_fault(); return; }
    let point_a = a.position_radius.xyz + rotation_matrix(a.orientation) * j.anchor_a.xyz;
    let point_b = b.position_radius.xyz + rotation_matrix(b.orientation) * j.anchor_b.xyz;
    var trial = robot_scratch.constraint_history[index];
    switch j.ids.z {
        case CONSTRAINT_JOINT: {
            initial.minus_angle = vec4<f32>(point_a - point_b, 0.0);
            initial.plus_valid = vec4<f32>(constraint_angular_error(j, a, b), 1.0);
            if (trial.flags.y != 0u) { initial.plus_valid.w = 0.0; }
            let decay = solver.alpha * solver.gamma;
            trial.lambda_linear *= decay;
            trial.lambda_angular *= decay;
            trial.penalty_linear = min(clamp(trial.penalty_linear * solver.gamma,
                vec4<f32>(CONSTRAINT_PENALTY_MIN), vec4<f32>(CONSTRAINT_PENALTY_MAX)), vec4<f32>(j.anchor_a.w));
            trial.penalty_angular = min(clamp(trial.penalty_angular * solver.gamma,
                vec4<f32>(CONSTRAINT_PENALTY_MIN), vec4<f32>(CONSTRAINT_PENALTY_MAX)), vec4<f32>(j.anchor_b.w));
        }
        case CONSTRAINT_GEAR: {
            let angle_a = gear_angle(a.orientation, j.reference_a.xyz);
            let angle_b = gear_angle(b.orientation, j.reference_b.xyz);
            if (trial.flags.x == 0u) {
                trial.lambda_linear = vec4<f32>(0.0, 100.0, 0.0, 0.0);
                trial.lambda_angular = vec4<f32>(j.axis_a.zw, 0.0, 0.0);
            }
            trial.lambda_linear.z += gear_wrap(angle_a - trial.lambda_angular.x);
            trial.lambda_linear.w += gear_wrap(angle_b - trial.lambda_angular.y);
            trial.lambda_angular = vec4<f32>(angle_a, angle_b, 0.0, 0.0);
            trial.lambda_linear.x *= solver.alpha * solver.gamma;
            trial.lambda_linear.y = max(100.0, trial.lambda_linear.y * solver.gamma);
            initial.minus_angle.x = gear_error(j, trial, a, b);
            initial.plus_valid.w = 1.0;
        }
        default: {
            // Springs have no multiplier. The mount damps B's anchor travel.
            initial.minus_angle = vec4<f32>(point_b, 0.0);
            initial.plus_valid.w = 1.0;
        }
    }
    trial.flags.x = 1u;
    write_solve_joint_initial(index, initial);
    robot_scratch.constraint_trial[index] = trial;
}

struct ConstraintGeometry { a: Body, b: Body, arm_a: vec3<f32>, arm_b: vec3<f32>, difference: vec3<f32>, }

fn constraint_geometry(j: JointRecord) -> ConstraintGeometry {
    let a = constraint_body(j.ids.x);
    let b = constraint_body(j.ids.y);
    let ra = constraint_rotation(j.ids.x, a) * j.anchor_a.xyz;
    let rb = constraint_rotation(j.ids.y, b) * j.anchor_b.xyz;
    return ConstraintGeometry(a, b, ra, rb, (a.position_radius.xyz - b.position_radius.xyz) + (ra - rb));
}

fn constraint_unit(k: u32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    n[k] = 1.0;
    return n;
}

fn assemble_joint_constraint(j: JointRecord, g: ConstraintGeometry, initial: JointInitial,
    s: ConstraintHistory, sign: f32, arm: vec3<f32>, block: ptr<function, RobotBlock>) {
    let alpha = constraint_solver().alpha;
    if (any(s.penalty_linear.xyz > vec3<f32>(0.0))) {
        var c = g.difference;
        if ((j.ids.w & CONSTRAINT_HARD_LINEAR) != 0u) { c -= alpha * initial.minus_angle.xyz; }
        let force = s.penalty_linear.xyz * c + s.lambda_linear.xyz;
        for (var k = 0u; k < 3u; k += 1u) {
            let n = constraint_unit(k);
            robot_add_row(block, sign * n, sign * cross(arm, n), force[k], s.penalty_linear[k]);
        }
        // Diagonal approximation of the ball socket's geometric stiffness.
        let r = sign * arm;
        for (var k = 0u; k < 3u; k += 1u) {
            var column = r * force[k];
            column[k] -= dot(r, force);
            (*block).angular[k][k] += length(column);
        }
    }
    if (any(s.penalty_angular.xyz > vec3<f32>(0.0))) {
        var c = constraint_angular_error(j, g.a, g.b);
        if ((j.ids.w & CONSTRAINT_HARD_ANGULAR) != 0u) { c -= alpha * initial.plus_valid.xyz; }
        let force = s.penalty_angular.xyz * c + s.lambda_angular.xyz;
        for (var k = 0u; k < 3u; k += 1u) {
            robot_add_row(block, vec3<f32>(0.0), sign * j.axis_a.x * constraint_unit(k), force[k], s.penalty_angular[k]);
        }
    }
}

fn assemble_constraint(index: u32, j: JointRecord, body_id: u32, block: ptr<function, RobotBlock>) {
    let initial = solve_joint_initial(index);
    if (initial.plus_valid.w == 0.0) { return; }
    let s = robot_scratch.constraint_trial[index];
    let is_a = body_id == j.ids.x;
    let sign = select(-1.0, 1.0, is_a);
    let g = constraint_geometry(j);
    let arm = select(g.arm_b, g.arm_a, is_a);
    if (j.ids.z == CONSTRAINT_JOINT) {
        assemble_joint_constraint(j, g, initial, s, sign, arm, block);
        return;
    }
    if (j.ids.z == CONSTRAINT_GEAR) {
        let c = gear_error(j, s, g.a, g.b) - constraint_solver().alpha * initial.minus_angle.x;
        let axis = select(constraint_rotation(j.ids.y, g.b) * j.reference_b.xyz * j.axis_a.x,
            constraint_rotation(j.ids.x, g.a) * j.reference_a.xyz, is_a);
        robot_add_row(block, vec3<f32>(0.0), axis, s.lambda_linear.y * c + s.lambda_linear.x, s.lambda_linear.y);
        return;
    }
    let distance = length(g.difference);
    if (distance > 1.0e-6) {
        let n = sign * g.difference / distance;
        robot_add_row(block, n, cross(arm, n), j.anchor_a.w * (distance - j.anchor_b.w), j.anchor_a.w);
    }
    if (j.ids.z == CONSTRAINT_MOUNTED && !is_a) {
        let coil = j.reference_a.xyz;
        let damping = j.axis_a.y / params.dt;
        var shear = -g.difference - j.reference_b.xyz;
        shear -= coil * dot(coil, shear);
        let travel = g.b.position_radius.xyz + g.arm_b - initial.minus_angle.xyz;
        let force = shear * j.axis_a.x + travel * damping;
        // The coil direction and two perpendicular shear directions.
        let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(coil.x) > 0.75);
        let tangent = normalize(cross(coil, helper));
        let axes = mat3x3<f32>(coil, tangent, cross(coil, tangent));
        for (var k = 0u; k < 3u; k += 1u) {
            robot_add_row(block, axes[k], cross(arm, axes[k]), dot(force, axes[k]),
                damping + select(j.axis_a.x, 0.0, k == 0u));
        }
    }
}

fn update_constraint(index: u32, j: JointRecord) {
    if (j.ids.z != CONSTRAINT_JOINT && j.ids.z != CONSTRAINT_GEAR) { return; }
    let initial = solve_joint_initial(index);
    if (initial.plus_valid.w == 0.0) { return; }
    var s = robot_scratch.constraint_trial[index];
    if (s.flags.y != 0u) { return; }
    let solver = constraint_solver();
    let g = constraint_geometry(j);
    if (j.ids.z == CONSTRAINT_GEAR) {
        let c = gear_error(j, s, g.a, g.b) - solver.alpha * initial.minus_angle.x;
        s.lambda_linear.x += s.lambda_linear.y * c;
        s.lambda_linear.y = min(1.0e6, s.lambda_linear.y + 1000.0 * abs(c));
    } else {
        var linear = g.difference;
        var angular = constraint_angular_error(j, g.a, g.b);
        if ((j.ids.w & CONSTRAINT_HARD_LINEAR) != 0u) {
            linear -= solver.alpha * initial.minus_angle.xyz;
            s.lambda_linear += vec4<f32>(s.penalty_linear.xyz * linear, 0.0);
        }
        if ((j.ids.w & CONSTRAINT_HARD_ANGULAR) != 0u) {
            angular -= solver.alpha * initial.plus_valid.xyz;
            s.lambda_angular += vec4<f32>(s.penalty_angular.xyz * angular, 0.0);
        }
        s.penalty_linear = min(s.penalty_linear + solver.beta_linear * vec4<f32>(abs(linear), 0.0), vec4<f32>(j.anchor_a.w));
        s.penalty_angular = min(s.penalty_angular + solver.beta_angular * vec4<f32>(abs(angular), 0.0), vec4<f32>(j.anchor_b.w));
        if ((j.ids.w & CONSTRAINT_FRACTURES) != 0u && length(s.lambda_angular.xyz) > j.axis_a.y) {
            s = ConstraintHistory(vec4<u32>(1u, 1u, 0u, 0u), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        }
    }
    if (!bounded3(s.lambda_linear.xyz, CONSTRAINT_DUAL_LIMIT) || !bounded3(s.lambda_angular.xyz, CONSTRAINT_DUAL_LIMIT)) {
        robot_joint_fault();
        return;
    }
    robot_scratch.constraint_trial[index] = s;
}

// Optional revolute warm starting keeps the multipliers in newtons, so it
// also survives a timestep change. An unset factor leaves the duals cold.
fn warm_revolute(index: u32) -> JointMultipliers {
    var dual: JointMultipliers;
    let factor = robot_colliders[0].rotation.x;
    let history = robot_scratch.constraint_history[index];
    if (factor == 0.0 || history.flags.x == 0u) { return dual; }
    dual.anchor_minus = factor * history.lambda_linear.xyz;
    dual.anchor_plus = factor * history.lambda_angular.xyz;
    dual.lower = factor * history.lambda_linear.w;
    dual.upper = factor * history.lambda_angular.w;
    return dual;
}

fn stage_revolute_history(index: u32, dual: JointMultipliers) {
    robot_scratch.constraint_trial[index] = ConstraintHistory(vec4<u32>(1u, 0u, 0u, 0u),
        vec4<f32>(dual.anchor_minus, dual.lower), vec4<f32>(dual.anchor_plus, dual.upper), vec4<f32>(0.0), vec4<f32>(0.0));
}
