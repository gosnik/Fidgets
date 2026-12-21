// Binding-free six-degree-of-freedom AVBD primal block, ported from Fidgets'
// rigid_primal.glsl. Keep the 6x6 Hessian in fixed 3x3 blocks so the
// GPU can keep the entries in registers. The diagonal blocks store only
// their lower triangles; the coupling block stores angular rows.
struct RobotBlock {
    linear: mat3x3<f32>,
    angular: mat3x3<f32>,
    coupling: mat3x3<f32>,
    linear_gradient: vec3<f32>,
    angular_gradient: vec3<f32>,
    valid: bool,
}

struct RobotPrimal {
    body: Body,
    valid: bool,
}

const ROBOT_PRIMAL_MAX_TRANSLATION: f32 = 1048576.0;
const ROBOT_PRIMAL_MAX_ROTATION: f32 = 0.5;

fn robot_primal_invalid(current: Body) -> RobotPrimal {
    return RobotPrimal(current, false);
}

fn robot_primal_error(a: vec4<f32>, b: vec4<f32>) -> vec3<f32> {
    // This is 2*vec(a*inverse(b)), with paired products retained so identical
    // (or sign-equivalent) quaternions remain exactly at rest. It is the same
    // convention as rigid_primal.glsl, not the transposed relative product.
    if (all(a == b) || all(a == -b)) { return vec3<f32>(0.0); }
    let sign = select(2.0, -2.0, dot(a, b) < 0.0);
    return sign * vec3<f32>(
        (a.x * b.w - a.w * b.x) + (a.z * b.y - a.y * b.z),
        (a.y * b.w - a.w * b.y) + (a.x * b.z - a.z * b.x),
        (a.z * b.w - a.w * b.z) + (a.y * b.x - a.x * b.y));
}

fn robot_primal_clamp_length(value: vec3<f32>, limit: f32) -> vec3<f32> {
    let magnitude = length(value);
    if (magnitude > limit) { return value * (limit / magnitude); }
    return value;
}

fn robot_block(current: Body, inertial: Body, dt: f32) -> RobotBlock {
    var block: RobotBlock;
    block.valid = false;
    if (!finite_scalar(dt) || dt <= 0.0 || !finite4(current.orientation) || !finite4(inertial.orientation) ||
        !finite3(current.position_radius.xyz) || !finite3(inertial.position_radius.xyz) ||
        !finite_scalar(current.linear_velocity_inv_mass.w)) {
        return block;
    }
    // Exact fixed-body support: constraints cannot move it and its AVBD inertial
    // block is deliberately zero rather than dividing by a zero inverse mass.
    if (current.linear_velocity_inv_mass.w == 0.0) {
        block.valid = true;
        return block;
    }
    if (current.linear_velocity_inv_mass.w < 0.0 || !finite3(current.principal_inertia.xyz) ||
        any(current.principal_inertia.xyz <= vec3<f32>(0.0))) {
        return block;
    }
    let q2 = dot(current.orientation, current.orientation);
    let target_q2 = dot(inertial.orientation, inertial.orientation);
    if (!finite_scalar(q2) || !finite_scalar(target_q2) || q2 < 1.17549435e-38 || target_q2 < 1.17549435e-38) {
        return block;
    }
    let q = current.orientation * inverseSqrt(q2);
    let target_q = inertial.orientation * inverseSqrt(target_q2);
    let inverse_dt2 = 1.0 / (dt * dt);
    let mass = inverse_dt2 / current.linear_velocity_inv_mass.w;
    // `rotation_matrix` maps body to world. Therefore the world inertia is
    // R(target) * diagonal(Ibody) * transpose(R(target)); the transpose is
    // essential and matches the native primal's target-pose metric.
    let r = rotation_matrix(target_q);
    let inertia = r * mat3x3<f32>(
        vec3<f32>(current.principal_inertia.x, 0.0, 0.0),
        vec3<f32>(0.0, current.principal_inertia.y, 0.0),
        vec3<f32>(0.0, 0.0, current.principal_inertia.z)) * transpose(r) * inverse_dt2;
    let linear_gradient = mass * (current.position_radius.xyz - inertial.position_radius.xyz);
    let angular_gradient = inertia * robot_primal_error(q, target_q);
    if (!finite_scalar(mass) || mass <= 0.0 || !finite3(linear_gradient) || !finite3(angular_gradient)) {
        return block;
    }
    block.linear = mat3x3<f32>(
        vec3<f32>(mass, 0.0, 0.0),
        vec3<f32>(0.0, mass, 0.0),
        vec3<f32>(0.0, 0.0, mass));
    block.angular = mat3x3<f32>(inertia[0], vec3<f32>(0.0, inertia[1].yz),
        vec3<f32>(0.0, 0.0, inertia[2].z));
    block.linear_gradient = linear_gradient;
    block.angular_gradient = angular_gradient;
    block.valid = true;
    return block;
}

// Lower triangle of a rank-one Hessian term, with column-major storage.
fn robot_symmetric_row(axis: vec3<f32>, penalty: f32) -> mat3x3<f32> {
    let weighted = penalty * axis;
    return mat3x3<f32>(weighted * axis.x, vec3<f32>(0.0, weighted.yz * axis.y),
        vec3<f32>(0.0, 0.0, weighted.z * axis.z));
}

fn robot_add_row(block: ptr<function, RobotBlock>, linear: vec3<f32>, angular: vec3<f32>,
    force: f32, penalty: f32) {
    if (!(*block).valid || !finite3(linear) || !finite3(angular) || !finite_scalar(force) ||
        !finite_scalar(penalty) || penalty < 0.0) {
        (*block).valid = false;
        return;
    }
    (*block).linear_gradient += linear * force;
    (*block).angular_gradient += angular * force;
    (*block).linear += robot_symmetric_row(linear, penalty);
    (*block).angular += robot_symmetric_row(angular, penalty);
    let weighted = penalty * angular;
    (*block).coupling += mat3x3<f32>(weighted * linear.x, weighted * linear.y, weighted * linear.z);
}

fn robot_diagonal(matrix: mat3x3<f32>) -> vec3<f32> {
    return vec3<f32>(matrix[0].x, matrix[1].y, matrix[2].z);
}

fn robot_scale_block(matrix: mat3x3<f32>, rows: vec3<f32>, columns: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(matrix[0] / (rows * columns.x),
        matrix[1] / (rows * columns.y), matrix[2] / (rows * columns.z));
}

fn robot_bounded_factor(matrix: mat3x3<f32>) -> bool {
    return bounded3(matrix[0], 1.00001) && bounded3(matrix[1], 1.00001) &&
        bounded3(matrix[2], 1.00001);
}

// Return an all-zero factor for a non-positive or ill-conditioned pivot.
fn robot_cholesky(matrix: mat3x3<f32>) -> mat3x3<f32> {
    var invalid: mat3x3<f32>;
    const MIN_PIVOT: f32 = 9.536743e-7;
    let pivot_x = matrix[0].x;
    if (!finite_scalar(pivot_x) || pivot_x < MIN_PIVOT) { return invalid; }
    let dx = sqrt(pivot_x);
    let below_x = matrix[0].yz / dx;
    let pivot_y = matrix[1].y - below_x.x * below_x.x;
    if (!finite_scalar(pivot_y) || pivot_y < MIN_PIVOT) { return invalid; }
    let dy = sqrt(pivot_y);
    let below_y = (matrix[1].z - below_x.y * below_x.x) / dy;
    let pivot_z = (matrix[2].z - below_x.y * below_x.y) - below_y * below_y;
    if (!finite_scalar(pivot_z) || pivot_z < MIN_PIVOT ||
        !bounded3(vec3<f32>(below_x, below_y), 1.00001)) { return invalid; }
    return mat3x3<f32>(vec3<f32>(dx, below_x), vec3<f32>(0.0, dy, below_y),
        vec3<f32>(0.0, 0.0, sqrt(pivot_z)));
}

fn robot_forward(factor: mat3x3<f32>, rhs: vec3<f32>) -> vec3<f32> {
    let x = rhs.x / factor[0].x;
    let y = (rhs.y - factor[0].y * x) / factor[1].y;
    let z = ((rhs.z - factor[0].z * x) - factor[1].z * y) / factor[2].z;
    return vec3<f32>(x, y, z);
}

fn robot_reverse(factor: mat3x3<f32>, rhs: vec3<f32>) -> vec3<f32> {
    let z = rhs.z / factor[2].z;
    let y = (rhs.y - factor[1].z * z) / factor[1].y;
    let x = ((rhs.x - factor[0].y * y) - factor[0].z * z) / factor[0].x;
    return vec3<f32>(x, y, z);
}

fn robot_primal(current: Body, block: RobotBlock) -> RobotPrimal {
    if (!block.valid || !finite4(current.orientation) || !finite3(current.position_radius.xyz)) {
        return robot_primal_invalid(current);
    }
    if (current.linear_velocity_inv_mass.w == 0.0) { return RobotPrimal(current, true); }
    if (current.linear_velocity_inv_mass.w < 0.0) { return robot_primal_invalid(current); }

    let linear_diagonal = robot_diagonal(block.linear);
    let angular_diagonal = robot_diagonal(block.angular);
    if (!finite3(linear_diagonal) || !finite3(angular_diagonal) ||
        any(min(linear_diagonal, angular_diagonal) < vec3<f32>(8.8817842e-16))) {
        return robot_primal_invalid(current);
    }
    // The same diagonally equilibrated Cholesky as the scalar solve, split
    // into a linear factor, a coupling block, and an angular Schur complement.
    let linear_scale = sqrt(linear_diagonal);
    let angular_scale = sqrt(angular_diagonal);
    let linear_rhs = -block.linear_gradient / linear_scale;
    let angular_rhs = -block.angular_gradient / angular_scale;
    let linear = robot_scale_block(block.linear, linear_scale, linear_scale);
    let angular = robot_scale_block(block.angular, angular_scale, angular_scale);
    let coupling = robot_scale_block(block.coupling, angular_scale, linear_scale);
    if (!bounded3(linear_rhs, 1.0995116e12) || !bounded3(angular_rhs, 1.0995116e12) ||
        !robot_bounded_factor(linear) || !robot_bounded_factor(angular) || !robot_bounded_factor(coupling)) {
        return robot_primal_invalid(current);
    }

    let lower = robot_cholesky(linear);
    if (lower[0].x == 0.0) { return robot_primal_invalid(current); }
    let x = coupling[0] / lower[0].x;
    let y = (coupling[1] - x * lower[0].y) / lower[1].y;
    let z = ((coupling[2] - x * lower[0].z) - y * lower[1].z) / lower[2].z;
    let linked = mat3x3<f32>(x, y, z);
    if (!robot_bounded_factor(linked)) { return robot_primal_invalid(current); }
    let schur = ((angular - robot_symmetric_row(x, 1.0)) - robot_symmetric_row(y, 1.0)) -
        robot_symmetric_row(z, 1.0);
    let upper = robot_cholesky(schur);
    if (upper[0].x == 0.0) { return robot_primal_invalid(current); }

    let forward_linear = robot_forward(lower, linear_rhs);
    let shifted_angular = ((angular_rhs - x * forward_linear.x) - y * forward_linear.y) -
        z * forward_linear.z;
    let forward_angular = robot_forward(upper, shifted_angular);
    let solved_angular = robot_reverse(upper, forward_angular);
    let transposed = transpose(linked);
    let shifted_linear = ((forward_linear - transposed[0] * solved_angular.x) -
        transposed[1] * solved_angular.y) - transposed[2] * solved_angular.z;
    let solved_linear = robot_reverse(lower, shifted_linear);
    if (!finite3(solved_linear) || !finite3(solved_angular)) { return robot_primal_invalid(current); }
    let translation = robot_primal_clamp_length(solved_linear / linear_scale,
        ROBOT_PRIMAL_MAX_TRANSLATION);
    let rotation = robot_primal_clamp_length(solved_angular / angular_scale,
        ROBOT_PRIMAL_MAX_ROTATION);
    if (!finite3(translation) || !finite3(rotation)) { return robot_primal_invalid(current); }
    var body = current;
    body.position_radius = vec4<f32>(current.position_radius.xyz + translation, current.position_radius.w);
    if (any(rotation != vec3<f32>(0.0))) { body.orientation = cayley_orientation(current.orientation, rotation); }
    if (!finite3(body.position_radius.xyz) || !finite4(body.orientation)) { return robot_primal_invalid(current); }
    return RobotPrimal(body, true);
}
