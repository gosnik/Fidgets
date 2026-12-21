// Angular rigid-body prediction. This module deliberately declares no bindings so
// it can be concatenated ahead of the rigid-body compute shader.

struct RotationPrediction {
    orientation: vec4<f32>,
    angular_velocity: vec3<f32>,
    valid: bool,
}

fn finite_scalar(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn finite3(value: vec3<f32>) -> bool {
    return finite_scalar(value.x) && finite_scalar(value.y) && finite_scalar(value.z);
}

fn finite4(value: vec4<f32>) -> bool {
    return finite_scalar(value.x) && finite_scalar(value.y) &&
        finite_scalar(value.z) && finite_scalar(value.w);
}

fn rotation_matrix(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        vec3<f32>(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        vec3<f32>(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)));
}

fn apply_inertia(q: vec4<f32>, principal_inertia: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let r = rotation_matrix(q);
    return r * (transpose(r) * v * principal_inertia);
}

fn apply_inverse_inertia(q: vec4<f32>, principal_inertia: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let r = rotation_matrix(q);
    return r * (transpose(r) * v / principal_inertia);
}

fn rotation_invalid() -> RotationPrediction {
    return RotationPrediction(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec3<f32>(0.0), false);
}

fn cayley_orientation(q: vec4<f32>, displacement: vec3<f32>) -> vec4<f32> {
    let next = vec4<f32>(
        q.xyz + 0.5 * (q.w * displacement + cross(displacement, q.xyz)),
        q.w - 0.5 * dot(displacement, q.xyz));
    return next * inverseSqrt(dot(next, next));
}

// Applies a world-space torque impulse, then evolves the torque-free Euler top
// with a dimensionless implicit midpoint step. The final velocity is recovered
// from the same world angular momentum at the new orientation.
fn predict_rotation(
    q_input: vec4<f32>,
    omega: vec3<f32>,
    torque: vec3<f32>,
    principal_inertia: vec3<f32>,
    dt: f32,
) -> RotationPrediction {
    if (!finite4(q_input) || !finite3(omega) || !finite3(torque) ||
        !finite3(principal_inertia) || !finite_scalar(dt) || dt <= 0.0 ||
        any(principal_inertia <= vec3<f32>(0.0))) {
        return rotation_invalid();
    }

    let q_squared = dot(q_input, q_input);
    if (!finite_scalar(q_squared) || q_squared < 1.17549435e-38) {
        return rotation_invalid();
    }
    let q = q_input * inverseSqrt(q_squared);

    // Angular momentum is a world-space vector. Kick it before the free-top
    // solve so a constant torque cannot be silently lost during prediction.
    let momentum = apply_inertia(q, principal_inertia, omega) + torque * dt;
    if (!finite3(momentum)) {
        return rotation_invalid();
    }
    let kicked_omega = apply_inverse_inertia(q, principal_inertia, momentum);
    if (!finite3(kicked_omega)) {
        return rotation_invalid();
    }

    let r = rotation_matrix(q);
    let initial = transpose(r) * kicked_omega * dt;
    if (!finite3(initial) || length(initial) > 0.5) {
        return rotation_invalid();
    }

    var endpoint = initial;
    var midpoint = initial;
    var converged = false;
    // A float-scale residual is intentional: the native GPU implementation
    // accepts at most 1e-3, while this fixed kernel uses the tighter 1e-5.
    let tolerance = 1.0e-5 * max(1.0, length(initial));

    for (var iteration = 0u; iteration < 9u; iteration = iteration + 1u) {
        midpoint = (initial + endpoint) * 0.5;
        var rows: array<vec4<f32>, 3>;
        var residual = 0.0;
        for (var i = 0u; i < 3u; i = i + 1u) {
            let j = (i + 1u) % 3u;
            let k = (i + 2u) % 3u;
            let factor = (principal_inertia[k] - principal_inertia[j]) / principal_inertia[i];
            let error = endpoint[i] - initial[i] + factor * midpoint[j] * midpoint[k];
            residual = max(residual, abs(error));
            var row = vec4<f32>(0.0);
            row[i] = 1.0;
            row[j] = factor * midpoint[k] * 0.5;
            row[k] = factor * midpoint[j] * 0.5;
            row.w = -error;
            rows[i] = row;
        }
        if (!finite_scalar(residual) || !finite3(midpoint)) {
            return rotation_invalid();
        }
        if (residual <= tolerance) {
            converged = true;
            break;
        }
        if (iteration == 8u) {
            break;
        }

        // The Euler-top Jacobian is nonsymmetric; use Gaussian elimination
        // with partial pivoting rather than an SPD factorization.
        for (var column = 0u; column < 3u; column = column + 1u) {
            var pivot = column;
            for (var row = column + 1u; row < 3u; row = row + 1u) {
                if (abs(rows[row][column]) > abs(rows[pivot][column])) {
                    pivot = row;
                }
            }
            if (!finite_scalar(rows[pivot][column]) || abs(rows[pivot][column]) < 1.0e-14) {
                return rotation_invalid();
            }
            let pivot_row = rows[pivot];
            rows[pivot] = rows[column];
            rows[column] = pivot_row;
            for (var row = column + 1u; row < 3u; row = row + 1u) {
                let scale = rows[row][column] / rows[column][column];
                rows[row] = rows[row] - scale * rows[column];
                if (!finite4(rows[row])) {
                    return rotation_invalid();
                }
            }
        }

        var correction = vec3<f32>(0.0);
        for (var reverse = 0u; reverse < 3u; reverse = reverse + 1u) {
            let row = 2u - reverse;
            var value = rows[row].w;
            for (var column = row + 1u; column < 3u; column = column + 1u) {
                value = value - rows[row][column] * correction[column];
            }
            correction[row] = value / rows[row][row];
        }
        endpoint = endpoint + correction;
        if (!finite3(endpoint) || any(abs(endpoint) > vec3<f32>(2.0))) {
            return rotation_invalid();
        }
    }

    let travel = length(midpoint);
    if (!converged || !finite_scalar(travel) || travel > 0.5) {
        return rotation_invalid();
    }
    let orientation = cayley_orientation(q, r * midpoint);
    if (!finite4(orientation)) {
        return rotation_invalid();
    }
    let angular_velocity = apply_inverse_inertia(orientation, principal_inertia, momentum);
    if (!finite3(angular_velocity)) {
        return rotation_invalid();
    }
    return RotationPrediction(orientation, angular_velocity, true);
}
