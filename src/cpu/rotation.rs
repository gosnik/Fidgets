//! Free rigid rotation in double precision, ported from `solvers/rotation.hpp`.

use super::{
    math::{turned, Mat3, Quat, Vec3},
    Fault, StepFailure,
};

type Matrix = [[f64; 3]; 3];

fn matrix(q: Quat) -> Matrix {
    let [x, y, z, w] = q.to_array().map(f64::from);
    let s = 2.0 / (x * x + y * y + z * z + w * w);
    [
        [1.0 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
        [s * (x * y + w * z), 1.0 - s * (x * x + z * z), s * (y * z - w * x)],
        [s * (x * z - w * y), s * (y * z + w * x), 1.0 - s * (x * x + y * y)],
    ]
}

fn to_local(r: &Matrix, v: Vec3) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).fold(0.0, |sum, j| sum + r[j][i] * f64::from(v[j])))
}

fn to_world(r: &Matrix, v: [f64; 3]) -> Vec3 {
    let world: [f64; 3] = std::array::from_fn(|i| (0..3).fold(0.0, |sum, j| sum + r[i][j] * v[j]));
    Vec3::from(world.map(|x| x as f32))
}

/// World angular momentum of a spin.
pub(crate) fn inertia_multiply(principal: Vec3, q: Quat, spin: Vec3) -> Vec3 {
    let r = matrix(q);
    let mut local = to_local(&r, spin);
    for (axis, value) in local.iter_mut().enumerate() {
        *value *= f64::from(principal[axis]);
    }
    to_world(&r, local)
}

/// World spin of an angular momentum.
pub(crate) fn inverse_inertia_multiply(principal: Vec3, q: Quat, momentum: Vec3) -> Vec3 {
    let r = matrix(q);
    let mut local = to_local(&r, momentum);
    for (axis, value) in local.iter_mut().enumerate() {
        *value /= f64::from(principal[axis]);
    }
    to_world(&r, local)
}

pub(crate) fn world_inertia(principal: Vec3, q: Quat) -> Mat3 {
    let r = matrix(q);
    let entry = |i: usize, j: usize| {
        (0..3).fold(0.0, |sum, k| sum + r[i][k] * f64::from(principal[k]) * r[j][k]) as f32
    };
    Mat3(std::array::from_fn(|i| Vec3::new(entry(i, 0), entry(i, 1), entry(i, 2))))
}

/// Shortest rotation vector from `b` to `a`. Exactly zero for equal inputs.
pub(crate) fn rotation_error(a: Quat, b: Quat) -> Vec3 {
    let [ax, ay, az, aw] = a.to_array().map(f64::from);
    let [bx, by, bz, bw] = b.to_array().map(f64::from);
    let norm = bx * bx + by * by + bz * bz + bw * bw;
    let sign = if ax * bx + ay * by + az * bz + aw * bw < 0.0 { -1.0 } else { 1.0 };
    let scale = 2.0 * sign / norm;
    Vec3::new(
        (scale * ((ax * bw - aw * bx) + (az * by - ay * bz))) as f32,
        (scale * ((ay * bw - aw * by) + (ax * bz - az * bx))) as f32,
        (scale * ((az * bw - aw * bz) + (ay * bx - ax * by))) as f32,
    )
}

/// Solve a small system by elimination with row pivoting.
pub(crate) fn eliminate(m: &mut [[f64; 4]; 3], smallest: f64) -> Option<[f64; 3]> {
    for column in 0..3 {
        let mut pivot = column;
        for row in column + 1..3 {
            if m[row][column].abs() > m[pivot][column].abs() {
                pivot = row;
            }
        }
        if !m[pivot][column].is_finite() || m[pivot][column].abs() < smallest {
            return None;
        }
        m.swap(column, pivot);
        for row in column + 1..3 {
            let scale = m[row][column] / m[column][column];
            for j in column..4 {
                m[row][j] -= scale * m[column][j];
            }
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let rest = (row + 1..3).fold(m[row][3], |rest, j| rest - m[row][j] * x[j]);
        x[row] = rest / m[row][row];
    }
    Some(x)
}

/// Implicit midpoint of the free Euler top in body axes, then a Cayley turn.
pub(crate) fn predict_rotation(
    principal: Vec3,
    q: Quat,
    spin: Vec3,
    dt: f32,
) -> Result<Quat, Fault> {
    let reject = |message| Err(Fault::Rejected(StepFailure::AngularPrediction, message));
    let step = f64::from(dt);
    let rotation = matrix(q);
    let initial = to_local(&rotation, spin);
    let inertia = principal.to_array().map(f64::from);
    if !initial.iter().all(|x| x.is_finite()) || !inertia.iter().all(|&x| x.is_finite() && x > 0.0)
    {
        return Err(Fault::Rejected(StepFailure::Nonfinite, "invalid angular prediction state"));
    }
    let magnitude = initial.iter().fold(0.0, |sum, x| sum + x * x);
    if step * magnitude.sqrt() > 0.5 {
        return reject("angular travel exceeds half a radian per substep");
    }
    let tolerance = 1e-11 * magnitude.sqrt().max(1.0);
    let mut end = initial;
    let mut middle = initial;
    let mut converged = false;
    for iteration in 0..9 {
        middle = std::array::from_fn(|i| (initial[i] + end[i]) * 0.5);
        let mut system = [[0.0; 4]; 3];
        let mut error = 0.0f64;
        for i in 0..3 {
            let [j, k] = [(i + 1) % 3, (i + 2) % 3];
            let factor = step * (inertia[k] - inertia[j]) / inertia[i];
            let residual = end[i] - initial[i] + factor * middle[j] * middle[k];
            error = error.max(residual.abs());
            system[i][i] = 1.0;
            system[i][j] = factor * middle[k] * 0.5;
            system[i][k] = factor * middle[j] * 0.5;
            system[i][3] = -residual;
        }
        if error <= tolerance {
            converged = true;
            break;
        }
        if iteration == 8 {
            break;
        }
        let Some(correction) = eliminate(&mut system, 1e-14) else {
            return reject("singular angular prediction");
        };
        for (end, correction) in end.iter_mut().zip(correction) {
            *end += correction;
        }
    }
    let travel = step * middle.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
    if !converged || !travel.is_finite() || travel > 0.5 {
        return reject("angular prediction failed its accuracy budget");
    }
    Ok(turned(q, to_world(&rotation, middle) * dt))
}
