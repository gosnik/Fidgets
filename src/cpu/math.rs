//! Math in the order of operations of the archived solver. The quaternions of
//! glam and fused operations would round differently.
//!
//! Adapted from `archive/third_party/avbd/maths.h`:
//!
//! Copyright (c) 2026 Chris Giles
//!
//! Permission to use, copy, modify, distribute and sell this software
//! and its documentation for any purpose is hereby granted without fee,
//! provided that the above copyright notice appear in all copies.
//! Chris Giles makes no representations about the suitability
//! of this software for any purpose.
//! It is provided "as is" without express or implied warranty.

use std::ops::{Add, AddAssign, Index, IndexMut, Mul, Neg, Sub};

pub(crate) use glam::{BVec3A, Vec3A};
use glam::{Mat3A, Vec4, Vec4Swizzles};
pub use glam::{Quat, Vec3};

pub(crate) fn finite(v: Vec3) -> bool {
    v.is_finite()
}

/// Scale a vector down to a maximum length.
pub(crate) fn bounded(v: Vec3, limit: f32) -> Vec3 {
    let length = v.length();
    if length > limit {
        v * (limit / length)
    } else {
        v
    }
}

/// Signed volume of a tetrahedron.
pub(crate) fn volume([a, b, c, d]: [Vec3; 4]) -> f32 {
    (b - a).dot((c - a).cross(d - a)) / 6.0
}

pub(crate) fn tangent(v: Vec3, normal: Vec3) -> Vec3 {
    v - normal * v.dot(normal)
}

/// Clip a tangential vector to an isotropic Coulomb disk.
pub(crate) fn friction_disk(v: Vec3, radius: f32) -> Vec3 {
    if radius <= 0.0 {
        Vec3::ZERO
    } else {
        bounded(v, radius)
    }
}

pub(crate) fn normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.length_squared() > 1e-12 {
        v / v.length()
    } else {
        fallback
    }
}

/// Three rows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3(pub [Vec3; 3]);

impl Mat3 {
    pub const IDENTITY: Self = Self([Vec3::X, Vec3::Y, Vec3::Z]);

    pub fn diagonal(value: f32) -> Self {
        Self([Vec3::X * value, Vec3::Y * value, Vec3::Z * value])
    }

    pub fn column(&self, index: usize) -> Vec3 {
        Vec3::new(self.0[0][index], self.0[1][index], self.0[2][index])
    }

    pub fn transpose(&self) -> Self {
        Self([self.column(0), self.column(1), self.column(2)])
    }

    pub fn determinant(&self) -> f32 {
        self.0[0].dot(self.0[1].cross(self.0[2]))
    }

    pub fn outer(a: Vec3, b: Vec3) -> Self {
        Self([b * a.x, b * a.y, b * a.z])
    }

    pub fn is_finite(&self) -> bool {
        self.0.iter().all(|row| row.is_finite())
    }
}

impl Index<usize> for Mat3 {
    type Output = Vec3;
    fn index(&self, row: usize) -> &Vec3 {
        &self.0[row]
    }
}

impl IndexMut<usize> for Mat3 {
    fn index_mut(&mut self, row: usize) -> &mut Vec3 {
        &mut self.0[row]
    }
}

impl Add for Mat3 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self([self[0] + other[0], self[1] + other[1], self[2] + other[2]])
    }
}

impl AddAssign for Mat3 {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Mat3 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self([self[0] - other[0], self[1] - other[1], self[2] - other[2]])
    }
}

impl Neg for Mat3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.map(|row| -row))
    }
}

impl Mul<f32> for Mat3 {
    type Output = Self;
    fn mul(self, scale: f32) -> Self {
        Self(self.0.map(|row| row * scale))
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3::new(self[0].dot(v), self[1].dot(v), self[2].dot(v))
    }
}

impl Mul for Mat3 {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        let columns = other.transpose();
        Self(
            self.0.map(|row| {
                Vec3::new(row.dot(columns[0]), row.dot(columns[1]), row.dot(columns[2]))
            }),
        )
    }
}

fn quat_mul(a: Quat, b: Quat) -> Quat {
    // Sums the products in the order of the parts of `a`, beginning with w.
    let (a, b) = (Vec4::from(a), Vec4::from(b));
    let sum = a.wwww() * b
        + a.xxxx() * (b.wzyx() * Vec4::new(1.0, -1.0, 1.0, -1.0))
        + a.yyyy() * (b.zwxy() * Vec4::new(1.0, 1.0, -1.0, -1.0))
        + a.zzzz() * (b.yxwz() * Vec4::new(-1.0, 1.0, 1.0, -1.0));
    Quat::from_vec4(sum)
}

fn quat_length_squared(q: Quat) -> f32 {
    q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
}

pub(crate) fn conjugate(q: Quat) -> Quat {
    Quat::from_xyzw(-q.x, -q.y, -q.z, q.w)
}

pub(crate) fn normalize(q: Quat) -> Quat {
    let length = quat_length_squared(q).sqrt();
    Quat::from_vec4(Vec4::from(q) / length)
}

/// Rotation vector from `b` to `a`, to first order.
pub(crate) fn rotation_between(a: Quat, b: Quat) -> Vec3 {
    let norm = quat_length_squared(b);
    let inverse = Quat::from_vec4(Vec4::from(conjugate(b)) / norm);
    let delta = quat_mul(a, inverse);
    Vec3::new(delta.x, delta.y, delta.z) * 2.0
}

/// Turn by a small rotation vector.
pub(crate) fn turned(q: Quat, v: Vec3) -> Quat {
    let d = quat_mul(Quat::from_xyzw(v.x, v.y, v.z, 0.0), q);
    normalize(Quat::from_vec4(Vec4::from(q) + Vec4::from(d) * 0.5))
}

pub(crate) fn rotate(q: Quat, v: Vec3) -> Vec3 {
    let (u, v) = (Vec3A::from_vec4(q.into()), Vec3A::from(v));
    let t = u.cross(v) * 2.0;
    (v + t * q.w + u.cross(t)).into()
}

pub(crate) fn transform(position: Vec3, rotation: Quat, v: Vec3) -> Vec3 {
    rotate(rotation, v) + position
}

pub(crate) fn skew(r: Vec3) -> Mat3 {
    Mat3([Vec3::new(0.0, -r.z, r.y), Vec3::new(r.z, 0.0, -r.x), Vec3::new(-r.y, r.x, 0.0)])
}

/// Two tangents that complete a normal.
pub(crate) fn orthonormal(normal: Vec3) -> Mat3 {
    let first = if normal.x.abs() > normal.z.abs() {
        Vec3::new(-normal.y, normal.x, 0.0)
    } else {
        Vec3::new(0.0, -normal.z, normal.y)
    };
    let first = first / first.length();
    Mat3([normal, first, normal.cross(first)])
}

/// Three columns in SIMD lanes. Sums and products round like those of [`Mat3`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Columns(pub [Vec3A; 3]);

impl Columns {
    pub fn new(m: &Mat3) -> Self {
        let [a, b, c] = &m.0;
        Self([Vec3A::new(a.x, b.x, c.x), Vec3A::new(a.y, b.y, c.y), Vec3A::new(a.z, b.z, c.z)])
    }

    #[inline(always)]
    pub fn rows(&self) -> [Vec3A; 3] {
        let [x, y, z] = self.0;
        let rows = Mat3A::from_cols(x, y, z).transpose();
        [rows.x_axis, rows.y_axis, rows.z_axis]
    }

    #[inline(always)]
    pub fn add_diagonal(&mut self, values: Vec3) {
        // Negative zeros change nothing.
        self.0[0] += Vec3A::new(values.x, -0.0, -0.0);
        self.0[1] += Vec3A::new(-0.0, values.y, -0.0);
        self.0[2] += Vec3A::new(-0.0, -0.0, values.z);
    }

    /// Add the transpose of `left` times `right`, both given by their rows.
    #[inline(always)]
    pub fn add_product(&mut self, left: &[Vec3A; 3], right: &[Vec3A; 3]) {
        let [a, b, c] = right;
        self.0[0] += left[0] * a.x + left[1] * b.x + left[2] * c.x;
        self.0[1] += left[0] * a.y + left[1] * b.y + left[2] * c.y;
        self.0[2] += left[0] * a.z + left[1] * b.z + left[2] * c.z;
    }
}

impl AddAssign for Columns {
    fn add_assign(&mut self, other: Self) {
        for (column, other) in self.0.iter_mut().zip(other.0) {
            *column += other;
        }
    }
}

impl Mul<Vec3A> for Columns {
    type Output = Vec3A;
    #[inline(always)]
    fn mul(self, v: Vec3A) -> Vec3A {
        combine(&self.0, v.into())
    }
}

/// Rows in SIMD lanes.
#[inline(always)]
pub(crate) fn lanes(m: &Mat3) -> [Vec3A; 3] {
    let [a, b, c] = m.0;
    [a.into(), b.into(), c.into()]
}

/// Sum of three vectors with a weight each.
#[inline(always)]
pub(crate) fn combine(vectors: &[Vec3A; 3], weights: Vec3) -> Vec3A {
    vectors[0] * weights.x + vectors[1] * weights.y + vectors[2] * weights.z
}

fn solve3(a: &Columns, b: Vec3) -> Vec3 {
    let a = |row: usize, column: usize| a.0[column][row];
    let d1 = a(0, 0);
    let [l21, l31] = [a(1, 0) / d1, a(2, 0) / d1];
    let d2 = a(1, 1) - l21 * l21 * d1;
    let l32 = (a(2, 1) - l21 * l31 * d1) / d2;
    let d3 = a(2, 2) - (l31 * l31 * d1 + l32 * l32 * d2);
    let y2 = b.y - l21 * b.x;
    let y3 = b.z - l31 * b.x - l32 * y2;
    let z3 = y3 / d3;
    let z2 = y2 / d2 - l32 * z3;
    Vec3::new(b.x / d1 - l21 * z2 - l31 * z3, z2, z3)
}

/// Solve a symmetric 6x6 system by LDL, using the lower triangle.
pub(crate) fn solve6(
    linear: &Columns,
    angular: &Columns,
    cross: &Columns,
    b: [Vec3A; 2],
) -> [Vec3; 2] {
    if cross.0 == [Vec3A::ZERO; 3] {
        return [solve3(linear, b[0].into()), solve3(angular, b[1].into())];
    }
    // Columns of L in two halves. What is above the diagonal is not used.
    let mut l = [[Vec3A::ZERO; 2]; 6];
    let mut d = [0.0f32; 6];
    let part = |halves: &[Vec3A; 2], row: usize| halves[row / 3][row % 3];
    for column in 0..3 {
        let mut rest = [linear.0[column], cross.0[column]];
        let mut used = 0.0;
        for k in 0..column {
            let scale = l[k][0][column];
            used += scale * scale * d[k];
            rest[0] -= l[k][0] * scale * d[k];
            rest[1] -= l[k][1] * scale * d[k];
        }
        d[column] = linear.0[column][column] - used;
        l[column] = [rest[0] / d[column], rest[1] / d[column]];
    }
    for column in 0..3 {
        let mut rest = angular.0[column];
        let mut used = 0.0;
        for k in 0..3 + column {
            let scale = l[k][1][column];
            used += scale * scale * d[k];
            rest -= l[k][1] * scale * d[k];
        }
        d[3 + column] = angular.0[column][column] - used;
        l[3 + column][1] = rest / d[3 + column];
    }
    let [mut upper, mut lower] = b;
    let mut y = [0.0f32; 6];
    for k in 0..3 {
        y[k] = upper[k];
        upper -= l[k][0] * y[k];
        lower -= l[k][1] * y[k];
    }
    for k in 0..3 {
        y[3 + k] = lower[k];
        lower -= l[3 + k][1] * y[3 + k];
    }
    let mut x = [0.0f32; 6];
    for row in (0..6).rev() {
        let mut rest = y[row] / d[row];
        for k in row + 1..6 {
            rest -= part(&l[row], k) * x[k];
        }
        x[row] = rest;
    }
    [Vec3::new(x[0], x[1], x[2]), Vec3::new(x[3], x[4], x[5])]
}
