//! Scalar math in the order of operations of the archived solver. SIMD
//! quaternions and fused operations would round differently.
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
