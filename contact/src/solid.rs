//! Small rigid fragments with a closed triangle surface and uniform density.
use crate::cap::Plane;
use glam::{DMat3, DVec3, Mat3, Quat, Vec3};

/// Shape in local coordinates with per-unit-mass inertia.
#[derive(Clone, Debug)]
pub struct Solid<const N: usize> {
    pub centroid: Vec3,
    pub volume: f32,
    points: [Vec3; N],
    inertia: Mat3,
    inverse: Mat3,
}

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub center: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    /// Angular momentum per unit mass in world coordinates.
    pub angular: Vec3,
}

fn outer(v: DVec3) -> DMat3 {
    DMat3::from_cols(v * v.x, v * v.y, v * v.z)
}

impl<const N: usize> Solid<N> {
    /// Faces must form a closed surface with consistent outward winding.
    /// Integrate signed tetrahedra relative to a nearby reference point.
    pub fn new(vertices: [Vec3; N], faces: &[[usize; 3]]) -> Option<Self> {
        let reference = vertices.first()?.as_dvec3();
        let mut volume = 0.;
        let mut first = DVec3::ZERO;
        let mut second = DMat3::ZERO;
        let p = vertices.map(|p| p.as_dvec3() - reference);
        for &[i, j, k] in faces {
            let (a, b, c) = (*p.get(i)?, *p.get(j)?, *p.get(k)?);
            let v = a.dot(b.cross(c)) / 6.;
            let sum = a + b + c;
            volume += v;
            first += sum * (v / 4.);
            second += (outer(sum) + outer(a) + outer(b) + outer(c)) * (v / 20.);
        }
        if !volume.is_finite() || volume <= 0. {
            return None;
        }
        let center = first / volume;
        let covariance = second * (1. / volume) - outer(center);
        let trace = covariance.x_axis.x + covariance.y_axis.y + covariance.z_axis.z;
        let tensor = DMat3::IDENTITY * trace - covariance;
        if tensor.determinant() <= 0. {
            return None;
        }
        let inertia = tensor.as_mat3();
        let inverse = tensor.inverse().as_mat3();
        let centroid = (reference + center).as_vec3();
        if !inertia.is_finite() || !inverse.is_finite() || !centroid.is_finite() {
            return None;
        }
        Some(Self {
            volume: volume as f32,
            centroid,
            inertia,
            inverse,
            points: vertices.map(|v| v - centroid),
        })
    }

    pub fn momentum(&self, rotation: Quat, omega: Vec3) -> Vec3 {
        rotation * (self.inertia * (rotation.inverse() * omega))
    }
    fn spin(&self, rotation: Quat, angular: Vec3) -> Vec3 {
        rotation * (self.inverse * (rotation.inverse() * angular))
    }

    /// Resolve a point contact using each solid's volume as its relative mass.
    /// `normal` points from `b` to `a`; positions are deliberately untouched.
    /// Returns the normal impulse applied to `a`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_mixed(
        &self,
        other: &Self,
        a: &mut Motion,
        b: &mut Motion,
        point: Vec3,
        normal: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        if !self.volume.is_finite()
            || !other.volume.is_finite()
            || self.volume <= 0.
            || other.volume <= 0.
        {
            return 0.;
        }
        let inverse_mass_a = self.volume.recip();
        let inverse_mass_b = other.volume.recip();
        if !inverse_mass_a.is_finite() || !inverse_mass_b.is_finite() {
            return 0.;
        }
        self.resolve_with_inverse_masses(
            other,
            a,
            b,
            point,
            normal,
            restitution,
            friction,
            inverse_mass_a,
            inverse_mass_b,
        )
    }

    /// Resolve a point contact between two identical, unit-mass solids.
    /// `normal` points from `b` to `a`; positions are deliberately untouched.
    /// Returns the normal impulse applied to `a`.
    pub fn resolve_pair(
        &self,
        a: &mut Motion,
        b: &mut Motion,
        point: Vec3,
        normal: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        self.resolve_with_inverse_masses(self, a, b, point, normal, restitution, friction, 1., 1.)
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_with_inverse_masses(
        &self,
        other: &Self,
        a: &mut Motion,
        b: &mut Motion,
        point: Vec3,
        normal: Vec3,
        restitution: f32,
        friction: f32,
        inverse_mass_a: f32,
        inverse_mass_b: f32,
    ) -> f32 {
        let n = normal.normalize_or_zero();
        if n == Vec3::ZERO || !point.is_finite() {
            return 0.;
        }

        let ra = point - a.center;
        let rb = point - b.center;
        let rotation_a = a.rotation;
        let rotation_b = b.rotation;
        let contact_velocity = |shape: &Self, body: &Motion, arm: Vec3| {
            body.velocity + shape.spin(body.rotation, body.angular).cross(arm)
        };
        let response = |axis: Vec3| {
            let ta = ra.cross(axis);
            let tb = rb.cross(axis);
            (inverse_mass_a + inverse_mass_b) * axis
                + self.spin(rotation_a, ta * inverse_mass_a).cross(ra)
                + other.spin(rotation_b, tb * inverse_mass_b).cross(rb)
        };
        let apply = |impulse: Vec3, a: &mut Motion, b: &mut Motion| {
            a.velocity += impulse * inverse_mass_a;
            a.angular += ra.cross(impulse) * inverse_mass_a;
            b.velocity -= impulse * inverse_mass_b;
            b.angular -= rb.cross(impulse) * inverse_mass_b;
        };

        let relative = contact_velocity(self, a, ra) - contact_velocity(other, b, rb);
        let closing = -relative.dot(n);
        if !closing.is_finite() || closing <= 0. {
            return 0.;
        }
        let rn = response(n);
        let normal_effective = n.dot(rn);
        if !normal_effective.is_finite() || normal_effective <= 0. {
            return 0.;
        }
        let normal_impulse = (1. + restitution.clamp(0., 1.)) * closing / normal_effective;
        let post_normal = relative + rn * normal_impulse;
        let slip = post_normal - n * post_normal.dot(n);
        let mut total = normal_impulse * n;
        if friction > 0. && slip.length_squared() > 0. && slip.is_finite() {
            let t0 = if n.x.abs() < 0.9 {
                n.cross(Vec3::X).normalize()
            } else {
                n.cross(Vec3::Y).normalize()
            };
            let t1 = n.cross(t0);
            // Eliminate the normal equation from the 3x3 contact matrix.
            // Each tangent impulse includes the normal correction needed to
            // keep the outgoing speed at the requested restitution.
            let u0 = t0 - n * (t0.dot(rn) / normal_effective);
            let u1 = t1 - n * (t1.dot(rn) / normal_effective);
            let r0 = response(u0);
            let r1 = response(u1);
            let k00 = t0.dot(r0);
            let k01 = t0.dot(r1);
            let k11 = t1.dot(r1);
            let determinant = k00 * k11 - k01 * k01;
            if determinant.is_finite() && determinant > 0. {
                let s0 = slip.dot(t0);
                let s1 = slip.dot(t1);
                let correction = u0 * ((k01 * s1 - k11 * s0) / determinant)
                    + u1 * ((k01 * s0 - k00 * s1) / determinant);
                let dn = correction.dot(n);
                let tangent = (correction - dn * n).length();
                // |t| * f <= mu * (normal_impulse + f * dn)
                let mut fraction = if tangent > friction * (normal_impulse + dn) {
                    friction * normal_impulse / (tangent - friction * dn)
                } else {
                    1.
                };
                // For strongly coupled elastic contacts, enforcing a sticking
                // exit velocity can add energy. Limit the correction to the
                // positive root of the impulse work quadratic in that case.
                let loss = 0.5 * normal_impulse * (closing - post_normal.dot(n)).max(0.);
                let linear = correction.dot(post_normal);
                let quadratic = 0.5 * correction.dot(response(correction));
                if fraction * (linear + fraction * quadratic) > loss && quadratic > 0. {
                    let root = (linear * linear + 4. * quadratic * loss).sqrt();
                    fraction = if linear > 0. {
                        2. * loss / (root + linear)
                    } else {
                        (root - linear) / (2. * quadratic)
                    };
                }
                if correction.is_finite() && fraction.is_finite() {
                    total += correction * fraction;
                }
            }
        }
        apply(total, a, b);
        total.dot(n)
    }
    /// Integrate a ballistic step. Evaluate the world inertia at the
    /// midpoint while holding angular momentum constant in free flight.
    pub fn advance(&self, body: &mut Motion, acceleration: Vec3, dt: f32) {
        body.center += (body.velocity + acceleration * (0.5 * dt)) * dt;
        body.velocity += acceleration * dt;
        let w = self.spin(body.rotation, body.angular);
        let mid = Quat::from_scaled_axis(w * (0.5 * dt)) * body.rotation;
        let turn = self.spin(mid.normalize(), body.angular) * dt;
        body.rotation = (Quat::from_scaled_axis(turn) * body.rotation).normalize();
    }

    /// Signed distance of the nearest vertex from the supporting plane.
    pub fn clearance(&self, body: &Motion, plane: Plane) -> f32 {
        self.clearance_scaled(body, plane, 1.)
    }

    /// Signed distance of the nearest scaled vertex from the supporting plane.
    pub fn clearance_scaled(&self, body: &Motion, plane: Plane, scale: f32) -> f32 {
        let n = body.rotation.inverse() * plane.normal;
        let nearest = self
            .points
            .iter()
            .map(|p| scale * p.dot(n))
            .fold(f32::INFINITY, f32::min);
        plane.normal.dot(body.center) + nearest - plane.distance
    }

    /// Resolve all vertices touching a static plane. Positions never feed
    /// numerical correction energy back into the velocity.
    pub fn resolve(&self, body: &mut Motion, plane: Plane) -> f32 {
        self.resolve_scaled(body, plane, 1.)
    }

    /// Resolve all scaled vertices touching a static plane. `body.angular`
    /// stays in the reference shape's inertia basis, so a fading fragment
    /// keeps its angular velocity while contact torques are rescaled back.
    pub fn resolve_scaled(&self, body: &mut Motion, plane: Plane, scale: f32) -> f32 {
        let depth = -self.clearance_scaled(body, plane, scale);
        if depth < 0. {
            return 0.;
        }
        let n = plane.normal;
        body.center += n * depth;
        let mut total = 0.;
        for point in self.points {
            let r = body.rotation * (point * scale);
            if (body.center + r).dot(n) - plane.distance > 0.0001 {
                continue;
            }
            let velocity = body.velocity + self.spin(body.rotation, body.angular).cross(r);
            let speed = -velocity.dot(n);
            if speed <= 0. {
                continue;
            }
            let effective = |axis: Vec3| {
                let torque = r.cross(axis);
                // A separately authored shape scaled by `scale` has inertia
                // `scale² * inertia`, while angular state remains reference-sized.
                let angular = if scale == 0. {
                    Vec3::ZERO
                } else {
                    self.spin(body.rotation, torque) / scale.powi(2)
                };
                1. + torque.dot(angular)
            };
            let bounce = if speed > 0.45 { plane.restitution } else { 0. };
            let j = speed * (1. + bounce) / effective(n);
            total += j;
            body.velocity += n * j;
            if scale != 0. {
                body.angular += r.cross(n * j) / scale.powi(2);
            }
            let v = body.velocity + self.spin(body.rotation, body.angular).cross(r);
            let slip = v.reject_from_normalized(n);
            if let Some(t) = slip.try_normalize() {
                let drag = -t * (slip.length() / effective(t)).min(j * plane.friction);
                body.velocity += drag;
                if scale != 0. {
                    body.angular += r.cross(drag) / scale.powi(2);
                }
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    fn tetra(offset: Vec3) -> Solid<4> {
        Solid::new(
            [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|x| x + offset),
            &FACES,
        )
        .unwrap()
    }
    fn scaled_tetra(scale: f32) -> Solid<4> {
        Solid::new(
            [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|point| point * scale),
            &FACES,
        )
        .unwrap()
    }
    fn pair_energy(shape: &Solid<4>, a: &Motion, b: &Motion) -> f32 {
        0.5 * (a.velocity.length_squared()
            + b.velocity.length_squared()
            + a.angular.dot(shape.spin(a.rotation, a.angular))
            + b.angular.dot(shape.spin(b.rotation, b.angular)))
    }
    fn pair_angular_momentum(a: &Motion, b: &Motion) -> Vec3 {
        a.center.cross(a.velocity) + a.angular + b.center.cross(b.velocity) + b.angular
    }
    fn mixed_energy(a_shape: &Solid<4>, b_shape: &Solid<4>, a: &Motion, b: &Motion) -> f32 {
        0.5 * (a_shape.volume
            * (a.velocity.length_squared() + a.angular.dot(a_shape.spin(a.rotation, a.angular)))
            + b_shape.volume
                * (b.velocity.length_squared()
                    + b.angular.dot(b_shape.spin(b.rotation, b.angular))))
    }
    fn mixed_angular_momentum(
        a_shape: &Solid<4>,
        b_shape: &Solid<4>,
        a: &Motion,
        b: &Motion,
    ) -> Vec3 {
        a_shape.volume * (a.center.cross(a.velocity) + a.angular)
            + b_shape.volume * (b.center.cross(b.velocity) + b.angular)
    }
    fn contact_velocity(shape: &Solid<4>, body: &Motion, point: Vec3) -> Vec3 {
        body.velocity
            + shape
                .spin(body.rotation, body.angular)
                .cross(point - body.center)
    }
    #[test]
    fn translated_tetra_keeps_volume_centroid_and_inertia() {
        let base = Vec3::new(15., -42., 80.);
        let shape = tetra(base);
        assert!((shape.volume - 1. / 6.).abs() < 1e-7);
        assert_eq!(shape.centroid, base + Vec3::splat(0.25));
        let angular = shape.momentum(Quat::IDENTITY, Vec3::X);
        assert!(angular.distance(Vec3::new(0.075, 0.0125, 0.0125)) < 1e-6);
        assert!(Solid::new([Vec3::ZERO; 4], &FACES).is_none());
    }
    #[test]
    fn angled_impact_trades_speed_for_spin_without_gaining_energy() {
        let shape = tetra(Vec3::ZERO);
        let floor = Plane {
            normal: Vec3::Z,
            distance: 0.,
            restitution: 0.4,
            friction: 0.25,
        };
        let mut body = Motion {
            center: Vec3::Z * 0.7,
            rotation: Quat::from_rotation_x(0.53) * Quat::from_rotation_y(0.47),
            velocity: Vec3::new(1., 0., -5.),
            angular: Vec3::ZERO,
        };
        let initial = body.velocity.length_squared();
        let mut hits = 0;
        for _ in 0..120 {
            shape.advance(&mut body, Vec3::ZERO, 1. / 120.);
            hits += usize::from(shape.resolve(&mut body, floor) > 0.);
            assert!(shape.clearance(&body, floor) >= -1e-5);
            let energy = body.velocity.length_squared()
                + body.angular.dot(shape.spin(body.rotation, body.angular));
            assert!(energy <= initial + 0.001);
        }
        assert!(hits > 0 && body.angular.length() > 0.01);
    }
    #[test]
    fn scaled_contact_matches_authored_scaled_shape() {
        let scale = 0.4;
        let shape = tetra(Vec3::ZERO);
        let scaled = Solid::new(
            [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|point| point * scale),
            &FACES,
        )
        .unwrap();
        let floor = Plane {
            normal: Vec3::Z,
            distance: 0.,
            restitution: 0.4,
            friction: 0.25,
        };
        let reference = Motion {
            center: Vec3::Z * 0.1,
            rotation: Quat::from_rotation_x(0.53) * Quat::from_rotation_y(0.47),
            velocity: Vec3::new(1., 0., -5.),
            angular: Vec3::new(0.03, -0.02, 0.01),
        };
        let mut scaled_body = reference;
        let mut authored_body = Motion {
            angular: reference.angular * scale.powi(2),
            ..reference
        };

        let impulse = shape.resolve_scaled(&mut scaled_body, floor, scale);
        let authored_impulse = scaled.resolve(&mut authored_body, floor);

        assert!((impulse - authored_impulse).abs() < 1e-5);
        assert!(scaled_body.center.distance(authored_body.center) < 1e-5);
        assert!(scaled_body.velocity.distance(authored_body.velocity) < 1e-5);
        assert!(
            scaled_body
                .angular
                .distance(authored_body.angular / scale.powi(2))
                < 1e-5
        );
        assert!(
            (shape.clearance_scaled(&scaled_body, floor, scale)
                - scaled.clearance(&authored_body, floor))
            .abs()
                < 1e-5
        );
    }
    #[test]
    fn zero_scale_is_a_finite_point_contact() {
        let shape = tetra(Vec3::ZERO);
        let floor = Plane {
            normal: Vec3::Z,
            distance: 0.,
            restitution: 0.,
            friction: 0.25,
        };
        let mut body = Motion {
            center: -Vec3::Z,
            rotation: Quat::IDENTITY,
            velocity: -Vec3::Z,
            angular: Vec3::new(0.03, -0.02, 0.01),
        };
        let angular = body.angular;

        assert!(shape.resolve_scaled(&mut body, floor, 0.).is_finite());
        assert!(shape.clearance_scaled(&body, floor, 0.).abs() < 1e-6);
        assert!(body.center.is_finite() && body.velocity.is_finite());
        assert_eq!(body.angular, angular);
    }
    #[test]
    fn off_center_elastic_pair_preserves_momentum_and_energy() {
        let shape = tetra(Vec3::ZERO);
        let point = Vec3::new(0., 0.35, -0.2);
        let mut a = Motion {
            center: Vec3::X,
            rotation: Quat::from_rotation_y(0.4),
            velocity: Vec3::new(-4., 0.7, -0.3),
            angular: Vec3::new(0.2, -0.1, 0.35),
        };
        let mut b = Motion {
            center: -Vec3::X,
            rotation: Quat::from_rotation_z(-0.3),
            velocity: Vec3::new(0.4, -0.2, 0.1),
            angular: Vec3::new(-0.15, 0.25, -0.05),
        };
        let linear = a.velocity + b.velocity;
        let angular = pair_angular_momentum(&a, &b);
        let energy = pair_energy(&shape, &a, &b);
        let a_spin = a.angular;
        let b_spin = b.angular;

        let impulse = shape.resolve_pair(&mut a, &mut b, point, Vec3::X, 1., 0.);

        assert!(impulse > 0.);
        assert!((a.velocity + b.velocity).distance(linear) < 1e-5);
        assert!(pair_angular_momentum(&a, &b).distance(angular) < 1e-5);
        assert!((pair_energy(&shape, &a, &b) - energy).abs() < 2e-5);
        assert!(a.angular.distance(a_spin) > 0.01 && b.angular.distance(b_spin) > 0.01);
    }
    #[test]
    fn resolve_pair_keeps_unit_mass_impulse_for_scaled_volume() {
        let shape = scaled_tetra(3.);
        let mut a = Motion {
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: -3. * Vec3::X,
            angular: Vec3::ZERO,
        };
        let mut b = Motion {
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::X,
            angular: Vec3::ZERO,
        };

        let impulse = shape.resolve_pair(&mut a, &mut b, Vec3::ZERO, Vec3::X, 0.5, 0.);

        assert!((impulse - 3.).abs() < 1e-6);
        assert!(a.velocity.length() < 1e-6);
        assert!((b.velocity + 2. * Vec3::X).length() < 1e-6);
    }
    #[test]
    fn off_center_pair_friction_removes_post_impact_slip() {
        let shape = tetra(Vec3::ZERO);
        let point = Vec3::new(0., 0.4, 0.25);
        let mut a = Motion {
            center: Vec3::X,
            rotation: Quat::from_rotation_z(0.35),
            velocity: Vec3::new(-3., 2., -1.),
            angular: Vec3::new(0.1, 0.2, -0.15),
        };
        let mut b = Motion {
            center: -Vec3::X,
            rotation: Quat::from_rotation_y(-0.25),
            velocity: Vec3::new(0.2, -0.4, 0.3),
            angular: Vec3::new(-0.1, 0.05, 0.2),
        };
        let normal = Vec3::X;
        let before = contact_velocity(&shape, &a, point) - contact_velocity(&shape, &b, point);
        let before_slip = (before - normal * before.dot(normal)).length();
        let energy = pair_energy(&shape, &a, &b);

        assert!(shape.resolve_pair(&mut a, &mut b, point, normal, 0.4, 10.) > 0.);

        let after = contact_velocity(&shape, &a, point) - contact_velocity(&shape, &b, point);
        let after_slip = (after - normal * after.dot(normal)).length();
        assert!((after.dot(normal) + 0.4 * before.dot(normal)).abs() < 2e-5);
        assert!(after_slip < 2e-5 && after_slip < before_slip);
        assert!(pair_energy(&shape, &a, &b) <= energy + 2e-5);
    }
    #[test]
    fn unequal_mass_elastic_pair_preserves_physical_momentum_and_energy() {
        let small = tetra(Vec3::ZERO);
        let large = scaled_tetra(2.);
        let point = Vec3::new(0., 0.35, -0.2);
        let mut a = Motion {
            center: Vec3::X,
            rotation: Quat::from_rotation_y(0.4),
            velocity: Vec3::new(-4., 0.7, -0.3),
            angular: Vec3::new(0.2, -0.1, 0.35),
        };
        let mut b = Motion {
            center: -Vec3::X,
            rotation: Quat::from_rotation_z(-0.3),
            velocity: Vec3::new(0.4, -0.2, 0.1),
            angular: Vec3::new(-0.15, 0.25, -0.05),
        };
        let linear = small.volume * a.velocity + large.volume * b.velocity;
        let angular = mixed_angular_momentum(&small, &large, &a, &b);
        let energy = mixed_energy(&small, &large, &a, &b);

        assert!(small.resolve_mixed(&large, &mut a, &mut b, point, Vec3::X, 1., 0.) > 0.);

        assert!((small.volume * a.velocity + large.volume * b.velocity).distance(linear) < 2e-6);
        assert!(mixed_angular_momentum(&small, &large, &a, &b).distance(angular) < 2e-6);
        assert!((mixed_energy(&small, &large, &a, &b) - energy).abs() < 2e-6);
    }
    #[test]
    fn unequal_mass_pair_friction_removes_post_impact_slip() {
        let small = tetra(Vec3::ZERO);
        let large = scaled_tetra(2.);
        let point = Vec3::new(0., 0.4, 0.25);
        let mut a = Motion {
            center: Vec3::X,
            rotation: Quat::from_rotation_z(0.35),
            velocity: Vec3::new(-3., 2., -1.),
            angular: Vec3::new(0.1, 0.2, -0.15),
        };
        let mut b = Motion {
            center: -Vec3::X,
            rotation: Quat::from_rotation_y(-0.25),
            velocity: Vec3::new(0.2, -0.4, 0.3),
            angular: Vec3::new(-0.1, 0.05, 0.2),
        };
        let normal = Vec3::X;
        let before = contact_velocity(&small, &a, point) - contact_velocity(&large, &b, point);
        let before_slip = (before - normal * before.dot(normal)).length();
        let energy = mixed_energy(&small, &large, &a, &b);

        assert!(small.resolve_mixed(&large, &mut a, &mut b, point, normal, 0.4, 10.) > 0.);

        let after = contact_velocity(&small, &a, point) - contact_velocity(&large, &b, point);
        let after_slip = (after - normal * after.dot(normal)).length();
        assert!((after.dot(normal) + 0.4 * before.dot(normal)).abs() < 2e-5);
        assert!(after_slip < 2e-5 && after_slip < before_slip);
        assert!(mixed_energy(&small, &large, &a, &b) <= energy + 2e-6);
    }

    #[test]
    fn sliding_mixed_contacts_respect_restitution_friction_and_energy() {
        let small = scaled_tetra(0.65);
        let large = scaled_tetra(1.4);
        for i in 0..64 {
            let theta = i as f32 * 0.173;
            let point = Vec3::new(0., theta.sin() * 0.31, theta.cos() * 0.19);
            for (bounce, mu) in [(0., 0.25), (0.34, 0.19), (0.95, 0.5), (1., 2.)] {
                let mut a = Motion {
                    center: 0.28 * Vec3::X,
                    rotation: Quat::from_rotation_y(theta),
                    velocity: Vec3::new(-3., 2. * theta.cos(), theta.sin()),
                    angular: Vec3::ZERO,
                };
                let mut b = Motion {
                    center: -0.6 * Vec3::X,
                    rotation: Quat::from_rotation_z(-theta),
                    velocity: Vec3::ZERO,
                    angular: Vec3::ZERO,
                };
                let energy = mixed_energy(&small, &large, &a, &b);
                let normal =
                    small.resolve_mixed(&large, &mut a, &mut b, point, Vec3::X, bounce, mu);
                let out = contact_velocity(&small, &a, point) - contact_velocity(&large, &b, point);
                assert!((out.x - 3. * bounce).abs() < 2e-5, "{out:?} e={bounce}");
                let impulse = -large.volume * b.velocity;
                assert!((impulse.x - normal).abs() < 1e-6 && normal > 0.);
                assert!(impulse.reject_from_normalized(Vec3::X).length() <= mu * normal + 1e-6);
                assert!(mixed_energy(&small, &large, &a, &b) <= energy + 2e-6);
            }
        }
    }
}
