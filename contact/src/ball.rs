use glam::Vec3;

/// A solid sphere with mass supplied at contact time. Angular velocity is measured in radians per
/// second; its moment of inertia is `2 m r² / 5`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ball {
    pub velocity: Vec3,
    pub spin: Vec3,
    pub radius: f32,
}

impl Ball {
    /// Resolve this ball against a surface with prescribed velocity at the
    /// contact point. This is useful for flippers, conveyor belts and other
    /// kinematic pinball hardware: `surface_velocity` is the velocity at the
    /// point returned by a sweep, rather than the body's centre velocity.
    ///
    /// `normal` points from the surface toward the ball. The return value is
    /// the positive normal closing speed before the impulse. A separating
    /// contact leaves the ball unchanged and returns zero.
    pub fn collide_surface(
        &mut self,
        normal: Vec3,
        surface_velocity: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        if !surface_velocity.is_finite() {
            return 0.;
        }
        // Resolve in the surface frame using the same inertia and friction
        // as a stationary plane. Preserve separating velocities exactly.
        let before = self.velocity;
        self.velocity -= surface_velocity;
        let closing = self.collide(None, normal, restitution, friction);
        if closing > 0. {
            self.velocity += surface_velocity;
        } else {
            self.velocity = before;
        }
        closing
    }

    /// Resolves this ball against an equal-mass ball or a static plane.
    ///
    /// `normal` points from `other` (or the plane) toward `self`. The return
    /// value is the positive normal closing speed before the impulse. A
    /// non-approaching contact leaves both balls unchanged and returns zero.
    pub fn collide(
        &mut self,
        other: Option<&mut Ball>,
        normal: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        let inverse = if other.is_some() { [1., 1.] } else { [1., 0.] };
        self.resolve(other, inverse, normal, restitution, friction)
    }

    /// Resolve two solid spheres. Masses are in [self, other] order and
    /// must be finite and positive. Only their ratio affects the response.
    pub fn collide_pair(
        &mut self,
        other: &mut Ball,
        masses: [f32; 2],
        normal: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        let [a, b] = masses;
        if !masses.iter().all(|m| m.is_finite() && *m > 0.) {
            return 0.;
        }
        // Scale reciprocal masses by the smaller mass so the impulse
        // denominator stays in [1,2] even for very small spheres.
        let scale = a.min(b);
        self.resolve(
            Some(other),
            [scale / a, scale / b],
            normal,
            restitution,
            friction,
        )
    }

    fn resolve(
        &mut self,
        other: Option<&mut Ball>,
        inverse: [f32; 2],
        normal: Vec3,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        let normal = normal.normalize_or_zero();
        if normal == Vec3::ZERO {
            return 0.;
        }

        let radius = self.radius.max(0.);
        let arm = -normal * radius;
        let self_contact_velocity = self.velocity + self.spin.cross(arm);
        let restitution = restitution.clamp(0., 1.);
        let friction = friction.max(0.);

        let (other_velocity, other_spin, other_radius) = match other.as_deref() {
            Some(other) => (other.velocity, other.spin, other.radius.max(0.)),
            None => (Vec3::ZERO, Vec3::ZERO, 0.),
        };
        let other_arm = normal * other_radius;
        let other_contact_velocity = other_velocity + other_spin.cross(other_arm);
        let relative = self_contact_velocity - other_contact_velocity;
        let closing = -relative.dot(normal);
        if !closing.is_finite() || closing <= 0. {
            return 0.;
        }

        let inverse_mass = inverse[0] + inverse[1];
        let normal_impulse = (1. + restitution) * closing / inverse_mass;
        let mut impulse = normal * normal_impulse;

        let slip = relative - normal * relative.dot(normal);
        let slip_length = slip.length();
        if slip_length > 0. && slip.is_finite() {
            let tangent = slip / slip_length;
            // A tangential impulse changes the contact velocity by 1 + 5/2
            // for each non-degenerate solid sphere: translation plus spin.
            let self_effective = inverse[0] * (1. + Self::spin_response(radius));
            let other_effective = inverse[1] * (1. + Self::spin_response(other_radius));
            let tangent_impulse =
                (-slip_length / (self_effective + other_effective)).max(-friction * normal_impulse);
            impulse += tangent * tangent_impulse;
        }

        let dv = impulse * inverse[0];
        self.velocity += dv;
        Self::apply_spin(&mut self.spin, arm, dv, radius);
        if let Some(other) = other {
            let dv = -impulse * inverse[1];
            other.velocity += dv;
            Self::apply_spin(&mut other.spin, other_arm, dv, other_radius);
        }
        closing
    }

    fn spin_response(radius: f32) -> f32 {
        if radius.is_finite() && radius > f32::EPSILON {
            2.5
        } else {
            0.
        }
    }

    fn apply_spin(spin: &mut Vec3, arm: Vec3, impulse: Vec3, radius: f32) {
        if radius.is_finite() && radius > f32::EPSILON {
            *spin += arm.cross(impulse) * (2.5 / (radius * radius));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energy(ball: Ball) -> f32 {
        0.5 * ball.velocity.length_squared()
            + 0.2 * ball.radius * ball.radius * ball.spin.length_squared()
    }

    #[test]
    fn oblique_unequal_mass_hit_conserves_linear_and_angular_momentum() {
        let mut a = Ball {
            radius: 0.5,
            velocity: Vec3::new(-3., 4., 0.),
            ..Default::default()
        };
        let mut b = Ball {
            radius: 1.,
            velocity: Vec3::X,
            ..Default::default()
        };
        // Angular momentum about the shared point of contact.
        let momentum = |body: Ball, side: f32| {
            (side * body.radius * Vec3::X).cross(body.velocity)
                + 0.4 * body.radius.powi(2) * body.spin
        };
        let p = a.velocity + 8. * b.velocity;
        let l = momentum(a, 1.) + 8. * momentum(b, -1.);
        let e = energy(a) + 8. * energy(b);
        let mut reversed = [a, b];
        a.collide_pair(&mut b, [1., 8.], Vec3::X, 0.6, 0.25);
        assert!(a.spin.z > 0. && b.spin.z > 0.);
        assert!((a.velocity + 8. * b.velocity).distance(p) < 1e-5);
        assert!((momentum(a, 1.) + 8. * momentum(b, -1.)).distance(l) < 1e-5);
        assert!(energy(a) + 8. * energy(b) < e);
        assert!((a.velocity.x - b.velocity.x - 2.4).abs() < 1e-5);
        let [first, second] = &mut reversed;
        second.collide_pair(first, [8., 1.], -Vec3::X, 0.6, 0.25);
        for (expected, actual) in [a, b].into_iter().zip(reversed) {
            assert!(expected.velocity.distance(actual.velocity) < 1e-6);
            assert!(expected.spin.distance(actual.spin) < 1e-6);
        }
    }

    #[test]
    fn elastic_head_on_hit_exchanges_equal_mass_velocities() {
        let mut a = Ball {
            velocity: -Vec3::X * 3.,
            radius: 1.,
            ..Default::default()
        };
        let mut b = Ball {
            radius: 1.,
            ..Default::default()
        };
        let before_momentum = a.velocity + b.velocity;

        assert_eq!(a.collide(Some(&mut b), Vec3::X, 1., 0.), 3.);
        assert!(a.velocity.length() < 1e-6);
        assert!(b.velocity.distance(-Vec3::X * 3.) < 1e-6);
        assert!((a.velocity + b.velocity - before_momentum).length() < 1e-6);
    }

    #[test]
    fn frictionless_elastic_hit_conserves_energy() {
        let mut a = Ball {
            velocity: Vec3::new(-3., 2., 0.),
            spin: Vec3::new(0., 0., 4.),
            radius: 0.75,
        };
        let mut b = Ball {
            velocity: Vec3::new(1., -1., 0.),
            spin: Vec3::new(0., 2., 0.),
            radius: 1.25,
        };
        let before_energy = energy(a) + energy(b);
        let before_momentum = a.velocity + b.velocity;

        a.collide(Some(&mut b), Vec3::X, 1., 0.);

        assert!((energy(a) + energy(b) - before_energy).abs() < 1e-5);
        assert!((a.velocity + b.velocity - before_momentum).length() < 1e-6);
    }

    #[test]
    fn static_friction_stops_contact_slip_and_creates_spin() {
        let mut ball = Ball {
            velocity: Vec3::new(4., -2., 0.),
            radius: 1.,
            ..Default::default()
        };

        assert_eq!(ball.collide(None, Vec3::Y, 0., 10.), 2.);
        let contact_velocity = ball.velocity + ball.spin.cross(-Vec3::Y * ball.radius);
        assert!(contact_velocity.reject_from(Vec3::Y).length() < 1e-6);
        assert!(ball.spin.z < -0.1);
    }

    #[test]
    fn both_spins_contribute_to_tangential_impulse() {
        let mut a = Ball {
            velocity: -Vec3::X,
            spin: Vec3::Z * 2.,
            radius: 1.,
        };
        let mut b = Ball {
            spin: -Vec3::Z * 3.,
            radius: 1.,
            ..Default::default()
        };

        a.collide(Some(&mut b), Vec3::X, 0., 10.);
        let a_contact = a.velocity + a.spin.cross(-Vec3::X * a.radius);
        let b_contact = b.velocity + b.spin.cross(Vec3::X * b.radius);
        assert!((a_contact - b_contact).reject_from(Vec3::X).length() < 1e-6);
    }

    #[test]
    fn zero_radius_is_a_finite_point_mass_contact() {
        let mut ball = Ball {
            velocity: Vec3::new(1., -2., 0.),
            radius: 0.,
            ..Default::default()
        };

        ball.collide(None, Vec3::Y, 0., 1.);
        assert!(ball.velocity.is_finite() && ball.spin.is_finite());
        assert_eq!(ball.spin, Vec3::ZERO);
    }

    #[test]
    fn moving_surface_transfers_motor_speed_and_spin() {
        let mut ball = Ball {
            velocity: -Vec3::Y,
            radius: 1.,
            ..Default::default()
        };
        let closing = ball.collide_surface(Vec3::Y, Vec3::new(3., 1., 0.), 0., 10.);
        assert_eq!(closing, 2.);
        let contact = ball.velocity + ball.spin.cross(-Vec3::Y);
        assert!(contact.distance(Vec3::new(3., 1., 0.)) < 1e-6);
        assert!(ball.spin.z > 0.);
    }
}
