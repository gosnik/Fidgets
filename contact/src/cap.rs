//! Uniform solid spherical caps. Distances are measured from the centre of
//! mass, and the symmetry axis points from the cut face to the retained pole.
use glam::{Quat, Vec3};
mod pair;

#[derive(Clone, Copy, Debug)]
pub struct Cap {
    radius: f32,
    cut: f32,
    rim: f32,
    centroid: f32,
    axial: f32,
    transverse: f32,
}

impl Cap {
    /// Retain points with axial coordinate >= cut * radius in the uncut
    /// sphere. A cut of -1 gives a sphere and 0 gives a hemisphere.
    pub fn new(radius: f32, cut: f32) -> Self {
        assert!(radius > 0. && (-1.0..1.0).contains(&cut));
        let h = cut;
        let k = 2. + h;
        // Integrate solid discs normal to the axis, then translate moments
        // to the centroid. Factored forms avoid cancellation in thin caps.
        let scale = radius * radius * (1. - h);
        Self {
            radius,
            cut,
            rim: radius * (1. - h * h).sqrt(),
            centroid: radius * 3. * (1. + h).powi(2) / (4. * k),
            axial: scale * (3. * h * h + 9. * h + 8.) / (10. * k),
            transverse: scale * (((9. * h + 45.) * h + 103.) * h + 83.) / (80. * k * k),
        }
    }
    pub fn fraction(self) -> f32 {
        (1. - self.cut).powi(2) * (2. + self.cut) * 0.25
    }
    pub fn centroid(self) -> f32 {
        self.centroid
    }

    /// Farthest point from the centre of mass in the given direction.
    /// Both world-space vectors must be unit length.
    pub fn support(self, axis: Vec3, direction: Vec3) -> Vec3 {
        let cos = axis.dot(direction);
        if cos >= self.cut {
            direction * self.radius - axis * self.centroid
        } else {
            // A face parallel to the plane bears load at its centre.
            let tangent = direction - axis * cos;
            let edge = if tangent.length_squared() < 1e-10 {
                Vec3::ZERO
            } else {
                tangent.normalize() * self.rim
            };
            axis * (self.radius * self.cut - self.centroid) + edge
        }
    }

    /// Angular momentum per unit mass.
    pub fn momentum(self, axis: Vec3, omega: Vec3) -> Vec3 {
        omega * self.transverse + axis * ((self.axial - self.transverse) * omega.dot(axis))
    }
    /// Change in angular velocity from angular impulse per unit mass.
    pub fn spin(self, axis: Vec3, torque: Vec3) -> Vec3 {
        torque / self.transverse
            + axis * ((self.axial.recip() - self.transverse.recip()) * torque.dot(axis))
    }
    /// Exact torque-free rotation of a symmetric top. The symmetry axis
    /// precesses about fixed momentum while the material spins around it.
    pub fn rotate(self, axis: Vec3, omega: &mut Vec3, dt: f32) -> Quat {
        let precession = self.momentum(axis, *omega) / self.transverse;
        let about_axis = *omega - precession;
        let turn = Quat::from_scaled_axis(precession * dt);
        *omega = precession + turn * about_axis;
        turn * Quat::from_scaled_axis(about_axis * dt)
    }

    /// Resolve a fixed plane at normal.dot(point) = distance. The normal
    /// points into the playable half-space. Returns normal impulse per mass.
    pub fn resolve(self, body: &mut CapBody, plane: Plane) -> f32 {
        let n = plane.normal;
        let r = self.support(body.axis, -n);
        let depth = plane.distance - n.dot(body.center + r);
        if depth < 0. {
            return 0.;
        }
        body.center += n * depth;
        let velocity = body.velocity + body.omega.cross(r);
        let incoming = -velocity.dot(n);
        if incoming <= 0. {
            return 0.;
        }
        let inverse_mass = |direction: Vec3| {
            let torque = r.cross(direction);
            1. + torque.dot(self.spin(body.axis, torque))
        };
        let bounce = if incoming > 0.5 {
            plane.restitution
        } else {
            0.
        };
        let normal = incoming * (1. + bounce) / inverse_mass(n);
        let impulse = n * normal;
        body.velocity += impulse;
        body.omega += self.spin(body.axis, r.cross(impulse));
        let slip = (body.velocity + body.omega.cross(r)).reject_from_normalized(n);
        if let Some(tangent) = slip.try_normalize() {
            let friction =
                -tangent * (slip.length() / inverse_mass(tangent)).min(plane.friction * normal);
            body.velocity += friction;
            body.omega += self.spin(body.axis, r.cross(friction));
        }
        normal
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CapBody {
    pub center: Vec3,
    pub axis: Vec3,
    pub velocity: Vec3,
    pub omega: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub normal: Vec3,
    pub distance: f32,
    pub restitution: f32,
    pub friction: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hemisphere_has_distinct_flat_rim_and_pole_support() {
        let cap = Cap::new(2., 0.);
        assert_eq!(cap.fraction(), 0.5);
        assert_eq!(cap.support(Vec3::Z, -Vec3::Z), -Vec3::Z * 0.75);
        assert_eq!(cap.support(Vec3::Z, Vec3::Z), Vec3::Z * 1.25);
        assert_eq!(cap.support(Vec3::Z, Vec3::X), Vec3::new(2., 0., -0.75));
    }

    #[test]
    fn asymmetric_pair_reassembles_sphere_inertia() {
        let w = Vec3::new(3., -5., 2.);
        let axis = Vec3::new(0.6, 0.8, 0.);
        for h in [0., 0.27, 0.78, 0.96] {
            let mut total = Vec3::ZERO;
            for side in [-1., 1.] {
                let cap = Cap::new(1.3, side * h);
                let r = axis * side * cap.centroid();
                total += cap.fraction() * (cap.momentum(axis, w) + r.cross(w.cross(r)));
            }
            assert!(total.distance(0.4 * 1.3 * 1.3 * w) < 1e-5);
        }
    }

    #[test]
    fn free_precession_preserves_momentum_and_energy() {
        let cap = Cap::new(0.6, 0.62);
        let mut axis = Vec3::Y;
        let mut w = Vec3::new(2., -3., 4.);
        let momentum = cap.momentum(axis, w);
        let twice_energy = w.dot(momentum);
        for _ in 0..240 {
            axis = (cap.rotate(axis, &mut w, 1. / 120.) * axis).normalize();
        }
        assert!(axis.distance(Vec3::Y) > 0.1);
        assert!(cap.momentum(axis, w).distance(momentum) < 1e-5);
        assert!((w.dot(momentum) - twice_energy).abs() < 1e-4);
    }

    #[test]
    fn plane_contact_removes_penetration_and_dissipates_energy() {
        let floor = Plane {
            normal: Vec3::Z,
            distance: 0.,
            restitution: 0.42,
            friction: 0.24,
        };
        for h in [-0.78, 0., 0.78] {
            let cap = Cap::new(0.66, h);
            for axis in [Vec3::Z, Vec3::X, Vec3::new(0., 0.6, 0.8)] {
                let mut b = CapBody {
                    center: Vec3::ZERO,
                    axis,
                    velocity: Vec3::new(3., -2., -6.),
                    omega: Vec3::ZERO,
                };
                let initial = b.velocity.length_squared();
                assert!(cap.resolve(&mut b, floor) > 0.);
                let r = cap.support(axis, -Vec3::Z);
                assert!((b.center + r).z.abs() < 1e-6);
                assert!(
                    b.velocity.length_squared() + b.omega.dot(cap.momentum(axis, b.omega))
                        < initial
                );
                assert!(b.omega.length() > 0.);
            }
        }
    }
}
