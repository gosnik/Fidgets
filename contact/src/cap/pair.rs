//! Uniform-density contacts between two independently clipped spheres.
use super::{Cap, CapBody};
use glam::{DVec3, Vec3};

struct Contact {
    point: Vec3,
    normal: Vec3,
    depth: f32,
}

// Project onto the intersection of two half-spaces. Try the unconstrained
// point, either face, then the line shared by both planes. Work in double
// precision because two pieces from one slice can be almost antiparallel.
fn project(p: DVec3, u: DVec3, v: DVec3, h: f64, k: f64) -> Option<(DVec3, f64)> {
    let a = h - u.dot(p);
    let b = k - v.dot(p);
    let dot = u.dot(v);
    if a <= 0. && b <= 0. {
        Some((p, 0.))
    } else if a >= 0. && dot * a >= b {
        Some((p + u * a, a))
    } else if b >= 0. && dot * b >= a {
        Some((p + v * b, 0.))
    } else {
        let det = 1. - dot * dot;
        if det < 1e-14 {
            return None;
        }
        let x = (a - b * dot) / det;
        let y = (b - a * dot) / det;
        Some((p + u * x + v * y, x))
    }
}

impl Cap {
    fn contact(self, a: &CapBody, other: Self, b: &CapBody) -> Option<Contact> {
        if !a.axis.is_normalized() || !b.axis.is_normalized() {
            return None;
        }
        let tolerance = 4. * f32::EPSILON * (self.radius + other.radius);
        let ca = a.center - a.axis * self.centroid;
        let cb = b.center - b.axis * other.centroid;
        if ca.distance_squared(cb) > (self.radius + other.radius + tolerance).powi(2) {
            return None;
        }

        let mut depth = f32::INFINITY;
        let mut normal = Vec3::ZERO;
        let mut check = |n: Vec3| {
            let overlap =
                n.dot((b.center - a.center) + other.support(b.axis, n) - self.support(a.axis, -n));
            if overlap < depth {
                normal = n;
                depth = overlap;
            }
            overlap >= -tolerance
        };
        if !check(a.axis) || !check(-b.axis) {
            return None;
        }
        if let Some(n) = (ca - cb).try_normalize()
            && !check(n)
        {
            return None;
        }

        // Minimize the larger of the two signed squared sphere distances
        // inside both cuts. A weighted sum minimizes at the projection of
        // the weighted centre. Its distance difference is monotone in t.
        // A common interior witness rules out contacts across missing rind.
        let u = a.axis.as_dvec3().normalize();
        let v = b.axis.as_dvec3().normalize();
        let delta = (ca - cb).as_dvec3();
        let h = u.dot(delta) + (self.cut * self.radius) as f64;
        let k = (other.cut * other.radius) as f64;
        let mut lo = 0.;
        let mut hi = 1.;
        let mut witness = None;
        for _ in 0..20 {
            let t = (lo + hi) * 0.5;
            let (x, reaction) = project(delta * t, u, v, h, k).or_else(|| {
                // Opposing faces can round to opposite sides of a shared plane.
                project(delta * t, u, v, h - tolerance as f64, k - tolerance as f64)
            })?;
            let da = x.distance_squared(delta) - (self.radius as f64).powi(2);
            let db = x.length_squared() - (other.radius as f64).powi(2);
            if da.max(db) <= f64::from(tolerance) * f64::from(self.radius.max(other.radius)) * 2. {
                // The two constrained gradients oppose each other. Include
                // their direction for edge-to-edge and edge-to-skin impacts.
                let gradient = (delta - x) * t + u * reaction;
                witness = Some((x, gradient));
            }
            if da > db {
                lo = t;
            } else {
                hi = t;
            }
        }
        let (x, gradient) = witness?;
        if let Some(n) = gradient.try_normalize()
            && !check(n.as_vec3())
        {
            return None;
        }
        Some(Contact {
            point: cb + x.as_vec3(),
            normal,
            depth: depth.max(0.),
        })
    }

    /// Resolve touching or overlapping caps. Return the shared point and the
    /// normal impulse divided by the lighter piece's mass. Integrate both
    /// poses to the same instant before calling. Use unit symmetry axes.
    pub fn resolve_pair(
        self,
        a: &mut CapBody,
        other: Self,
        b: &mut CapBody,
        bounce: f32,
        grip: f32,
    ) -> Option<(Vec3, f32)> {
        let hit = self.contact(a, other, b)?;
        if !bounce.is_finite() || !grip.is_finite() {
            return None;
        }
        let n = hit.normal;
        let ia = (self.radius.powi(3) * self.fraction()).recip();
        let ib = (other.radius.powi(3) * other.fraction()).recip();
        if !(ia + ib).is_finite() || ia <= 0. || ib <= 0. {
            return None;
        }
        let correction = n * (hit.depth / (ia + ib));
        a.center += correction * ia;
        b.center -= correction * ib;
        let ra = hit.point - a.center;
        let rb = hit.point - b.center;
        let relative = |a: &CapBody, b: &CapBody| {
            a.velocity + a.omega.cross(ra) - b.velocity - b.omega.cross(rb)
        };
        let closing = -n.dot(relative(a, b));
        if closing <= 0. || !closing.is_finite() {
            return None;
        }
        let ua = a.axis;
        let ub = b.axis;
        let effective = |d: Vec3| {
            let ta = ra.cross(d);
            let tb = rb.cross(d);
            ia * (1. + ta.dot(self.spin(ua, ta))) + ib * (1. + tb.dot(other.spin(ub, tb)))
        };
        let apply = |a: &mut CapBody, b: &mut CapBody, impulse: Vec3| {
            a.velocity += impulse * ia;
            b.velocity -= impulse * ib;
            a.omega += self.spin(ua, ra.cross(impulse)) * ia;
            b.omega -= other.spin(ub, rb.cross(impulse)) * ib;
        };
        let restitution = if closing > 0.5 {
            bounce.clamp(0., 1.)
        } else {
            0.
        };
        let inverse_mass = effective(n);
        if !inverse_mass.is_finite() || inverse_mass <= 0. {
            return None;
        }
        let impulse = (1. + restitution) * closing / inverse_mass;
        apply(a, b, n * impulse);
        let slip = relative(a, b).reject_from_normalized(n);
        if let Some(tangent) = slip.try_normalize()
            && let denom = effective(tangent)
            && denom.is_finite()
            && denom > 0.
        {
            let friction = (slip.length() / denom).min(grip.max(0.) * impulse);
            apply(a, b, -tangent * friction);
        }
        Some((hit.point, impulse * ia.max(ib)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(axis: Vec3, center: Vec3, velocity: Vec3) -> CapBody {
        CapBody {
            axis,
            center,
            velocity,
            omega: Vec3::ZERO,
        }
    }

    #[test]
    fn face_gap_is_empty_even_when_source_spheres_overlap() {
        for cut in [-0.78, 0., 0.78] {
            let cap = Cap::new(0.65, cut);
            let face = cap.centroid() - cut * 0.65;
            let mut a = body(Vec3::X, Vec3::X * (face + 0.002), -Vec3::X);
            let mut b = body(-Vec3::X, -a.center, Vec3::X);
            assert!(cap.contact(&a, cap, &b).is_none());
            a.center.x -= 0.003;
            b.center.x += 0.003;
            let (_, hit) = cap.resolve_pair(&mut a, cap, &mut b, 0.5, 0.2).unwrap();
            assert!((hit - 1.5).abs() < 1e-4);
            assert!((a.center.x - face).abs() < 1e-5);
            assert!(a.omega.length() < 1e-5 && b.omega.length() < 1e-5);
        }
    }

    #[test]
    fn exact_touch_responds_only_when_closing() {
        for cut in [-1., 0., 0.78] {
            let cap = Cap::new(0.65, cut);
            let face = cap.centroid() - cut * 0.65;
            let mut a = body(Vec3::X, Vec3::X * face, -Vec3::X);
            let mut b = body(-Vec3::X, -a.center, Vec3::X);
            let (p, speed) = cap.resolve_pair(&mut a, cap, &mut b, 0.5, 0.).unwrap();
            assert!(p.length() < 1e-5 && (speed - 1.5).abs() < 1e-5);
            assert!(cap.resolve_pair(&mut a, cap, &mut b, 0.5, 0.).is_none());
        }
    }

    #[test]
    fn invalid_axes_leave_both_caps_in_place() {
        let cap = Cap::new(0.5, 0.);
        for axis in [Vec3::ZERO, Vec3::X * 2., Vec3::NAN] {
            let mut a = body(axis, Vec3::X * 0.1, -Vec3::X);
            let mut b = body(-Vec3::X, -a.center, Vec3::X);
            assert!(cap.resolve_pair(&mut a, cap, &mut b, 0.5, 0.).is_none());
            assert_eq!((a.center, b.center), (Vec3::X * 0.1, -Vec3::X * 0.1));
            assert_eq!((a.velocity, b.velocity), (-Vec3::X, Vec3::X));
        }
    }

    #[test]
    fn tilted_rims_have_a_shared_witness_and_conserve_momentum() {
        let a = Cap::new(0.68, 0.28);
        let b = Cap::new(0.51, -0.35);
        let u = Vec3::new(0.6, 0.8, 0.);
        let v = Vec3::new(-0.8, 0., 0.6);
        let mut left = body(u, -Vec3::X * 0.17, Vec3::new(4., 1., 0.));
        let mut right = body(v, Vec3::X * 0.23, Vec3::new(-3., 0., 1.));
        let hit = a.contact(&left, b, &right).unwrap();
        let reversed = b.contact(&right, a, &left).unwrap();
        assert!(hit.normal.distance(-reversed.normal) < 1e-4);
        assert!(hit.point.distance(reversed.point) < 1e-4);
        for (shape, body) in [(a, left), (b, right)] {
            let p = hit.point - body.center + shape.centroid * body.axis;
            assert!(p.length() < shape.radius + 1e-5);
            assert!(p.dot(body.axis) >= shape.cut * shape.radius - 1e-5);
        }
        let mass = |c: Cap| c.radius.powi(3) * c.fraction();
        let linear = |x: CapBody, y: CapBody| mass(a) * x.velocity + mass(b) * y.velocity;
        let initial = linear(left, right);
        let velocities = [left.velocity, right.velocity];
        let energy = |c: Cap, x: CapBody| {
            mass(c) * (x.velocity.length_squared() + x.omega.dot(c.momentum(x.axis, x.omega)))
        };
        let before = energy(a, left) + energy(b, right);
        assert!(
            a.resolve_pair(&mut left, b, &mut right, 0.38, 0.25)
                .is_some()
        );
        assert!(initial.distance(linear(left, right)) < 1e-5);
        assert!(energy(a, left) + energy(b, right) < before);
        let mut change = Vec3::ZERO;
        for (i, (c, x)) in [(a, left), (b, right)].into_iter().enumerate() {
            change += mass(c)
                * (x.center.cross(x.velocity - velocities[i]) + c.momentum(x.axis, x.omega));
        }
        assert!(change.length() < 1e-5 && left.omega.length() > 0.1);
    }
}
