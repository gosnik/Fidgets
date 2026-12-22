//! Portable continuous contacts for small, latency-sensitive Fidgets scenes.
//! Coordinates, distances and velocities are all in the caller's world units.
pub mod ball;
pub mod cap;
pub mod hinge;
pub mod hose;
pub mod hydraulics;
pub mod panel;
pub mod post;
pub mod sat;
pub mod solid;
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub time: f32,
    pub normal: Vec3,
    pub depth: f32,
}

fn entry(delta: Vec3, velocity: Vec3, radius: f32) -> Option<f32> {
    let a = velocity.length_squared();
    let b = delta.dot(velocity);
    let c = delta.length_squared() - radius * radius;
    if c <= 0. {
        return Some(0.);
    }
    let disc = b * b - a * c;
    if b >= 0. || disc < 0. {
        return None;
    }
    Some(c / (-b + disc.sqrt()))
}

/// Sweep a point against a capsule. Add the moving sphere's radius to
/// `radius` for sphere queries. Equal endpoints give a sphere.
pub fn sweep(p: Vec3, v: Vec3, a: Vec3, b: Vec3, radius: f32, dt: f32) -> Option<Hit> {
    // A NaN horizon otherwise passes the `time > dt` check below and leaks a
    // nonsensical immediate contact into the solver. Negative radii are not a
    // meaningful Minkowski expansion either.
    if !p.is_finite()
        || !v.is_finite()
        || !a.is_finite()
        || !b.is_finite()
        || !radius.is_finite()
        || radius < 0.
        || !dt.is_finite()
        || dt < 0.
    {
        return None;
    }
    let axis = b - a;
    let unit = axis.normalize_or_zero();
    let nearest = |q: Vec3| a + unit * (q - a).dot(unit).clamp(0., axis.length());
    let flat = |d: Vec3| d - unit * d.dot(unit);
    // Round targets have no cylindrical section. The side and both
    // endpoint equations coincide, so one quadratic gives the whole cast.
    let time = if a == b {
        entry(p - a, v, radius)?
    } else {
        let mut time = f32::INFINITY;
        if let Some(t) = entry(flat(p - a), flat(v), radius) {
            let x = (p + t * v - a).dot(unit);
            if x >= 0. && x <= axis.length() {
                time = t;
            }
        }
        for tip in [a, b] {
            if let Some(t) = entry(p - tip, v, radius) {
                time = time.min(t);
            }
        }
        time
    };
    if time > dt {
        return None;
    }
    let center = p + time * v;
    let offset = center - nearest(center);
    let normal = offset.try_normalize().unwrap_or_else(|| {
        flat(-v).try_normalize().unwrap_or_else(|| {
            if unit == Vec3::ZERO {
                Vec3::X
            } else {
                unit.any_orthonormal_vector()
            }
        })
    });
    let depth = (radius - offset.length()).max(0.);
    if depth <= 1e-6 && normal.dot(v) >= 0. {
        return None;
    }
    Some(Hit {
        time,
        normal,
        depth,
    })
}

impl Hit {
    /// Frictionless impulse per unit mass against a moving surface.
    pub fn rebound(self, velocity: Vec3, surface: Vec3, restitution: f32) -> Vec3 {
        let closing = (velocity - surface).dot(self.normal).min(0.);
        velocity - self.normal * (1. + restitution) * closing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_crossing_and_end_cap() {
        let cast = |x| {
            sweep(
                Vec3::new(x, 4., 0.),
                -Vec3::Y * 1000.,
                -Vec3::X,
                Vec3::X,
                0.5,
                0.01,
            )
        };
        let h = cast(0.).unwrap();
        assert!((h.time - 0.0035).abs() < 1e-6);
        assert!((cast(1.3).unwrap().normal - Vec3::new(0.6, 0.8, 0.)).length() < 1e-4);
        assert!(cast(1.51).is_none());
    }
    #[test]
    fn sphere_cast_matches_the_exposed_tip_and_handles_a_buried_start() {
        let center = Vec3::new(2., -1., 3.);
        let velocity = Vec3::X * 80.;
        for y in [0., 0.43, 0.99, 1.01] {
            let p = center + Vec3::new(-4., y, 0.);
            let cast = |end| sweep(p, velocity, center, end, 1., 0.06);
            let sphere = cast(center);
            let cap = cast(center + Vec3::X * 2.);
            assert_eq!(sphere.is_some(), cap.is_some());
            if let (Some(a), Some(b)) = (sphere, cap) {
                assert_eq!(a.time, b.time);
                assert!(a.normal.distance(b.normal) < 1e-6);
            }
        }
        let h = sweep(center, velocity, center, center, 1., 0.).unwrap();
        assert_eq!((h.time, h.depth, h.normal), (0., 1., -Vec3::X));
        assert!(sweep(center - Vec3::X * 3., velocity, center, center, 1., 0.01).is_none());
    }

    #[test]
    fn moving_surface_and_separation() {
        let cast = |v| sweep(Vec3::Y, v, Vec3::ZERO, Vec3::ZERO, 1., 0.1);
        assert!(cast(Vec3::Y).is_none());
        let h = cast(-Vec3::Y).unwrap();
        assert_eq!(h.rebound(-Vec3::Y, Vec3::Y * 2., 1.), Vec3::Y * 5.);
    }

    #[test]
    fn rejects_invalid_sweep_parameters() {
        let valid = (Vec3::Y, -Vec3::Y, Vec3::ZERO, Vec3::X, 0.5, 1.);
        assert!(sweep(valid.0, valid.1, valid.2, valid.3, -0.5, valid.5).is_none());
        assert!(sweep(valid.0, valid.1, valid.2, valid.3, valid.4, -1.).is_none());
        assert!(sweep(valid.0, valid.1, valid.2, valid.3, valid.4, f32::NAN).is_none());
        assert!(sweep(Vec3::NAN, valid.1, valid.2, valid.3, valid.4, valid.5).is_none());
    }
}

/// Height and velocity along a gravity axis, relative to a rest position.
/// Useful for guided objects (stacks, chutes, sliding carriages). The support
/// moves linearly during one step. Both queries treat the support as a
/// one-sided floor. If the initial height is below the floor, project it
/// onto the surface before integration without changing its velocity.
/// Closing motion then hits at time zero. Separating motion travels freely
/// until gravity brings the slider back to the support.
#[derive(Clone, Copy, Debug, Default)]
pub struct Slider {
    pub height: f32,
    pub speed: f32,
}

/// The first approach of a [`Slider`] to a linearly moving support.
#[derive(Clone, Copy, Debug)]
pub struct AxisHit {
    /// Time from the start of the query to contact.
    pub time: f32,
    /// World height of the support at contact.
    pub height: f32,
    /// Positive speed at which the slider closes on the support.
    pub closing: f32,
    /// Constant world speed of the support during the query.
    pub support_speed: f32,
}

#[derive(Clone, Copy)]
struct AxisApproach {
    support_height: f32,
    support_speed: f32,
    gap: f32,
    relative_speed: f32,
    end_gap: f32,
}

impl AxisHit {
    /// Resolve this impact between the slider and a support with finite mass.
    /// `mass_ratio` is slider mass divided by support mass; zero keeps the
    /// support fixed. The result is `[slider_speed, support_speed]`.
    pub fn rebound(self, mass_ratio: f32, restitution: f32) -> [f32; 2] {
        let ratio = mass_ratio.max(0.);
        let impulse = (1. + restitution.clamp(0., 1.)) * self.closing / (1. + ratio);
        [
            self.support_speed - self.closing + impulse,
            self.support_speed - ratio * impulse,
        ]
    }
}

impl Slider {
    fn approach(&self, support: [f32; 2], gravity: f32, dt: f32) -> Option<AxisApproach> {
        if dt <= 0. || gravity <= 0. {
            return None;
        }
        let support_speed = (support[1] - support[0]) / dt;
        let gap = (self.height - support[0]).max(0.);
        let relative_speed = self.speed - support_speed;
        Some(AxisApproach {
            support_height: support[0],
            support_speed,
            gap,
            relative_speed,
            end_gap: gap + (relative_speed - 0.5 * gravity * dt) * dt,
        })
    }

    fn first_crossing(approach: AxisApproach, gravity: f32, dt: f32) -> Option<AxisHit> {
        if approach.end_gap > 0. {
            return None;
        }
        let closing = (approach.relative_speed * approach.relative_speed
            + 2. * gravity * approach.gap)
            .sqrt();
        let time = if approach.relative_speed < 0. {
            2. * approach.gap / (closing - approach.relative_speed)
        } else {
            (closing + approach.relative_speed) / gravity
        }
        .clamp(0., dt);
        Some(AxisHit {
            time,
            height: time.mul_add(approach.support_speed, approach.support_height),
            closing,
            support_speed: approach.support_speed,
        })
    }

    /// Return the first analytic crossing of this ballistic slider and a
    /// linearly moving support during `dt`.
    pub fn crossing(&self, support: [f32; 2], gravity: f32, dt: f32) -> Option<AxisHit> {
        let approach = self.approach(support, gravity, dt)?;
        Self::first_crossing(approach, gravity, dt)
    }

    /// Advance under constant downward acceleration, resolving contact at
    /// the analytic crossing time. Returns the relative impact speed.
    pub fn descend(&mut self, support: [f32; 2], gravity: f32, bounce: f32, dt: f32) -> f32 {
        let Some(approach) = self.approach(support, gravity, dt) else {
            return 0.;
        };
        if approach.end_gap > 0. {
            self.height = support[1] + approach.end_gap;
            self.speed -= gravity * dt;
            return 0.;
        }
        let hit = Self::first_crossing(approach, gravity, dt)
            .expect("a non-positive end gap must cross the support");
        let closing = hit.closing;
        let time = hit.time;
        let mut remaining = (dt - time).max(0.);
        let e = bounce.clamp(0., 1.);
        let mut outgoing = closing * e;
        // Later impacts form a geometric series of flight times. Skip whole
        // flights in constant time even for a nearly elastic long step.
        let flight = 2. * outgoing / gravity;
        if flight == 0. || remaining * (1. - e) >= flight {
            self.height = support[1];
            self.speed = approach.support_speed;
        } else {
            if remaining >= flight {
                if e == 1. {
                    remaining %= flight;
                } else {
                    let ratio = remaining * (1. - e) / flight;
                    let count = ((-ratio).ln_1p() / e.ln()).floor();
                    let log_scale = count * e.ln();
                    remaining += flight * log_scale.exp_m1() / (1. - e);
                    outgoing *= log_scale.exp();
                }
            }
            remaining = remaining.clamp(0., 2. * outgoing / gravity);
            let lift = remaining * (outgoing - 0.5 * gravity * remaining);
            self.height = support[1] + lift.max(0.);
            self.speed = approach.support_speed + outgoing - gravity * remaining;
        }
        closing
    }
}

#[cfg(test)]
mod slider_tests {
    use super::*;
    #[test]
    fn initial_overlap_recovers_without_an_extra_impulse() {
        for floor_speed in [-2., 0., 2.] {
            let floor = [0., floor_speed * 0.05];
            let mut outward = Slider {
                height: -1.,
                speed: floor_speed + 10.,
            };
            assert!(outward.crossing(floor, 10., 0.05).is_none());
            assert_eq!(outward.descend(floor, 10., 0.8, 0.05), 0.);
            assert!((outward.height - floor[1] - 0.4875).abs() < 1e-6);
            assert!((outward.speed - floor_speed - 9.5).abs() < 1e-6);

            let mut inward = Slider {
                height: -1.,
                speed: floor_speed - 3.,
            };
            let hit = inward.crossing(floor, 10., 0.05).unwrap();
            assert_eq!((hit.time, hit.height, hit.closing), (0., 0., 3.));
            assert_eq!(inward.descend(floor, 10., 0., 0.05), 3.);
            assert_eq!((inward.height, inward.speed), (floor[1], floor_speed));
        }
    }

    #[test]
    fn crossing_reports_first_ballistic_approach() {
        let body = Slider {
            height: 1.0005,
            speed: -98.,
        };
        let hit = body.crossing([0., 0.04], 10., 0.02).unwrap();
        assert!((hit.time - 0.01).abs() < 1e-6);
        assert!((hit.height - 0.02).abs() < 1e-6);
        assert!((hit.closing - 100.1).abs() < 1e-4);
        assert_eq!(hit.support_speed, 2.);
        assert!(body.crossing([0., 0.04], 10., 0.009).is_none());
    }
    #[test]
    fn finite_mass_rebound_conserves_elastic_momentum_and_energy() {
        let hit = AxisHit {
            time: 0.,
            height: 0.,
            closing: 6.,
            support_speed: 4.,
        };
        let [slider, support] = hit.rebound(2., 1.);
        let incoming_slider = hit.support_speed - hit.closing;
        let initial_momentum = 2. * incoming_slider + hit.support_speed;
        let final_momentum = 2. * slider + support;
        let initial_energy = incoming_slider * incoming_slider + 0.5 * hit.support_speed.powi(2);
        let final_energy = slider * slider + 0.5 * support.powi(2);
        assert!((initial_momentum - final_momentum).abs() < 1e-6);
        assert!((initial_energy - final_energy).abs() < 1e-6);
        assert!(((slider - support) - hit.closing).abs() < 1e-6);
    }
    #[test]
    fn high_speed_bounce_preserves_remaining_time_and_support_velocity() {
        // Floor rises at 2 units/s. The gap closes exactly at t = 0.01.
        let mut body = Slider {
            height: 1.0005,
            speed: -98.,
        };
        let hit = body.descend([0., 0.04], 10., 0.5, 0.02);
        assert!((hit - 100.1).abs() < 1e-4);
        assert!((body.height - 0.54).abs() < 1e-5);
        assert!((body.speed - 51.95).abs() < 1e-4);
    }
    #[test]
    fn late_impact_and_multiple_bounces_match_small_steps() {
        let initial = Slider {
            height: 4.05,
            speed: 0.,
        };
        let mut late = initial;
        late.descend([0.; 2], 10., 0.5, 1.);
        assert!((late.height - 0.4).abs() < 1e-5 && (late.speed - 3.5).abs() < 1e-5);
        for e in [0.5, 0.97, 1.] {
            let mut long = initial;
            let mut short = initial;
            long.descend([0.; 2], 10., e, 2.1);
            for _ in 0..210 {
                short.descend([0.; 2], 10., e, 0.01);
            }
            assert!((long.height - short.height).abs() < 1e-4);
            assert!((long.speed - short.speed).abs() < 1e-4);
        }
    }
    #[test]
    fn touching_bodies_can_separate_and_eventually_sleep() {
        let mut body = Slider {
            height: 0.,
            speed: 4.,
        };
        for tick in 0..240 {
            body.descend([0., 0.], 20., 0.35, 1. / 120.);
            assert!(body.height >= 0.);
            if tick == 10 {
                assert!(body.height > 0.2);
            }
        }
        assert_eq!((body.height, body.speed), (0., 0.));
    }
}

/// Sweep a disk against a rectangle in the XY plane. Supply position and
/// velocity relative to the rectangle centre, half extents, and disk radius.
/// For a filleted box subtract the fillet radius from both half extents and
/// add it to the query radius. The returned normal points out of the box.
pub fn sweep_rect(
    p: glam::Vec2,
    v: glam::Vec2,
    half: glam::Vec2,
    radius: f32,
    dt: f32,
) -> Option<Hit> {
    use glam::Vec2;
    debug_assert!(half.min_element() >= 0. && radius >= 0. && dt >= 0.);
    let end = p + v * dt;
    let bounds = half + Vec2::splat(radius);
    if p.min(end).cmpgt(bounds).any() || p.max(end).cmplt(-bounds).any() {
        return None;
    }
    let offset = p - p.clamp(-half, half);
    if offset.length_squared() <= radius * radius {
        let (n, depth) = if let Some(n) = offset.try_normalize() {
            (n, radius - offset.length())
        } else {
            let gap = bounds - p.abs();
            let axis = if gap.x < gap.y { Vec2::X } else { Vec2::Y };
            let side = axis.dot(p);
            let side = if side == 0. { -axis.dot(v) } else { side };
            (axis * 1f32.copysign(side), gap.min_element())
        };
        return (depth > 1e-6 || v.dot(n) < 0.).then_some(Hit {
            time: 0.,
            normal: n.extend(0.),
            depth: depth.max(0.),
        });
    }
    // A face can only be entered from beyond its supporting plane.
    // At most two faces are candidates. Their rounded endpoints account
    // for the circular arcs where the rectangular slab test overestimates.
    let mut result: Option<Hit> = None;
    for axis in [Vec2::X, Vec2::Y] {
        let d = axis.dot(p);
        if d.abs() < axis.dot(half) || d * axis.dot(v) >= 0. {
            continue;
        }
        let center = axis * axis.dot(half).copysign(d);
        let extent = axis.perp().abs() * half;
        if let Some(hit) = sweep(
            p.extend(0.),
            v.extend(0.),
            (center - extent).extend(0.),
            (center + extent).extend(0.),
            radius,
            dt,
        ) && result.is_none_or(|h| hit.time < h.time)
        {
            result = Some(hit);
        }
    }
    result
}

#[cfg(test)]
mod rect_tests {
    use super::*;
    use glam::Vec2;
    #[test]
    fn rounded_corner_and_fast_side() {
        let cast = |y, dt| sweep_rect(Vec2::new(3., y), -Vec2::X * 1000., Vec2::ONE, 0.5, dt);
        let side = cast(0., 0.002).unwrap();
        assert_eq!(side.normal, Vec3::X);
        assert!((side.time - 0.0015).abs() < 1e-7);
        assert!(cast(1.4, 0.0016).is_none());
        let hit = cast(1.4, 0.002).unwrap();
        assert!((hit.normal - Vec3::new(0.6, 0.8, 0.)).length() < 1e-5);
        assert!((hit.time - 0.0017).abs() < 1e-7);
    }
    #[test]
    fn interior_recovery_and_outgoing_touch() {
        let hit = sweep_rect(Vec2::Y * 0.9, Vec2::Y, Vec2::ONE, 0.25, 0.1).unwrap();
        assert!((hit.depth - 0.35).abs() < 1e-6);
        assert_eq!(hit.normal, Vec3::Y);
        assert!(sweep_rect(Vec2::Y * 1.25, Vec2::Y, Vec2::ONE, 0.25, 0.1).is_none());
    }
}

/// Motion relative to a kinematic rest pose, in world units. Sum neighbour
/// forces from a snapshot before advancing any of the connected nodes.
#[derive(Clone, Copy, Debug, Default)]
pub struct ElasticNode {
    pub offset: Vec3,
    pub velocity: Vec3,
}

impl ElasticNode {
    /// Unit-mass vector spring. The opposite endpoint receives -force.
    /// Equal displacements leave the connection at its rest vector.
    pub fn link_force(self, other: Self, stiffness: f32, damping: f32) -> Vec3 {
        (other.offset - self.offset) * stiffness + (other.velocity - self.velocity) * damping
    }

    /// Backward Euler for the local tether, with external acceleration
    /// (including link forces) held constant over the substep.
    pub fn advance(&mut self, acceleration: Vec3, stiffness: f32, damping: f32, dt: f32) {
        debug_assert!(dt >= 0. && stiffness >= 0. && damping >= 0.);
        self.velocity = (self.velocity + (acceleration - self.offset * stiffness) * dt)
            / (1. + dt * (damping + dt * stiffness));
        self.offset += dt * self.velocity;
    }
}

#[cfg(test)]
mod elastic_tests {
    use super::*;
    #[test]
    fn free_pair_transfers_motion_without_changing_total_momentum() {
        let mut a = ElasticNode {
            velocity: Vec3::X,
            ..Default::default()
        };
        let mut b = ElasticNode::default();
        for _ in 0..120 {
            let force = a.link_force(b, 90., 4.);
            a.advance(force, 0., 0., 1. / 120.);
            b.advance(-force, 0., 0., 1. / 120.);
        }
        assert!((a.velocity + b.velocity - Vec3::X).length() < 1e-5);
        assert!((a.velocity - b.velocity).length() < 0.03);
        assert!((b.offset.x - 0.5).abs() < 0.01);
    }
    #[test]
    fn stiff_tether_recovers_after_a_long_frame() {
        let mut node = ElasticNode {
            offset: Vec3::Y,
            velocity: Vec3::Z * 3.,
        };
        for _ in 0..24 {
            node.advance(Vec3::ZERO, 2200., 9., 0.05);
        }
        assert!(node.offset.length() < 1e-5 && node.velocity.length() < 1e-5);
    }
}

/// A planar, unit-mass solid disc. Angular velocity is in radians per second.
/// Supply contacts in stable order and repeat a few times for packed beds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Disc {
    pub center: glam::Vec2,
    pub velocity: glam::Vec2,
    pub spin: f32,
}
impl Disc {
    /// Resolve two equal discs. Tangential impulse is limited by Coulomb
    /// friction and includes both moments of inertia (I = m r² / 2).
    /// Returns the normal impulse. A separating overlap only changes position.
    pub fn contact(
        &mut self,
        other: &mut Self,
        radius: f32,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        debug_assert!(radius > 0. && (0.0..=1.).contains(&restitution) && friction >= 0.);
        let d = self.center - other.center;
        let diameter = 2. * radius;
        if d.length_squared() > diameter * diameter {
            return 0.;
        }
        let len = d.length();
        let rel = self.velocity - other.velocity;
        let n = if len > 1e-7 {
            d / len
        } else {
            (-rel).try_normalize().unwrap_or(glam::Vec2::X)
        };
        let fix = n * ((diameter - len).max(0.) * 0.5);
        self.center += fix;
        other.center -= fix;
        let speed = -rel.dot(n);
        if speed <= 0. {
            return 0.;
        }
        let j = 0.5 * (1. + restitution) * speed;
        let tangent = n.perp();
        let slip = rel.dot(tangent) - radius * (self.spin + other.spin);
        let jt = (-slip / 6.).clamp(-friction * j, friction * j);
        let impulse = n * j + tangent * jt;
        self.velocity += impulse;
        other.velocity -= impulse;
        let dw = -2. * jt / radius;
        self.spin += dw;
        other.spin += dw;
        j
    }
    /// Contact against a translating surface with outward unit normal.
    pub fn wall(
        &mut self,
        normal: glam::Vec2,
        depth: f32,
        surface: glam::Vec2,
        radius: f32,
        restitution: f32,
        friction: f32,
    ) -> f32 {
        debug_assert!(normal.is_normalized() && radius > 0. && friction >= 0.);
        self.center += normal * depth.max(0.);
        let relative = self.velocity - surface;
        let j = -(1. + restitution) * relative.dot(normal).min(0.);
        let tangent = normal.perp();
        let slip = relative.dot(tangent) - radius * self.spin;
        let jt = (-slip / 3.).clamp(-friction * j, friction * j);
        self.velocity += normal * j + tangent * jt;
        self.spin -= 2. * jt / radius;
        j
    }
}

#[cfg(test)]
mod disc_tests {
    use super::*;
    use glam::Vec2;
    #[test]
    fn glancing_hit_conserves_momentum_and_converts_slip_to_spin() {
        let mut a = Disc {
            center: Vec2::X,
            velocity: Vec2::new(-3., 1.),
            ..Default::default()
        };
        let mut b = Disc::default();
        let initial = a.velocity;
        a.contact(&mut b, 0.5, 0.6, 0.5);
        assert!((a.velocity + b.velocity - initial).length() < 1e-6);
        assert!((a.velocity.x - b.velocity.x - 1.8).abs() < 1e-5);
        assert!((a.velocity.y - b.velocity.y - 0.5 * (a.spin + b.spin)).abs() < 1e-6);
        let angular = a.center.perp_dot(a.velocity)
            + b.center.perp_dot(b.velocity)
            + 0.125 * (a.spin + b.spin);
        assert!((angular - 1.).abs() < 1e-5);
    }
    #[test]
    fn piston_carries_and_releases_without_suction() {
        let mut a = Disc::default();
        let n = Vec2::NEG_Y;
        a.wall(n, 0.07, n * 2., 0.4, 0., 0.35);
        assert_eq!(a.velocity, n * 2.);
        a.wall(n, 0., -n * 3., 0.4, 0., 0.35);
        assert_eq!(a.velocity, n * 2.);
    }
}
