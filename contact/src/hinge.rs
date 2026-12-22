//! Continuous contacts against a rigid arm rotating about a fixed pivot.
use super::{Hit, sweep};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Hinge {
    pub pivot: Vec3,
    /// Vector from the pivot to the other endpoint at time zero.
    pub arm: Vec3,
    /// World-space angular velocity in radians per second.
    pub omega: Vec3,
}

impl Hinge {
    /// Sweep a sphere against the rotating capsule over [0, dt]. Radius
    /// includes both shapes. Returns the hit and the centerline velocity at
    /// the witness, sufficient for frictionless normal impulses.
    pub fn sweep(self, p: Vec3, v: Vec3, radius: f32, dt: f32) -> Option<(Hit, Vec3)> {
        self.query(p, v, radius, dt, false)
    }

    /// Sweep against a sphere mounted at the end of a rotating arm.
    /// Only the tip collides. Supply the sum of the two sphere radii.
    pub fn sweep_tip(self, p: Vec3, v: Vec3, radius: f32, dt: f32) -> Option<(Hit, Vec3)> {
        self.query(p, v, radius, dt, true)
    }

    fn query(self, p: Vec3, v: Vec3, radius: f32, dt: f32, tip_only: bool) -> Option<(Hit, Vec3)> {
        let Self { pivot, arm, omega } = self;
        if !pivot.is_finite()
            || !arm.is_finite()
            || !omega.is_finite()
            || !p.is_finite()
            || !v.is_finite()
            || !radius.is_finite()
            || radius < 0.
            || !dt.is_finite()
            || dt < 0.
        {
            return None;
        }
        let tip_speed = omega.cross(arm).length();
        if tip_speed == 0. {
            let start = if tip_only { pivot + arm } else { pivot };
            return sweep(p, v, start, pivot + arm, radius, dt).map(|h| (h, Vec3::ZERO));
        }
        let offset = p - pivot;
        let nearest = |pos: Vec3, axis: Vec3| {
            if tip_only {
                axis
            } else {
                axis * (pos.dot(axis) / axis.length_squared()).clamp(0., 1.)
            }
        };
        let limit = radius + dt * (v.length() + tip_speed);
        if (offset - nearest(offset, arm)).length_squared() > limit * limit {
            return None;
        }
        let speed = omega.length();
        let axis = omega / speed;
        // In the arm's rotating frame the segment is stationary and the
        // sphere follows R(-t)(offset + v*t). Bound the second derivative
        // over the interval using the endpoint norms of its affine factor.
        let acceleration = |pos| omega.cross(omega.cross(pos) - 2. * v).length();
        let accel = acceleration(offset).max(acceleration(offset + v * dt));
        let mut time = 0.;
        const EPS: f32 = 1e-6;
        for _ in 0..48 {
            let end = Quat::from_axis_angle(axis, speed * time) * arm;
            let pos = offset + v * time;
            let witness = nearest(pos, end);
            let delta = pos - witness;
            let surface = omega.cross(witness);
            let normal = delta.try_normalize().unwrap_or_else(|| {
                let relative = surface - v;
                (if tip_only {
                    relative
                } else {
                    relative.reject_from(end)
                })
                .try_normalize()
                .unwrap_or_else(|| end.normalize().any_orthonormal_vector())
            });
            let gap = delta.length() - radius;
            if gap <= EPS && (gap < -EPS || normal.dot(surface - v) > 0.) {
                return Some((
                    Hit {
                        time,
                        normal,
                        depth: (-gap).max(0.),
                    },
                    surface,
                ));
            }
            if time >= dt {
                break;
            }
            // In that frame the current tangent plane separates the
            // sphere from the whole segment. Solve gap = approach*t +
            // accel*t²/2 for the earliest possible plane crossing.
            let approach = normal.dot(omega.cross(pos) - v);
            let distance = gap.max(0.);
            let root = (approach * approach + 2. * accel * distance).sqrt();
            let step = if approach > 0. {
                2. * distance / (root + approach)
            } else if accel > 0. {
                (root - approach) / accel
            } else {
                break;
            };
            if step > dt - time + EPS / (v.length() + tip_speed) {
                break;
            }
            time = (time + step.max(EPS / (v.length() + tip_speed))).min(dt);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const ARM: Hinge = Hinge {
        pivot: Vec3::ZERO,
        arm: Vec3::new(2., 0., 0.),
        omega: Vec3::new(0., 0., PI),
    };

    #[test]
    fn rotating_tip_skips_shaft_and_catches_mid_arc() {
        assert!(ARM.sweep_tip(Vec3::Y, Vec3::ZERO, 0.1, 1.).is_none());
        let (hit, u) = ARM.sweep_tip(Vec3::Y * 2., Vec3::ZERO, 0.1, 1.).unwrap();
        let angle = PI * 0.5 - 2. * 0.025_f32.asin();
        assert!((hit.time * PI - angle).abs() < 1e-5);
        assert!((u.length() - 2. * PI).abs() < 1e-5);
        let still = Hinge {
            omega: Vec3::ZERO,
            ..ARM
        };
        assert!(still.sweep_tip(Vec3::X, Vec3::ZERO, 0.1, 1.).is_none());
        assert!(still.sweep_tip(Vec3::X * 2., Vec3::ZERO, 0.1, 1.).is_some());
    }

    #[test]
    fn side_crosses_between_disjoint_end_poses() {
        let (hit, surface) = ARM.sweep(Vec3::Y, Vec3::ZERO, 0.1, 1.).unwrap();
        assert!((hit.time - 0.1_f32.acos() / PI).abs() < 1e-5);
        let witness = Vec3::Y - hit.normal * 0.1;
        assert!(surface.distance(ARM.omega.cross(witness)) < 1e-5);
    }

    #[test]
    fn near_pivot_contact_uses_local_speed() {
        let p = Vec3::Y * 0.11;
        let (hit, _) = ARM.sweep(p, Vec3::ZERO, 0.1, 1.).unwrap();
        assert!((hit.time - (0.1_f32 / 0.11).acos() / PI).abs() < 1e-5);
    }

    #[test]
    fn tip_hits_in_vertical_arc_and_respects_clearance() {
        let arm = Hinge {
            omega: -Vec3::Y * PI,
            ..ARM
        };
        let p = Vec3::Z * 2.1;
        let (hit, _) = arm.sweep(p, Vec3::ZERO, 0.2, 1.).unwrap();
        let expected = ((4. + 2.1_f32.powi(2) - 0.04) / 8.4).asin() / PI;
        assert!((hit.time - expected).abs() < 1e-5);
        assert!(arm.sweep(p + Vec3::Y * 0.2, Vec3::ZERO, 0.2, 1.).is_none());
    }

    #[test]
    fn separating_contact_can_return_after_a_revolution() {
        let p = Vec3::X - Vec3::Y * 0.25;
        assert!(ARM.sweep(p, Vec3::ZERO, 0.25, 0.2).is_none());
        let (hit, _) = ARM.sweep(p, Vec3::ZERO, 0.25, 2.).unwrap();
        assert!((hit.time - (2. - 2. * 0.25_f32.atan() / PI)).abs() < 1e-5);
    }

    #[test]
    fn malformed_queries_do_not_report_a_contact() {
        assert!(ARM.sweep(Vec3::Y, Vec3::ZERO, -0.1, 1.).is_none());
        assert!(ARM.sweep(Vec3::Y, Vec3::ZERO, 0.1, f32::NAN).is_none());
        let broken = Hinge {
            omega: Vec3::NAN,
            ..ARM
        };
        assert!(broken.sweep(Vec3::Y, Vec3::ZERO, 0.1, 1.).is_none());
    }
}
