//! Finite, flat-capped posts with circular or stadium-shaped footprints.
use super::Hit;
use glam::{Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Post {
    /// Endpoints of the footprint centerline. Use the same point for a cylinder.
    pub a: Vec2,
    pub b: Vec2,
    pub radius: f32,
    /// Extends from z = 0 to z = height.
    pub height: f32,
}

impl Post {
    /// Sweep a sphere with its own radius. The post's radius is horizontal
    /// only, so a sphere can land on the cap and glance off the rim.
    pub fn sweep(self, p: Vec3, v: Vec3, radius: f32, dt: f32) -> Option<Hit> {
        let edge = self.b - self.a;
        let axis = edge.normalize_or_zero();
        let mut time = 0.;
        for _ in 0..24 {
            let q = p + time * v;
            let d = q.truncate() - self.a;
            let out = d - axis * d.dot(axis).clamp(0., edge.length());
            let radial = out.length() - self.radius;
            let z = q.z - self.height * 0.5;
            let vertical = z.abs() - self.height * 0.5;
            let side = out
                .try_normalize()
                .unwrap_or_else(|| {
                    if axis == Vec2::ZERO {
                        Vec2::X
                    } else {
                        axis.perp()
                    }
                })
                .extend(0.);
            let cap = Vec3::Z * z.signum();
            let (distance, normal) = if radial > 0. && vertical > 0. {
                let delta = side * radial + cap * vertical;
                (delta.length(), delta.normalize())
            } else if radial > vertical {
                (radial, side)
            } else {
                (vertical, cap)
            };
            let gap = distance - radius;
            let closing = -v.dot(normal);
            if gap <= 1e-6 {
                return (gap < -1e-6 || closing > 0.).then_some(Hit {
                    time,
                    normal,
                    depth: (-gap).max(0.),
                });
            }
            // Convexity keeps the whole post behind this tangent plane.
            if closing <= 0. || time >= dt || gap > closing * (dt - time) + 1e-6 {
                break;
            }
            time = (time + gap / closing).min(dt);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const POST: Post = Post {
        a: Vec2::ZERO,
        b: Vec2::ZERO,
        radius: 1.,
        height: 1.,
    };
    #[test]
    fn overhead_pass_and_vertical_landing() {
        assert!(
            POST.sweep(Vec3::new(-3., 0., 1.26), Vec3::X * 6., 0.25, 1.)
                .is_none()
        );
        let hit = POST.sweep(Vec3::Z * 3., -Vec3::Z * 10., 0.25, 1.).unwrap();
        assert!((hit.time - 0.175).abs() < 1e-6 && hit.normal == Vec3::Z);
    }
    #[test]
    fn glancing_blow_on_rounded_end() {
        let bar = Post { b: Vec2::X, ..POST };
        let hit = bar
            .sweep(Vec3::new(3., 0., 1.15), -Vec3::X * 10., 0.25, 1.)
            .unwrap();
        assert!((hit.time - 0.08).abs() < 1e-6);
        assert!(hit.normal.distance(Vec3::new(0.8, 0., 0.6)) < 1e-5);
    }
}
