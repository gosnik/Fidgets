//! Two-sided, zero-thickness rectangular panels.

use crate::{Hit, sweep};
use glam::Vec3;

/// A finite rectangular panel. `right` and `up` are perpendicular half-extents.
#[derive(Clone, Copy, Debug)]
pub struct Panel {
    pub center: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl Panel {
    /// Sweep a sphere against both faces and the rounded boundary of this panel.
    pub fn sweep(self, p: Vec3, v: Vec3, radius: f32, dt: f32) -> Option<Hit> {
        debug_assert!(radius >= 0. && dt >= 0.);
        let normal = self.right.cross(self.up).try_normalize()?;
        let right_squared = self.right.length_squared();
        let up_squared = self.up.length_squared();
        if right_squared == 0. || up_squared == 0. {
            return None;
        }

        let local = p - self.center;
        let x = local.dot(self.right) / right_squared;
        let y = local.dot(self.up) / up_squared;
        let nearest = self.center + self.right * x.clamp(-1., 1.) + self.up * y.clamp(-1., 1.);
        let offset = p - nearest;
        let distance = offset.length();
        if distance <= radius {
            let normal = offset.try_normalize().unwrap_or_else(|| {
                let side = -v.dot(normal).signum();
                if side == 0. { normal } else { normal * side }
            });
            let depth = (radius - distance).max(0.);
            return (depth > 1e-6 || v.dot(normal) < 0.).then_some(Hit {
                time: 0.,
                normal,
                depth,
            });
        }

        let mut result = None;
        let height = local.dot(normal);
        let normal_speed = v.dot(normal);
        if height != 0. && height * normal_speed < 0. {
            let side = height.signum();
            let time = (side * radius - height) / normal_speed;
            if time >= 0. && time <= dt {
                let at = p + v * time - self.center;
                let at_x = at.dot(self.right) / right_squared;
                let at_y = at.dot(self.up) / up_squared;
                if at_x.abs() <= 1. && at_y.abs() <= 1. {
                    result = Some(Hit {
                        time,
                        normal: normal * side,
                        depth: 0.,
                    });
                }
            }
        }

        let corners = [
            self.center - self.right - self.up,
            self.center + self.right - self.up,
            self.center + self.right + self.up,
            self.center - self.right + self.up,
        ];
        for [a, b] in [
            [corners[0], corners[1]],
            [corners[1], corners[2]],
            [corners[2], corners[3]],
            [corners[3], corners[0]],
        ] {
            if let Some(hit) = sweep(p, v, a, b, radius, dt)
                && result.is_none_or(|previous: Hit| hit.time < previous.time)
            {
                result = Some(hit);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PANEL: Panel = Panel {
        center: Vec3::ZERO,
        right: Vec3::X,
        up: Vec3::Y,
    };

    #[test]
    fn two_sided_faces_and_parallel_touches() {
        let top = PANEL.sweep(Vec3::Z * 3., -Vec3::Z * 10., 0.5, 1.).unwrap();
        assert!((top.time - 0.25).abs() < 1e-6 && top.normal == Vec3::Z);
        let bottom = PANEL.sweep(-Vec3::Z * 3., Vec3::Z * 10., 0.5, 1.).unwrap();
        assert!((bottom.time - 0.25).abs() < 1e-6 && bottom.normal == -Vec3::Z);
        assert!(PANEL.sweep(Vec3::Z * 0.5, Vec3::X, 0.5, 1.).is_none());
        assert!(PANEL.sweep(Vec3::Z * 0.5, Vec3::Z, 0.5, 1.).is_none());
    }

    #[test]
    fn rounded_boundary_and_steep_approach() {
        let corner = PANEL
            .sweep(Vec3::new(3., 1.4, 0.), -Vec3::X * 10., 0.5, 1.)
            .unwrap();
        assert!((corner.time - 0.17).abs() < 1e-6);
        assert!(corner.normal.distance(Vec3::new(0.6, 0.8, 0.)) < 1e-5);
        let steep = PANEL
            .sweep(Vec3::new(0., 1.4, 3.), Vec3::new(0., -4., -30.), 0.5, 1.)
            .unwrap();
        assert!(steep.time > 0. && steep.normal.y > 0. && steep.normal.z > 0.);
    }

    #[test]
    fn overlap_uses_nearest_point_normal() {
        let hit = PANEL
            .sweep(Vec3::new(1.2, 0., 0.1), Vec3::X, 0.3, 1.)
            .unwrap();
        assert!(hit.time == 0. && hit.depth > 0.);
        assert!(hit.normal.distance(Vec3::new(0.2, 0., 0.1).normalize()) < 1e-6);
    }
}
