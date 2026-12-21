//! Continuous separating-axis tests for translating convex bodies.
use crate::Hit;
use glam::{Quat, Vec3};

/// A convex prism formed by extruding a three- or four-corner belt by
/// `half` in both directions. Corners are relative to the prism centre and
/// must be ordered around its convex perimeter.
#[derive(Clone, Copy, Debug)]
pub struct Prism<const N: usize> {
    corners: [Vec3; N],
    half: Vec3,
    bound: Vec3,
}

impl<const N: usize> Prism<N> {
    /// Construct a triangular or quadrilateral prism from its centre-plane
    /// perimeter and its half extrusion vector.
    pub fn new(corners: [Vec3; N], half: Vec3) -> Self {
        assert!(matches!(N, 3 | 4), "a prism belt has three or four corners");
        let bound = corners.iter().fold(Vec3::ZERO, |b, v| b.max(v.abs())) + half.abs();
        Self {
            corners,
            half,
            bound,
        }
    }

    /// Rotate the centre-relative prism into world orientation.
    pub fn rotated(self, rotation: Quat) -> Self {
        Self::new(self.corners.map(|v| rotation * v), rotation * self.half)
    }

    fn edges(&self) -> [Vec3; N] {
        std::array::from_fn(|i| self.corners[(i + 1) % N] - self.corners[i])
    }

    fn range(&self, axis: Vec3) -> (f32, f32) {
        let extent = self.half.dot(axis).abs();
        let (minimum, maximum) = self
            .corners
            .iter()
            .map(|v| v.dot(axis))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), value| {
                (lo.min(value), hi.max(value))
            });
        (minimum - extent, maximum + extent)
    }

    /// Return the average of the furthest tied perimeter corners, then the
    /// furthest extrusion endpoint. Averaging keeps face-on contacts stable.
    pub fn support(&self, axis: Vec3) -> Vec3 {
        let maximum = self
            .corners
            .iter()
            .map(|v| v.dot(axis))
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = Vec3::ZERO;
        let mut count = 0.;
        for corner in self.corners {
            if corner.dot(axis) >= maximum - 1e-5 {
                sum += corner;
                count += 1.;
            }
        }
        let side = self.half.dot(axis);
        sum / count
            + if side.abs() < 1e-5 {
                Vec3::ZERO
            } else {
                self.half * side.signum()
            }
    }

    /// First contact while this prism moves relative to `other`.
    pub fn sweep(&self, other: &Self, delta: Vec3, velocity: Vec3, dt: f32) -> Option<crate::Hit> {
        let a = self.edges();
        let b = other.edges();
        // Keep the belt axis order: cap normals, side normals, then every
        // pairwise edge cross (including the extrusion edges), without
        // allocating per query.
        let axes = [self.half, other.half]
            .into_iter()
            .chain(a.iter().map(|edge| edge.cross(self.half)))
            .chain(b.iter().map(|edge| edge.cross(other.half)))
            .chain(a.iter().chain(std::iter::once(&self.half)).flat_map(|u| {
                b.iter()
                    .chain(std::iter::once(&other.half))
                    .map(move |v| u.cross(*v))
            }));
        sweep(
            axes,
            |axis| self.range(axis),
            |axis| other.range(axis),
            delta,
            velocity,
            dt,
        )
    }

    /// Sweep this prism against an axis-aligned box. Supply the position
    /// and velocity of the prism relative to the centre of the box. The
    /// box has only three independent edge directions, all face normals.
    pub fn sweep_box(&self, half: Vec3, delta: Vec3, velocity: Vec3, dt: f32) -> Option<Hit> {
        if !half.is_finite() || half.min_element() <= 0. {
            return None;
        }
        let edges = self.edges();
        let axes = [Vec3::X, Vec3::Y, Vec3::Z, self.half]
            .into_iter()
            .chain(edges.iter().map(|edge| edge.cross(self.half)))
            .chain(edges.iter().chain([&self.half]).flat_map(|edge| {
                [
                    edge.cross(Vec3::X),
                    edge.cross(Vec3::Y),
                    edge.cross(Vec3::Z),
                ]
            }));
        sweep(
            axes,
            |axis| self.range(axis),
            |axis| {
                let r = half.dot(axis.abs());
                (-r, r)
            },
            delta,
            velocity,
            dt,
        )
    }

    /// Return the minimum separating normal and depth for an existing overlap.
    pub fn overlap(&self, other: &Self, delta: Vec3) -> Option<(Vec3, f32)> {
        if delta.abs().cmpge(self.bound + other.bound).any() {
            return None;
        }
        self.sweep(other, delta, Vec3::ZERO, 0.)
            .map(|hit| (hit.normal, hit.depth))
    }

    /// Axis-aligned radius around the prism centre.
    pub fn bound(&self) -> Vec3 {
        self.bound
    }
}

/// First contact of A and B during a constant-velocity interval. Supply
/// both sets of face normals and the pairwise edge crosses as axes.
/// Each range is relative to its own centre. `delta` and `velocity`
/// are A minus B, and the returned normal points from B towards A.
/// Initial penetration returns the shortest translation out of B.
/// A touching pair moving apart or sliding along a face is ignored.
pub fn sweep(
    axes: impl IntoIterator<Item = Vec3>,
    range_a: impl Fn(Vec3) -> (f32, f32),
    range_b: impl Fn(Vec3) -> (f32, f32),
    delta: Vec3,
    velocity: Vec3,
    dt: f32,
) -> Option<Hit> {
    if !dt.is_finite() || dt < 0. || !delta.is_finite() || !velocity.is_finite() {
        return None;
    }
    let mut entry = f32::NEG_INFINITY;
    let mut exit = dt;
    let mut face = Vec3::ZERO;
    let mut minimum = Hit {
        time: 0.,
        normal: Vec3::ZERO,
        depth: f32::INFINITY,
    };
    for raw in axes {
        let len2 = raw.length_squared();
        if len2 < 1e-12 {
            continue;
        }
        let n = raw / len2.sqrt();
        let (a, b) = range_a(n);
        let (c, d) = range_b(n);
        let x = delta.dot(n);
        // Overlap along n requires lo <= relative travel <= hi.
        let lo = c - b - x;
        let hi = d - a - x;
        let speed = velocity.dot(n);
        if speed == 0. {
            if lo >= 0. || hi <= 0. {
                return None;
            }
        } else {
            let (near, far, normal) = if speed > 0. {
                (lo / speed, hi / speed, -n)
            } else {
                (hi / speed, lo / speed, n)
            };
            if near > entry {
                entry = near;
                face = normal;
            }
            exit = exit.min(far);
            if entry > exit || exit < 0. {
                return None;
            }
        }
        if hi.min(-lo) < minimum.depth {
            minimum.depth = hi.min(-lo);
            minimum.normal = if hi < -lo { n } else { -n };
        }
    }
    if minimum.depth > 0. && minimum.depth.is_finite() {
        Some(minimum)
    } else if entry >= 0. && entry <= exit && (exit > 0. || dt == 0.) {
        Some(Hit {
            time: entry.max(0.),
            normal: face,
            depth: 0.,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Prism<4> {
        Prism::new(
            [
                Vec3::new(-1., -1., 0.),
                Vec3::new(1., -1., 0.),
                Vec3::new(1., 1., 0.),
                Vec3::new(-1., 1., 0.),
            ],
            Vec3::Z * 0.5,
        )
    }

    fn triangle() -> Prism<3> {
        Prism::new(
            [
                Vec3::new(-1., -1., 0.),
                Vec3::new(1., -1., 0.),
                Vec3::new(0., 1., 0.),
            ],
            Vec3::Z * 0.5,
        )
    }

    #[test]
    fn box_cast_matches_full_prism_for_rotations_and_relative_motion() {
        let half = Vec3::new(1., 1., 0.5);
        for i in 0..256 {
            let t = i as f32 * 0.67;
            let q = Quat::from_rotation_y(t) * Quat::from_rotation_z(t * 0.82);
            let v = Vec3::new(t.sin(), (t * 0.37).cos(), t.cos()) * 6.;
            let p = Vec3::new(1.7 * (t * 0.23).cos(), 0.6, 0.3) - v * 0.42;
            let part = square().rotated(q);
            let shape = square();
            let full = part.sweep(&shape, p, v, 0.67);
            let fast = part.sweep_box(half, p, v, 0.67);
            assert_eq!(full.is_some(), fast.is_some());
            if let (Some(a), Some(b)) = (full, fast) {
                assert!((a.time - b.time).abs() < 1e-5 && (a.depth - b.depth).abs() < 1e-5);
                assert!(a.normal.dot(b.normal) > 0.999);
            }
        }
        let edge = triangle()
            .sweep_box(half, Vec3::Z * 2., -Vec3::Z * 4., 1.)
            .unwrap();
        assert_eq!(edge.time, 0.25);
        assert_eq!(edge.normal, Vec3::Z);
        assert!(
            square()
                .sweep_box(Vec3::ZERO, Vec3::ZERO, Vec3::X, 1.)
                .is_none()
        );
    }

    fn boxes(delta: Vec3, velocity: Vec3, dt: f32) -> Option<Hit> {
        let range = |_: Vec3| (-0.5, 0.5);
        sweep(
            [Vec3::ZERO, Vec3::X * 2., Vec3::Y, Vec3::Z],
            range,
            range,
            delta,
            velocity,
            dt,
        )
    }
    #[test]
    fn intervals_must_overlap_in_time() {
        let v = Vec3::new(10., 10., 0.);
        assert!(boxes(Vec3::new(-2., -5., 0.), v, 1.).is_none());
        for side in [-1., 1.] {
            let start = Vec3::new(-2., -3.5, 0.) * side;
            let hit = boxes(start, v * side, 1.).unwrap();
            assert_eq!(hit.time, 0.25);
            assert_eq!(hit.normal, -Vec3::Y * side);
            assert_eq!(hit.depth, 0.);
            assert!(boxes(start, v * side, 0.24).is_none());
        }
    }
    #[test]
    fn touching_and_penetrating_boxes_have_distinct_responses() {
        assert!(boxes(Vec3::X, Vec3::X, 1.).is_none());
        assert!(boxes(Vec3::X, Vec3::Y, 1.).is_none());
        let contact = boxes(Vec3::X, -Vec3::X, 1.).unwrap();
        assert_eq!((contact.normal, contact.time), (Vec3::X, 0.));
        let overlap = boxes(Vec3::Y * -0.75, Vec3::ZERO, 0.).unwrap();
        assert_eq!((overlap.normal, overlap.depth), (-Vec3::Y, 0.25));
    }

    #[test]
    fn prism_support_bounds_and_rotation_are_centre_relative() {
        let belt = square();
        assert_eq!(belt.bound(), Vec3::new(1., 1., 0.5));
        assert_eq!(belt.support(Vec3::X), Vec3::X);
        assert_eq!(belt.support(Vec3::Z), Vec3::Z * 0.5);

        let turned = belt.rotated(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
        assert!(turned.bound().abs_diff_eq(Vec3::new(1., 0.5, 1.), 1e-6));
        assert!(turned.support(Vec3::Y).abs_diff_eq(Vec3::Y * 0.5, 1e-6));
    }

    #[test]
    fn quadrilateral_prisms_sweep_and_resolve_penetration() {
        let belt = square();
        let hit = belt.sweep(&belt, -Vec3::X * 3., Vec3::X * 4., 1.).unwrap();
        assert_eq!((hit.time, hit.normal, hit.depth), (0.25, -Vec3::X, 0.));

        let (normal, depth) = belt.overlap(&belt, Vec3::X * 1.5).unwrap();
        assert_eq!((normal, depth), (Vec3::X, 0.5));
        assert!(belt.overlap(&belt, Vec3::X * 2.).is_none());
    }

    #[test]
    fn triangular_prisms_use_the_same_sat_path() {
        let belt = triangle();
        let hit = belt.sweep(&belt, Vec3::Z * 2., -Vec3::Z * 4., 1.).unwrap();
        assert_eq!((hit.time, hit.normal, hit.depth), (0.25, Vec3::Z, 0.));
    }
}
