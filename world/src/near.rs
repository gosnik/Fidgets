//! How far apart two shapes are, also when one is far larger than the other.
//!
//! Parry's general distance algorithm can be several millimeters off, and far
//! more between a small shape and a large one: a capsule can seem to touch a
//! box of 50 m that is 1 cm away. Its contact manifolds are exact as long as
//! both shapes are of similar size. So these decide here, with large boxes cut
//! down to the part that matters.

use crate::{Pose, Vec3};
use parry3d::{
    bounding_volume::{Aabb, BoundingVolume},
    query::{
        ClosestPoints, ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher,
        ShapeCastHit, ShapeCastOptions, ShapeCastStatus, closest_points, intersection_test,
    },
    shape::{Cuboid, Shape},
};

/// A gap between two shapes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gap {
    /// Negative inside.
    pub distance: f32,
    /// On the second shape, in the world.
    pub point: Vec3,
    /// Out of the second shape.
    pub normal: Vec3,
}

/// The part of a large box within `margin` of some bounds.
fn trim(pose: &Pose, shape: &dyn Shape, near: &Aabb, margin: f32) -> Option<(Pose, Cuboid)> {
    let size = shape.as_cuboid()?.half_extents;
    let near = near.transform_by(&pose.inverse()).loosened(margin);
    if size.max_element() <= 2.0 * near.half_extents().max_element() {
        return None;
    }
    // Where the bounds are beside the box, its next face remains.
    let low = near.mins.clamp(-size, size);
    let high = near.maxs.clamp(-size, size);
    let half = 0.5 * (high - low);
    if half.min_element() <= 0.0 {
        return None;
    }
    let place = Pose::from_translation(0.5 * (low + high));
    Some((*pose * place, Cuboid::new(half)))
}

/// Calls `with` with a pair of shapes that behaves like the given one up to a
/// distance of `margin`.
fn trimmed<T>(
    poses: [&Pose; 2],
    shapes: [&dyn Shape; 2],
    bounds: [Aabb; 2],
    margin: f32,
    with: impl FnOnce([&Pose; 2], [&dyn Shape; 2]) -> T,
) -> T {
    let first = trim(poses[0], shapes[0], &bounds[1], margin);
    let second = trim(poses[1], shapes[1], &bounds[0], margin);
    let (a, one) = first.as_ref().map_or((poses[0], shapes[0]), |(pose, cuboid)| (pose, cuboid));
    let (b, two) = second.as_ref().map_or((poses[1], shapes[1]), |(pose, cuboid)| (pose, cuboid));
    with([a, b], [one, two])
}

/// Every place where two shapes are within `margin`, one for each pair of
/// their parts.
pub(crate) fn gaps(
    poses: [&Pose; 2],
    shapes: [&dyn Shape; 2],
    margin: f32,
    mut found: impl FnMut(Gap),
) {
    let bounds = [0, 1].map(|at| shapes[at].compute_aabb(poses[at]));
    // Far enough that the way out isn't through where the box was cut.
    let small = |at: usize| bounds[at].half_extents().max_element();
    let around = margin + 2.0 * small(0).min(small(1));
    trimmed(poses, shapes, bounds, around, |poses, shapes| {
        let mut manifolds: Vec<ContactManifold<(), ()>> = Vec::new();
        let known = DefaultQueryDispatcher.contact_manifolds(
            &poses[0].inv_mul(poses[1]),
            shapes[0],
            shapes[1],
            margin,
            &mut manifolds,
            &mut None,
        );
        if known.is_err() {
            return;
        }
        for manifold in &manifolds {
            let least = manifold.points.iter().min_by(|a, b| a.dist.total_cmp(&b.dist));
            let Some(point) = least.filter(|point| point.dist <= margin) else { continue };
            let second = manifold.subshape_pos2().map_or(*poses[1], |part| *poses[1] * *part);
            found(Gap {
                distance: point.dist,
                point: second * point.local_p2,
                normal: second.rotation * manifold.local_n2,
            });
        }
    });
}

/// Where two shapes are closest or deepest in each other, if they are within
/// `margin`.
pub(crate) fn gap(poses: [&Pose; 2], shapes: [&dyn Shape; 2], margin: f32) -> Option<Gap> {
    let mut nearest: Option<Gap> = None;
    gaps(poses, shapes, margin, |gap| {
        if nearest.is_none_or(|nearest| gap.distance < nearest.distance) {
            nearest = Some(gap);
        }
    });
    nearest.or_else(|| match closest_points(poses[0], shapes[0], poses[1], shapes[1], margin) {
        Ok(ClosestPoints::WithinMargin(a, b)) => {
            let distance = a.distance(b);
            Some(Gap { distance, point: b, normal: (a - b) / distance.max(f32::MIN_POSITIVE) })
        }
        _ => None,
    })
}

/// Whether two shapes overlap.
pub(crate) fn overlap(poses: [&Pose; 2], shapes: [&dyn Shape; 2]) -> bool {
    // This never misses an overlap, but sees some that are none.
    let maybe = intersection_test(poses[0], shapes[0], poses[1], shapes[1])
        .is_ok_and(|found| found.intersecting);
    maybe && gap(poses, shapes, 1.0e-3).is_some_and(|gap| gap.distance <= 0.0)
}

/// When a shape that moves without turning first hits one at rest.
pub(crate) fn cast(
    poses: [&Pose; 2],
    way: Vec3,
    shapes: [&dyn Shape; 2],
    length: f32,
) -> Option<ShapeCastHit> {
    let options = ShapeCastOptions {
        max_time_of_impact: length,
        target_distance: 0.0,
        stop_at_penetration: false,
        compute_impact_geometry_on_penetration: true,
    };
    let start = shapes[0].compute_aabb(poses[0]);
    let path = start.merged(&start.translated(length * way));
    let bounds = [path, shapes[1].compute_aabb(poses[1])];
    trimmed(poses, shapes, bounds, 0.1, |poses, shapes| {
        let [one, two] = shapes;
        let hit =
            parry3d::query::cast_shapes(poses[0], way, one, poses[1], Vec3::ZERO, two, options);
        let mut hit = hit.ok()??;
        if hit.status == ShapeCastStatus::Failed {
            return None;
        }
        // The point and the normal in the world.
        hit.witness2 = *poses[1] * hit.witness2;
        hit.normal2 = poses[1].rotation * hit.normal2;
        // The cast can be off by centimeters next to a large shape.
        for _ in 0..2 {
            let there = poses[0].append_translation(hit.time_of_impact * way);
            let Some(gap) = gap([&there, poses[1]], shapes, 0.1) else { break };
            let closing = -gap.normal.dot(way);
            if hit.time_of_impact <= 0.0 || closing < 0.05 {
                break;
            }
            hit.time_of_impact = (hit.time_of_impact + gap.distance / closing).max(0.0);
            (hit.witness2, hit.normal2) = (gap.point, gap.normal);
        }
        (hit.time_of_impact <= length).then_some(hit)
    })
}

#[cfg(test)]
mod tests {
    use super::gap as gap_of;
    use super::*;
    use crate::Quat;
    use parry3d::shape::{Ball, Capsule, ConvexPolyhedron, Triangle};

    struct Random(u32);

    impl Random {
        /// Between -1 and 1.
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
        }

        fn vector(&mut self) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next())
        }

        fn turn(&mut self) -> Quat {
            Quat::from_scaled_axis(3.0 * self.vector())
        }
    }

    /// How far a segment is from a box around the origin, in f64.
    fn from_box(ends: [Vec3; 2], size: Vec3) -> f64 {
        let [a, b] = ends.map(|end| end.to_array().map(f64::from));
        let size = size.to_array().map(f64::from);
        let distance = |t: f64| {
            let outside = |k: usize| ((a[k] + t * (b[k] - a[k])).abs() - size[k]).max(0.0);
            (0..3).map(|k| outside(k).powi(2)).sum::<f64>().sqrt()
        };
        // The distance to a convex shape has a single valley.
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..100 {
            let third = (high - low) / 3.0;
            if distance(low + third) < distance(high - third) {
                high -= third;
            } else {
                low += third;
            }
        }
        distance(0.5 * (low + high))
    }

    #[test]
    fn capsules_near_boxes_of_any_size() {
        let (half, radius) = (0.55, 0.35);
        let capsule = Capsule::new_y(half, radius);
        let mut random = Random(3);
        for size in [0.5, 5.0, 50.0, 500.0] {
            let size = Vec3::new(size, 0.5, 0.7 * size);
            let cuboid = Cuboid::new(size);
            let place = Pose::from_parts(random.vector(), random.turn());
            let mut seen = [0; 2];
            for _ in 0..20_000 {
                let spot = size * random.vector() * 1.1;
                let local = Pose::from_parts(spot + 1.5 * random.next() * Vec3::Y, random.turn());
                let ends = [half, -half].map(|end| local * Vec3::new(0.0, end, 0.0));
                let gap = from_box(ends, size) - f64::from(radius);
                // Rounding alone moves a point 500 m away by 0.03 mm.
                let blur = 1.0e-4 + 1.0e-6 * f64::from(size.max_element());
                if gap.abs() < blur {
                    continue;
                }
                seen[usize::from(gap < 0.0)] += 1;
                let pose = place * local;
                let (poses, shapes) = ([&pose, &place], [&capsule as &dyn Shape, &cuboid as _]);
                assert_eq!(overlap(poses, shapes), gap < 0.0, "{size}: gap {gap} at {local:?}");
                if gap < 0.0 || gap > 0.9 {
                    continue;
                }
                let found = gap_of(poses, shapes, 1.0).map(|found| f64::from(found.distance));
                let right = |found: f64| (found - gap).abs() < 5.0 * blur + 1.0e-3 * gap;
                assert!(found.is_some_and(right), "{size}: {found:?}, not {gap}");
            }
            assert!(seen.iter().all(|&seen| seen > 1000), "{size}: {seen:?}");
        }
    }

    #[test]
    fn casts_hit_floors_of_any_size_in_time() {
        let shapes: [(&dyn Shape, f32); 3] = [
            (&Capsule::new_y(0.55, 0.35), 0.9),
            (&Ball::new(0.4), 0.4),
            (&Cuboid::new(Vec3::splat(0.5)), 0.5),
        ];
        let mut random = Random(5);
        for size in [5.0, 50.0, 500.0] {
            let big = size;
            let corners = [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]
                .map(|[x, z]| Vec3::new(x * big, 0.5, z * big));
            let below = corners.map(|corner| corner - Vec3::Y);
            let hull = ConvexPolyhedron::from_convex_hull(&[corners, below].concat()).unwrap();
            let floors: [(&str, &dyn Shape); 3] = [
                ("box", &Cuboid::new(Vec3::new(big, 0.5, big))),
                ("hull", &hull),
                ("triangle", &Triangle::new(corners[0], corners[1], corners[2])),
            ];
            for (name, floor) in floors {
                let place = Pose::from_translation(Vec3::new(0.0, -0.5, 0.0));
                let mut worst = 0.0f32;
                for (shape, low) in shapes {
                    for _ in 0..2000 {
                        let gap = 0.01 + 0.5 * (1.0 + random.next());
                        // Within the triangle.
                        let (x, z) = (0.45 + 0.25 * random.next(), 0.2 * random.next());
                        let start = Vec3::new(big * x, low + gap, big * z);
                        let start = Pose::from_translation(start);
                        let way = Vec3::new(0.6, -0.8, 0.0);
                        let hit = cast([&start, &place], way, [shape, floor], 3.0);
                        let hit = hit.unwrap_or_else(|| panic!("{name} {size}: missed"));
                        worst = worst.max((0.8 * hit.time_of_impact - gap).abs());
                    }
                }
                println!("{name} of {size}: {worst}");
                assert!(worst < 1.0e-3, "{name} of {size}: a cast is off by {worst}");
            }
        }
    }
}
