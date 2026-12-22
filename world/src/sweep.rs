//! Follows fast bodies through a step, so that none passes through another.

use crate::{
    Pose, Quat, Vec3,
    body::{ColliderState, RigidBody},
    near,
};
use parry3d::{
    bounding_volume::{Aabb, BoundingVolume},
    shape::Shape,
};

/// The path of a body within a step, at constant velocity and spin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sweep {
    pub start: Vec3,
    pub shift: Vec3,
    pub rotation: Quat,
    /// Axis times angle.
    pub turn: Vec3,
    pub local_center: Vec3,
    pub outer_radius: f32,
    pub inner_radius: f32,
}

impl Sweep {
    /// The path of a body that stays where it is.
    pub fn still(body: &RigidBody) -> Self {
        Self {
            start: body.center(),
            shift: Vec3::ZERO,
            rotation: body.desc.pose.rotation,
            turn: Vec3::ZERO,
            local_center: body.local_center,
            outer_radius: body.outer_radius,
            inner_radius: body.inner_radius,
        }
    }

    pub fn at(&self, time: f32) -> Pose {
        let rotation = (Quat::from_scaled_axis(time * self.turn) * self.rotation).normalize();
        let center = self.start + time * self.shift;
        Pose::from_parts(center - rotation * self.local_center, rotation)
    }

    /// Whether the contacts of the next step could come too late.
    pub fn is_fast(&self) -> bool {
        let moved = self.shift.length()
            + self.turn.length() * (self.outer_radius - self.inner_radius).max(0.0);
        self.inner_radius > 0.0 && moved > speculation(self.inner_radius)
    }

    pub fn bounds(&self) -> Aabb {
        let end = self.start + self.shift;
        Aabb::new(self.start.min(end), self.start.max(end)).loosened(self.outer_radius)
    }
}

/// How far ahead contacts may be found for a body of this size.
pub(crate) fn speculation(inner_radius: f32) -> f32 {
    0.25 * inner_radius
}

/// A convex part of a collider.
pub(crate) struct Part<'a> {
    pub shape: &'a dyn Shape,
    /// On its body.
    pub pose: Pose,
}

/// `near` is in the frame of the collider.
pub(crate) fn each_part(collider: &ColliderState, near: Option<&Aabb>, work: &mut dyn FnMut(Part)) {
    let shape = &*collider.desc.shape.0;
    let Some(composite) = shape.as_composite_shape() else {
        if let Some(field) = shape.as_heightfield() {
            let all = field.local_aabb();
            field.map_elements_in_local_aabb(near.unwrap_or(&all), &mut |_, triangle| {
                work(Part { shape: triangle, pose: collider.desc.pose });
            });
        } else {
            work(Part { shape, pose: collider.desc.pose });
        }
        return;
    };
    let mut visit = |at: u32| {
        composite.map_part_at(at, &mut |pose, shape, _| {
            let pose = pose.map_or(collider.desc.pose, |pose| collider.desc.pose * *pose);
            work(Part { shape, pose });
        });
    };
    match near {
        Some(near) => composite.bvh().intersect_aabb(near).for_each(&mut visit),
        None => composite.bvh().leaves(|_| true).for_each(&mut visit),
    }
}

/// When two bodies first touch, as a share of the step, if one then gets
/// deep into the other. Those that only graze each other, such as a box that
/// slides over tiles, are left to the solver.
pub(crate) fn time_of_impact(
    fast: (&Sweep, &ColliderState),
    other: (&Sweep, &ColliderState),
    reach: f32,
    gap: f32,
    before: f32,
) -> Option<f32> {
    // Where the fast body may be, seen from the other shape.
    let path = fast.0.bounds().loosened(gap);
    let frames = [0.0, 1.0].map(|time| (other.0.at(time) * other.1.desc.pose).inverse());
    let mut near = path.transform_by(&frames[0]).merged(&path.transform_by(&frames[1]));
    if other.0.turn != Vec3::ZERO {
        near.loosen(other.0.outer_radius * other.0.turn.length().min(1.0));
    }
    let mut first = None;
    each_part(fast.1, None, &mut |part| {
        each_part(other.1, Some(&near), &mut |target| {
            let hit =
                part_impact(fast.0, &part, other.0, &target, reach, gap, first.unwrap_or(before));
            if hit.is_some() {
                first = hit;
            }
        });
    });
    first
}

/// Conservative advancement: step by the time that it takes at least to close
/// the gap, or to get deep, at the highest speed that any two points have.
fn part_impact(
    a: &Sweep,
    part: &Part,
    b: &Sweep,
    target: &Part,
    reach: f32,
    gap: f32,
    before: f32,
) -> Option<f32> {
    let mut deep = 0.5 * part.shape.ccd_thickness();
    let turning = a.turn.length() * a.outer_radius + b.turn.length() * b.outer_radius;
    let fastest = (a.shift - b.shift).length() + turning;
    if fastest <= 0.0 {
        return None;
    }
    let far = 2.0 * fastest + gap + reach;
    let mut time = 0.0;
    // Since when the bodies touch without a break. The solver knows of
    // contacts that it started with, and has to fail before one counts.
    let mut touching = None;
    for round in 0..256 {
        if time >= before {
            return None;
        }
        let poses = [a.at(time) * part.pose, b.at(time) * target.pose];
        let nearest = near::gap([&poses[0], &poses[1]], [part.shape, target.shape], far)?;
        let distance = nearest.distance;
        let speed = if distance > 0.0 {
            let turning =
                |sweep: &Sweep| sweep.turn.cross(nearest.normal).length() * sweep.outer_radius;
            (b.shift - a.shift).dot(nearest.normal) + turning(a) + turning(b)
        } else {
            fastest
        };
        if round == 0 && distance <= -deep {
            // Bodies that start in each other are free to leave, but may only
            // get a little deeper while they are pushed out. One may have been
            // stopped here before, and must not pass for that.
            deep = 0.5 * deep - distance;
        }
        if distance <= -deep {
            return touching.map(|(since, known)| if known { time } else { since });
        }
        let known = round == 0 && distance <= reach.max(gap);
        // One that whirls just in front of the other for long counts as
        // touching, so that larger steps are safe.
        let near = if round < PATIENCE { 1.1 * gap } else { deep.max(1.1 * gap) };
        if known || distance <= near {
            touching.get_or_insert((time, known));
            time += ((distance + deep) / fastest).max(1.0e-4);
        } else {
            touching = None;
            if speed <= 0.0 {
                return None;
            }
            time += (distance - gap) / speed;
        }
    }
    // Rather stop too early than pass through.
    match touching {
        Some((since, false)) => Some(since),
        _ => Some(time.min(before)),
    }
}

/// Looks before larger steps are taken.
const PATIENCE: usize = 24;
