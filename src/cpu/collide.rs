//! Box and sphere manifolds, ported from `archive/third_party/avbd/collide.cpp`:
//!
//! Copyright (c) 2026 Chris Giles
//!
//! Permission to use, copy, modify, distribute and sell this software
//! and its documentation for any purpose is hereby granted without fee,
//! provided that the above copyright notice appear in all copies.
//! Chris Giles makes no representations about the suitability
//! of this software for any purpose.
//! It is provided "as is" without express or implied warranty.

use super::{
    avbd::{Rigid, COLLISION_MARGIN},
    math::{conjugate, orthonormal, rotate, transform, Mat3, Vec3},
    Shape,
};

const MAX_CONTACTS: usize = 8;
const AXIS_EPSILON: f32 = 1.0e-6;
const PLANE_EPSILON: f32 = 1.0e-5;
const MERGE_DISTANCE_SQUARED: f32 = 1.0e-6;
const SPHERE_FEATURE: i32 = 0x53_50_48;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Witness {
    /// Identifies the touching features between steps.
    pub feature: i32,
    /// The contact in each body's frame.
    pub anchors: [Vec3; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Touch {
    /// Normal from B to A, then two tangents.
    pub basis: Mat3,
    pub witnesses: Vec<Witness>,
}

pub(crate) struct Obb {
    center: Vec3,
    half: Vec3,
    axes: [Vec3; 3],
}

impl Obb {
    pub fn new(body: &Rigid) -> Self {
        Self {
            center: body.position,
            half: body.size * 0.5,
            axes: [
                rotate(body.rotation, Vec3::X),
                rotate(body.rotation, Vec3::Y),
                rotate(body.rotation, Vec3::Z),
            ],
        }
    }

    fn reach(&self, normal: Vec3) -> f32 {
        self.half.x * normal.dot(self.axes[0]).abs()
            + self.half.y * normal.dot(self.axes[1]).abs()
            + self.half.z * normal.dot(self.axes[2]).abs()
    }

    fn support(&self, direction: Vec3) -> Vec3 {
        (0..3).fold(self.center, |point, axis| {
            point + self.axes[axis] * (self.half[axis] * sign(direction.dot(self.axes[axis])))
        })
    }

    /// The two axes along a face, with their half extents.
    fn face_axes(&self, axis: usize) -> [(Vec3, f32); 2] {
        [[1, 2], [0, 2], [0, 1]][axis].map(|other| (self.axes[other], self.half[other]))
    }

    /// The edge along an axis that lies farthest in a direction.
    fn support_edge(&self, axis: usize, direction: Vec3) -> [Vec3; 2] {
        let center =
            [(axis + 1) % 3, (axis + 2) % 3].into_iter().fold(self.center, |point, other| {
                point
                    + self.axes[other] * (self.half[other] * sign(direction.dot(self.axes[other])))
            });
        let along = self.axes[axis] * self.half[axis];
        [center - along, center + along]
    }
}

fn sign(x: f32) -> f32 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[derive(Clone, Copy)]
enum Axis {
    FaceA(usize),
    FaceB(usize),
    Edge(usize, usize),
}

/// The least penetrating axis so far.
struct Separation {
    axis: Axis,
    distance: f32,
    /// Points from A to B.
    normal: Vec3,
}

/// The axis that keeps two boxes apart, if [`collide`] would find one. Tries the
/// last one first, which mostly still does.
pub(crate) fn separating_axis(pair: [&Obb; 2], last: u8) -> Option<u8> {
    let [a, b] = pair;
    let delta = b.center - a.center;
    let separates = |index: u8| {
        let (i, j) = (usize::from(index) / 3, usize::from(index) % 3);
        let (direction, axis) = match i {
            0 => (a.axes[j], Axis::FaceA(j)),
            1 => (b.axes[j], Axis::FaceB(j)),
            _ => (a.axes[i - 2].cross(b.axes[j]), Axis::Edge(i - 2, j)),
        };
        !test_axis(pair, delta, direction, axis, &mut None)
    };
    if separates(last) {
        return Some(last);
    }
    (0..15).find(|index| separates(*index))
}

/// Returns false when the axis separates the boxes.
fn test_axis(
    [a, b]: [&Obb; 2],
    delta: Vec3,
    direction: Vec3,
    axis: Axis,
    best: &mut Option<Separation>,
) -> bool {
    let squared = direction.length_squared();
    if squared < AXIS_EPSILON {
        return true;
    }
    let mut normal = direction * (1.0 / squared.sqrt());
    if normal.dot(delta) < 0.0 {
        normal = -normal;
    }
    let distance = delta.dot(normal).abs() - (a.reach(normal) + b.reach(normal));
    if distance > 0.0 {
        return false;
    }
    if best.as_ref().is_none_or(|best| distance > best.distance) {
        *best = Some(Separation { axis, distance, normal });
    }
    true
}

fn clip(polygon: &[Vec3], normal: Vec3, offset: f32) -> Vec<Vec3> {
    let mut clipped = Vec::with_capacity(polygon.len() + 1);
    let Some(&last) = polygon.last() else {
        return clipped;
    };
    let mut a = last;
    let mut from = normal.dot(a) - offset;
    for &b in polygon {
        let to = normal.dot(b) - offset;
        let inside = to <= PLANE_EPSILON;
        if (from <= PLANE_EPSILON) != inside {
            let span = from - to;
            let t = if span.abs() > AXIS_EPSILON { (from / span).clamp(0.0, 1.0) } else { 0.0 };
            clipped.push(a + (b - a) * t);
        }
        if inside {
            clipped.push(b);
        }
        a = b;
        from = to;
    }
    clipped
}

/// Closest points of two segments.
fn closest_on_segments([p0, p1]: [Vec3; 2], [q0, q1]: [Vec3; 2]) -> [Vec3; 2] {
    let (d1, d2, r) = (p1 - p0, q1 - q0, p0 - q0);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (mut s, mut t) = (0.0, 0.0);
    if a <= AXIS_EPSILON && e <= AXIS_EPSILON {
        return [p0, q0];
    }
    if a <= AXIS_EPSILON {
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= AXIS_EPSILON {
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let determinant = a * e - b * b;
            if determinant.abs() > AXIS_EPSILON {
                s = ((b * f - c * e) / determinant).clamp(0.0, 1.0);
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    [p0 + d1 * s, q0 + d2 * t]
}

/// Collects witnesses and drops those that nearly coincide.
struct Builder<'a> {
    bodies: [&'a Rigid; 2],
    midpoints: Vec<Vec3>,
    witnesses: Vec<Witness>,
}

impl Builder<'_> {
    fn add(&mut self, points: [Vec3; 2], feature: i32) {
        let middle = (points[0] + points[1]) * 0.5;
        let near = |other: &Vec3| (middle - *other).length_squared() < MERGE_DISTANCE_SQUARED;
        if self.witnesses.len() == MAX_CONTACTS || self.midpoints.iter().any(near) {
            return;
        }
        let anchor = |i: usize| self.bodies[i].to_local(points[i]);
        self.witnesses.push(Witness { feature, anchors: [anchor(0), anchor(1)] });
        self.midpoints.push(middle);
    }
}

fn face_contacts(
    builder: &mut Builder<'_>,
    [a, b]: [&Obb; 2],
    reference_is_a: bool,
    reference_axis: usize,
    normal: Vec3,
) {
    let (reference, incident, outward) =
        if reference_is_a { (a, b, normal) } else { (b, a, -normal) };
    let direction = reference.axes[reference_axis];
    let face_normal = direction * sign(outward.dot(direction));
    let face_center = reference.center + face_normal * reference.half[reference_axis];

    let mut incident_axis = 0;
    let mut best = -f32::MAX;
    for axis in 0..3 {
        let alignment = incident.axes[axis].dot(face_normal).abs();
        if alignment > best {
            best = alignment;
            incident_axis = axis;
        }
    }
    let direction = incident.axes[incident_axis];
    let away = direction * if direction.dot(face_normal) > 0.0 { -1.0 } else { 1.0 };
    let center = incident.center + away * incident.half[incident_axis];
    let [(u, along_u), (v, along_v)] = incident.face_axes(incident_axis);
    let mut polygon = vec![
        center + u * along_u + v * along_v,
        center - u * along_u + v * along_v,
        center - u * along_u - v * along_v,
        center + u * along_u - v * along_v,
    ];
    for (axis, extent) in reference.face_axes(reference_axis) {
        for side in [axis, -axis] {
            polygon = clip(&polygon, side, side.dot(face_center) + extent);
        }
    }
    if polygon.is_empty() {
        return;
    }
    let kind = i32::from(!reference_is_a);
    let prefix = kind << 24 | (reference_axis as i32) << 16 | (incident_axis as i32) << 8;
    for (index, &point) in polygon.iter().enumerate() {
        let distance = (point - face_center).dot(face_normal);
        if distance > PLANE_EPSILON {
            continue;
        }
        let projected = point - face_normal * distance;
        let points = if reference_is_a { [projected, point] } else { [point, projected] };
        builder.add(points, prefix | index as i32);
    }
    if builder.witnesses.is_empty() {
        builder.add([a.support(normal), b.support(-normal)], prefix);
    }
}

/// Contact of a sphere with a box or another sphere.
fn collide_sphere(a: &Rigid, b: &Rigid) -> Option<Touch> {
    let swap = a.shape != Shape::Sphere;
    let (sphere, other) = if swap { (b, a) } else { (a, b) };
    let (normal, on_other);
    if other.shape == Shape::Sphere {
        let delta = sphere.position - other.position;
        let distance = delta.length();
        if distance > sphere.radius + other.radius + COLLISION_MARGIN {
            return None;
        }
        normal = if distance > 1e-6 { delta / distance } else { Vec3::Z };
        on_other = other.position + normal * other.radius;
    } else {
        let local = other.to_local(sphere.position);
        let half = other.size * 0.5;
        let mut closest = local.clamp(-half, half);
        let mut delta = local - closest;
        let distance = delta.length();
        if distance > sphere.radius + COLLISION_MARGIN {
            return None;
        }
        if distance < 1e-6 {
            let axis = nearest_face(local, half);
            delta = Vec3::ZERO;
            delta[axis] = if local[axis] < 0.0 { -1.0 } else { 1.0 };
            closest[axis] = delta[axis] * half[axis];
        } else {
            delta /= distance;
        }
        normal = rotate(other.rotation, delta);
        on_other = transform(other.position, other.rotation, closest);
    }
    let on_sphere = sphere.position - normal * sphere.radius;
    let (normal, points) =
        if swap { (-normal, [on_other, on_sphere]) } else { (normal, [on_sphere, on_other]) };
    let tangent = normal.cross(if normal.z.abs() < 0.9 { Vec3::Z } else { Vec3::X });
    let tangent = tangent / tangent.length();
    Some(Touch {
        basis: Mat3([normal, tangent, normal.cross(tangent)]),
        witnesses: vec![Witness {
            feature: SPHERE_FEATURE,
            anchors: [a.to_local(points[0]), b.to_local(points[1])],
        }],
    })
}

/// Axis of the box face closest to a point inside.
pub(crate) fn nearest_face(local: Vec3, half: Vec3) -> usize {
    let depth = |axis: usize| half[axis] - local[axis].abs();
    (1..3).fold(0, |best, axis| if depth(axis) < depth(best) { axis } else { best })
}

pub(crate) fn collide(a: &Rigid, b: &Rigid) -> Option<Touch> {
    if a.shape == Shape::Sphere || b.shape == Shape::Sphere {
        return collide_sphere(a, b);
    }
    let boxes = [Obb::new(a), Obb::new(b)];
    let pair = [&boxes[0], &boxes[1]];
    let delta = boxes[1].center - boxes[0].center;
    let (mut face, mut edge) = (None, None);
    for i in 0..3 {
        if !test_axis(pair, delta, boxes[0].axes[i], Axis::FaceA(i), &mut face) {
            return None;
        }
    }
    for i in 0..3 {
        if !test_axis(pair, delta, boxes[1].axes[i], Axis::FaceB(i), &mut face) {
            return None;
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let direction = boxes[0].axes[i].cross(boxes[1].axes[j]);
            if !test_axis(pair, delta, direction, Axis::Edge(i, j), &mut edge) {
                return None;
            }
        }
    }
    // Prefer faces unless an edge is clearly better.
    let face = face?;
    let best = match edge {
        Some(edge) if 0.95 * edge.distance > face.distance + 0.01 => edge,
        _ => face,
    };
    let normal = best.normal;
    let mut builder = Builder { bodies: [a, b], midpoints: Vec::new(), witnesses: Vec::new() };
    match best.axis {
        Axis::FaceA(axis) => face_contacts(&mut builder, pair, true, axis, normal),
        Axis::FaceB(axis) => face_contacts(&mut builder, pair, false, axis, normal),
        Axis::Edge(i, j) => {
            let edges = [boxes[0].support_edge(i, normal), boxes[1].support_edge(j, -normal)];
            let feature = 2 << 24 | (i as i32) << 8 | j as i32;
            builder.add(closest_on_segments(edges[0], edges[1]), feature);
        }
    }
    let witnesses = builder.witnesses;
    (!witnesses.is_empty()).then(|| Touch { basis: orthonormal(-normal), witnesses })
}

/// World frame helpers shared by the narrow phases.
impl Rigid {
    pub fn to_local(&self, point: Vec3) -> Vec3 {
        rotate(conjugate(self.rotation), point - self.position)
    }
}
