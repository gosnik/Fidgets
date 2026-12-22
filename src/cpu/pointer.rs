//! Picks and drags the contents of a [`PhysicsWorld`], ported from
//! `pointer.hpp`.

use super::{
    math::{conjugate, rotate},
    BodyId, ConstraintId, GrainId, GrainTarget, JointDesc, MeshId, MeshNodeTarget, Motion, MpmId,
    MpmTarget, PhysicsWorld, Quat, Shape, Vec3,
};
use crate::Error;

const LARGEST_COORDINATE: f32 = 1024.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerRay {
    pub origin: Vec3,
    /// Of any length but zero.
    pub direction: Vec3,
    pub max_distance: f32,
}

impl PointerRay {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self { origin, direction, max_distance: 1000.0 }
    }

    /// Check the ray and give its direction unit length.
    pub(crate) fn validated(mut self) -> Result<Self, Error> {
        if !in_reach(self.origin)
            || !self.direction.is_finite()
            || !(self.max_distance > 0.0 && self.max_distance <= LARGEST_COORDINATE)
        {
            return Err(Error::InvalidInput("invalid pointer ray"));
        }
        let direction = self.direction.to_array().map(f64::from);
        let length = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length < 1e-8 {
            return Err(Error::InvalidInput("a pointer ray needs a direction"));
        }
        self.direction = Vec3::from(direction.map(|x| (x / length) as f32));
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerSettings {
    /// Of the spring between the pointer and what it holds, in N/m.
    pub stiffness: f32,
    /// Size of the markers that stand for soft body nodes.
    pub node_radius: f32,
    /// How fast the held end of the spring follows the pointer, in m/s.
    pub max_target_speed: f32,
}

impl Default for PointerSettings {
    fn default() -> Self {
        Self { stiffness: 350.0, node_radius: 0.08, max_target_speed: 10.0 }
    }
}

impl PointerSettings {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let within = |value: f32, limit: f32| value > 0.0 && value <= limit;
        if within(self.stiffness, 1.0e4)
            && within(self.node_radius, 1.0)
            && within(self.max_target_speed, 50.0)
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid pointer settings"))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerTarget {
    Body(BodyId),
    /// A fixed or kinematic body, which hides what is behind it.
    FixedBody(BodyId),
    Node(MeshId, u32),
    FixedNode(MeshId, u32),
    /// Inside of a soft body's triangle, which hides what is behind it.
    Surface(MeshId, u32),
    Grain(GrainId),
    /// One of the points of a material.
    Material(MpmId, u32),
}

impl PointerTarget {
    /// Whether the pointer can drag it.
    pub fn is_movable(&self) -> bool {
        matches!(self, Self::Body(_) | Self::Node(..) | Self::Grain(_) | Self::Material(..))
    }
}

/// The first thing on a ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerHit {
    pub target: PointerTarget,
    pub point: Vec3,
    /// The point in coordinates of a body or grain, or the offset from the point
    /// to the center of a node or material point.
    pub local: Vec3,
    pub distance: f32,
}

fn in_reach(v: Vec3) -> bool {
    // NaN fails the comparison.
    v.to_array().iter().all(|x| x.abs() <= LARGEST_COORDINATE)
}

/// Distance to a sphere around the origin.
fn hit_sphere(origin: Vec3, direction: Vec3, radius: f32, limit: f32) -> Option<f32> {
    let o = origin.to_array().map(f64::from);
    let d = direction.to_array().map(f64::from);
    // Projecting first keeps the precision far from the sphere.
    let middle = -(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]);
    let [x, y, z] = std::array::from_fn(|k| o[k] + middle * d[k]);
    let rest = f64::from(radius) * f64::from(radius) - x * x - y * y - z * z;
    if rest < 0.0 {
        return None;
    }
    let delta = rest.sqrt();
    let near = middle - delta;
    let t = if near >= 0.0 { near } else { middle + delta };
    (t >= 0.0 && t <= f64::from(limit)).then_some(t as f32)
}

/// Distance to a box around the origin.
fn hit_box(origin: Vec3, direction: Vec3, half: Vec3, limit: f32) -> Option<f32> {
    let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
    for k in 0..3 {
        if direction[k] == 0.0 {
            if origin[k].abs() > half[k] {
                return None;
            }
            continue;
        }
        let [o, d, h] = [origin[k], direction[k], half[k]].map(f64::from);
        let (a, b) = ((-h - o) / d, (h - o) / d);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    let t = if near >= 0.0 { near } else { far };
    (far >= near && t >= 0.0 && t <= f64::from(limit)).then_some(t as f32)
}

fn hit_triangle(ray: &PointerRay, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = ray.direction.cross(e2);
    let determinant = f64::from(e1.dot(p));
    if determinant.abs() <= 1e-8 * f64::from(e1.length()) * f64::from(e2.length()) {
        return None;
    }
    let offset = ray.origin - a;
    let q = offset.cross(e1);
    let u = f64::from(offset.dot(p)) / determinant;
    let v = f64::from(ray.direction.dot(q)) / determinant;
    let t = f64::from(e2.dot(q)) / determinant;
    let inside = u >= 0.0 && v >= 0.0 && u + v <= 1.0;
    (inside && t >= 0.0 && t <= f64::from(ray.max_distance)).then_some(t as f32)
}

/// The nearest hit so far. The first of equal hits stays.
pub(crate) struct Nearest<'a, T> {
    ray: &'a PointerRay,
    pub hit: Option<(T, Vec3, Vec3, f32)>,
}

impl<'a, T> Nearest<'a, T> {
    pub fn new(ray: &'a PointerRay) -> Self {
        Self { ray, hit: None }
    }

    pub fn add(&mut self, target: T, distance: Option<f32>, local: impl FnOnce(Vec3) -> Vec3) {
        if let Some(t) = distance {
            if self.hit.as_ref().is_none_or(|hit| t < hit.3) {
                let point = self.ray.origin + self.ray.direction * t;
                self.hit = Some((target, point, local(point), t));
            }
        }
    }

    pub fn solid(&mut self, target: T, shape: Shape, size: Vec3, position: Vec3, rotation: Quat) {
        let q = conjugate(rotation);
        let origin = rotate(q, self.ray.origin - position);
        let direction = rotate(q, self.ray.direction);
        let limit = self.ray.max_distance;
        let distance = match shape {
            Shape::Sphere => hit_sphere(origin, direction, size.x * 0.5, limit),
            Shape::Box => hit_box(origin, direction, size * 0.5, limit),
        };
        self.add(target, distance, |point| rotate(q, point - position));
    }

    /// A marker, held by its center.
    pub fn marker(&mut self, target: T, center: Vec3, radius: f32) {
        let ray = self.ray;
        let distance = hit_sphere(ray.origin - center, ray.direction, radius, ray.max_distance);
        self.add(target, distance, |point| center - point);
    }

    pub fn triangle(&mut self, target: T, corners: [Vec3; 3]) {
        let distance = hit_triangle(self.ray, corners);
        self.add(target, distance, |_| Vec3::ZERO);
    }

    pub fn grain(&mut self, target: T, center: Vec3, rotation: Quat, radius: f32) {
        let ray = self.ray;
        let distance = hit_sphere(ray.origin - center, ray.direction, radius, ray.max_distance);
        self.add(target, distance, |point| rotate(conjugate(rotation), point - center));
    }
}

/// Radius that a material point fills with its current volume.
pub(crate) fn point_radius(volume: f32) -> f32 {
    0.625 * volume.cbrt()
}

/// Where the held end of the pointer's spring is, and where it should go.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drag {
    grip: Vec3,
    /// From the picked point to what the spring holds.
    offset: Vec3,
    normal: Vec3,
    target: Vec3,
    desired: Vec3,
    /// Target after the last accepted step.
    base: Vec3,
    step: Option<u64>,
}

impl Drag {
    /// `None` out of reach.
    pub fn new(ray: &PointerRay, point: Vec3, local: Vec3, held_by_center: bool) -> Option<Self> {
        let offset = if held_by_center { local } else { Vec3::ZERO };
        let target = if held_by_center { point + local } else { point };
        (in_reach(target) && in_reach(local)).then_some(Self {
            grip: point,
            offset,
            normal: ray.direction,
            target,
            desired: target,
            base: target,
            step: None,
        })
    }

    pub fn target(&self) -> Vec3 {
        self.target
    }

    /// Follow a ray in the plane through the picked point.
    pub fn follow(&mut self, ray: &PointerRay) {
        let slope = ray.direction.dot(self.normal);
        if slope.abs() < 1e-6 {
            return;
        }
        let t = (self.grip - ray.origin).dot(self.normal) / slope;
        let point = ray.origin + ray.direction * t + self.offset;
        if t >= 0.0 && in_reach(point) {
            self.desired = point;
        }
    }

    /// Move the target for the step after `step`. A repeated step starts over.
    pub fn advance(&mut self, step: u64, reach: f32) -> Vec3 {
        if self.step != Some(step) {
            self.base = self.target;
            self.step = Some(step);
        }
        self.target = self.base;
        let delta = self.desired - self.target;
        let distance = delta.length();
        if distance > 0.0 {
            self.target += delta * (reach / distance).min(1.0);
        }
        self.target
    }
}

impl PhysicsWorld {
    /// Find the first thing on a ray. Fixed bodies and surfaces hide what is
    /// behind them.
    pub fn pick(&self, ray: PointerRay, node_radius: f32) -> Result<Option<PointerHit>, Error> {
        let ray = ray.validated()?;
        PointerSettings { node_radius, ..Default::default() }.validate()?;
        let mut nearest = Nearest::new(&ray);
        for id in self.bodies() {
            let (Some(body), Some(desc)) = (self.body(id), self.body_description(id)) else {
                continue;
            };
            let target = if desc.motion == Motion::Dynamic {
                PointerTarget::Body(id)
            } else {
                PointerTarget::FixedBody(id)
            };
            nearest.solid(target, desc.shape, desc.size, body.position, body.rotation);
        }
        let meshes: Vec<_> =
            self.meshes().into_iter().filter_map(|id| Some((id, self.mesh(id)?))).collect();
        for &(id, mesh) in &meshes {
            for (index, node) in (0..).zip(mesh.nodes()) {
                let target = if node.inverse_mass > 0.0 {
                    PointerTarget::Node(id, index)
                } else {
                    PointerTarget::FixedNode(id, index)
                };
                nearest.marker(target, node.position, node_radius);
            }
        }
        for &(id, mesh) in &meshes {
            for (index, face) in (0..).zip(&mesh.description().surface) {
                let corners = face.map(|node| mesh.nodes()[node as usize].position);
                nearest.triangle(PointerTarget::Surface(id, index), corners);
            }
        }
        for id in self.grains() {
            if let Some(grain) = self.grain(id) {
                let target = PointerTarget::Grain(id);
                nearest.grain(target, grain.position, grain.rotation, grain.radius);
            }
        }
        for id in self.mpm_bodies() {
            for (index, point) in (0..).zip(self.mpm(id).map_or(&[][..], |body| body.points())) {
                let radius = point_radius(point.rest_volume * point.volume_ratio);
                nearest.marker(PointerTarget::Material(id, index), point.position, radius);
            }
        }
        Ok(nearest.hit.map(|(target, point, local, distance)| PointerHit {
            target,
            point,
            local,
            distance,
        }))
    }
}

struct Grip {
    drag: Drag,
    settings: PointerSettings,
    joint: Option<ConstraintId>,
    /// Held material points, with their offsets from the target.
    points: Vec<(u32, Vec3)>,
}

/// Drags one thing at a time. It owns all targets of nodes, grains and material
/// points in its world while it holds something.
#[derive(Default)]
pub struct WorldPointer {
    hit: Option<PointerHit>,
    grip: Option<Grip>,
}

impl WorldPointer {
    pub fn new() -> Self {
        Self::default()
    }

    /// What the last press hit, until its release.
    pub fn selection(&self) -> Option<&PointerHit> {
        self.hit.as_ref()
    }

    /// Whether the pointer drags something.
    pub fn is_holding(&self) -> bool {
        self.grip.is_some()
    }

    /// Where the pointer pulls to.
    pub fn target(&self) -> Option<Vec3> {
        self.grip.as_ref().map(|grip| grip.drag.target())
    }

    /// Press on whatever the ray hits first. Moves then stay in the plane
    /// through that point across the ray.
    pub fn begin(
        &mut self,
        world: &mut PhysicsWorld,
        ray: PointerRay,
        settings: PointerSettings,
    ) -> Result<(), Error> {
        let ray = ray.validated()?;
        settings.validate()?;
        let hit = world.pick(ray, settings.node_radius)?;
        self.release(world);
        let Some(hit) = hit else { return Ok(()) };
        let centered = matches!(
            hit.target,
            PointerTarget::Node(..) | PointerTarget::FixedNode(..) | PointerTarget::Material(..)
        );
        let Some(drag) = Drag::new(&ray, hit.point, hit.local, centered) else { return Ok(()) };
        self.hit = Some(hit);
        let mut grip = Grip { drag, settings, joint: None, points: Vec::new() };
        match hit.target {
            PointerTarget::Body(body) => {
                grip.joint = Some(world.create_joint(&JointDesc {
                    linear_stiffness: settings.stiffness,
                    ..JointDesc::new(None, body, drag.target(), hit.local)
                })?);
            }
            PointerTarget::Material(material, _) => {
                if let Some(body) = world.mpm(material) {
                    let reach = 4.0 * body.grid().spacing;
                    grip.points = (0..)
                        .zip(body.points())
                        .map(|(index, point)| (index, point.position - drag.target()))
                        .filter(|(_, offset)| offset.length() <= reach)
                        .collect();
                }
            }
            PointerTarget::Node(..) | PointerTarget::Grain(_) => {}
            _ => return Ok(()),
        }
        self.grip = Some(grip);
        Ok(())
    }

    pub fn move_to(&mut self, ray: PointerRay) -> Result<(), Error> {
        let ray = ray.validated()?;
        if let Some(grip) = &mut self.grip {
            grip.drag.follow(&ray);
        }
        Ok(())
    }

    /// Update the pull. Call this before every step, with the step's size.
    pub fn advance(&mut self, world: &mut PhysicsWorld, dt: f32) -> Result<(), Error> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::InvalidInput("invalid pointer interval"));
        }
        let (Some(hit), Some(grip)) = (&self.hit, &mut self.grip) else { return Ok(()) };
        let PointerSettings { stiffness, max_target_speed, .. } = grip.settings;
        let position = grip.drag.advance(world.step_count(), max_target_speed * dt);
        let held = match hit.target {
            PointerTarget::Body(_) => match grip.joint {
                Some(joint) if world.contains_constraint(joint) => {
                    world.set_joint_world_anchor(joint, position)?;
                    true
                }
                _ => false,
            },
            PointerTarget::Grain(grain) => match world.grain(grain) {
                Some(state) => {
                    let damping =
                        grain_damping(state.mass, state.inertia, hit.local, stiffness);
                    world.set_grain_targets(&[GrainTarget {
                        grain,
                        position,
                        local_anchor: hit.local,
                        stiffness,
                        damping,
                    }])?;
                    true
                }
                None => false,
            },
            PointerTarget::Material(material, _) => match world.mpm(material) {
                Some(body) => {
                    let grid = *body.grid();
                    let targets: Vec<_> = grip
                        .points
                        .iter()
                        .map(|&(point, offset)| {
                            MpmTarget::new(material, point, grid.held_inside(position + offset))
                        })
                        .collect();
                    world.set_mpm_targets(&targets)?;
                    true
                }
                None => false,
            },
            PointerTarget::Node(mesh, node) => match world.mesh(mesh) {
                Some(_) => {
                    world.set_node_targets(&[MeshNodeTarget { mesh, node, position, stiffness }])?;
                    true
                }
                None => false,
            },
            _ => true,
        };
        if !held {
            self.release(world);
        }
        Ok(())
    }

    pub fn release(&mut self, world: &mut PhysicsWorld) {
        if let Some(grip) = self.grip.take() {
            if let Some(joint) = grip.joint {
                world.remove_constraint(joint);
            }
            let cleared = world
                .set_node_targets(&[])
                .and(world.set_grain_targets(&[]))
                .and(world.set_mpm_targets(&[]));
            cleared.expect("no targets are always valid");
        }
        self.hit = None;
    }
}

/// Critical damping of a spring at a point of a grain.
pub(crate) fn grain_damping(mass: f32, inertia: f32, anchor: Vec3, stiffness: f32) -> f32 {
    let response = 1.0 / mass + anchor.length_squared() / inertia;
    2.0 * (stiffness / response).sqrt()
}
