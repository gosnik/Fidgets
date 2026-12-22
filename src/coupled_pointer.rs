//! Picks and drags the contents of a [`CoupledWorld`], after `world_pointer.hpp`.

use crate::{
    cpu::{
        conjugate, grain_damping, point_radius, rotate, Drag, GrainId, GrainState, MpmPoint,
        Nearest, PointerRay, PointerSettings, Quat, Vec3,
    },
    CoupledSnapshot, CoupledView, CoupledWorld, Error, GrainLoad, MaterialTarget, RayQuery,
    SoftNodeState,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoupledTarget {
    Body(usize),
    /// A fixed or kinematic body, or a collider of the world. It hides what is
    /// behind it.
    FixedBody(Option<usize>),
    /// Soft body and node.
    Node(usize, u32),
    FixedNode(usize, u32),
    /// Inside of a soft body's triangle, which hides what is behind it.
    Surface(usize, u32),
    Grain(GrainId),
    /// One of the material points.
    Material(usize),
}

impl CoupledTarget {
    /// Whether the pointer can drag it.
    pub fn is_movable(&self) -> bool {
        matches!(self, Self::Body(_) | Self::Node(..) | Self::Grain(_) | Self::Material(_))
    }
}

/// The first thing on a ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledHit {
    pub target: CoupledTarget,
    pub point: Vec3,
    /// The point in coordinates of a body or grain, or the offset from the point
    /// to the center of a node or material point.
    pub local: Vec3,
    pub distance: f32,
}

impl CoupledWorld {
    /// Find the first thing on a ray in the last accepted state.
    pub fn pick(&mut self, ray: PointerRay, node_radius: f32) -> Result<Option<CoupledHit>, Error> {
        let ray = ray.validated()?;
        PointerSettings { node_radius, ..Default::default() }.validate()?;
        let snapshot = self.snapshot()?;
        self.pick_in(&snapshot, &ray, node_radius)
    }

    fn pick_in(
        &mut self,
        snapshot: &CoupledSnapshot,
        ray: &PointerRay,
        node_radius: f32,
    ) -> Result<Option<CoupledHit>, Error> {
        let mut nearest = Nearest::new(ray);
        let query =
            RayQuery::new(ray.origin.to_array(), ray.direction.to_array(), ray.max_distance);
        if let Some(hit) = self.rigid().raycast_batch(&[query])?[0] {
            let target = match hit.body {
                Some(body) if self.bodies[body].dynamic => CoupledTarget::Body(body),
                body => CoupledTarget::FixedBody(body),
            };
            nearest.add(target, Some(hit.distance), |point| match hit.body {
                Some(body) => {
                    let state = &snapshot.rigid.state.bodies[body];
                    let inverse = conjugate(Quat::from_array(state.orientation));
                    rotate(inverse, point - Vec3::from(state.position))
                }
                None => point,
            });
        }
        let soft: Vec<_> = snapshot.soft.iter().map(|soft| &soft.nodes[..]).collect();
        let grains = snapshot.grains.as_ref().map_or(&[][..], |grains| &grains.grains);
        let points = snapshot.material.as_ref().map_or(&[][..], |material| &material.points);
        self.add_deformable(&mut nearest, &soft, grains, points, node_radius);
        Ok(into_hit(nearest))
    }

    /// Everything but the rigid bodies.
    pub(crate) fn add_deformable(
        &self,
        nearest: &mut Nearest<'_, CoupledTarget>,
        soft_nodes: &[&[SoftNodeState]],
        grains: &[(GrainId, GrainState)],
        points: &[MpmPoint],
        node_radius: f32,
    ) {
        for (soft, nodes) in soft_nodes.iter().enumerate() {
            for (index, node) in (0..).zip(*nodes) {
                let target = if node.inverse_mass > 0.0 {
                    CoupledTarget::Node(soft, index)
                } else {
                    CoupledTarget::FixedNode(soft, index)
                };
                nearest.marker(target, Vec3::from(node.position), node_radius);
            }
        }
        for face in &self.merged.surface {
            let first = self.merged.parts[face.soft].nodes.start;
            let nodes = soft_nodes[face.soft];
            let corners = face.nodes.map(|node| nodes[(node - first) as usize].position.into());
            nearest.triangle(CoupledTarget::Surface(face.soft, face.triangle), corners);
        }
        for (id, grain) in grains {
            let target = CoupledTarget::Grain(*id);
            nearest.grain(target, grain.position, grain.rotation, grain.radius);
        }
        for (index, point) in points.iter().enumerate() {
            let radius = point_radius(point.rest_volume * point.volume_ratio);
            nearest.marker(CoupledTarget::Material(index), point.position, radius);
        }
    }
}

pub(crate) fn into_hit(nearest: Nearest<'_, CoupledTarget>) -> Option<CoupledHit> {
    nearest.hit.map(|(target, point, local, distance)| CoupledHit {
        target,
        point,
        local,
        distance,
    })
}

struct Grip {
    drag: Drag,
    settings: PointerSettings,
    /// Mass and inertia of a held grain.
    grain: (f32, f32),
    /// Held material points, with their offsets from the target.
    points: Vec<(usize, Vec3)>,
}

/// Drags one thing at a time. While it holds a grain or material points it owns
/// their loads and targets.
#[derive(Default)]
pub struct CoupledPointer {
    hit: Option<CoupledHit>,
    grip: Option<Grip>,
}

impl CoupledPointer {
    pub fn new() -> Self {
        Self::default()
    }

    /// What the last press hit, until its release.
    pub fn selection(&self) -> Option<&CoupledHit> {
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
    /// through that point across the ray. Waits for the GPU.
    pub fn begin(
        &mut self,
        world: &mut CoupledWorld,
        ray: PointerRay,
        settings: PointerSettings,
    ) -> Result<(), Error> {
        let ray = ray.validated()?;
        settings.validate()?;
        let snapshot = world.snapshot()?;
        let hit = world.pick_in(&snapshot, &ray, settings.node_radius)?;
        let grains = snapshot.grains.as_ref().map_or(&[][..], |grains| &grains.grains);
        let points = snapshot.material.as_ref().map_or(&[][..], |material| &material.points);
        self.press(world, hit, &ray, settings, grains, points)
    }

    /// Press on what [`SceneWorld::pick`](crate::SceneWorld::pick) found in the
    /// same view. Does not wait for the GPU.
    pub fn begin_in_view(
        &mut self,
        world: &mut CoupledWorld,
        view: &CoupledView,
        hit: Option<CoupledHit>,
        ray: PointerRay,
        settings: PointerSettings,
    ) -> Result<(), Error> {
        let ray = ray.validated()?;
        settings.validate()?;
        self.press(world, hit, &ray, settings, &view.grains, &view.material)
    }

    fn press(
        &mut self,
        world: &mut CoupledWorld,
        hit: Option<CoupledHit>,
        ray: &PointerRay,
        settings: PointerSettings,
        grains: &[(GrainId, GrainState)],
        points: &[MpmPoint],
    ) -> Result<(), Error> {
        self.release(world)?;
        let Some(hit) = hit else { return Ok(()) };
        let centered = matches!(
            hit.target,
            CoupledTarget::Node(..) | CoupledTarget::FixedNode(..) | CoupledTarget::Material(_)
        );
        let Some(drag) = Drag::new(ray, hit.point, hit.local, centered) else { return Ok(()) };
        self.hit = Some(hit);
        if !hit.target.is_movable() {
            return Ok(());
        }
        let mut grip = Grip { drag, settings, grain: (1.0, 1.0), points: Vec::new() };
        match hit.target {
            CoupledTarget::Grain(held) => {
                for (_, grain) in grains.iter().filter(|(id, _)| *id == held) {
                    grip.grain = (grain.mass, grain.inertia);
                }
            }
            CoupledTarget::Material(_) => {
                if let Some(material) = world.material() {
                    let reach = 4.0 * material.grid().spacing;
                    let offsets =
                        points.iter().map(|point| point.position - drag.target()).enumerate();
                    grip.points = offsets.filter(|(_, offset)| offset.length() <= reach).collect();
                }
            }
            _ => {}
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
    pub fn advance(&mut self, world: &mut CoupledWorld, dt: f32) -> Result<(), Error> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::InvalidInput("invalid pointer interval"));
        }
        let (Some(hit), Some(grip)) = (&self.hit, &mut self.grip) else { return Ok(()) };
        let PointerSettings { stiffness, max_target_speed, .. } = grip.settings;
        let step = u64::from(world.rigid().submitted_steps());
        let position = grip.drag.advance(step, max_target_speed * dt);
        match hit.target {
            CoupledTarget::Body(body) => {
                world.set_body_target(body, Some((hit.local, position, stiffness)))?;
            }
            CoupledTarget::Node(soft, node) => {
                let first = world.merged.parts[soft].nodes.start;
                if let Some(soft) = world.soft() {
                    soft.set_pointer(Some((first + node, position.to_array(), stiffness)));
                }
            }
            CoupledTarget::Grain(grain) => {
                let load = GrainLoad {
                    target: position,
                    local_anchor: hit.local,
                    stiffness,
                    damping: grain_damping(grip.grain.0, grip.grain.1, hit.local, stiffness),
                    ..Default::default()
                };
                let held =
                    world.grains().is_some_and(|grains| grains.set_load(grain, load).is_ok());
                if !held {
                    // The grain was removed.
                    self.hit = None;
                    self.grip = None;
                }
            }
            CoupledTarget::Material(_) => {
                if let Some(material) = world.material() {
                    let grid = *material.grid();
                    for &(point, offset) in &grip.points {
                        let target = MaterialTarget::new(grid.held_inside(position + offset));
                        material.set_target(point, Some(target))?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub fn release(&mut self, world: &mut CoupledWorld) -> Result<(), Error> {
        let (hit, grip) = (self.hit.take(), self.grip.take());
        let (Some(hit), Some(grip)) = (hit, grip) else { return Ok(()) };
        match hit.target {
            CoupledTarget::Body(body) => world.set_body_target(body, None)?,
            CoupledTarget::Node(..) => {
                if let Some(soft) = world.soft() {
                    soft.set_pointer(None);
                }
            }
            CoupledTarget::Grain(grain) => {
                if let Some(grains) = world.grains() {
                    // A removed grain has no load left to clear.
                    let _ = grains.set_load(grain, GrainLoad::default());
                }
            }
            CoupledTarget::Material(_) => {
                if let Some(material) = world.material() {
                    for (point, _) in grip.points {
                        material.set_target(point, None)?;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}
