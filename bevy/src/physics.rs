//! The world behind the entities.

use bevy::{ecs::entity::EntityHashMap, platform::collections::HashMap, prelude::*};
use fidgets::{
    BodyHandle, BodyRef, ColliderHandle, Error, Filter, JointHandle, MatterHandle, Points, Pose,
    Shape, World,
};

/// The physics itself: queries, pushes and everything that isn't a component.
///
/// Entities take part from the step after they were spawned. What is asked
/// about others returns `None` or [`Error::Stale`].
#[derive(Resource)]
pub struct Physics {
    pub(crate) world: World,
    pub(crate) bodies: EntityHashMap<BodyHandle>,
    pub(crate) colliders: EntityHashMap<ColliderHandle>,
    pub(crate) joints: EntityHashMap<JointHandle>,
    pub(crate) matter: EntityHashMap<MatterHandle>,
    pub(crate) characters: EntityHashMap<fidgets::Character>,
    /// Whose they are, also of those that just went.
    pub(crate) body_names: HashMap<BodyHandle, Entity>,
    pub(crate) collider_names: HashMap<ColliderHandle, Entity>,
    pub(crate) joint_names: HashMap<JointHandle, Entity>,
    /// Counts them.
    pub(crate) steps: u32,
    /// The scale of colliders without a body, which got a fixed one.
    pub(crate) lone: EntityHashMap<Vec3>,
}

/// Which colliders a query sees.
#[derive(Clone, Copy, Debug, Default)]
pub struct Seen<'a> {
    pub filter: Filter,
    /// Whether to see sensors.
    pub sensors: bool,
    /// Don't see the colliders of these bodies.
    pub without: &'a [Entity],
}

impl<'a> Seen<'a> {
    pub fn without(without: &'a [Entity]) -> Self {
        Self { without, ..Self::default() }
    }
}

/// What a ray or a moving shape hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The entity of the collider.
    pub collider: Entity,
    /// The entity of its body.
    pub body: Entity,
    pub distance: f32,
    pub point: Vec3,
    /// Out of the surface. Zero if a ray starts inside.
    pub normal: Vec3,
}

/// The point of a collider that is closest to another one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Closest {
    pub collider: Entity,
    pub body: Entity,
    pub point: Vec3,
    pub distance: f32,
    pub inside: bool,
}

impl Physics {
    pub(crate) fn new(world: World) -> Self {
        Self {
            world,
            bodies: default(),
            colliders: default(),
            joints: default(),
            matter: default(),
            characters: default(),
            body_names: default(),
            collider_names: default(),
            joint_names: default(),
            steps: 0,
            lone: default(),
        }
    }

    /// The world, for everything that has no method here.
    pub fn world(&self) -> &World {
        &self.world
    }

    /// The same to change it. Bodies, colliders, joints and matter belong to
    /// their entities: don't remove them here, and don't use their
    /// `user_data`.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    pub fn body_handle(&self, entity: Entity) -> Option<BodyHandle> {
        self.bodies.get(&entity).copied()
    }

    pub fn collider_handle(&self, entity: Entity) -> Option<ColliderHandle> {
        self.colliders.get(&entity).copied()
    }

    pub fn joint_handle(&self, entity: Entity) -> Option<JointHandle> {
        self.joints.get(&entity).copied()
    }

    pub fn matter_handle(&self, entity: Entity) -> Option<MatterHandle> {
        self.matter.get(&entity).copied()
    }

    /// What is known about a body: its mass, its velocity and so on.
    pub fn body(&self, entity: Entity) -> Option<BodyRef<'_>> {
        self.world.body(self.body_handle(entity)?)
    }

    /// The points of sand, slime or a soft body, in the world.
    pub fn points(&self, entity: Entity) -> Option<Points<'_>> {
        self.world.points(self.matter_handle(entity)?)
    }

    fn named(&self, body: Entity) -> Result<BodyHandle, Error> {
        self.body_handle(body).ok_or(Error::Stale)
    }

    /// Push a body at a point in the world, in N·s.
    pub fn apply_impulse(&mut self, body: Entity, impulse: Vec3, point: Vec3) -> Result<(), Error> {
        self.world.apply_impulse(self.named(body)?, impulse, point)
    }

    /// Turn a body, in N·m·s.
    pub fn apply_turn_impulse(&mut self, body: Entity, impulse: Vec3) -> Result<(), Error> {
        self.world.apply_turn_impulse(self.named(body)?, impulse)
    }

    /// Pull at a body during the next step, in N, and turn it, in N·m.
    pub fn apply_force(&mut self, body: Entity, force: Vec3, torque: Vec3) -> Result<(), Error> {
        self.world.apply_force(self.named(body)?, force, torque)
    }

    /// Hold a point of a soft body to a body, at an anchor seen from there, or
    /// to a place in the world.
    pub fn pin_point(
        &mut self,
        matter: Entity,
        point: usize,
        body: Option<Entity>,
        anchor: Vec3,
    ) -> Result<(), Error> {
        let matter = self.matter_handle(matter).ok_or(Error::Stale)?;
        let body = body.map(|body| self.named(body)).transpose()?;
        self.world.pin_point(matter, point, body, anchor)
    }

    pub fn unpin_point(&mut self, matter: Entity, point: usize) -> Result<(), Error> {
        let matter = self.matter_handle(matter).ok_or(Error::Stale)?;
        self.world.unpin_point(matter, point)
    }

    pub(crate) fn body_name(&self, body: BodyHandle) -> Entity {
        self.body_names.get(&body).copied().unwrap_or(Entity::PLACEHOLDER)
    }

    pub(crate) fn collider_name(&self, collider: ColliderHandle) -> Entity {
        self.collider_names.get(&collider).copied().unwrap_or(Entity::PLACEHOLDER)
    }

    fn see<T>(&self, seen: &Seen, ask: impl FnOnce(&fidgets::QueryFilter) -> T) -> T {
        let accept = |collider: ColliderHandle| {
            let body = self.world.collider_body(collider);
            body.is_none_or(|body| !seen.without.contains(&self.body_name(body)))
        };
        let accept: Option<&dyn Fn(ColliderHandle) -> bool> =
            if seen.without.is_empty() { None } else { Some(&accept) };
        let (filter, sensors) = (seen.filter, seen.sensors);
        ask(&fidgets::QueryFilter { filter, sensors, exclude: None, accept })
    }

    /// The first collider along a ray.
    pub fn cast_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        seen: &Seen,
    ) -> Result<Option<Hit>, Error> {
        let hit = self.see(seen, |seen| self.world.cast_ray(origin, direction, length, seen))?;
        Ok(hit.map(|hit| self.ray_hit(hit)))
    }

    /// Every collider along a ray, near ones first.
    pub fn cast_ray_all(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        seen: &Seen,
    ) -> Result<Vec<Hit>, Error> {
        let hits =
            self.see(seen, |seen| self.world.cast_ray_all(origin, direction, length, seen))?;
        Ok(hits.into_iter().map(|hit| self.ray_hit(hit)).collect())
    }

    fn ray_hit(&self, hit: fidgets::RayHit) -> Hit {
        Hit {
            collider: self.collider_name(hit.collider),
            body: self.body_name(hit.body),
            distance: hit.distance,
            point: hit.point,
            normal: hit.normal,
        }
    }

    /// The first collider that a shape touches while it moves without turning.
    pub fn cast_shape(
        &self,
        shape: &Shape,
        pose: Pose,
        direction: Vec3,
        length: f32,
        seen: &Seen,
    ) -> Result<Option<Hit>, Error> {
        let hit = self.see(seen, |seen: &fidgets::QueryFilter| {
            self.world.cast_shape(shape, pose, direction, length, seen)
        })?;
        Ok(hit.map(|hit| Hit {
            collider: self.collider_name(hit.collider),
            body: self.body_name(hit.body),
            distance: hit.distance,
            point: hit.point,
            normal: hit.normal,
        }))
    }

    /// The entities of all colliders that overlap a shape.
    pub fn overlap(&self, shape: &Shape, pose: Pose, seen: &Seen) -> Result<Vec<Entity>, Error> {
        let found = self.see(seen, |seen| self.world.overlap(shape, pose, seen))?;
        Ok(found.into_iter().map(|collider| self.collider_name(collider)).collect())
    }

    /// The point of a collider that is closest to another point, within a
    /// distance.
    pub fn closest_point(
        &self,
        point: Vec3,
        within: f32,
        seen: &Seen,
    ) -> Result<Option<Closest>, Error> {
        let found = self.see(seen, |seen| self.world.closest_point(point, within, seen))?;
        Ok(found.map(|hit| Closest {
            collider: self.collider_name(hit.collider),
            body: self.body_name(hit.body),
            point: hit.point,
            distance: hit.distance,
            inside: hit.inside,
        }))
    }
}
