//! The world: what is in it, and how a step goes.

use crate::{
    Body, BodyHandle, BodyKind, Collider, ColliderHandle, Error, Filter, Joint, JointHandle, Motor,
    Pose, Vec3,
    body::{AWAKE, Away, ColliderState, RigidBody},
    contact::{Contact, Row, rolls},
    joint::{JointSim, JointState},
    matter::Matter,
    slots::Slots,
    solver::{Motion, SimBody, Softness, Solver, StepSettings},
    sweep::{Sweep, speculation, time_of_impact},
    threads::{Pool, Shared},
};
use parry3d::{
    bounding_volume::{Aabb, BoundingVolume},
    partitioning::{Bvh, BvhWorkspace},
};
use std::{collections::HashMap, time::Duration};

/// When bodies may rest without being computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sleep {
    /// In m/s.
    pub speed: f32,
    /// In rad/s.
    pub spin: f32,
    /// How long all bodies that touch each other must be slower, in seconds.
    pub delay: f32,
}

impl Default for Sleep {
    fn default() -> Self {
        Self { speed: 0.01, spin: 0.01, delay: 0.5 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub gravity: Vec3,
    /// More of them make stacks, joints and heavy loads stiffer. Eight at 60
    /// steps per second hold 30 boxes on each other, or a load 50 times as
    /// heavy as the boxes below it. Four take half the time and hold ten.
    pub substeps: u32,
    pub sleep: Option<Sleep>,
    /// Threads that share a step, or 0 to let the machine decide. The result
    /// doesn't depend on it.
    pub threads: usize,
    /// The fastest that overlapping bodies are pushed apart, in m/s.
    pub push_speed: f32,
    /// Slower impacts don't bounce, in m/s.
    pub bounce_speed: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            substeps: 8,
            sleep: Some(Sleep::default()),
            threads: 0,
            push_speed: 3.0,
            bounce_speed: 1.0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<(), Error> {
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        let valid = self.gravity.is_finite()
            && (1..=64).contains(&self.substeps)
            && self.threads <= 256
            && nonnegative(self.push_speed)
            && nonnegative(self.bounce_speed)
            && self.sleep.is_none_or(|sleep| {
                [sleep.speed, sleep.spin, sleep.delay].into_iter().all(nonnegative)
            });
        if valid { Ok(()) } else { Err(Error::InvalidInput("invalid settings")) }
    }
}

/// A place where two colliders press against each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    pub point: Vec3,
    /// From the first collider to the second.
    pub normal: Vec3,
    /// The push over the whole step, in N·s.
    pub impulse: f32,
}

/// How two colliders touched during a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactReport {
    pub colliders: [ColliderHandle; 2],
    pub bodies: [BodyHandle; 2],
    /// Where they touch, weighted by the push.
    pub point: Vec3,
    /// From the first collider to the second.
    pub normal: Vec3,
    /// The push over the whole step, in N·s.
    pub impulse: f32,
}

/// Something that happened during a step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Event {
    /// Two colliders began to touch. Only for colliders with
    /// [`Collider::events`], like the next two.
    ContactBegan(ContactReport),
    /// Two colliders still touch.
    ContactStayed(ContactReport),
    ContactEnded {
        colliders: [ColliderHandle; 2],
        bodies: [BodyHandle; 2],
    },
    /// Something entered a sensor.
    SensorEntered {
        sensor: ColliderHandle,
        other: ColliderHandle,
        body: BodyHandle,
    },
    SensorLeft {
        sensor: ColliderHandle,
        other: ColliderHandle,
        body: BodyHandle,
    },
    /// A joint broke and is gone.
    JointBroke {
        joint: JointHandle,
        bodies: [BodyHandle; 2],
        force: f32,
        torque: f32,
    },
}

/// How long the parts of the last step took.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub pairs: Duration,
    pub contacts: Duration,
    pub solve: Duration,
    pub finish: Duration,
    pub total: Duration,
    pub awake_bodies: usize,
    pub touching: usize,
}

/// The contact distance of large bodies, in meters.
const REACH: f32 = 0.02;
/// Colliders this close touch.
const SLOP: f32 = 0.005;
/// How much the boxes in the search tree are enlarged.
const MARGIN: f32 = 0.05;
/// Fewer bodies than this are not worth waking other threads.
const CROWD: usize = 96;

pub struct World {
    settings: Settings,
    pub(crate) bodies: Slots<RigidBody>,
    pub(crate) colliders: Slots<ColliderState>,
    pub(crate) joints: Slots<JointState>,
    contacts: Vec<Option<Contact>>,
    free_contacts: Vec<u32>,
    pairs: HashMap<(u32, u32), u32, foldhash::fast::FixedState>,
    pub(crate) tree: Bvh,
    workspace: BvhWorkspace,
    /// Colliders whose boxes changed since pairs were last sought.
    moved: Vec<u32>,
    /// Bodies at rest that touch each other.
    islands: Slots<Vec<u32>>,
    events: Vec<Event>,
    last_events: Vec<Event>,
    pool: Pool,
    solver: Solver,
    pub(crate) matter: Matter,
    index: Vec<u32>,
    last_substep: f32,
    timings: Timings,
    /// Colliders that are sensors.
    sensors: usize,
    /// What a GPU does for the world.
    #[cfg(feature = "gpu")]
    pub(crate) split: Option<Box<crate::split::Split>>,
}

/// What changed about a body, for the GPU.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) enum Change {
    /// What it is made of.
    Shape,
    /// What it is joined to.
    Joints,
    Pose,
    Velocity,
    GravityScale,
    Force,
    /// An impulse in N·s at a point, and one in N·m·s.
    Push(Vec3, Vec3, Vec3),
    Wake,
    Gone,
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("settings", &self.settings)
            .field("bodies", &self.bodies.len())
            .field("colliders", &self.colliders.len())
            .field("joints", &self.joints.len())
            .finish_non_exhaustive()
    }
}

/// A look at a body.
#[derive(Clone, Copy, Debug)]
pub struct BodyRef<'a> {
    world: &'a World,
    body: &'a RigidBody,
}

impl<'a> BodyRef<'a> {
    pub fn kind(&self) -> BodyKind {
        self.body.desc.kind
    }

    pub fn pose(&self) -> Pose {
        self.body.desc.pose
    }

    /// Velocity of the center of mass.
    pub fn velocity(&self) -> Vec3 {
        self.body.desc.velocity
    }

    pub fn spin(&self) -> Vec3 {
        self.body.desc.spin
    }

    /// Velocity of a point in the world that moves with the body.
    pub fn velocity_at(&self, point: Vec3) -> Vec3 {
        self.body.desc.velocity + self.body.desc.spin.cross(point - self.body.center())
    }

    pub fn center_of_mass(&self) -> Vec3 {
        self.body.center()
    }

    /// Zero for bodies that forces don't move.
    pub fn mass(&self) -> f32 {
        if self.body.inverse_mass > 0.0 { self.body.inverse_mass.recip() } else { 0.0 }
    }

    /// About the center of mass, along the axes of the body.
    pub fn inertia(&self) -> parry3d::math::Mat3 {
        self.body.inertia
    }

    pub fn is_sleeping(&self) -> bool {
        self.body.island != AWAKE || self.body.away_asleep
    }

    pub fn user_data(&self) -> u64 {
        self.body.desc.user_data
    }

    pub fn gravity_scale(&self) -> f32 {
        self.body.desc.gravity_scale
    }

    pub fn colliders(&self) -> impl Iterator<Item = ColliderHandle> + 'a {
        let colliders = &self.world.colliders;
        self.body
            .colliders
            .iter()
            .map(|&slot| ColliderHandle { slot, generation: colliders.generation(slot) })
    }

    pub fn joints(&self) -> impl Iterator<Item = JointHandle> + 'a {
        let joints = &self.world.joints;
        self.body
            .joints
            .iter()
            .map(|&slot| JointHandle { slot, generation: joints.generation(slot) })
    }
}

fn threads(wanted: usize) -> usize {
    if wanted > 0 {
        return wanted;
    }
    // Two hardware threads share a core, and a game needs some for itself.
    std::thread::available_parallelism().map_or(1, |threads| (threads.get() / 2).clamp(1, 8))
}

impl World {
    pub fn new(settings: Settings) -> Result<Self, Error> {
        settings.validate()?;
        Ok(Self {
            settings,
            bodies: Slots::default(),
            colliders: Slots::default(),
            joints: Slots::default(),
            contacts: Vec::new(),
            free_contacts: Vec::new(),
            pairs: HashMap::default(),
            tree: Bvh::new(),
            workspace: BvhWorkspace::default(),
            moved: Vec::new(),
            islands: Slots::default(),
            events: Vec::new(),
            last_events: Vec::new(),
            pool: Pool::new(threads(settings.threads)),
            solver: Solver::default(),
            matter: Matter::default(),
            index: Vec::new(),
            last_substep: 0.0,
            timings: Timings::default(),
            sensors: 0,
            #[cfg(feature = "gpu")]
            split: None,
        })
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Change the settings. Wakes everything.
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Error> {
        settings.validate()?;
        if threads(settings.threads) != self.pool.threads() {
            self.pool = Pool::new(threads(settings.threads));
        }
        self.settings = settings;
        let slots: Vec<u32> = self.bodies.iter().map(|(slot, _)| slot).collect();
        slots.into_iter().for_each(|slot| self.wake_slot(slot));
        #[cfg(feature = "gpu")]
        if let Some(split) = &mut self.split {
            split.set_settings(settings)?;
        }
        Ok(())
    }

    /// Tell the GPU about a change, if one works for the world.
    #[inline]
    pub(crate) fn tell(&mut self, slot: u32, change: Change) {
        #[cfg(feature = "gpu")]
        if let Some(mut split) = self.split.take() {
            split.note(self, slot, change);
            self.split = Some(split);
        }
        #[cfg(not(feature = "gpu"))]
        let _ = (slot, change);
    }

    /// What the last step reported, in an order that doesn't depend on the
    /// number of threads.
    #[expect(clippy::misnamed_getters)]
    pub fn events(&self) -> &[Event] {
        &self.last_events
    }

    pub fn timings(&self) -> &Timings {
        &self.timings
    }

    // Bodies.

    fn body_slot(&self, body: BodyHandle) -> Result<&RigidBody, Error> {
        self.bodies.get(body.slot, body.generation).ok_or(Error::Stale)
    }

    /// A body to change, awake from now on.
    fn body_mut(&mut self, body: BodyHandle) -> Result<&mut RigidBody, Error> {
        self.body_slot(body)?;
        self.wake_slot(body.slot);
        self.bodies.get_mut(body.slot, body.generation).ok_or(Error::Stale)
    }

    pub(crate) fn body_name(&self, slot: u32) -> BodyHandle {
        BodyHandle { slot, generation: self.bodies.generation(slot) }
    }

    pub(crate) fn collider_name(&self, slot: u32) -> ColliderHandle {
        ColliderHandle { slot, generation: self.colliders.generation(slot) }
    }

    pub fn add_body(&mut self, body: Body) -> Result<BodyHandle, Error> {
        body.validate()?;
        let mut state = RigidBody::new(body);
        state.desc.pose.rotation = state.desc.pose.rotation.normalize();
        state.weigh([].iter());
        let (slot, generation) = self.bodies.insert(state);
        self.tell(slot, Change::Shape);
        Ok(BodyHandle { slot, generation })
    }

    /// Remove a body with its colliders and joints.
    pub fn remove_body(&mut self, body: BodyHandle) -> Result<(), Error> {
        self.body_mut(body)?;
        for slot in self.bodies.at(body.slot).colliders.clone() {
            self.remove_collider_slot(slot);
        }
        for slot in self.bodies.at(body.slot).joints.clone() {
            self.remove_joint_slot(slot);
        }
        self.tell(body.slot, Change::Gone);
        self.matter.forget(body.slot);
        self.bodies.remove(body.slot, body.generation);
        Ok(())
    }

    pub fn body(&self, body: BodyHandle) -> Option<BodyRef<'_>> {
        let state = self.bodies.get(body.slot, body.generation)?;
        Some(BodyRef { world: self, body: state })
    }

    /// All bodies, in the order of their handles' slots.
    pub fn bodies(&self) -> impl Iterator<Item = (BodyHandle, BodyRef<'_>)> {
        self.bodies.iter().map(|(slot, body)| (self.body_name(slot), BodyRef { world: self, body }))
    }

    /// Put a body somewhere else. To move a kinematic body so that it pushes
    /// others, use [`Self::move_to`].
    pub fn set_pose(&mut self, body: BodyHandle, pose: Pose) -> Result<(), Error> {
        if !pose.is_finite() || (pose.rotation.length_squared() - 1.0).abs() > 1.0e-2 {
            return Err(Error::InvalidInput("invalid pose"));
        }
        self.wake_touching(body)?;
        let state = self.body_mut(body)?;
        state.desc.pose = Pose::from_parts(pose.translation, pose.rotation.normalize());
        for slot in state.colliders.clone() {
            self.place_collider(slot);
        }
        self.tell(body.slot, Change::Pose);
        Ok(())
    }

    /// Set the velocity of the center of mass and the spin.
    pub fn set_velocity(
        &mut self,
        body: BodyHandle,
        velocity: Vec3,
        spin: Vec3,
    ) -> Result<(), Error> {
        if !velocity.is_finite() || !spin.is_finite() {
            return Err(Error::InvalidInput("invalid velocity"));
        }
        let state = self.body_mut(body)?;
        if state.desc.kind != BodyKind::Fixed {
            (state.desc.velocity, state.desc.spin) = (velocity, spin);
            self.tell(body.slot, Change::Velocity);
        }
        Ok(())
    }

    /// Give a kinematic body the velocity that brings it to a pose within
    /// `dt`, the length of the next step.
    pub fn move_to(&mut self, body: BodyHandle, pose: Pose, dt: f32) -> Result<(), Error> {
        let state = self.body_slot(body)?;
        if state.desc.kind != BodyKind::Kinematic || !(pose.is_finite() && dt > 0.0) {
            return Err(Error::InvalidInput("only kinematic bodies follow a finite pose"));
        }
        let turn = pose.rotation.normalize() * state.desc.pose.rotation.inverse();
        let turn = if turn.w < 0.0 { -turn } else { turn };
        let shift = pose * state.local_center - state.center();
        let (velocity, spin) = (shift / dt, turn.to_scaled_axis() / dt);
        if (velocity, spin) != (state.desc.velocity, state.desc.spin) {
            self.set_velocity(body, velocity, spin)?;
        }
        Ok(())
    }

    /// Push a body at a point in the world, in N·s.
    pub fn apply_impulse(
        &mut self,
        body: BodyHandle,
        impulse: Vec3,
        point: Vec3,
    ) -> Result<(), Error> {
        if !impulse.is_finite() || !point.is_finite() {
            return Err(Error::InvalidInput("invalid impulse"));
        }
        let state = self.body_mut(body)?;
        if state.is_dynamic() {
            state.desc.velocity += state.free_mass() * impulse;
            state.desc.spin +=
                state.world_inverse_inertia() * (point - state.center()).cross(impulse);
            self.tell(body.slot, Change::Push(point, impulse, Vec3::ZERO));
        }
        Ok(())
    }

    /// Turn a body, in N·m·s.
    pub fn apply_turn_impulse(&mut self, body: BodyHandle, impulse: Vec3) -> Result<(), Error> {
        if !impulse.is_finite() {
            return Err(Error::InvalidInput("invalid impulse"));
        }
        let state = self.body_mut(body)?;
        state.desc.spin += state.world_inverse_inertia() * impulse;
        self.tell(body.slot, Change::Push(Vec3::ZERO, Vec3::ZERO, impulse));
        Ok(())
    }

    /// Pull on a body during the next step, in N and N·m about its center of
    /// mass.
    pub fn apply_force(
        &mut self,
        body: BodyHandle,
        force: Vec3,
        torque: Vec3,
    ) -> Result<(), Error> {
        if !force.is_finite() || !torque.is_finite() {
            return Err(Error::InvalidInput("invalid force"));
        }
        let state = self.body_mut(body)?;
        state.force += force;
        state.torque += torque;
        self.tell(body.slot, Change::Force);
        Ok(())
    }

    pub fn set_gravity_scale(&mut self, body: BodyHandle, scale: f32) -> Result<(), Error> {
        if !scale.is_finite() {
            return Err(Error::InvalidInput("invalid gravity scale"));
        }
        self.body_mut(body)?.desc.gravity_scale = scale;
        self.tell(body.slot, Change::GravityScale);
        Ok(())
    }

    /// Change what moves a body.
    pub fn set_kind(&mut self, body: BodyHandle, kind: BodyKind) -> Result<(), Error> {
        let state = self.body_slot(body)?;
        if kind == BodyKind::Dynamic
            && !state.colliders.iter().all(|&slot| self.colliders.at(slot).desc.shape.is_solid())
        {
            return Err(Error::InvalidInput("a dynamic body needs solid shapes"));
        }
        self.wake_touching(body)?;
        self.body_mut(body)?.desc.kind = kind;
        self.weigh(body.slot);
        let state = self.bodies.at_mut(body.slot);
        if kind == BodyKind::Fixed {
            (state.desc.velocity, state.desc.spin) = (Vec3::ZERO, Vec3::ZERO);
        }
        // Different pairs may touch now.
        for slot in state.colliders.clone() {
            self.forget_contacts(slot);
        }
        self.tell(body.slot, Change::Shape);
        Ok(())
    }

    /// Change how a body is described: its damping, locked axes, mass and so
    /// on. It keeps its pose and velocity, which have methods of their own.
    pub fn edit_body(
        &mut self,
        body: BodyHandle,
        edit: impl FnOnce(&mut Body),
    ) -> Result<(), Error> {
        let old = self.body_slot(body)?.desc.clone();
        let mut new = old.clone();
        edit(&mut new);
        (new.pose, new.velocity, new.spin) = (old.pose, old.velocity, old.spin);
        new.validate()?;
        if new.kind != old.kind {
            self.set_kind(body, new.kind)?;
            let state = &self.bodies.at(body.slot).desc;
            (new.velocity, new.spin) = (state.velocity, state.spin);
        }
        self.body_mut(body)?.desc = new;
        self.weigh(body.slot);
        self.tell(body.slot, Change::Shape);
        Ok(())
    }

    pub fn wake(&mut self, body: BodyHandle) -> Result<(), Error> {
        self.body_mut(body)?;
        self.tell(body.slot, Change::Wake);
        Ok(())
    }

    fn weigh(&mut self, slot: u32) {
        let colliders = &self.colliders;
        let body = self.bodies.at_mut(slot);
        let parts = body.colliders.clone();
        body.weigh(parts.iter().map(|&slot| colliders.at(slot)));
    }

    // Rest.

    fn wake_slot(&mut self, slot: u32) {
        let body = self.bodies.at_mut(slot);
        body.idle = 0.0;
        if body.island == AWAKE {
            return;
        }
        let island = body.island;
        let generation = self.islands.generation(island);
        for slot in self.islands.remove(island, generation).unwrap_or_default() {
            let body = self.bodies.at_mut(slot);
            body.island = AWAKE;
            body.idle = 0.0;
        }
    }

    /// Wake what rests on a body.
    fn wake_touching(&mut self, body: BodyHandle) -> Result<(), Error> {
        let mut neighbors = Vec::new();
        for &collider in &self.body_slot(body)?.colliders {
            for &contact in &self.colliders.at(collider).contacts {
                neighbors.extend(
                    self.contacts[contact as usize]
                        .as_ref()
                        .map(|contact| contact.bodies)
                        .into_iter()
                        .flatten(),
                );
            }
        }
        neighbors.into_iter().for_each(|slot| self.wake_slot(slot));
        Ok(())
    }

    // Colliders.

    pub fn add_collider(
        &mut self,
        body: BodyHandle,
        collider: Collider,
    ) -> Result<ColliderHandle, Error> {
        collider.validate()?;
        let state = self.body_slot(body)?;
        if state.is_dynamic() && !collider.sensor && !collider.shape.is_solid() {
            return Err(Error::InvalidInput("a dynamic body needs solid shapes"));
        }
        let state = ColliderState {
            pose: state.desc.pose * collider.pose,
            bounds: Aabb::new(Vec3::ZERO, Vec3::ZERO),
            desc: collider,
            body: body.slot,
            contacts: Vec::new(),
        };
        let (slot, generation) = self.colliders.insert(state);
        self.body_mut(body)?.colliders.push(slot);
        self.weigh(body.slot);
        self.place_collider(slot);
        self.sensors += usize::from(self.colliders.at(slot).desc.sensor);
        self.tell(body.slot, Change::Shape);
        Ok(ColliderHandle { slot, generation })
    }

    pub fn remove_collider(&mut self, collider: ColliderHandle) -> Result<(), Error> {
        let body = self.colliders.get(collider.slot, collider.generation).ok_or(Error::Stale)?.body;
        self.wake_slot(body);
        self.remove_collider_slot(collider.slot);
        self.weigh(body);
        self.tell(body, Change::Shape);
        Ok(())
    }

    fn remove_collider_slot(&mut self, slot: u32) {
        self.forget_contacts(slot);
        self.moved.retain(|&other| other != slot);
        self.tree.remove(slot);
        let generation = self.colliders.generation(slot);
        if let Some(collider) = self.colliders.remove(slot, generation) {
            self.sensors -= usize::from(collider.desc.sensor);
            self.bodies.at_mut(collider.body).colliders.retain(|&other| other != slot);
        }
    }

    pub fn collider(&self, collider: ColliderHandle) -> Option<&Collider> {
        self.colliders.get(collider.slot, collider.generation).map(|state| &state.desc)
    }

    pub fn collider_body(&self, collider: ColliderHandle) -> Option<BodyHandle> {
        self.colliders
            .get(collider.slot, collider.generation)
            .map(|state| self.body_name(state.body))
    }

    /// Where a collider is in the world.
    pub fn collider_pose(&self, collider: ColliderHandle) -> Option<Pose> {
        self.colliders.get(collider.slot, collider.generation).map(|state| state.pose)
    }

    /// All colliders, in the order of their handles' slots.
    pub fn colliders(&self) -> impl Iterator<Item = (ColliderHandle, &Collider)> {
        self.colliders.iter().map(|(slot, state)| (self.collider_name(slot), &state.desc))
    }

    pub fn set_filter(&mut self, collider: ColliderHandle, filter: Filter) -> Result<(), Error> {
        let state =
            self.colliders.get_mut(collider.slot, collider.generation).ok_or(Error::Stale)?;
        state.desc.filter = filter;
        let body = state.body;
        self.wake_slot(body);
        self.forget_contacts(collider.slot);
        self.tell(body, Change::Shape);
        Ok(())
    }

    /// Change how slippery and bouncy a collider is.
    pub fn set_surface(
        &mut self,
        collider: ColliderHandle,
        friction: f32,
        restitution: f32,
    ) -> Result<(), Error> {
        let state =
            self.colliders.get_mut(collider.slot, collider.generation).ok_or(Error::Stale)?;
        let desc = state.desc.clone().friction(friction).restitution(restitution);
        desc.validate()?;
        state.desc = desc;
        let body = state.body;
        for at in state.contacts.clone() {
            let Some(contact) = &mut self.contacts[at as usize] else { continue };
            let [a, b] = contact.colliders.map(|slot| &self.colliders.at(slot).desc);
            contact.friction = (a.friction * b.friction).sqrt();
            contact.restitution = a.restitution.max(b.restitution);
            contact.bodies.into_iter().for_each(|slot| self.wake_slot(slot));
        }
        self.tell(body, Change::Shape);
        Ok(())
    }

    /// Enter a collider in the search tree where its body is.
    pub(crate) fn place_collider(&mut self, slot: u32) {
        let collider = self.colliders.at_mut(slot);
        collider.pose = self.bodies.at(collider.body).desc.pose * collider.desc.pose;
        collider.bounds = collider.desc.shape.bounds(&collider.pose).loosened(MARGIN);
        if self.bodies.at(collider.body).away != Away::Unseen {
            self.tree.insert(collider.bounds, slot);
            self.moved.push(slot);
        }
    }

    /// Put a body that the GPU computes where it is said to be.
    #[cfg(feature = "gpu")]
    pub(crate) fn follow(&mut self, slot: u32, pose: Pose, velocity: Vec3, spin: Vec3) {
        let body = self.bodies.at_mut(slot);
        let mut sweep = Sweep::still(body);
        (body.desc.pose, body.desc.velocity, body.desc.spin) = (pose, velocity, spin);
        for &slot in &body.colliders {
            let collider = self.colliders.at_mut(slot);
            collider.pose = pose * collider.desc.pose;
            let bounds = collider.desc.shape.bounds(&collider.pose);
            if !collider.bounds.contains(&bounds) {
                collider.bounds = bounds.loosened(MARGIN);
                self.tree.insert_or_update_partially(collider.bounds, slot, 0.0);
                if self.sensors > 0 {
                    self.moved.push(slot);
                }
            }
        }
        if self.sensors > 0 {
            sweep.shift = body.center() - sweep.start;
            let turn = pose.rotation * sweep.rotation.inverse();
            sweep.turn = if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis();
            if sweep.is_fast() {
                self.cross_sensors(slot, &sweep);
            }
        }
    }

    /// Tell about the sensors that a body crossed since it was last heard of.
    #[cfg(feature = "gpu")]
    fn cross_sensors(&mut self, slot: u32, sweep: &Sweep) {
        let mut crossed = Vec::new();
        let mut near: Vec<u32> = self.tree.intersect_aabb(&sweep.bounds()).collect();
        near.sort_unstable();
        for other in near {
            let target = self.colliders.at(other);
            if target.body == slot {
                continue;
            }
            for &mine in &self.bodies.at(slot).colliders {
                let collider = self.colliders.at(mine);
                if !(collider.desc.sensor || target.desc.sensor)
                    || !self.may_touch(mine.min(other), mine.max(other))
                {
                    continue;
                }
                let still = Sweep::still(self.bodies.at(target.body));
                let hit = time_of_impact((sweep, collider), (&still, target), 0.0, 1.0e-4, 1.0);
                let (sensor, visitor) =
                    if target.desc.sensor { (other, mine) } else { (mine, other) };
                if hit.is_some() && !self.overlap_after(sensor, visitor) {
                    crossed.push((sensor, visitor));
                }
            }
        }
        for (sensor, visitor) in crossed {
            let (name, other) = (self.collider_name(sensor), self.collider_name(visitor));
            let body = self.body_name(self.colliders.at(visitor).body);
            self.events.push(Event::SensorEntered { sensor: name, other, body });
            self.events.push(Event::SensorLeft { sensor: name, other, body });
        }
    }

    /// Once all are where they should be.
    #[cfg(feature = "gpu")]
    pub(crate) fn followed(&mut self) {
        self.tree.refit(&mut self.workspace);
    }

    /// Let the GPU compute a body, or don't any more. Returns the pairs that
    /// were reported to touch.
    #[cfg(feature = "gpu")]
    pub(crate) fn send_away(&mut self, slot: u32, away: Away) -> Vec<ContactReport> {
        self.wake_slot(slot);
        let mut reported = Vec::new();
        let was = std::mem::replace(&mut self.bodies.at_mut(slot).away, away);
        self.bodies.at_mut(slot).away_asleep = false;
        for collider in self.bodies.at(slot).colliders.clone() {
            for at in self.colliders.at(collider).contacts.clone() {
                if let Some(contact) = &mut self.contacts[at as usize]
                    && !contact.sensor
                    && std::mem::take(&mut contact.reported)
                {
                    let pose = self.colliders.at(contact.colliders[0]).pose;
                    reported.push(summary(contact, pose));
                }
            }
            self.forget_contacts(collider);
            if away == Away::Unseen {
                self.tree.remove(collider);
                self.moved.retain(|&other| other != collider);
            } else if was == Away::Unseen {
                self.place_collider(collider);
            }
        }
        reported
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn report_event(&mut self, event: Event) {
        self.events.push(event);
    }

    /// Tell what was reported since with the events of the last step.
    #[cfg(feature = "gpu")]
    pub(crate) fn report_at_once(&mut self) {
        self.last_events.append(&mut self.events);
    }

    /// Forget a joint that broke on the GPU.
    #[cfg(feature = "gpu")]
    pub(crate) fn joint_broke(&mut self, slot: u32, [force, torque]: [f32; 2]) {
        let bodies = self.joints.at(slot).desc.bodies;
        let name = JointHandle { slot, generation: self.joints.generation(slot) };
        self.remove_joint_slot(slot);
        self.events.push(Event::JointBroke { joint: name, bodies, force, torque });
    }

    // Contacts.

    /// Drop the contacts of a collider, and look for them again.
    fn forget_contacts(&mut self, slot: u32) {
        for at in self.colliders.at(slot).contacts.clone() {
            if let Some(contact) = &self.contacts[at as usize] {
                contact.bodies.into_iter().for_each(|slot| self.wake_slot(slot));
            }
            self.remove_contact(at);
        }
        self.moved.push(slot);
    }

    fn remove_contact(&mut self, at: u32) {
        let Some(mut contact) = self.contacts[at as usize].take() else { return };
        contact.touching = false;
        report(&mut contact, &self.colliders, &mut self.events);
        let [a, b] = contact.colliders;
        self.pairs.remove(&(a, b));
        for slot in [a, b] {
            let list = &mut self.colliders.at_mut(slot).contacts;
            if let Some(place) = list.iter().position(|&other| other == at) {
                list.swap_remove(place);
            }
        }
        self.free_contacts.push(at);
    }

    /// Whether two colliders can ever touch.
    fn may_touch(&self, a: u32, b: u32) -> bool {
        let [first, second] = [a, b].map(|slot| self.colliders.at(slot));
        if first.body == second.body || !first.desc.filter.allows(second.desc.filter) {
            return false;
        }
        let [p, q] = [first, second].map(|collider| self.bodies.at(collider.body));
        if p.away == Away::Unseen || q.away == Away::Unseen {
            return false;
        }
        if first.desc.sensor || second.desc.sensor {
            return !(first.desc.sensor && second.desc.sensor)
                && (p.desc.kind != BodyKind::Fixed || q.desc.kind != BodyKind::Fixed);
        }
        if p.away != Away::No || q.away != Away::No {
            return false;
        }
        let joined = |&joint: &u32| {
            let joint = self.joints.at(joint);
            !joint.desc.collide
                && joint.slots.contains(&first.body)
                && joint.slots.contains(&second.body)
        };
        (p.is_dynamic() || q.is_dynamic()) && !p.joints.iter().any(joined)
    }

    /// Find colliders whose boxes newly overlap.
    fn find_pairs(&mut self, pool: &mut Pool) {
        let mut moved = std::mem::take(&mut self.moved);
        moved.sort_unstable();
        moved.dedup();
        let mut found: Vec<Vec<(u32, u32)>> = vec![Vec::new(); moved.len().div_ceil(64)];
        {
            let shared = Shared::new(&mut found);
            let this = &*self;
            let moved = &moved;
            let search = |range: std::ops::Range<usize>| {
                for block in range {
                    // SAFETY: each block is visited once.
                    let found = unsafe { shared.at(block) };
                    for &slot in moved.iter().skip(64 * block).take(64) {
                        let bounds = this.colliders.at(slot).bounds;
                        for other in this.tree.intersect_aabb(&bounds) {
                            let pair = (slot.min(other), slot.max(other));
                            if slot != other
                                && !this.pairs.contains_key(&pair)
                                && this.may_touch(pair.0, pair.1)
                            {
                                found.push(pair);
                            }
                        }
                    }
                }
            };
            pool.run(shared.len(), 1, &search);
        }
        let mut pairs: Vec<(u32, u32)> = found.into_iter().flatten().collect();
        pairs.sort_unstable();
        pairs.dedup();
        for (a, b) in pairs {
            let names = [a, b].map(|slot| self.collider_name(slot));
            let [first, second] = [a, b].map(|slot| self.colliders.at(slot));
            let bodies = [first, second].map(|collider| self.body_name(collider.body));
            let contact = Contact::new(names, bodies, first, second);
            let at = self.free_contacts.pop().unwrap_or_else(|| {
                self.contacts.push(None);
                self.contacts.len() as u32 - 1
            });
            self.contacts[at as usize] = Some(contact);
            self.pairs.insert((a, b), at);
            for slot in [a, b] {
                self.colliders.at_mut(slot).contacts.push(at);
            }
        }
        moved.clear();
        self.moved = moved;
    }

    /// Every pair of colliders that touches, with the push of the last step.
    /// On the GPU only pairs with [`Collider::events`].
    pub fn contacts(&self) -> impl Iterator<Item = ContactReport> {
        let own = self.contacts.iter().flatten();
        let own = own
            .filter(|contact| contact.touching && !contact.sensor)
            .map(|contact| summary(contact, self.colliders.at(contact.colliders[0]).pose));
        #[cfg(feature = "gpu")]
        return own.chain(self.split.iter().flat_map(|split| split.touching()));
        #[cfg(not(feature = "gpu"))]
        own
    }

    /// The points at which a collider touches others, but not those on the GPU.
    pub fn contact_points(&self, collider: ColliderHandle) -> Vec<(ColliderHandle, ContactPoint)> {
        let Some(state) = self.colliders.get(collider.slot, collider.generation) else {
            return Vec::new();
        };
        let mut points = Vec::new();
        for contact in state.contacts.iter().filter_map(|&at| self.contacts[at as usize].as_ref()) {
            let first = contact.names[0] == collider;
            let other = contact.names[usize::from(first)];
            let sign = if first { 1.0 } else { -1.0 };
            let pose = self.colliders.at(contact.colliders[0]).pose;
            points.extend(contact.loads(pose).filter(|load| load.2 > 0.0).map(
                |(point, normal, impulse)| {
                    (other, ContactPoint { point, normal: sign * normal, impulse })
                },
            ));
        }
        points
    }

    /// What is inside a sensor.
    pub fn inside(&self, sensor: ColliderHandle) -> Vec<ColliderHandle> {
        let Some(state) = self.colliders.get(sensor.slot, sensor.generation) else {
            return Vec::new();
        };
        let contacts = state.contacts.iter().filter_map(|&at| self.contacts[at as usize].as_ref());
        let mut inside: Vec<ColliderHandle> = contacts
            .filter(|contact| contact.sensor && contact.touching)
            .map(|contact| contact.names[usize::from(contact.names[0] == sensor)])
            .collect();
        inside.sort_unstable();
        inside
    }

    // Joints.

    pub fn add_joint(&mut self, joint: Joint) -> Result<JointHandle, Error> {
        joint.validate()?;
        let [a, b] = joint.bodies;
        if a == b {
            return Err(Error::InvalidInput("a joint needs two different bodies"));
        }
        let kinds = [self.body_slot(a)?.is_dynamic(), self.body_slot(b)?.is_dynamic()];
        if kinds == [false; 2] {
            return Err(Error::InvalidInput("a joint needs a dynamic body"));
        }
        self.body_mut(a)?;
        self.body_mut(b)?;
        let (slot, generation) = self.joints.insert(JointState::new(joint));
        for body in [a, b] {
            self.bodies.at_mut(body.slot).joints.push(slot);
        }
        if !joint.collide {
            self.part(a.slot, b.slot);
        }
        self.tell(a.slot, Change::Joints);
        self.tell(b.slot, Change::Joints);
        Ok(JointHandle { slot, generation })
    }

    /// Drop the contacts between two bodies.
    fn part(&mut self, a: u32, b: u32) {
        for collider in self.bodies.at(a).colliders.clone() {
            for at in self.colliders.at(collider).contacts.clone() {
                if self.contacts[at as usize]
                    .as_ref()
                    .is_some_and(|contact| !contact.sensor && contact.bodies.contains(&b))
                {
                    self.remove_contact(at);
                }
            }
        }
    }

    pub fn remove_joint(&mut self, joint: JointHandle) -> Result<(), Error> {
        self.joints.get(joint.slot, joint.generation).ok_or(Error::Stale)?;
        self.remove_joint_slot(joint.slot);
        Ok(())
    }

    fn remove_joint_slot(&mut self, slot: u32) {
        let generation = self.joints.generation(slot);
        let Some(joint) = self.joints.remove(slot, generation) else { return };
        for body in joint.slots {
            self.wake_slot(body);
            let state = self.bodies.at_mut(body);
            state.joints.retain(|&other| other != slot);
            // The bodies may touch each other again.
            if state.away != Away::Unseen {
                self.moved.extend(&state.colliders);
            }
        }
        #[cfg(feature = "gpu")]
        if let Some(split) = &mut self.split {
            split.drop_joint(slot);
        }
        for body in joint.slots {
            self.tell(body, Change::Joints);
        }
    }

    pub fn joint(&self, joint: JointHandle) -> Option<&Joint> {
        self.joints.get(joint.slot, joint.generation).map(|state| &state.desc)
    }

    pub fn joints(&self) -> impl Iterator<Item = (JointHandle, &Joint)> {
        self.joints.iter().map(|(slot, state)| {
            (JointHandle { slot, generation: self.joints.generation(slot) }, &state.desc)
        })
    }

    /// The angle of a hinge in rad, which counts full turns, or the distance
    /// of a slider or between anchors in m.
    pub fn joint_position(&self, joint: JointHandle) -> Option<f32> {
        let state = self.joints.get(joint.slot, joint.generation)?;
        #[cfg(feature = "gpu")]
        if let Some([position, ..]) = self.split.as_ref().and_then(|split| split.joint(joint.slot))
        {
            return Some(position);
        }
        Some(state.position(state.slots.map(|slot| self.bodies.at(slot))))
    }

    /// The force in N and torque in N·m that the joint carried at the end of
    /// the last step.
    pub fn joint_load(&self, joint: JointHandle) -> Option<[f32; 2]> {
        let state = self.joints.get(joint.slot, joint.generation)?;
        #[cfg(feature = "gpu")]
        if let Some([_, force, torque]) =
            self.split.as_ref().and_then(|split| split.joint(joint.slot))
        {
            return Some([force, torque]);
        }
        Some(state.load)
    }

    /// Change what a joint does, for example its motor. The kind must stay.
    pub fn set_joint(&mut self, joint: JointHandle, kind: crate::JointKind) -> Result<(), Error> {
        let state = self.joints.get_mut(joint.slot, joint.generation).ok_or(Error::Stale)?;
        let desc = Joint { kind, ..state.desc };
        desc.validate()?;
        if std::mem::discriminant(&kind) != std::mem::discriminant(&state.desc.kind) {
            return Err(Error::InvalidInput("a joint keeps its kind"));
        }
        let changed = state.desc != desc;
        state.desc = desc;
        let slots = state.slots;
        if changed {
            slots.into_iter().for_each(|slot| self.wake_slot(slot));
            #[cfg(feature = "gpu")]
            if let Some(split) = &mut self.split {
                split.set_joint(joint.slot, kind)?;
            }
        }
        Ok(())
    }

    /// Change the motor of a hinge or slider.
    pub fn set_motor(&mut self, joint: JointHandle, new: Option<Motor>) -> Result<(), Error> {
        let mut kind = self.joint(joint).ok_or(Error::Stale)?.kind;
        match &mut kind {
            crate::JointKind::Hinge { motor, .. } | crate::JointKind::Slider { motor, .. } => {
                *motor = new
            }
            _ => return Err(Error::InvalidInput("only hinges and sliders have motors")),
        }
        self.set_joint(joint, kind)
    }

    // The step.

    /// Move the world on by `dt` seconds. Steps of the same length give the
    /// steadiest results.
    pub fn step(&mut self, dt: f32) -> Result<(), Error> {
        if !(dt.is_finite() && dt > 0.0 && dt <= 1.0) {
            return Err(Error::InvalidInput("a step takes up to a second"));
        }
        #[cfg(feature = "gpu")]
        if let Some(mut split) = self.split.take() {
            let result = split.step(self, dt);
            self.split = Some(split);
            return result;
        }
        self.step_here(dt)
    }

    /// The part of a step that the CPU does.
    pub(crate) fn step_here(&mut self, dt: f32) -> Result<(), Error> {
        let crowd = self.bodies.iter().filter(|(_, body)| body.is_awake()).count()
            + self.matter.positions.len() / 4;
        let mut pool = std::mem::replace(&mut self.pool, Pool::new(1));
        pool.set_awake(crowd >= CROWD);
        let result = self.step_with(&mut pool, dt);
        pool.set_awake(false);
        self.pool = pool;
        result
    }

    fn step_with(&mut self, pool: &mut Pool, dt: f32) -> Result<(), Error> {
        let clock = Clock::start();
        self.find_pairs(pool);
        let pairs = clock.elapsed();

        if !self.matter.is_empty() || !self.matter.woken.is_empty() {
            self.matter.wake_near(&self.bodies, &self.colliders, dt);
            for slot in std::mem::take(&mut self.matter.woken) {
                // It may be gone by now.
                if self.bodies.iter().any(|(at, _)| at == slot) {
                    self.wake_slot(slot);
                }
            }
        }
        let mut active = self.active_contacts();
        self.update_contacts(pool, &active, dt);
        active.retain(|&at| {
            let contact = self.contacts[at as usize].as_ref().expect("active contacts exist");
            let [a, b] = contact.colliders.map(|slot| &self.colliders.at(slot).bounds);
            let near = a.intersects(b);
            if !near {
                self.remove_contact(at);
            }
            near
        });
        if self.wake_neighbors(&active) {
            active = self.active_contacts();
        }
        let contacts = clock.elapsed();

        let substep = dt / self.settings.substeps as f32;
        let settings = self.step_settings(substep);
        self.gather(&active, &settings);
        let mut solver = std::mem::take(&mut self.solver);
        let rolling = |slot: u32| {
            let collider = self.colliders.at(slot);
            (collider.pose, rolls(collider, self.bodies.at(collider.body)))
        };
        solver.prepare(pool, &settings, &self.contacts, &self.index, &rolling);
        let gravity = self.settings.gravity;
        let matter = if self.matter.is_empty() {
            None
        } else {
            let (bodies, colliders) = (&self.bodies, &self.colliders);
            self.matter.prepare(
                pool,
                bodies,
                colliders,
                &self.tree,
                &self.index,
                &settings,
                gravity,
            );
            Some((&mut self.matter, gravity))
        };
        solver.solve(pool, &settings, &mut self.contacts, &mut self.joints, matter);
        let solve = clock.elapsed();

        let valid = self.matter.finish(self.settings.sleep, dt);
        let valid = valid
            && solver.motions.iter().all(|motion| {
                [motion.velocity, motion.spin, motion.shift, motion.turn]
                    .iter()
                    .flatten()
                    .all(|value| value.is_finite())
            });
        if valid {
            self.finish(pool, &solver, dt);
        }
        self.solver = solver;
        self.last_substep = substep;
        if !valid {
            if !self.matter.is_empty() {
                self.matter.undo();
            }
            return Err(Error::Diverged);
        }
        self.report_contacts(&active);
        self.break_joints();
        self.rest(&active, dt);
        self.last_events = std::mem::take(&mut self.events);
        let total = clock.elapsed();
        self.timings = Timings {
            pairs,
            contacts: contacts - pairs,
            solve: solve - contacts,
            finish: total - solve,
            total,
            awake_bodies: self.solver.bodies.len() - 1,
            touching: self.solver.rows.len(),
        };
        Ok(())
    }

    /// The solver as it starts the next step, for tests of other solvers.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn ready_solver(&mut self, dt: f32) -> (StepSettings, &mut Solver) {
        let mut pool = Pool::new(1);
        self.find_pairs(&mut pool);
        let active = self.active_contacts();
        self.update_contacts(&mut pool, &active, dt);
        let settings = self.step_settings(dt / self.settings.substeps as f32);
        self.gather(&active, &settings);
        let mut solver = std::mem::take(&mut self.solver);
        let rolling = |slot: u32| {
            let collider = self.colliders.at(slot);
            (collider.pose, rolls(collider, self.bodies.at(collider.body)))
        };
        solver.prepare(&mut pool, &settings, &self.contacts, &self.index, &rolling);
        self.solver = solver;
        (settings, &mut self.solver)
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn solver(&mut self) -> &mut Solver {
        &mut self.solver
    }

    /// What the last solver call found, without moving the world.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn solve_ready(&mut self, settings: &StepSettings) -> &Solver {
        let mut solver = std::mem::take(&mut self.solver);
        solver.solve(&mut Pool::new(1), settings, &mut self.contacts, &mut self.joints, None);
        self.solver = solver;
        &self.solver
    }

    /// Contacts with a body that is computed.
    fn active_contacts(&self) -> Vec<u32> {
        // Sensors also notice what moves on the GPU.
        let awake = |contact: &Contact| {
            contact.bodies.iter().any(|&slot| {
                let body = self.bodies.at(slot);
                body.is_awake() || body.away != Away::No && !body.away_asleep
            })
        };
        let active = self
            .contacts
            .iter()
            .enumerate()
            .filter(|(_, contact)| contact.as_ref().is_some_and(awake));
        active.map(|(at, _)| at as u32).collect()
    }

    fn update_contacts(&mut self, pool: &mut Pool, active: &[u32], dt: f32) {
        let contacts = Shared::new(&mut self.contacts);
        let (colliders, bodies) = (&self.colliders, &self.bodies);
        pool.run(active.len(), 32, &|range| {
            for &at in &active[range] {
                // SAFETY: each contact is listed once.
                let Some(contact) = (unsafe { contacts.at(at as usize) }) else { continue };
                let [a, b] = contact.colliders.map(|slot| colliders.at(slot));
                let [p, q] = [a, b].map(|collider| bodies.at(collider.body));
                let size = size_of_pair(p, q);
                // Whatever closes in faster than this is swept.
                let closing = (p.desc.velocity - q.desc.velocity).length()
                    + p.desc.spin.length() * p.outer_radius
                    + q.desc.spin.length() * q.outer_radius;
                let closing = closing * dt;
                let reach = REACH.min(0.5 * size) + closing.min(speculation(size));
                contact.update(a, b, reach, SLOP.min(0.1 * size), closing);
            }
        });
    }

    /// Wake bodies at rest that something moving touches.
    fn wake_neighbors(&mut self, active: &[u32]) -> bool {
        let mut sleepers = Vec::new();
        for &at in active {
            let contact = self.contacts[at as usize].as_ref().expect("active contacts exist");
            if contact.touching && !contact.sensor {
                sleepers.extend(self.sleeper(contact.bodies));
            }
        }
        sleepers.extend(self.joints.iter().filter_map(|(_, joint)| self.sleeper(joint.slots)));
        let found = !sleepers.is_empty();
        sleepers.into_iter().for_each(|slot| self.wake_slot(slot));
        found
    }

    /// The one of two bodies that rests, if the other one moves.
    fn sleeper(&self, slots: [u32; 2]) -> Option<u32> {
        let [a, b] = slots.map(|slot| self.bodies.at(slot));
        let moves = |body: &RigidBody| body.is_awake() && (body.is_dynamic() || is_moving(body));
        if a.island != AWAKE && moves(b) {
            Some(slots[0])
        } else if b.island != AWAKE && moves(a) {
            Some(slots[1])
        } else {
            None
        }
    }

    fn step_settings(&self, substep: f32) -> StepSettings {
        // Stiffer contacts than this don't settle between substeps.
        let frequency = (0.125 / substep).min(60.0);
        StepSettings {
            substep,
            substeps: self.settings.substeps,
            contact: Softness::new(frequency, 10.0, substep),
            fixed_contact: Softness::new(2.0 * frequency, 10.0, substep),
            joint: Softness::new(2.0 * frequency, 2.0, substep),
            push_speed: self.settings.push_speed,
            bounce_speed: self.settings.bounce_speed,
            carry: if self.last_substep > 0.0 { substep / self.last_substep } else { 1.0 },
        }
    }

    /// Hand the awake part of the world to the solver.
    fn gather(&mut self, active: &[u32], settings: &StepSettings) {
        let solver = &mut self.solver;
        self.index.clear();
        self.index.resize(self.bodies.span(), 0);
        solver.bodies.clear();
        solver.motions.clear();
        // Everything that can't move shares an entry.
        solver.bodies.push(SimBody::FIXED);
        solver.motions.push(Motion::REST);
        for (slot, body) in self.bodies.iter().filter(|(_, body)| body.is_awake()) {
            self.index[slot as usize] = solver.bodies.len() as u32;
            let desc = &body.desc;
            let dynamic = body.is_dynamic();
            let inverse_mass = body.free_mass();
            let world_inverse_inertia = body.world_inverse_inertia();
            let locked = desc.lock_turning != [false; 3];
            let round = {
                let [a, b, c] = [body.inertia.x_axis, body.inertia.y_axis, body.inertia.z_axis];
                let mean = (a.x + b.y + c.z) / 3.0;
                let off = Vec3::new(a.y, a.z, b.z).abs().max_element();
                (Vec3::new(a.x, b.y, c.z) - mean).abs().max_element().max(off) <= 1.0e-4 * mean
            };
            let uneven = {
                let trace = |m: &parry3d::math::Mat3| m.x_axis.x + m.y_axis.y + m.z_axis.z;
                // At least the ratio of the largest to the smallest moment.
                trace(&body.inertia) * trace(&body.inverse_inertia)
            };
            let fall =
                if dynamic { desc.gravity_scale * self.settings.gravity } else { Vec3::ZERO };
            let free =
                Vec3::from_array(desc.lock_movement.map(|locked| if locked { 0.0 } else { 1.0 }));
            solver.bodies.push(SimBody {
                slot,
                center: body.center(),
                rotation: desc.pose.rotation,
                velocity: desc.velocity,
                spin: desc.spin,
                inverse_mass,
                world_inverse_inertia,
                inertia: (dynamic && !round && !locked)
                    .then_some((body.inertia, body.inverse_inertia)),
                acceleration: free * fall + inverse_mass * body.force,
                uneven,
                torque: body.torque,
                damping: desc.damping,
                spin_damping: desc.spin_damping,
                dynamic,
            });
            let mut motion = Motion::REST;
            let turns =
                Vec3::from_array(desc.lock_turning.map(|locked| if locked { 0.0 } else { 1.0 }));
            motion.set_velocity(if dynamic { free * desc.velocity } else { desc.velocity });
            motion.set_spin(if dynamic { turns * desc.spin } else { desc.spin });
            solver.motions.push(motion);
        }
        solver.rows.clear();
        for &at in active {
            let contact = self.contacts[at as usize].as_ref().expect("active contacts exist");
            if contact.sensor
                || !contact.bodies.iter().any(|&slot| self.bodies.at(slot).is_dynamic())
            {
                continue;
            }
            for (manifold, found) in contact.manifolds.iter().enumerate() {
                if found.data.count > 0 {
                    solver.rows.push(Row { contact: at, manifold: manifold as u32 });
                }
            }
        }
        solver.joints.clear();
        for (slot, joint) in self.joints.iter() {
            let bodies = joint.slots.map(|slot| self.bodies.at(slot));
            if bodies.iter().any(|body| body.is_dynamic() && body.is_awake()) {
                let index = joint.slots.map(|slot| self.index[slot as usize]);
                solver.joints.push(JointSim::prepare(
                    slot,
                    joint,
                    bodies,
                    index,
                    &solver.bodies,
                    settings,
                ));
            }
        }
    }

    /// Put the bodies where the solver moved them, and stop fast ones where
    /// they hit something.
    fn finish(&mut self, pool: &mut Pool, solver: &Solver, dt: f32) {
        let count = solver.bodies.len();
        let mut sweeps = Vec::with_capacity(count);
        for (sim, motion) in solver.bodies.iter().zip(&solver.motions).skip(1) {
            let body = self.bodies.at_mut(sim.slot);
            let turn = motion.turn();
            // More than half a turn looks like less than that.
            let turned = motion.spin().length() * dt;
            let turn = if turned > 3.0 {
                dt * motion.spin()
            } else {
                if turn.w < 0.0 { -turn } else { turn }.to_scaled_axis()
            };
            sweeps.push(Sweep { shift: motion.shift(), turn, ..Sweep::still(body) });
            body.desc.velocity = motion.velocity();
            body.desc.spin = motion.spin();
            (body.force, body.torque) = (Vec3::ZERO, Vec3::ZERO);
            let rotation = (motion.turn() * sim.rotation).normalize();
            let center = sim.center + motion.shift();
            body.desc.pose = Pose::from_parts(center - rotation * body.local_center, rotation);
        }
        let fast: Vec<bool> = sweeps
            .iter()
            .zip(&solver.bodies[1..])
            .map(|(sweep, sim)| self.bodies.at(sim.slot).desc.continuous && sweep.is_fast())
            .collect();
        let assembly = if fast.contains(&true) { self.assemblies(solver) } else { Vec::new() };
        // Those that are joined to a fast body may have to stop with it.
        let mut follows = fast.clone();
        for at in (0..assembly.len()).filter(|&at| fast[at]) {
            follows[assembly[at] as usize] = true;
        }
        for at in 0..assembly.len() {
            follows[at] |= follows[assembly[at] as usize];
        }
        self.place_moved(pool, solver, &sweeps, &follows, dt);
        if fast.contains(&true) {
            self.stop_fast(pool, solver, &sweeps, &fast, &assembly);
        }
        self.tree.refit(&mut self.workspace);
    }

    /// Move the colliders along with their bodies.
    fn place_moved(
        &mut self,
        pool: &mut Pool,
        solver: &Solver,
        sweeps: &[Sweep],
        fast: &[bool],
        dt: f32,
    ) {
        let slots: Vec<(u32, usize)> = solver.bodies[1..]
            .iter()
            .enumerate()
            .flat_map(|(at, sim)| {
                self.bodies.at(sim.slot).colliders.iter().map(move |&slot| (slot, at))
            })
            .collect();
        let mut placed = vec![(Pose::IDENTITY, None); slots.len()];
        {
            let placed = Shared::new(&mut placed);
            let (bodies, colliders) = (&self.bodies, &self.colliders);
            pool.run(slots.len(), 64, &|range| {
                for at in range {
                    let (slot, body) = slots[at];
                    let collider = colliders.at(slot);
                    let state = bodies.at(collider.body);
                    let pose = state.desc.pose * collider.desc.pose;
                    let mut bounds = collider.desc.shape.bounds(&pose);
                    if fast[body] {
                        bounds.merge(&sweeps[body].bounds());
                    }
                    let bounds = (!collider.bounds.contains(&bounds)).then(|| {
                        // Room for the next steps, mostly ahead.
                        let ahead = 2.0 * dt * state.desc.velocity;
                        let far = Aabb::new(bounds.mins + ahead, bounds.maxs + ahead);
                        bounds.merged(&far).loosened(MARGIN)
                    });
                    // SAFETY: each place is written once.
                    unsafe { *placed.at(at) = (pose, bounds) };
                }
            });
        }
        for ((slot, _), (pose, bounds)) in slots.into_iter().zip(placed) {
            let collider = self.colliders.at_mut(slot);
            collider.pose = pose;
            if let Some(bounds) = bounds {
                collider.bounds = bounds;
                self.tree.insert_or_update_partially(bounds, slot, 0.0);
                self.moved.push(slot);
            }
        }
    }

    /// Follow fast bodies along their path, and put those that hit something
    /// back to where they did. They keep their speed for the next step.
    fn stop_fast(
        &mut self,
        pool: &mut Pool,
        solver: &Solver,
        sweeps: &[Sweep],
        fast: &[bool],
        assembly: &[u32],
    ) {
        // The boxes in the tree must hold the paths.
        self.tree.refit(&mut self.workspace);
        // Fast bodies that forces don't move can hit slow ones.
        let mut swept = fast.to_vec();
        for at in (0..fast.len()).filter(|&at| fast[at]) {
            let sim = &solver.bodies[at + 1];
            if sim.dynamic {
                continue;
            }
            swept[at] = false;
            for collider in self.tree.intersect_aabb(&sweeps[at].bounds()) {
                let index = self.index[self.colliders.at(collider).body as usize] as usize;
                if index > 0 && solver.bodies[index].dynamic {
                    swept[index - 1] = true;
                }
            }
        }
        let fast: Vec<usize> = (0..swept.len()).filter(|&at| swept[at]).collect();
        let mut times: Vec<Impact> = vec![Impact::default(); fast.len()];
        {
            let times = Shared::new(&mut times);
            let this = &*self;
            pool.run(fast.len(), 1, &|range| {
                for at in range {
                    // SAFETY: each place is written once.
                    unsafe { *times.at(at) = this.first_hit(solver, sweeps, assembly, fast[at]) };
                }
            });
        }
        // Joined bodies stop together, or their joints would open.
        let mut first = vec![(1.0, None); sweeps.len()];
        for (&at, impact) in fast.iter().zip(&times) {
            let first = &mut first[assembly[at] as usize];
            if impact.time < first.0 {
                *first = (impact.time, impact.carrier);
            }
        }
        for (&at, Impact { sensors, .. }) in fast.iter().zip(times) {
            let (time, _) = first[assembly[at] as usize];
            // A sensor that the body crossed within the step noticed nothing.
            for (when, sensor, visitor) in sensors {
                if when < time && !self.overlap_after(sensor, visitor) {
                    let (name, other) = (self.collider_name(sensor), self.collider_name(visitor));
                    let body = self.body_name(solver.bodies[at + 1].slot);
                    self.events.push(Event::SensorEntered { sensor: name, other, body });
                    self.events.push(Event::SensorLeft { sensor: name, other, body });
                }
            }
        }
        for at in 0..sweeps.len() {
            let (time, carrier) = first[assembly[at] as usize];
            if time >= 1.0 || !solver.bodies[at + 1].dynamic {
                continue;
            }
            let mut pose = sweeps[at].at(time);
            if let Some(carrier) = carrier {
                // What hit it moves on, and takes it along.
                pose = sweeps[carrier].at(1.0) * sweeps[carrier].at(time).inverse() * pose;
                pose.rotation = pose.rotation.normalize();
            }
            let body = self.bodies.at_mut(solver.bodies[at + 1].slot);
            body.desc.spin = body.spin_after(pose.rotation);
            body.desc.pose = pose;
            body.idle = 0.0;
            for &slot in &body.colliders {
                let collider = self.colliders.at_mut(slot);
                collider.pose = pose * collider.desc.pose;
            }
        }
    }

    /// For every body of the solver but the first, a number that it shares
    /// with all that joints connect it to through bodies that can move.
    fn assemblies(&self, solver: &Solver) -> Vec<u32> {
        let mut parents: Vec<u32> = (0..solver.bodies.len() as u32 - 1).collect();
        for (_, joint) in self.joints.iter() {
            let [a, b] = joint.slots.map(|slot| self.index[slot as usize]);
            if [a, b].iter().all(|&index| index > 0 && solver.bodies[index as usize].dynamic) {
                let [a, b] = [a - 1, b - 1].map(|at| root(&mut parents, at));
                parents[a.max(b) as usize] = a.min(b);
            }
        }
        (0..parents.len() as u32).map(|at| root(&mut parents, at)).collect()
    }

    /// Whether the usual events tell about a visitor of a sensor.
    fn overlap_after(&self, sensor: u32, visitor: u32) -> bool {
        let [a, b] = [sensor, visitor].map(|slot| self.colliders.at(slot));
        let known = self
            .pairs
            .get(&(sensor.min(visitor), sensor.max(visitor)))
            .and_then(|&at| self.contacts[at as usize].as_ref())
            .is_some_and(|contact| contact.touching);
        known || crate::near::overlap([&a.pose, &b.pose], [&*a.desc.shape.0, &*b.desc.shape.0])
    }

    /// When a fast body first hits something, and the sensors on its way.
    fn first_hit(&self, solver: &Solver, sweeps: &[Sweep], assembly: &[u32], at: usize) -> Impact {
        let sweep = &sweeps[at];
        let body = self.bodies.at(solver.bodies[at + 1].slot);
        let path = sweep.bounds();
        let mut first = Impact::default();
        let mut near: Vec<u32> = self.tree.intersect_aabb(&path).collect();
        near.sort_unstable();
        for other in near {
            let target = self.colliders.at(other);
            let index = self.index[target.body as usize] as usize;
            // The solver keeps the parts of an assembly apart well enough. If
            // they stopped each other, a chain could hardly swing.
            if index > 0 && assembly[index - 1] == assembly[at] && !target.desc.sensor {
                continue;
            }
            let still;
            let other_sweep = if index == 0 {
                still = Sweep::still(self.bodies.at(target.body));
                &still
            } else {
                &sweeps[index - 1]
            };
            for &mine in &body.colliders {
                if !self.may_touch(mine.min(other), mine.max(other)) {
                    continue;
                }
                let collider = self.colliders.at(mine);
                let size = size_of_pair(body, self.bodies.at(target.body));
                let gap = 0.5 * SLOP.min(0.1 * size);
                if collider.desc.sensor || target.desc.sensor {
                    if let Some(when) =
                        time_of_impact((sweep, collider), (other_sweep, target), 0.0, gap, 1.0)
                    {
                        let (sensor, visitor) =
                            if target.desc.sensor { (other, mine) } else { (mine, other) };
                        first.sensors.push((when, sensor, visitor));
                    }
                    continue;
                }
                let reach = REACH.min(0.5 * size);
                if let Some(hit) =
                    time_of_impact((sweep, collider), (other_sweep, target), reach, gap, first.time)
                {
                    first.time = hit;
                    let moves = index > 0 && !solver.bodies[index].dynamic;
                    first.carrier = moves.then(|| index - 1);
                }
            }
        }
        first
    }

    fn report_contacts(&mut self, active: &[u32]) {
        for &at in active {
            if let Some(contact) = &mut self.contacts[at as usize] {
                report(contact, &self.colliders, &mut self.events);
            }
        }
    }

    fn break_joints(&mut self) {
        let mut broken = Vec::new();
        for (slot, joint) in self.joints.iter() {
            let [force, torque] = joint.load;
            if force > joint.desc.break_force || torque > joint.desc.break_torque {
                broken.push(slot);
            }
        }
        for slot in broken {
            let joint = self.joints.at(slot);
            let [force, torque] = joint.load;
            let bodies = joint.desc.bodies;
            let name = JointHandle { slot, generation: self.joints.generation(slot) };
            self.remove_joint_slot(slot);
            self.events.push(Event::JointBroke { joint: name, bodies, force, torque });
        }
    }

    /// Let bodies rest once everything that they touch is slow as well.
    fn rest(&mut self, active: &[u32], dt: f32) {
        let Some(sleep) = self.settings.sleep else { return };
        let mut any = false;
        for sim in &self.solver.bodies[1..] {
            let body = self.bodies.at_mut(sim.slot);
            let desc = &body.desc;
            let slow = desc.velocity.length() <= sleep.speed && desc.spin.length() <= sleep.spin;
            body.idle =
                if slow && desc.can_sleep && body.is_dynamic() { body.idle + dt } else { 0.0 };
            any |= body.idle >= sleep.delay;
        }
        any |= self.matter.awake_pieces().any(|(_, idle)| idle >= sleep.delay);
        if !any {
            return;
        }
        // Join bodies that touch, by the root of the tree that each is in.
        let count = self.solver.bodies.len();
        // Pieces of matter come after the bodies.
        let all = count + self.matter.piece_count();
        let mut parents: Vec<u32> = (0..all as u32).collect();
        let mut restless = vec![false; all];
        let mut join = |slots: [u32; 2]| {
            let [a, b] = slots.map(|slot| self.index[slot as usize]);
            let dynamic = |at: u32| self.solver.bodies[at as usize].dynamic;
            if dynamic(a) && dynamic(b) {
                let (a, b) = (root(&mut parents, a), root(&mut parents, b));
                parents[a.max(b) as usize] = a.min(b);
            }
            // What a moving kinematic body carries can't rest.
            for (carrier, load) in [(a, b), (b, a)] {
                let sim = &self.solver.bodies[carrier as usize];
                if carrier != 0
                    && !sim.dynamic
                    && (sim.velocity != Vec3::ZERO || sim.spin != Vec3::ZERO)
                {
                    restless[load as usize] = true;
                }
            }
        };
        for &at in active {
            if let Some(contact) = &self.contacts[at as usize]
                && contact.touching
                && !contact.sensor
            {
                join(contact.bodies);
            }
        }
        self.joints.iter().for_each(|(_, joint)| join(joint.slots));
        let body_links = self.matter.body_links();
        for &(piece, sim) in &body_links {
            let piece = count as u32 + piece;
            let sim_body = &self.solver.bodies[sim as usize];
            if sim_body.dynamic {
                let (a, b) = (root(&mut parents, piece), root(&mut parents, sim));
                parents[a.max(b) as usize] = a.min(b);
            } else if (sim_body.velocity, sim_body.spin) != (Vec3::ZERO, Vec3::ZERO) {
                restless[piece as usize] = true;
            }
        }
        for (a, b) in self.matter.piece_links() {
            let [a, b] = [a, b].map(|piece| root(&mut parents, count as u32 + piece));
            parents[a.max(b) as usize] = a.min(b);
        }
        let mut awake = vec![false; all];
        for (piece, idle) in self.matter.awake_pieces() {
            let at = count as u32 + piece;
            if restless[at as usize] || idle < sleep.delay {
                awake[root(&mut parents, at) as usize] = true;
            }
        }
        for at in 1..count {
            let body = self.bodies.at(self.solver.bodies[at].slot);
            if restless[at] || body.idle < sleep.delay {
                awake[root(&mut parents, at as u32) as usize] = true;
            }
        }
        let resting: Vec<u32> = self
            .matter
            .awake_pieces()
            .map(|(piece, _)| piece)
            .filter(|&piece| !awake[root(&mut parents, count as u32 + piece) as usize])
            .collect();
        for piece in resting {
            let own = body_links.iter().filter(|link| link.0 == piece);
            let bodies = own.map(|link| &self.solver.bodies[link.1 as usize]);
            let bodies = bodies.filter(|body| body.dynamic).map(|body| body.slot).collect();
            self.matter.sleep(piece, bodies);
        }
        let mut islands: Vec<Vec<u32>> = vec![Vec::new(); all];
        for at in 1..count {
            let root = root(&mut parents, at as u32) as usize;
            if !awake[root] && self.solver.bodies[at].dynamic {
                islands[root].push(self.solver.bodies[at].slot);
            }
        }
        for members in islands.into_iter().filter(|members| !members.is_empty()) {
            let (island, _) = self.islands.insert(members.clone());
            for slot in members {
                let body = self.bodies.at_mut(slot);
                body.island = island;
                (body.desc.velocity, body.desc.spin) = (Vec3::ZERO, Vec3::ZERO);
            }
        }
    }
}

/// The first of the things that are connected to this one.
pub(crate) fn root(parents: &mut [u32], mut at: u32) -> u32 {
    while parents[at as usize] != at {
        parents[at as usize] = parents[parents[at as usize] as usize];
        at = parents[at as usize];
    }
    at
}

/// What a fast body meets on its way.
#[derive(Clone)]
struct Impact {
    /// When it stops, as a share of the step.
    time: f32,
    /// The kinematic body that it hit, as the place of its path.
    carrier: Option<usize>,
    /// Times, sensors and what they notice.
    sensors: Vec<(f32, u32, u32)>,
}

impl Default for Impact {
    fn default() -> Self {
        Self { time: 1.0, carrier: None, sensors: Vec::new() }
    }
}

fn is_moving(body: &RigidBody) -> bool {
    body.desc.velocity != Vec3::ZERO || body.desc.spin != Vec3::ZERO
}

/// The radius that both bodies hold, among those that can move.
fn size_of_pair(a: &RigidBody, b: &RigidBody) -> f32 {
    let size = |body: &RigidBody| {
        if body.is_dynamic() && body.inner_radius > 0.0 { body.inner_radius } else { f32::MAX }
    };
    size(a).min(size(b)).min(1.0e3)
}

fn summary(contact: &Contact, pose: Pose) -> ContactReport {
    let (mut point, mut normal, mut impulse) = (Vec3::ZERO, Vec3::ZERO, 0.0);
    let (mut middle, mut count) = (Vec3::ZERO, 0.0);
    for (place, along, push) in contact.loads(pose) {
        point += push * place;
        normal += push * along;
        impulse += push;
        middle += place;
        count += 1.0;
    }
    if impulse > 0.0 {
        point /= impulse;
    } else if count > 0.0 {
        point = middle / count;
        normal = contact.manifolds.iter().map(|manifold| manifold.data.normal).sum();
    }
    ContactReport {
        colliders: contact.names,
        bodies: contact.body_names,
        point,
        normal: normal.normalize_or_zero(),
        impulse,
    }
}

/// Tell what changed about a contact.
fn report(contact: &mut Contact, colliders: &Slots<ColliderState>, events: &mut Vec<Event>) {
    let was = std::mem::replace(&mut contact.reported, contact.touching);
    if contact.sensor {
        if was != contact.touching {
            let first = colliders.at(contact.colliders[0]).desc.sensor;
            let at = usize::from(!first);
            let (sensor, other, body) =
                (contact.names[at], contact.names[1 - at], contact.body_names[1 - at]);
            events.push(if was {
                Event::SensorLeft { sensor, other, body }
            } else {
                Event::SensorEntered { sensor, other, body }
            });
        }
        return;
    }
    if !contact.events {
        return;
    }
    if contact.touching {
        let about = summary(contact, colliders.at(contact.colliders[0]).pose);
        events.push(if was { Event::ContactStayed(about) } else { Event::ContactBegan(about) });
    } else if was {
        events.push(Event::ContactEnded { colliders: contact.names, bodies: contact.body_names });
    }
}

/// Measures time where there is a clock.
struct Clock(#[cfg(not(target_family = "wasm"))] std::time::Instant);

impl Clock {
    fn start() -> Self {
        Self(
            #[cfg(not(target_family = "wasm"))]
            std::time::Instant::now(),
        )
    }

    fn elapsed(&self) -> Duration {
        #[cfg(not(target_family = "wasm"))]
        return self.0.elapsed();
        #[cfg(target_family = "wasm")]
        Duration::ZERO
    }
}
