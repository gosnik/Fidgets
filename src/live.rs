//! Adds and removes parts of a running [`RobotWorld`].

use std::collections::HashSet;

use crate::{
    robot::{check_collider, check_joint, transfer::Moves},
    world::BodyRecord,
    Body, Collider, Constraint, Error, RevoluteJoint, RobotGpuContext, RobotScene, RobotSnapshot,
    RobotWorld,
};

const STALE: Error = Error::InvalidInput("the handle refers to something that was removed");

macro_rules! handles {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        $(
            $(#[$doc])*
            /// It stays valid while other parts come and go, and never refers
            /// to a later occupant of the same slot.
            #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
            pub struct $name(Handle);
        )*
    };
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Handle {
    slot: u32,
    generation: u32,
}

handles!(
    /// Handle of a body in a [`LiveWorld`].
    BodyId,
    /// Handle of a collider in a [`LiveWorld`].
    ColliderId,
    /// Handle of a revolute joint in a [`LiveWorld`].
    JointId,
    /// Handle of a constraint in a [`LiveWorld`].
    ConstraintId,
);

struct Slot<T> {
    generation: u32,
    value: Option<T>,
    /// Index in the built world.
    built: Option<usize>,
}

/// Values with generation-checked handles. A built world lists the live ones
/// in slot order.
struct Slots<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    built: Vec<Handle>,
}

impl<T> Slots<T> {
    fn new() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), built: Vec::new() }
    }

    fn insert(&mut self, value: T) -> Handle {
        let slot = self.free.pop().unwrap_or_else(|| {
            self.slots.push(Slot { generation: 0, value: None, built: None });
            (self.slots.len() - 1) as u32
        });
        let entry = &mut self.slots[slot as usize];
        entry.value = Some(value);
        Handle { slot, generation: entry.generation }
    }

    fn slot(&self, handle: Handle) -> Result<&Slot<T>, Error> {
        self.slots
            .get(handle.slot as usize)
            .filter(|slot| slot.generation == handle.generation && slot.value.is_some())
            .ok_or(STALE)
    }

    fn get(&self, handle: Handle) -> Result<&T, Error> {
        self.slot(handle).map(|slot| slot.value.as_ref().expect("the slot is occupied"))
    }

    fn get_mut(&mut self, handle: Handle) -> Result<&mut T, Error> {
        self.slot(handle)?;
        Ok(self.slots[handle.slot as usize].value.as_mut().expect("the slot is occupied"))
    }

    fn remove(&mut self, handle: Handle) -> Result<T, Error> {
        self.slot(handle)?;
        let slot = &mut self.slots[handle.slot as usize];
        slot.built = None;
        // A slot whose generations ran out is not used again.
        if let Some(next) = slot.generation.checked_add(1) {
            slot.generation = next;
            self.free.push(handle.slot);
        }
        Ok(slot.value.take().expect("the slot is occupied"))
    }

    fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let gone: Vec<_> =
            self.iter().filter(|(_, value, _)| !keep(value)).map(|(handle, ..)| handle).collect();
        for handle in gone {
            self.remove(handle).expect("the handle was just listed");
        }
    }

    /// Live values in slot order, with their place in the built world.
    fn iter(&self) -> impl Iterator<Item = (Handle, &T, Option<usize>)> {
        self.slots.iter().zip(0..).filter_map(|(entry, slot)| {
            let handle = Handle { slot, generation: entry.generation };
            Some((handle, entry.value.as_ref()?, entry.built))
        })
    }

    /// Where the entries of the built world go in the next one.
    fn moves(&self) -> Vec<Option<usize>> {
        let mut moves = vec![None; self.built.len()];
        for (next, (_, _, built)) in self.iter().enumerate() {
            if let Some(old) = built {
                moves[old] = Some(next);
            }
        }
        moves
    }

    /// Index in the next world to be built, by slot.
    fn order(&self) -> Vec<usize> {
        let mut order = vec![usize::MAX; self.slots.len()];
        for (next, (handle, ..)) in self.iter().enumerate() {
            order[handle.slot as usize] = next;
        }
        order
    }

    fn mark_built(&mut self) {
        self.built = self.iter().map(|(handle, ..)| handle).collect();
        for (index, handle) in self.built.iter().enumerate() {
            self.slots[handle.slot as usize].built = Some(index);
        }
    }

    fn index(&self, handle: Handle) -> Option<usize> {
        self.slot(handle).ok()?.built
    }

    fn handle(&self, index: usize) -> Option<Handle> {
        self.built.get(index).copied().filter(|handle| self.slot(*handle).is_ok())
    }
}

struct BodyEntry {
    body: Body,
    kinematic: bool,
    /// The given pose replaces the one in the built world.
    placed: bool,
}

struct ColliderEntry {
    collider: Collider,
    body: Option<BodyId>,
    group: i32,
}

struct JointEntry {
    joint: RevoluteJoint,
    bodies: [BodyId; 2],
}

struct ConstraintEntry {
    constraint: Constraint,
    bodies: [Option<BodyId>; 2],
}

/// A [`RobotWorld`] whose bodies, colliders, joints and constraints can change
/// between steps, with handles that stay valid across changes.
///
/// Edits collect until [`world`](Self::world), or a call that steps or reads
/// the world, applies them together. That builds the device tables again and
/// carries over all accepted state: motion, wrenches, contact and joint
/// multipliers, soil, fractures, drives, frictions, scheduled commands and step
/// counts. It costs one readback and one world construction however many edits
/// there are. Like other setters, edits wake sleeping bodies.
///
/// `RobotWorld` and its snapshots number the parts without gaps, so an edit
/// can change those indices. Look them up with `body_index` and its siblings.
pub struct LiveWorld {
    context: RobotGpuContext,
    /// Scene options, with empty lists.
    options: RobotScene<'static>,
    bodies: Slots<BodyEntry>,
    colliders: Slots<ColliderEntry>,
    joints: Slots<JointEntry>,
    constraints: Slots<ConstraintEntry>,
    separated: HashSet<[BodyId; 2]>,
    world: RobotWorld,
    edited: bool,
    resume: bool,
}

fn ordered(a: BodyId, b: BodyId) -> [BodyId; 2] {
    [a.min(b), a.max(b)]
}

impl LiveWorld {
    /// Build a world from a scene, which may be empty. Handles of its parts
    /// come from `body_id` and its siblings.
    pub fn new(context: &RobotGpuContext, scene: &RobotScene<'_>) -> Result<Self, Error> {
        let world = RobotWorld::from_scene(context, scene)?;
        let mut bodies = Slots::new();
        for (index, &body) in scene.bodies.iter().enumerate() {
            let kinematic = scene.kinematic_bodies.contains(&index);
            bodies.insert(BodyEntry { body, kinematic, placed: false });
        }
        bodies.mark_built();
        // Construction has checked every index.
        let id = |index: usize| BodyId(bodies.built[index]);
        let mut colliders = Slots::new();
        for (index, collider) in scene.colliders.iter().enumerate() {
            colliders.insert(ColliderEntry {
                collider: collider.clone(),
                body: collider.body.map(id),
                group: scene.collision_groups.get(index).copied().unwrap_or(0),
            });
        }
        let mut joints = Slots::new();
        for &joint in scene.joints {
            joints.insert(JointEntry { joint, bodies: joint.bodies.map(id) });
        }
        let mut constraints = Slots::new();
        for &constraint in scene.constraints {
            let bodies = constraint.endpoints().map(|body| body.map(id));
            constraints.insert(ConstraintEntry { constraint, bodies });
        }
        let separated =
            scene.disabled_body_pairs.iter().map(|pair| ordered(id(pair[0]), id(pair[1]))).collect();
        colliders.mark_built();
        joints.mark_built();
        constraints.mark_built();
        Ok(Self {
            context: context.clone(),
            options: RobotScene {
                settings: scene.settings,
                constraint_settings: scene.constraint_settings,
                damping: scene.damping,
                max_step_halvings: scene.max_step_halvings,
                sleeping: scene.sleeping,
                pair_capacity: scene.pair_capacity,
                ..Default::default()
            },
            bodies,
            colliders,
            joints,
            constraints,
            separated,
            world,
            edited: false,
            resume: false,
        })
    }

    pub fn insert_body(&mut self, body: Body) -> Result<BodyId, Error> {
        self.add_body(body, false)
    }

    /// Insert a body of zero inverse mass that moves at its velocity.
    pub fn insert_kinematic_body(&mut self, body: Body) -> Result<BodyId, Error> {
        if body.inverse_mass != 0.0 {
            return Err(Error::InvalidInput("a kinematic body has zero inverse mass"));
        }
        self.add_body(body, true)
    }

    fn add_body(&mut self, body: Body, kinematic: bool) -> Result<BodyId, Error> {
        BodyRecord::pack(body, self.bodies.iter().count())?;
        self.edited = true;
        Ok(BodyId(self.bodies.insert(BodyEntry { body, kinematic, placed: false })))
    }

    /// Replace a body's state and mass, dropping the history of its contacts.
    pub fn set_body(&mut self, id: BodyId, body: Body) -> Result<(), Error> {
        BodyRecord::pack(body, self.bodies.index(id.0).unwrap_or(0))?;
        let entry = self.bodies.get_mut(id.0)?;
        if entry.kinematic && body.inverse_mass != 0.0 {
            return Err(Error::InvalidInput("a kinematic body has zero inverse mass"));
        }
        entry.body = body;
        entry.placed = true;
        self.edited = true;
        Ok(())
    }

    /// Remove a body with its colliders, joints and constraints.
    pub fn remove_body(&mut self, id: BodyId) -> Result<(), Error> {
        self.bodies.remove(id.0)?;
        self.colliders.retain(|entry| entry.body != Some(id));
        self.joints.retain(|entry| !entry.bodies.contains(&id));
        self.constraints.retain(|entry| !entry.bodies.contains(&Some(id)));
        self.separated.retain(|pair| !pair.contains(&id));
        self.edited = true;
        Ok(())
    }

    /// Attach a collider to a body, or to the world. `collider.body` is ignored.
    pub fn insert_collider(
        &mut self,
        body: Option<BodyId>,
        collider: Collider,
    ) -> Result<ColliderId, Error> {
        if let Some(body) = body {
            self.bodies.get(body.0)?;
        }
        let checked = Collider { body: body.map(|_| 0), ..collider.clone() };
        if !check_collider(&checked) {
            return Err(Error::InvalidCollider(self.colliders.iter().count()));
        }
        self.edited = true;
        Ok(ColliderId(self.colliders.insert(ColliderEntry { collider, body, group: 0 })))
    }

    pub fn remove_collider(&mut self, id: ColliderId) -> Result<(), Error> {
        self.colliders.remove(id.0)?;
        self.edited = true;
        Ok(())
    }

    /// Change which colliders a collider meets. Contacts that both sides still
    /// accept keep their history.
    pub fn set_collision_filter(
        &mut self,
        id: ColliderId,
        membership: u32,
        collision_mask: u32,
    ) -> Result<(), Error> {
        let entry = self.colliders.get_mut(id.0)?;
        entry.collider.membership = membership;
        entry.collider.collision_mask = collision_mask;
        self.edited = true;
        Ok(())
    }

    /// Change a collider's group, with the meaning of `RobotScene::collision_groups`.
    pub fn set_collision_group(&mut self, id: ColliderId, group: i32) -> Result<(), Error> {
        self.colliders.get_mut(id.0)?.group = group;
        self.edited = true;
        Ok(())
    }

    /// Let two bodies collide or keep them from it. Bodies that share a joint
    /// or an intact constraint never collide.
    pub fn set_pair_collision(&mut self, a: BodyId, b: BodyId, collide: bool) -> Result<(), Error> {
        self.bodies.get(a.0)?;
        self.bodies.get(b.0)?;
        if a == b {
            return Err(Error::InvalidInput(
                "disabled collision pairs require two distinct body indices",
            ));
        }
        if collide {
            self.separated.remove(&ordered(a, b));
        } else {
            self.separated.insert(ordered(a, b));
        }
        self.edited = true;
        Ok(())
    }

    /// Join two bodies. `joint.bodies` is ignored.
    pub fn insert_joint(
        &mut self,
        bodies: [BodyId; 2],
        joint: RevoluteJoint,
    ) -> Result<JointId, Error> {
        self.bodies.get(bodies[0].0)?;
        self.bodies.get(bodies[1].0)?;
        let checked = RevoluteJoint { bodies: [0, 1], ..joint };
        if bodies[0] == bodies[1] || !check_joint(checked) {
            return Err(Error::InvalidJoint(self.joints.iter().count()));
        }
        self.edited = true;
        Ok(JointId(self.joints.insert(JointEntry { joint, bodies })))
    }

    pub fn remove_joint(&mut self, id: JointId) -> Result<(), Error> {
        self.joints.remove(id.0)?;
        self.edited = true;
        Ok(())
    }

    /// Add a constraint between two bodies, or from the world to a body. The
    /// indices inside `constraint` are ignored. Lengths and angles that it
    /// measures at creation use the poses when the edit is applied.
    pub fn insert_constraint(
        &mut self,
        bodies: [Option<BodyId>; 2],
        constraint: Constraint,
    ) -> Result<ConstraintId, Error> {
        let mut states = Vec::new();
        let mut ends = [None; 2];
        for (end, body) in ends.iter_mut().zip(bodies) {
            if let Some(body) = body {
                *end = Some(states.len());
                states.push(self.bodies.get(body.0)?.body);
            }
        }
        let valid = bodies[0] != bodies[1]
            && constraint.attached(ends).is_some_and(|checked| checked.pack(&states).is_some());
        if !valid {
            return Err(Error::InvalidConstraint(self.constraints.iter().count()));
        }
        self.edited = true;
        Ok(ConstraintId(self.constraints.insert(ConstraintEntry { constraint, bodies })))
    }

    pub fn remove_constraint(&mut self, id: ConstraintId) -> Result<(), Error> {
        self.constraints.remove(id.0)?;
        self.edited = true;
        Ok(())
    }

    /// Reserve room for this many collider pairs, as `RobotScene::pair_capacity`.
    pub fn set_pair_capacity(&mut self, pairs: usize) {
        self.options.pair_capacity = pairs;
        self.edited = true;
    }

    /// Continue a rejected world from its last accepted interval. Combine this
    /// with an edit that removes the reason for the rejection.
    pub fn resume(&mut self) {
        self.resume = true;
        self.edited = true;
    }

    /// Apply pending edits and return the world. If the device can't hold the
    /// edited scene, the edits stay pending and the old world stays as it was.
    pub fn world(&mut self) -> Result<&mut RobotWorld, Error> {
        if self.edited {
            self.rebuild()?;
        }
        Ok(&mut self.world)
    }

    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.world()?.advance(steps)
    }

    pub fn snapshot(&mut self) -> Result<RobotSnapshot, Error> {
        self.world()?.snapshot()
    }

    fn rebuild(&mut self) -> Result<(), Error> {
        let mut carried = self.world.export()?;
        if self.resume {
            carried.clear_fault();
        }
        let order = self.bodies.order();
        let index = |body: BodyId| order[body.0.slot as usize];
        let mut kinematic = Vec::new();
        let mut placed = HashSet::new();
        let mut bodies = Vec::new();
        for (next, (_, entry, built)) in self.bodies.iter().enumerate() {
            bodies.push(match built {
                Some(old) if !entry.placed => carried.body(old),
                _ => entry.body,
            });
            if entry.placed {
                placed.insert(next);
            }
            if entry.kinematic {
                kinematic.push(next);
            }
        }
        let groups: Vec<_> = self.colliders.iter().map(|(_, entry, _)| entry.group).collect();
        let colliders: Vec<_> = self
            .colliders
            .iter()
            .map(|(_, entry, _)| Collider { body: entry.body.map(index), ..entry.collider.clone() })
            .collect();
        let joints: Vec<_> = self
            .joints
            .iter()
            .map(|(_, entry, _)| RevoluteJoint { bodies: entry.bodies.map(index), ..entry.joint })
            .collect();
        let constraints: Vec<_> = self
            .constraints
            .iter()
            .map(|(_, entry, _)| {
                let ends = entry.bodies.map(|body| body.map(index));
                entry.constraint.attached(ends).expect("insertion checked the endpoints")
            })
            .collect();
        let separated: Vec<_> = self.separated.iter().map(|pair| pair.map(index)).collect();
        let mut world = RobotWorld::from_scene(
            &self.context,
            &RobotScene {
                settings: carried.settings,
                damping: carried.damping,
                bodies: &bodies,
                colliders: &colliders,
                joints: &joints,
                constraints: &constraints,
                disabled_body_pairs: &separated,
                kinematic_bodies: &kinematic,
                collision_groups: &groups,
                ..self.options
            },
        )?;
        let moves = Moves {
            bodies: self.bodies.moves(),
            colliders: self.colliders.moves(),
            joints: self.joints.moves(),
            constraints: self.constraints.moves(),
            friction: colliders.iter().map(|collider| collider.friction).collect(),
            placed,
        };
        world.import(&carried, &moves)?;
        self.world = world;
        self.bodies.mark_built();
        self.colliders.mark_built();
        self.joints.mark_built();
        self.constraints.mark_built();
        for slot in &mut self.bodies.slots {
            if let Some(entry) = &mut slot.value {
                entry.placed = false;
            }
        }
        self.edited = false;
        self.resume = false;
        Ok(())
    }

    /// Index of a body in the world as last returned by `world`, or `None` if
    /// it was removed or is yet to be applied.
    pub fn body_index(&self, id: BodyId) -> Option<usize> {
        self.bodies.index(id.0)
    }

    pub fn collider_index(&self, id: ColliderId) -> Option<usize> {
        self.colliders.index(id.0)
    }

    pub fn joint_index(&self, id: JointId) -> Option<usize> {
        self.joints.index(id.0)
    }

    pub fn constraint_index(&self, id: ConstraintId) -> Option<usize> {
        self.constraints.index(id.0)
    }

    /// Handle of a body by its index in the world, unless it was removed since.
    pub fn body_id(&self, index: usize) -> Option<BodyId> {
        self.bodies.handle(index).map(BodyId)
    }

    pub fn collider_id(&self, index: usize) -> Option<ColliderId> {
        self.colliders.handle(index).map(ColliderId)
    }

    pub fn joint_id(&self, index: usize) -> Option<JointId> {
        self.joints.handle(index).map(JointId)
    }

    pub fn constraint_id(&self, index: usize) -> Option<ConstraintId> {
        self.constraints.handle(index).map(ConstraintId)
    }
}
