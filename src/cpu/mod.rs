//! CPU ports of the archived solvers. They follow the C++ order of
//! operations, serve as the reference for the GPU solvers, and run where
//! compute shaders are missing.

mod activity;
mod avbd;
mod bvh;
mod collide;
mod cord;
mod deformable;
mod domains;
mod elastic;
mod grains;
pub(crate) mod math;
mod mpm;
mod pointer;
mod rotation;
mod sand;
mod slime;
mod surface;
mod triangle;
mod world;

pub use cord::AvbdCord;
pub use deformable::{
    NodeTarget, SoftBody, SoftBodyDesc, SoftCollision, SoftNode, SoftNodeDesc, SurfaceTarget,
};
pub use elastic::{ElasticLattice, LatticeShape};
pub use grains::{
    GrainContactState, GrainDesc, GrainLimits, GrainMaterial, GrainState, GrainStatistics,
    GrainTarget,
};
pub use math::{Mat3, Quat, Vec3};
pub(crate) use mpm::mpm_timestep_limit;
pub use mpm::{MpmBody, MpmGrid, MpmMaterial, MpmNode, MpmPoint};
pub(crate) use math::{conjugate, rotate};
pub(crate) use pointer::{grain_damping, point_radius, Drag, Nearest};
pub use pointer::{PointerHit, PointerRay, PointerSettings, PointerTarget, WorldPointer};
pub use sand::{SandGrain, SandTool, SandTray};
pub use slime::{Slime, SlimePoint, SlimeTool};
pub use surface::MaterialSurface;
pub use world::{
    AdvanceResult, BodyDesc, BodyState, CollisionStatistics, CouplingStatus, CpuPolicy, CpuProfile,
    ImpulseCommand, InteractionGroup, JointDesc, KinematicCommand, MeshNodeTarget,
    MpmBoundaryContact, MpmBoundaryStatistics, MpmTarget, PhysicsWorld, PointSpace, SpringDesc,
    StepReport, SurfaceContactState, WorldConfig,
};

use std::sync::atomic::{AtomicU32, Ordering};

use crate::Error;

/// One vertex of a mesh made for display.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: [f32; 2],
}

impl SurfaceVertex {
    /// Texture coordinates slant with the height.
    pub(crate) fn textured(position: Vec3, normal: Vec3) -> Self {
        let uv = [position.x + position.z * 0.67, position.y + position.z * 0.43];
        Self { position, normal, uv }
    }
}

/// Decides which surfaces collide.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CollisionFilter {
    pub category: u32,
    pub mask: u32,
    /// Equal positive groups always collide and equal negative groups never
    /// do. Otherwise each mask must accept the other's category.
    pub group: i32,
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self { category: 1, mask: u32::MAX, group: 0 }
    }
}

impl CollisionFilter {
    pub fn allows(self, other: Self) -> bool {
        if self.group != 0 && self.group == other.group {
            return self.group > 0;
        }
        self.category & other.mask != 0 && other.category & self.mask != 0
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Shape {
    #[default]
    Box,
    Sphere,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Motion {
    #[default]
    Dynamic,
    Fixed,
    /// Follows a prescribed velocity.
    Kinematic,
}

/// Why a step was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum StepFailure {
    Nonfinite,
    CollisionSearch,
    InterfaceResidual,
    AngularPrediction,
    GrainStability,
    MaterialStability,
}

/// Interrupts a substep. Rejections may be retried with smaller substeps.
#[derive(Debug)]
pub(crate) enum Fault {
    Rejected(StepFailure, &'static str),
    Fatal(Error),
}

impl From<Error> for Fault {
    fn from(error: Error) -> Self {
        Self::Fatal(error)
    }
}

macro_rules! ids {
    ($($(#[$meta:meta])* $name:ident),+ $(,)?) => {$(
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name {
            pub(crate) world: u32,
            pub(crate) slot: u32,
            pub(crate) generation: u32,
        }
    )+};
}

ids! {
    /// Handle of a rigid body in a [`PhysicsWorld`]. Never refers to another
    /// body, even after removal.
    BodyId,
    /// Handle of a joint, spring, gear or attachment.
    ConstraintId,
    /// Handle of a grain.
    GrainId,
    /// Handle of a soft body.
    MeshId,
    /// Handle of a body of material points.
    MpmId,
}

/// Tells the handles of different worlds apart.
pub(crate) fn next_world_id() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Debug)]
struct Slot<T> {
    value: Option<T>,
    generation: u32,
}

/// Values at stable indices. A generation tells reused slots apart.
#[derive(Clone, Debug)]
pub(crate) struct Slots<T> {
    slots: Vec<Slot<T>>,
    /// No slot below this one is free.
    first_free: usize,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self { slots: Vec::new(), first_free: 0 }
    }
}

impl<T> Slots<T> {
    pub fn insert(&mut self, value: T) -> u32 {
        let free = |slot: &Slot<T>| slot.value.is_none() && slot.generation != u32::MAX;
        let start = self.first_free;
        let index = start + self.slots[start..].iter().take_while(|slot| !free(slot)).count();
        if index == self.slots.len() {
            self.slots.push(Slot { value: None, generation: 1 });
        }
        self.slots[index].value = Some(value);
        self.first_free = index + 1;
        index as u32
    }

    pub fn remove(&mut self, slot: u32) -> Option<T> {
        let entry = self.slots.get_mut(slot as usize)?;
        let value = entry.value.take()?;
        entry.generation = entry.generation.saturating_add(1);
        self.first_free = self.first_free.min(slot as usize);
        Some(value)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Number of slots in use.
    pub fn count(&self) -> usize {
        self.iter().count()
    }

    pub fn generation(&self, slot: u32) -> u32 {
        self.slots[slot as usize].generation
    }

    pub fn get(&self, slot: u32) -> Option<&T> {
        self.slots.get(slot as usize)?.value.as_ref()
    }

    pub fn get_mut(&mut self, slot: u32) -> Option<&mut T> {
        self.slots.get_mut(slot as usize)?.value.as_mut()
    }

    pub fn values(&self) -> impl Iterator<Item = Option<&T>> {
        self.slots.iter().map(|slot| slot.value.as_ref())
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        (0..).zip(self.values()).filter_map(|(index, value)| Some((index, value?)))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u32, &mut T)> {
        (0..).zip(&mut self.slots).filter_map(|(index, slot)| Some((index, slot.value.as_mut()?)))
    }
}
