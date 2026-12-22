//! Rigid-body physics for games.
//!
//! A [`World`] holds bodies, the colliders that give them a shape, and joints
//! between them. [`World::step`] moves it on, on as many threads as you allow
//! and with the same result for any number of them. Rays, shapes and points
//! can be tested against it at any time.
//!
//! ```
//! use fidgets::{Body, Collider, Settings, Shape, Vec3, World};
//!
//! let mut world = World::new(Settings::default())?;
//! let ground = world.add_body(Body::fixed())?;
//! world.add_collider(ground, Collider::new(Shape::half_space(Vec3::Y)?))?;
//! let ball = world.add_body(Body::dynamic().position(Vec3::new(0.0, 2.0, 0.0)))?;
//! world.add_collider(ball, Collider::new(Shape::ball(0.5)?))?;
//! for _ in 0..120 {
//!     world.step(1.0 / 60.0)?;
//! }
//! assert!((world.body(ball).unwrap().pose().translation.y - 0.5).abs() < 0.01);
//! # Ok::<(), fidgets::Error>(())
//! ```
//!
//! With the feature `gpu`, a GPU can compute all of a world or a part of it,
//! while the rest stays on the CPU. `World::use_gpu` switches that on, and the
//! README lists what is different there.

mod body;
mod character;
mod contact;
#[cfg(feature = "gpu")]
pub mod gpu;
mod joint;
mod matter;
mod near;
mod query;
mod seams;
mod shape;
mod slots;
mod solver;
#[cfg(feature = "gpu")]
mod split;
mod sweep;
mod threads;
mod world;

pub use body::{Body, BodyHandle, BodyKind, Collider, ColliderHandle, Filter, Home, JointHandle};
pub use character::{Character, CharacterSettings, Ground};
pub use joint::{Joint, JointKind, Motor, Spring};
pub use matter::{Grains, MatterHandle, Points, Slime, Soft, SoftSpring, fill_box};
pub use parry3d::{
    self,
    math::{Mat3, Vec3},
};
pub use query::{PointHit, QueryFilter, RayHit, ShapeHit};
pub use shape::Shape;
#[cfg(feature = "gpu")]
pub use split::{GpuInfo, GpuOptions, Processor};
pub use world::{BodyRef, ContactPoint, ContactReport, Event, Settings, Sleep, Timings, World};

/// A position and a rotation.
pub type Pose = parry3d::math::Pose3;
pub type Quat = parry3d::math::Rot3;

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("the handle names nothing in this world")]
    Stale,
    /// The world stays as it was before the step.
    #[error("the step gave numbers without a value")]
    Diverged,
    /// No GPU can run the shaders.
    #[error("no GPU that can compute was found")]
    NoGpu,
}
