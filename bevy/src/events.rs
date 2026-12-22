//! What happens in the physics, as messages.
//!
//! They name the entities of colliders and bodies. A collider without a
//! [`RigidBody`](crate::RigidBody) is its own body.

use bevy::prelude::*;

/// Two colliders began to touch, one of which has
/// [`Collider::events`](crate::Collider::events).
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct ContactBegan(pub Contact);

/// Two colliders still touch.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct ContactStayed(pub Contact);

/// How two colliders touched in a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub colliders: [Entity; 2],
    pub bodies: [Entity; 2],
    pub point: Vec3,
    /// From the first collider to the second.
    pub normal: Vec3,
    /// The push over the whole step, in N·s.
    pub impulse: f32,
}

#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct ContactEnded {
    pub colliders: [Entity; 2],
    pub bodies: [Entity; 2],
}

/// Something entered a collider that is a sensor.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct SensorEntered {
    pub sensor: Entity,
    pub other: Entity,
    pub body: Entity,
}

#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct SensorLeft {
    pub sensor: Entity,
    pub other: Entity,
    pub body: Entity,
}

/// A joint broke. Its entity is about to vanish.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct JointBroke {
    pub joint: Entity,
    pub bodies: [Entity; 2],
    pub force: f32,
    pub torque: f32,
}
