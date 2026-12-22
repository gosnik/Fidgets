//! Physics for [Bevy](https://bevy.org), on the CPU and the GPU that draws.
//!
//! ```no_run
//! use bevy::prelude::*;
//! use bevy_fidgets::prelude::*;
//!
//! fn main() {
//!     App::new()
//!         .add_plugins((DefaultPlugins, PhysicsPlugin::default()))
//!         .add_systems(Startup, setup)
//!         .run();
//! }
//!
//! fn setup(mut commands: Commands) {
//!     commands.spawn(Collider::half_space());
//!     commands.spawn((
//!         RigidBody::Dynamic,
//!         Collider::ball(0.5),
//!         Transform::from_xyz(0.0, 3.0, 0.0),
//!     ));
//! }
//! ```
//!
//! The physics steps in [`FixedPostUpdate`], so that systems in [`FixedUpdate`]
//! can steer it. Bevy runs these 64 times a second unless you change
//! `Time<Fixed>`. In the frames between, each [`Transform`] shows its body
//! between its last two poses.

mod components;
mod events;
mod physics;
mod sync;

pub use components::*;
pub use events::*;
pub use fidgets;
pub use physics::{Closest, Hit, Physics, Seen};

use bevy::prelude::*;

/// Everything that most games need.
pub mod prelude {
    pub use crate::{
        BodyOptions, Character, CharacterState, Collider, ContactBegan, ContactEnded,
        ContactStayed, Joint, JointBroke, Matter, Physics, PhysicsPlugin, PhysicsSystems,
        RigidBody, Seen, SensorEntered, SensorLeft, Velocity,
    };
    pub use fidgets::{
        CharacterSettings, Filter, Grains, Home, JointKind, Motor, Pose, Settings, Shape, Slime,
        Soft, Spring,
    };
}

/// The parts of a step, in [`FixedPostUpdate`].
#[derive(SystemSet, Clone, Debug, Eq, Hash, PartialEq)]
pub enum PhysicsSystems {
    /// Takes over what changed on entities.
    Enter,
    /// Moves everything.
    Step,
    /// Tells the entities.
    Follow,
}

/// Adds the physics to an app.
#[derive(Clone, Debug, Default)]
pub struct PhysicsPlugin {
    pub settings: fidgets::Settings,
}

impl Plugin for PhysicsPlugin {
    fn build(&self, app: &mut App) {
        let world = fidgets::World::new(self.settings).expect("valid physics settings");
        app.insert_resource(Physics::new(world))
            .register_type::<RigidBody>()
            .register_type::<Velocity>()
            .register_type::<NoInterpolation>()
            .add_message::<ContactBegan>()
            .add_message::<ContactStayed>()
            .add_message::<ContactEnded>()
            .add_message::<SensorEntered>()
            .add_message::<SensorLeft>()
            .add_message::<JointBroke>()
            .configure_sets(
                FixedPostUpdate,
                (PhysicsSystems::Enter, PhysicsSystems::Step, PhysicsSystems::Follow).chain(),
            )
            .add_systems(
                FixedPostUpdate,
                (
                    (sync::enter, sync::follow_transforms, sync::follow_velocities, sync::walk)
                        .chain()
                        .in_set(PhysicsSystems::Enter),
                    sync::step.in_set(PhysicsSystems::Step),
                    (sync::follow_bodies, sync::stop_led_bodies)
                        .chain()
                        .in_set(PhysicsSystems::Follow),
                ),
            )
            .add_systems(
                RunFixedMainLoop,
                (
                    sync::restore.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
                    sync::interpolate.in_set(RunFixedMainLoopSystems::AfterFixedMainLoop),
                ),
            );
    }
}
