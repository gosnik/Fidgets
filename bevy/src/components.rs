//! What describes physics on entities.

use bevy::prelude::*;
use fidgets::{Error, Filter, Home, JointKind, Pose, Shape};

/// A body that the physics moves, or that others bump into.
///
/// Its [`Transform`] is where it starts. Afterwards the physics writes it. If
/// you change it, a dynamic or fixed body jumps there, while a kinematic one
/// moves there within the next step and pushes what is in the way.
#[derive(Component, Clone, Copy, Debug, Default, Eq, PartialEq, Reflect)]
#[reflect(Component, Default)]
#[require(Transform, Motion)]
pub enum RigidBody {
    /// Moves by forces, contacts and joints.
    #[default]
    Dynamic,
    /// Moves only by its [`Velocity`], or to where you put its [`Transform`].
    Kinematic,
    /// Stays.
    Fixed,
}

impl From<RigidBody> for fidgets::BodyKind {
    fn from(body: RigidBody) -> Self {
        match body {
            RigidBody::Dynamic => Self::Dynamic,
            RigidBody::Kinematic => Self::Kinematic,
            RigidBody::Fixed => Self::Fixed,
        }
    }
}

/// The velocity of a body. Add it to choose or to read it; the physics keeps it
/// up to date.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[reflect(Component, Default)]
pub struct Velocity {
    /// Of the center of mass, in m/s.
    pub linear: Vec3,
    /// About the world's axes, in rad/s.
    pub angular: Vec3,
}

impl Velocity {
    pub fn linear(linear: Vec3) -> Self {
        Self { linear, ..Self::default() }
    }

    pub fn angular(angular: Vec3) -> Self {
        Self { angular, ..Self::default() }
    }
}

macro_rules! setters {
    ($($(#[$doc:meta])* $name:ident: $kind:ty),+ $(,)?) => {$(
        $(#[$doc])*
        pub fn $name(mut self, $name: $kind) -> Self {
            self.$name = $name.into();
            self
        }
    )+};
}

/// Everything else about a body. Without it the defaults count.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct BodyOptions {
    /// How fast the velocity fades, per second.
    pub damping: f32,
    /// How fast the spin fades, per second.
    pub spin_damping: f32,
    pub gravity_scale: f32,
    /// World axes along which the body can't move.
    pub lock_movement: [bool; 3],
    /// World axes about which the body can't turn.
    pub lock_turning: [bool; 3],
    /// In kg, instead of what its colliders add up to.
    pub mass: Option<f32>,
    pub can_sleep: bool,
    /// Whether the body can't pass through others within a step.
    pub continuous: bool,
    /// Which processor computes the body.
    pub home: Home,
}

impl Default for BodyOptions {
    fn default() -> Self {
        let body = fidgets::Body::default();
        Self {
            damping: body.damping,
            spin_damping: body.spin_damping,
            gravity_scale: body.gravity_scale,
            lock_movement: body.lock_movement,
            lock_turning: body.lock_turning,
            mass: body.mass,
            can_sleep: body.can_sleep,
            continuous: body.continuous,
            home: body.home,
        }
    }
}

impl BodyOptions {
    setters! {
        damping: f32, spin_damping: f32, gravity_scale: f32, lock_movement: [bool; 3],
        lock_turning: [bool; 3], mass: f32, can_sleep: bool, continuous: bool, home: Home,
    }

    pub(crate) fn apply(&self, body: &mut fidgets::Body) {
        body.damping = self.damping;
        body.spin_damping = self.spin_damping;
        body.gravity_scale = self.gravity_scale;
        body.lock_movement = self.lock_movement;
        body.lock_turning = self.lock_turning;
        body.mass = self.mass;
        body.can_sleep = self.can_sleep;
        body.continuous = self.continuous;
        body.home = self.home;
    }
}

/// Gives a shape to a body: to the [`RigidBody`] on the same entity, or on the
/// closest one above it. With neither it stands still in the world.
///
/// The scale of the entity counts. The simple shapes panic if their size isn't
/// positive.
#[derive(Component, Clone, Debug)]
#[require(Transform)]
pub struct Collider {
    pub shape: Shape,
    /// In kg/m³.
    pub density: f32,
    /// The friction of two colliders is the geometric mean of theirs.
    pub friction: f32,
    /// Share of the speed that a bounce keeps. The larger of two counts.
    pub restitution: f32,
    /// Reports what overlaps it with [`SensorEntered`](crate::SensorEntered)
    /// and [`SensorLeft`](crate::SensorLeft), but touches nothing.
    pub sensor: bool,
    pub filter: Filter,
    /// Report what it touches, with [`ContactBegan`](crate::ContactBegan) and
    /// the like.
    pub events: bool,
}

fn sound(shape: Result<Shape, Error>) -> Collider {
    match shape {
        Ok(shape) => Collider::new(shape),
        Err(error) => panic!("{error}"),
    }
}

impl Collider {
    pub fn new(shape: Shape) -> Self {
        let desc = fidgets::Collider::new(shape);
        Self {
            shape: desc.shape,
            density: desc.density,
            friction: desc.friction,
            restitution: desc.restitution,
            sensor: desc.sensor,
            filter: desc.filter,
            events: desc.events,
        }
    }

    pub fn ball(radius: f32) -> Self {
        sound(Shape::ball(radius))
    }

    /// A box, by its edge lengths like [`Cuboid::new`].
    pub fn cuboid(x: f32, y: f32, z: f32) -> Self {
        sound(Shape::cuboid(0.5 * Vec3::new(x, y, z)))
    }

    /// Along Y, by the length between the centers of its ends, like
    /// [`Capsule3d::new`].
    pub fn capsule(radius: f32, length: f32) -> Self {
        sound(Shape::capsule(0.5 * length, radius))
    }

    /// Along Y.
    pub fn cylinder(radius: f32, height: f32) -> Self {
        sound(Shape::cylinder(0.5 * height, radius))
    }

    /// Along Y with its tip up.
    pub fn cone(radius: f32, height: f32) -> Self {
        sound(Shape::cone(0.5 * height, radius))
    }

    /// Everything below the entity. Only for bodies that don't move by forces.
    pub fn half_space() -> Self {
        sound(Shape::half_space(Vec3::Y))
    }

    /// The smallest convex shape around the points.
    pub fn hull(points: &[Vec3]) -> Result<Self, Error> {
        Shape::convex_hull(points).map(Self::new)
    }

    /// The triangles of a mesh, for levels. Only for bodies that don't move by
    /// forces.
    pub fn surface(mesh: &Mesh) -> Result<Self, Error> {
        let no_triangles = Error::InvalidInput("the mesh has no list of triangles");
        let vertices = corners(mesh)?;
        let indices: Vec<u32> = match mesh.indices() {
            Some(indices) => indices.iter().map(|at| at as u32).collect(),
            None => (0..vertices.len() as u32).collect(),
        };
        if mesh.primitive_topology() != bevy::mesh::PrimitiveTopology::TriangleList {
            return Err(no_triangles);
        }
        // Meshes repeat a corner for each of its normals. A seam only is one if
        // both sides know the same corners.
        let (mut same, mut kept) = (std::collections::HashMap::new(), Vec::new());
        let names: Vec<u32> = vertices
            .iter()
            .map(|corner| {
                *same.entry(corner.to_array().map(|x| (x + 0.0).to_bits())).or_insert_with(|| {
                    kept.push(*corner);
                    kept.len() as u32 - 1
                })
            })
            .collect();
        let name = |at: u32| names.get(at as usize).copied().unwrap_or(u32::MAX);
        let (corners, _) = indices.as_chunks::<3>();
        let triangles = corners.iter().map(|corners| corners.map(name)).collect();
        Shape::mesh(kept, triangles).map(Self::new)
    }

    /// The smallest convex shape around a mesh.
    pub fn hull_around(mesh: &Mesh) -> Result<Self, Error> {
        Self::hull(&corners(mesh)?)
    }

    setters! {
        density: f32, friction: f32, restitution: f32, sensor: bool, filter: Filter, events: bool,
    }

    pub(crate) fn describe(&self, shape: Shape, pose: Pose, entity: Entity) -> fidgets::Collider {
        fidgets::Collider::new(shape)
            .pose(pose)
            .density(self.density)
            .friction(self.friction)
            .restitution(self.restitution)
            .sensor(self.sensor)
            .filter(self.filter)
            .events(self.events)
            .user_data(entity.to_bits())
    }
}

fn corners(mesh: &Mesh) -> Result<Vec<Vec3>, Error> {
    let places = mesh.attribute(Mesh::ATTRIBUTE_POSITION).and_then(|places| places.as_float3());
    let places = places.ok_or(Error::InvalidInput("the mesh has no positions"))?;
    Ok(places.iter().map(|place| Vec3::from_array(*place)).collect())
}

/// Connects two bodies. It lives on an entity of its own, which vanishes when
/// the joint breaks. If a body goes, so does what the joint does.
#[derive(Component, Clone, Copy, Debug, Deref, DerefMut)]
pub struct Joint(pub fidgets::Joint<Entity>);

impl Joint {
    /// The frames tell where the joint is on each body: its anchor, and with
    /// their X axis the one that hinges turn about and sliders move along.
    pub fn new(kind: JointKind, bodies: [Entity; 2], frames: [Pose; 2]) -> Self {
        Self(fidgets::Joint::new(kind, bodies, frames))
    }

    /// Let the two bodies touch each other.
    pub fn collide(self, collide: bool) -> Self {
        Self(self.0.collide(collide))
    }

    /// Break above a force in N or a torque in N·m.
    pub fn breaks_above(mut self, force: f32, torque: f32) -> Self {
        (self.0.break_force, self.0.break_torque) = (force, torque);
        self
    }
}

/// Sand, slime or a soft body.
///
/// The [`Transform`] tells where the points start, and doesn't follow them.
/// [`Physics::points`](crate::Physics::points) has their places. If you change
/// this component, the matter starts anew.
#[derive(Component, Clone, Debug)]
#[require(Transform)]
pub enum Matter {
    /// Balls that roll and pile up, by their centers.
    Grains(fidgets::Grains, Vec<Vec3>),
    /// A lump that flows and sticks together, by points that fill it.
    Slime(fidgets::Slime, Vec<Vec3>),
    /// A body, cloth or rope that bends and stretches.
    Soft(Box<fidgets::Soft>),
}

impl Matter {
    /// A box full of sand around the entity.
    pub fn sand(grains: fidgets::Grains, size: Vec3) -> Self {
        // A little apart, so that they don't start pressed together.
        let points = fidgets::fill_box(-0.5 * size, 0.5 * size, 2.02 * grains.radius);
        Self::Grains(grains, points)
    }

    /// A box of slime around the entity.
    pub fn slime(slime: fidgets::Slime, size: Vec3) -> Self {
        Self::Slime(slime, fidgets::fill_box(-0.5 * size, 0.5 * size, slime.spacing))
    }

    pub fn point_count(&self) -> usize {
        match self {
            Self::Grains(_, points) | Self::Slime(_, points) => points.len(),
            Self::Soft(soft) => soft.nodes.len(),
        }
    }

    pub fn soft(soft: fidgets::Soft) -> Self {
        Self::Soft(Box::new(soft))
    }
}

/// A capsule that walks, climbs steps, jumps and pushes things.
///
/// The physics writes the translation of its [`Transform`], which is the center
/// of the capsule. Its rotation is yours. Others bump into it, and events and
/// queries name its entity.
#[derive(Component, Clone, Debug)]
#[require(Transform, Motion, CharacterState)]
pub struct Character {
    pub settings: fidgets::CharacterSettings,
    /// Where to go, in m/s across the direction up.
    pub walk: Vec3,
    /// Jump with this speed in the next step, if it stands. Then it is `None`
    /// again.
    pub jump: Option<f32>,
    /// What it collides with.
    pub filter: Filter,
}

impl Default for Character {
    fn default() -> Self {
        Self::new(fidgets::CharacterSettings::default())
    }
}

impl Character {
    pub fn new(settings: fidgets::CharacterSettings) -> Self {
        Self { settings, walk: Vec3::ZERO, jump: None, filter: Filter::ALL }
    }
}

/// Matter that is on the GPU doesn't tell where its points are, which saves
/// time. A [`PhysicsMaterial`](crate::PhysicsMaterial) draws it nevertheless.
/// Add it together with the [`Matter`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Unwatched;

/// What a [`Character`] did in the last step.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterState {
    /// How far it really got, per second.
    pub velocity: Vec3,
    /// What it stands on. `None` in the air, and on slopes that are too steep.
    pub ground: Option<CharacterGround>,
}

/// What a [`Character`] stands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterGround {
    pub body: Entity,
    pub normal: Vec3,
    pub point: Vec3,
    /// How the ground moves there.
    pub velocity: Vec3,
}

/// Show the body where the last step left it, and not between the last two.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component, Default)]
pub struct NoInterpolation;

/// Where a body was after the last two steps. The physics writes it, and the
/// [`Transform`] is drawn between the two.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Motion {
    pub(crate) last: Pose,
    pub(crate) now: Pose,
    /// What the physics wrote last. Another value came from you.
    pub(crate) written: Option<Transform>,
    /// The step that it jumped before, for the drawing.
    pub(crate) jumped: u32,
    /// Somebody else wrote the transform.
    pub(crate) moved: bool,
    /// Whether a kinematic body follows its transform.
    pub(crate) led: bool,
    pub(crate) velocity: Velocity,
    pub(crate) scale: Vec3,
    pub(crate) body: Option<fidgets::BodyHandle>,
}

impl Motion {
    /// The pose after the last step.
    pub fn pose(&self) -> Pose {
        self.now
    }

    /// The pose after the step before.
    pub fn last_pose(&self) -> Pose {
        self.last
    }

    /// The pose a part of the way from the last step but one to the last.
    pub fn between(&self, part: f32) -> Pose {
        if self.last == self.now {
            return self.now;
        }
        Pose::from_parts(
            self.last.translation.lerp(self.now.translation, part),
            self.last.rotation.slerp(self.now.rotation, part),
        )
    }
}
