//! Bodies and the colliders that give them a shape.

use crate::{Error, Pose, Quat, Shape, Vec3};
use parry3d::{bounding_volume::Aabb, mass_properties::MassProperties, math::Mat3};

macro_rules! handles {
    ($($(#[$doc:meta])* $name:ident),+ $(,)?) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name {
            pub(crate) slot: u32,
            pub(crate) generation: u32,
        }

        impl $name {
            /// A number that can be stored elsewhere, such as in user data.
            pub fn to_bits(self) -> u64 {
                u64::from(self.generation) << 32 | u64::from(self.slot)
            }

            pub fn from_bits(bits: u64) -> Self {
                Self { slot: bits as u32, generation: (bits >> 32) as u32 }
            }
        }
    )+};
}

handles! {
    /// Names a body of a [`World`](crate::World), and never another one after
    /// its removal.
    BodyHandle,
    /// Names a collider.
    ColliderHandle,
    /// Names a joint.
    JointHandle,
}

/// What moves a body.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BodyKind {
    /// Forces, contacts and joints.
    #[default]
    Dynamic,
    /// Only its velocity, which nothing in the world changes. It pushes
    /// dynamic bodies.
    Kinematic,
    /// Nothing.
    Fixed,
}

/// Where a body that moves by forces is computed. Only matters in a world that
/// uses a GPU; others compute everything on the CPU.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Home {
    /// Where the world likes.
    #[default]
    Any,
    /// On the CPU, so that a game always knows where it is.
    Cpu,
    /// On the GPU. News of it take some steps.
    Gpu,
    /// On the GPU and only to be seen: the world doesn't hear of it any more,
    /// so that rays pass through it and its pose stays the first one.
    Effect,
}

/// Where a body is while the world doesn't compute it itself.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Away {
    #[default]
    No,
    /// On the GPU, which tells about it.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    Seen,
    Unseen,
}

/// Describes a body to add to a world.
#[derive(Clone, Debug)]
pub struct Body {
    pub kind: BodyKind,
    pub pose: Pose,
    /// Velocity of the center of mass, in m/s.
    pub velocity: Vec3,
    /// Turning velocity about the world's axes, in rad/s.
    pub spin: Vec3,
    /// How fast the velocity fades, per second.
    pub damping: f32,
    /// How fast the spin fades, per second.
    pub spin_damping: f32,
    pub gravity_scale: f32,
    /// World axes along which the body can't move.
    pub lock_movement: [bool; 3],
    /// World axes about which the body can't turn.
    pub lock_turning: [bool; 3],
    /// Mass in kg instead of the one that its colliders add up to.
    pub mass: Option<f32>,
    /// Whether the body may rest without being computed.
    pub can_sleep: bool,
    /// Whether fast motion is swept, so that the body can't pass through
    /// others within a step.
    pub continuous: bool,
    pub home: Home,
    /// Yours to use.
    pub user_data: u64,
}

impl Default for Body {
    fn default() -> Self {
        Self {
            kind: BodyKind::Dynamic,
            pose: Pose::IDENTITY,
            velocity: Vec3::ZERO,
            spin: Vec3::ZERO,
            damping: 0.0,
            spin_damping: 0.0,
            gravity_scale: 1.0,
            lock_movement: [false; 3],
            lock_turning: [false; 3],
            mass: None,
            can_sleep: true,
            continuous: true,
            home: Home::Any,
            user_data: 0,
        }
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

impl Body {
    pub fn dynamic() -> Self {
        Self::default()
    }

    pub fn kinematic() -> Self {
        Self { kind: BodyKind::Kinematic, ..Self::default() }
    }

    pub fn fixed() -> Self {
        Self { kind: BodyKind::Fixed, ..Self::default() }
    }

    pub fn position(mut self, position: Vec3) -> Self {
        self.pose.translation = position;
        self
    }

    pub fn rotation(mut self, rotation: Quat) -> Self {
        self.pose.rotation = rotation;
        self
    }

    setters! {
        pose: Pose, velocity: Vec3, spin: Vec3, damping: f32, spin_damping: f32,
        gravity_scale: f32, lock_movement: [bool; 3], lock_turning: [bool; 3], mass: f32,
        can_sleep: bool, continuous: bool, home: Home, user_data: u64,
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        let valid = self.pose.is_finite()
            && (self.pose.rotation.length_squared() - 1.0).abs() < 1.0e-2
            && self.velocity.is_finite()
            && self.spin.is_finite()
            && nonnegative(self.damping)
            && nonnegative(self.spin_damping)
            && self.gravity_scale.is_finite()
            && self.mass.is_none_or(|mass| mass.is_finite() && mass > 0.0);
        if valid { Ok(()) } else { Err(Error::InvalidInput("invalid body")) }
    }
}

/// Decides which colliders touch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Filter {
    /// The groups a collider belongs to.
    pub groups: u32,
    /// The groups that it touches.
    pub mask: u32,
}

impl Filter {
    pub const ALL: Self = Self { groups: 1, mask: u32::MAX };
    pub const NONE: Self = Self { groups: 0, mask: 0 };

    /// Both must accept each other.
    pub fn allows(self, other: Self) -> bool {
        self.groups & other.mask != 0 && other.groups & self.mask != 0
    }
}

impl Default for Filter {
    fn default() -> Self {
        Self::ALL
    }
}

/// Describes a collider to attach to a body.
#[derive(Clone, Debug)]
pub struct Collider {
    pub shape: Shape,
    /// Where the shape is on its body.
    pub pose: Pose,
    /// Mass per volume, in kg/m³.
    pub density: f32,
    /// The friction of two colliders is the geometric mean of theirs.
    pub friction: f32,
    /// Share of the speed that a bounce keeps. The larger of two counts.
    pub restitution: f32,
    /// Reports what overlaps it, but touches nothing.
    pub sensor: bool,
    pub filter: Filter,
    /// Report the contacts of this collider as events.
    pub events: bool,
    /// Yours to use.
    pub user_data: u64,
}

impl Collider {
    pub fn new(shape: Shape) -> Self {
        Self {
            shape,
            pose: Pose::IDENTITY,
            density: 1000.0,
            friction: 0.6,
            restitution: 0.0,
            sensor: false,
            filter: Filter::ALL,
            events: false,
            user_data: 0,
        }
    }

    setters! {
        pose: Pose, density: f32, friction: f32, restitution: f32, sensor: bool, filter: Filter,
        events: bool, user_data: u64,
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        let valid = self.pose.is_finite()
            && nonnegative(self.density)
            && nonnegative(self.friction)
            && nonnegative(self.restitution)
            && self.restitution <= 1.0;
        if valid { Ok(()) } else { Err(Error::InvalidInput("invalid collider")) }
    }
}

/// The marker of a body that is not in an island at rest.
pub(crate) const AWAKE: u32 = u32::MAX;

/// A body in the world.
#[derive(Clone, Debug)]
pub(crate) struct RigidBody {
    pub desc: Body,
    pub colliders: Vec<u32>,
    pub joints: Vec<u32>,
    pub force: Vec3,
    pub torque: Vec3,
    pub inverse_mass: f32,
    /// About the center of mass, in the body's frame.
    pub inverse_inertia: Mat3,
    pub inertia: Mat3,
    pub local_center: Vec3,
    /// Radius around the center of mass that holds all colliders, and the one
    /// that a collider holds.
    pub outer_radius: f32,
    pub inner_radius: f32,
    /// How long the body has been slow, in seconds.
    pub idle: f32,
    /// The island at rest that holds the body.
    pub island: u32,
    pub away: Away,
    /// Whether it sleeps there.
    pub away_asleep: bool,
}

impl RigidBody {
    pub fn new(desc: Body) -> Self {
        Self {
            desc,
            colliders: Vec::new(),
            joints: Vec::new(),
            force: Vec3::ZERO,
            torque: Vec3::ZERO,
            inverse_mass: 0.0,
            inverse_inertia: Mat3::ZERO,
            inertia: Mat3::ZERO,
            local_center: Vec3::ZERO,
            outer_radius: 0.0,
            inner_radius: 0.0,
            idle: 0.0,
            island: AWAKE,
            away: Away::No,
            away_asleep: false,
        }
    }

    pub fn is_dynamic(&self) -> bool {
        self.desc.kind == BodyKind::Dynamic
    }

    pub fn is_awake(&self) -> bool {
        self.island == AWAKE && self.desc.kind != BodyKind::Fixed && self.away == Away::No
    }

    pub fn center(&self) -> Vec3 {
        self.desc.pose * self.local_center
    }

    /// Inverse inertia about the world's axes.
    pub fn world_inverse_inertia(&self) -> Mat3 {
        let turn = Mat3::from_quat(self.desc.pose.rotation);
        lock(turn * self.inverse_inertia * turn.transpose(), self.desc.lock_turning)
    }

    #[cfg(feature = "gpu")]
    pub fn mass(&self) -> f32 {
        if self.inverse_mass > 0.0 { self.inverse_mass.recip() } else { 0.0 }
    }

    /// Inertia about the world's axes.
    #[cfg(feature = "gpu")]
    pub fn world_inertia(&self) -> Mat3 {
        let turn = Mat3::from_quat(self.desc.pose.rotation);
        turn * self.inertia * turn.transpose()
    }

    /// The spin that goes with another rotation, after a fast body was put back
    /// to where it hit something. A thin rod that whirls about its length must
    /// not whirl across it then: that takes a thousand times the energy.
    pub fn spin_after(&self, rotation: Quat) -> Vec3 {
        let spin = self.desc.spin;
        let energy = |rotation: Quat| {
            let own = rotation.inverse() * spin;
            own.dot(self.inertia * own)
        };
        let (now, then) = (energy(self.desc.pose.rotation), energy(rotation));
        if (then - now).abs() <= 0.01 * now {
            return spin;
        }
        rotation * (self.desc.pose.rotation.inverse() * spin)
    }

    /// Inverse mass along the world's axes.
    pub fn free_mass(&self) -> Vec3 {
        let free =
            self.desc.lock_movement.map(|locked| if locked { 0.0 } else { self.inverse_mass });
        Vec3::from_array(free)
    }

    /// Add up the colliders.
    pub fn weigh<'a>(&mut self, colliders: impl Iterator<Item = &'a ColliderState> + Clone) {
        let old_center = self.center();
        let mut mass = 0.0;
        let mut center = Vec3::ZERO;
        let parts = colliders.clone().filter(|collider| !collider.desc.sensor).map(|collider| {
            // Without a density the shape still gives the body its inertia.
            collider
                .desc
                .shape
                .mass(collider.desc.density.max(1.0e-9))
                .transform_by(&collider.desc.pose)
        });
        for part in parts.clone() {
            mass += part.mass();
            center += part.mass() * part.local_com;
        }
        self.local_center = if mass > 0.0 { center / mass } else { Vec3::ZERO };
        let mut inertia = Mat3::ZERO;
        for part in parts {
            inertia += inertia_about(&part, self.local_center);
        }
        if let Some(wanted) = self.desc.mass {
            inertia *= if mass > 0.0 { wanted / mass } else { 0.0 };
            mass = wanted;
        }
        self.outer_radius = 0.0;
        self.inner_radius = f32::INFINITY;
        for collider in colliders.filter(|collider| !collider.desc.sensor) {
            let sphere = collider.desc.shape.0.compute_bounding_sphere(&collider.desc.pose);
            self.outer_radius =
                self.outer_radius.max((sphere.center - self.local_center).length() + sphere.radius);
            self.inner_radius = self.inner_radius.min(collider.desc.shape.0.ccd_thickness());
        }
        if !self.inner_radius.is_finite() {
            self.inner_radius = 0.0;
        }
        if self.is_dynamic() {
            // A body without a shape still has to move.
            let mass = if mass > 0.0 { mass } else { 1.0 };
            self.inverse_mass = mass.recip();
            let [least, most] = moments(&inertia);
            // A needle that is hit spins up about its length beyond what a
            // step can follow.
            let missing = (most / NEEDLE - least).max(0.0);
            inertia += Mat3::from_diagonal(Vec3::splat(missing));
            let volume = inertia.determinant();
            (self.inertia, self.inverse_inertia) =
                if volume > 0.0 { (inertia, inertia.inverse()) } else { (Mat3::ZERO, Mat3::ZERO) };
        } else {
            (self.inverse_mass, self.inertia, self.inverse_inertia) = (0.0, Mat3::ZERO, Mat3::ZERO);
        }
        // The same motion, seen from the new center.
        self.desc.velocity += self.desc.spin.cross(self.center() - old_center);
    }
}

/// A body resists turning about one axis at most this many times as much as
/// about another.
const NEEDLE: f32 = 200.0;

/// The smallest and largest moment of a symmetric matrix.
fn moments(m: &Mat3) -> [f32; 2] {
    let [a, b, c] = [m.x_axis.x, m.y_axis.y, m.z_axis.z].map(f64::from);
    let [d, e, f] = [m.x_axis.y, m.y_axis.z, m.x_axis.z].map(f64::from);
    let mean = (a + b + c) / 3.0;
    let [x, y, z] = [a - mean, b - mean, c - mean];
    let size = ((x * x + y * y + z * z + 2.0 * (d * d + e * e + f * f)) / 6.0).sqrt();
    if size <= 1.0e-12 * mean {
        return [mean as f32; 2];
    }
    let volume = x * (y * z - e * e) - d * (d * z - e * f) + f * (d * e - y * f);
    let angle = (volume / (2.0 * size.powi(3))).clamp(-1.0, 1.0).acos() / 3.0;
    let most = mean + 2.0 * size * angle.cos();
    let least = mean + 2.0 * size * (angle + std::f64::consts::TAU / 3.0).cos();
    [least as f32, most as f32]
}

/// Remove turning about locked world axes from an inverse inertia.
pub(crate) fn lock(mut inverse: Mat3, axes: [bool; 3]) -> Mat3 {
    if axes == [false; 3] {
        return inverse;
    }
    // Locking an axis adds an infinite inertia about it.
    for (axis, _) in axes.into_iter().enumerate().filter(|(_, locked)| *locked) {
        let column = inverse.col(axis);
        let pivot = column[axis];
        if pivot > 0.0 {
            let along = column / pivot;
            inverse -= Mat3::from_cols(column * along.x, column * along.y, column * along.z);
        }
    }
    let keep = Vec3::from_array(axes.map(|locked| if locked { 0.0 } else { 1.0 }));
    Mat3::from_diagonal(keep) * inverse * Mat3::from_diagonal(keep)
}

fn inertia_about(part: &MassProperties, center: Vec3) -> Mat3 {
    let arm = part.local_com - center;
    let outer = Mat3::from_cols(arm * arm.x, arm * arm.y, arm * arm.z);
    part.reconstruct_inertia_matrix()
        + (Mat3::from_diagonal(Vec3::splat(arm.length_squared())) - outer) * part.mass()
}

/// A collider in the world.
#[derive(Clone, Debug)]
pub(crate) struct ColliderState {
    pub desc: Collider,
    pub body: u32,
    /// Where the shape is in the world.
    pub pose: Pose,
    /// The enlarged box in the search tree.
    pub bounds: Aabb,
    /// Contacts whose boxes overlap this one's.
    pub contacts: Vec<u32>,
}
