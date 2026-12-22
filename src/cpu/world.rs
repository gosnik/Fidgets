//! One world of rigid bodies, soft bodies, grains and material points, ported
//! from `physics_engine/world.cpp`, `world_step.cpp` and `mpm_world.cpp`.

use std::{
    collections::{BTreeSet, HashSet, VecDeque},
    sync::Arc,
    time::Duration,
};

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(super) use std::time::Instant;
// The clock of the standard library panics in browsers.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(super) use web_time::Instant;

use super::{
    activity::{Activity, Rules},
    avbd::{
        find_force, Bodies, Force, ForceKind, Gear, Joint, Manifold, Mount, Rigid, RigidStep,
        Spring, Tuning, COLLISION_MARGIN,
    },
    bvh::{Bounds, BoundsTree, Neighbors, Sphere},
    collide::{collide, separating_axis, Obb},
    domains::{Attachment, SurfaceContact},
    grains::{Grain, Grains, Partner, Surroundings},
    math::{finite, normalize, rotate, turned, Quat, Vec3},
    mpm::{exchange, surface_distance, Obstacle},
    rotation::inverse_inertia_multiply,
    BodyId, CollisionFilter, ConstraintId, Fault, GrainContactState, GrainDesc, GrainId,
    GrainLimits, GrainMaterial, GrainState, GrainStatistics, GrainTarget, MeshId, Motion, MpmBody,
    MpmGrid, MpmId, MpmPoint, Shape, Slots, SoftBody, SoftBodyDesc, StepFailure,
};
use crate::Error;

/// Farthest coordinate of targets and anchors.
pub(super) const EXTENT: f32 = 1024.0;
const MAX_TARGETS: usize = 131_072;
const MAX_MATERIAL_VISITS: usize = 1_048_576;
const MAX_MATERIAL_CONTACTS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldConfig {
    pub timestep: f64,
    /// Most steps that one `advance` call may take.
    pub max_substeps: u32,
    pub gravity: f32,
    pub iterations: u32,
    /// Exponential velocity decay per second.
    pub damping: f32,
    /// A rejected step is retried with up to 2^n smaller substeps. At most 8.
    pub max_step_halvings: u32,
    /// Largest accepted gap between coupled solvers in meters. Zero accepts any.
    pub max_interface_residual: f32,
    pub grains: GrainLimits,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            timestep: 1.0 / 120.0,
            max_substeps: 12,
            gravity: -4.0,
            iterations: 12,
            damping: 0.15,
            max_step_halvings: 3,
            max_interface_residual: 0.0,
            grains: GrainLimits::default(),
        }
    }
}

impl WorldConfig {
    pub fn validate(&self) -> Result<(), Error> {
        self.grains.validate()?;
        let smallest = (self.timestep / f64::from(1u32 << self.max_step_halvings.min(8))) as f32;
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        if self.timestep > 0.0
            && (self.timestep as f32).is_finite()
            && smallest * smallest > 0.0
            && self.max_substeps > 0
            && self.gravity.is_finite()
            && self.iterations > 0
            && nonnegative(self.damping)
            && self.max_step_halvings <= 8
            && nonnegative(self.max_interface_residual)
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid world configuration"))
        }
    }
}

/// How the CPU runs a world. None of this belongs to the physical scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuPolicy {
    /// Fill the timings of [`CpuProfile`]. Needs a clock, which
    /// `wasm32-unknown-unknown` lacks.
    pub profiling: bool,
    /// Skip resting islands. Only worlds of rigid bodies sleep.
    pub sleeping: bool,
    /// Stop iterating once rigid constraints hold.
    pub adaptive_iterations: bool,
    /// Start with smaller substeps when the velocities already need them.
    pub preflight: bool,
    pub minimum_iterations: u32,
    /// Iterations in a row that must hold.
    pub converged_iterations: u32,
    pub linear_tolerance: f32,
    pub angular_tolerance: f32,
    /// Slower islands fall asleep after the delay, in m/s, rad/s and seconds.
    pub sleep_linear_velocity: f32,
    pub sleep_angular_velocity: f32,
    pub sleep_delay: f32,
}

impl Default for CpuPolicy {
    fn default() -> Self {
        Self {
            profiling: false,
            sleeping: false,
            adaptive_iterations: false,
            preflight: true,
            minimum_iterations: 4,
            converged_iterations: 2,
            linear_tolerance: 1.0e-5,
            angular_tolerance: 1.0e-5,
            sleep_linear_velocity: 0.01,
            sleep_angular_velocity: 0.01,
            sleep_delay: 0.5,
        }
    }
}

impl CpuPolicy {
    pub fn validate(&self) -> Result<(), Error> {
        let nonnegative = |value: f32| value.is_finite() && value >= 0.0;
        if (1..=40).contains(&self.minimum_iterations)
            && (1..=40).contains(&self.converged_iterations)
            && nonnegative(self.linear_tolerance)
            && nonnegative(self.angular_tolerance)
            && nonnegative(self.sleep_linear_velocity)
            && nonnegative(self.sleep_angular_velocity)
            && nonnegative(self.sleep_delay)
            && self.sleep_delay > 0.0
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid CPU policy"))
        }
    }
}

/// Work of the last step, over all attempts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuProfile {
    pub total: Duration,
    /// Saving the state for a possible retry.
    pub checkpoint: Duration,
    /// Rigid collision detection and warm starting.
    pub collision: Duration,
    /// Rigid iterations.
    pub solve: Duration,
    /// Everything else, which is soft bodies, grains, material and coupling.
    pub domains: Duration,
    pub bodies: usize,
    pub awake_bodies: usize,
    pub forces: usize,
    pub contacts: usize,
    pub iterations: u32,
    pub preflight_level: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyDesc {
    pub motion: Motion,
    pub shape: Shape,
    /// Full widths. A sphere needs its diameter on every axis.
    pub size: Vec3,
    pub density: f32,
    pub friction: f32,
    pub position: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub rotation: Quat,
    pub filter: CollisionFilter,
}

impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            motion: Motion::Dynamic,
            shape: Shape::Box,
            size: Vec3::ONE,
            density: 1.0,
            friction: 0.6,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            filter: CollisionFilter::default(),
        }
    }
}

impl BodyDesc {
    pub fn validate(&self) -> Result<(), Error> {
        let invalid = |message| Err(Error::InvalidInput(message));
        let norm = self.rotation.length_squared();
        let dynamic = self.motion == Motion::Dynamic;
        if !finite(self.size)
            || self.size.min_element() <= 0.0
            || !(self.density.is_finite() && self.density >= 0.0)
            || (dynamic && self.density == 0.0)
            || !(self.friction.is_finite() && self.friction >= 0.0)
            || ![self.position, self.velocity, self.angular_velocity].into_iter().all(finite)
            || !(norm.is_finite() && norm >= 1e-12)
        {
            return invalid("invalid rigid body");
        }
        if self.shape == Shape::Sphere && self.size != Vec3::splat(self.size.x) {
            return invalid("a sphere needs three equal diameters");
        }
        if dynamic {
            let fill = if self.shape == Shape::Sphere { 0.523_598_8 } else { 1.0 };
            let mass = fill * self.size.x * self.size.y * self.size.z * self.density;
            let [low, high] = [self.size.min_element(), self.size.max_element()];
            if !(mass > 0.0 && (high * high * mass).is_finite() && low * low * mass / 12.0 > 0.0) {
                return invalid("rigid mass or inertia is out of range");
            }
        }
        if self.motion == Motion::Fixed
            && (self.velocity != Vec3::ZERO || self.angular_velocity != Vec3::ZERO)
        {
            return invalid("fixed bodies cannot move, use kinematic motion");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub rotation: Quat,
    /// Zero for fixed and kinematic bodies.
    pub mass: f32,
    pub inertia: Vec3,
}

/// Holds two anchors together. Two zero stiffnesses only stop the bodies from
/// colliding with each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointDesc {
    /// `None` anchors to the world.
    pub a: Option<BodyId>,
    pub b: BodyId,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    /// Infinite stiffness makes a hard constraint.
    pub linear_stiffness: f32,
    pub angular_stiffness: f32,
}

impl JointDesc {
    /// A ball joint.
    pub fn new(a: Option<BodyId>, b: BodyId, anchor_a: Vec3, anchor_b: Vec3) -> Self {
        Self { a, b, anchor_a, anchor_b, linear_stiffness: f32::INFINITY, angular_stiffness: 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringDesc {
    /// `None` anchors to the world.
    pub a: Option<BodyId>,
    pub b: BodyId,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub stiffness: f32,
    /// `None` measures the length now.
    pub rest_length: Option<f32>,
}

/// Pulls a soft body node with a spring in N/m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshNodeTarget {
    pub mesh: MeshId,
    pub node: u32,
    pub position: Vec3,
    pub stiffness: f32,
}

/// Pulls a material point with critically damped motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmTarget {
    pub material: MpmId,
    pub point: u32,
    pub position: Vec3,
    pub frequency: f32,
    pub max_acceleration: f32,
}

impl MpmTarget {
    pub fn new(material: MpmId, point: u32, position: Vec3) -> Self {
        Self { material, point, position, frequency: 8.0, max_acceleration: 10.0 }
    }
}

/// Whether an impulse acts at a world point or at one that moves with the body.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PointSpace {
    #[default]
    World,
    Local,
}

/// An impulse at the start of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpulseCommand {
    pub body: BodyId,
    pub impulse: Vec3,
    pub point: Vec3,
    pub step: u64,
    pub space: PointSpace,
}

/// A new velocity of a kinematic body from a step on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KinematicCommand {
    pub body: BodyId,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub step: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StepReport {
    pub attempts: u32,
    pub attempted_substeps: u32,
    pub committed_substeps: u32,
    /// Halvings of the last attempt.
    pub subdivision_level: u32,
    pub accepted: bool,
    pub last_rejection: Option<StepFailure>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdvanceResult {
    pub steps: u32,
    pub simulated_time: f64,
    pub pending_time: f64,
}

/// A contact of a rigid body and a soft surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceContactState {
    /// Stays the same while the contact lasts.
    pub id: u64,
    pub body: BodyId,
    pub mesh: MeshId,
    /// The nodes of the touched vertex, edge or face in ascending order.
    pub feature: [Option<u32>; 3],
    /// Tells the two sides of a face apart.
    pub side: u32,
    /// Substeps so far.
    pub age: u64,
    pub point: Vec3,
    /// Points to the rigid body.
    pub normal: Vec3,
    /// Friction on the rigid body.
    pub tangential_force: Vec3,
    pub normal_force: f32,
    pub active: bool,
    /// Bits of the touched box faces.
    pub rigid_feature: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CollisionStatistics {
    pub bodies: usize,
    /// Rigid pairs whose bounds overlap.
    pub candidates: usize,
    pub surface_triangles: usize,
    pub surface_candidates: usize,
    /// Contacts that kept their force from the substep before.
    pub warm_started_contacts: usize,
    /// Contacts found by sweeping fast spheres.
    pub swept_contacts: usize,
}

/// Agreement of the rigid and the soft solver in the last substep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingStatus {
    /// Largest interface gap in meters.
    pub error: f32,
    /// Largest interface motion in the last iteration.
    pub update_error: f32,
    pub iterations: u32,
    pub converged: bool,
}

/// Objects that influence each other. Fixed ones do not join groups.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InteractionGroup {
    pub bodies: Vec<BodyId>,
    pub meshes: Vec<MeshId>,
    pub grains: Vec<GrainId>,
    pub materials: Vec<MpmId>,
    pub boundary_bodies: Vec<BodyId>,
    pub boundary_meshes: Vec<MeshId>,
    /// Something ties the group to a fixed point.
    pub world_anchor: bool,
}

/// Contact of a material grid node with a body or a grain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpmBoundaryContact {
    pub material: MpmId,
    /// Exactly one of `body` and `grain` is set.
    pub body: Option<BodyId>,
    pub grain: Option<GrainId>,
    pub node: u32,
    pub point: Vec3,
    pub normal: Vec3,
    pub grid_impulse: Vec3,
    pub solid_angular_impulse: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MpmBoundaryStatistics {
    pub visits: usize,
    pub timestep: f32,
    pub dissipation: f64,
    pub boundary_work: f64,
}

/// Everything a rejected step restores, except material points.
#[derive(Clone, Debug, Default)]
pub(super) struct State {
    pub bodies: Bodies,
    /// In order of creation.
    pub forces: Vec<Force>,
    pub next_force: u64,
    /// Ids of the forces that users made.
    pub constraints: Slots<u64>,
    pub meshes: Slots<SoftBody>,
    pub attachments: Vec<Attachment>,
    pub surface_contacts: Vec<SurfaceContact>,
    pub next_contact: u64,
    pub grains: Grains,
    pub mpm_contacts: Vec<MpmBoundaryContact>,
    pub mpm_statistics: MpmBoundaryStatistics,
    pub coupling: CouplingStatus,
    pub statistics: CollisionStatistics,
    pub activity: Activity,
    pub step: u64,
    pub impulses: VecDeque<ImpulseCommand>,
    pub velocities: VecDeque<KinematicCommand>,
    pub rejected_commands: u64,
}

impl Default for CouplingStatus {
    fn default() -> Self {
        Self { error: 0.0, update_error: 0.0, iterations: 0, converged: true }
    }
}

impl State {
    pub fn add_force(&mut self, a: Option<u32>, b: u32, kind: ForceKind) -> u64 {
        self.next_force += 1;
        let id = self.next_force;
        self.forces.push(Force { id, a, b, kind });
        id
    }

    fn remove_force(&mut self, id: u64) {
        if let Some(index) = find_force(&self.forces, id) {
            self.forces.remove(index);
        }
    }
}

/// CPU world that couples every kind of body. A step either completes or
/// leaves the world unchanged.
pub struct PhysicsWorld {
    pub(super) config: WorldConfig,
    pub(super) policy: CpuPolicy,
    pub(super) profile: CpuProfile,
    identity: u32,
    pub(super) state: State,
    pub(super) materials: Slots<MpmBody>,
    pub(super) node_targets: Vec<MeshNodeTarget>,
    mpm_targets: Vec<MpmTarget>,
    pub(super) coupling_iterations: u32,
    pub(super) coupling_tolerance: f32,
    pub(super) surface_warm_starting: bool,
    neighbors: Neighbors,
    pub(super) surface_trees: Vec<BoundsTree>,
    impulse_log: Vec<ImpulseCommand>,
    pending: f64,
    report: StepReport,
}

fn within_extent(v: Vec3) -> bool {
    finite(v) && v.abs().max_element() <= EXTENT
}

fn has_duplicates<T: Ord>(keys: impl Iterator<Item = T>) -> bool {
    let mut seen = BTreeSet::new();
    !keys.into_iter().all(|key| seen.insert(key))
}

const STALE: Error = Error::InvalidInput("the handle is stale or from another world");

impl PhysicsWorld {
    pub fn new(config: WorldConfig) -> Result<Self, Error> {
        config.validate()?;
        Ok(Self {
            config,
            policy: CpuPolicy::default(),
            profile: CpuProfile::default(),
            identity: super::next_world_id(),
            state: State::default(),
            materials: Slots::default(),
            node_targets: Vec::new(),
            mpm_targets: Vec::new(),
            coupling_iterations: 32,
            coupling_tolerance: 1.0e-6,
            surface_warm_starting: true,
            neighbors: Neighbors::default(),
            surface_trees: Vec::new(),
            impulse_log: Vec::new(),
            pending: 0.0,
            report: StepReport::default(),
        })
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn policy(&self) -> &CpuPolicy {
        &self.policy
    }

    pub fn set_policy(&mut self, policy: CpuPolicy) -> Result<(), Error> {
        policy.validate()?;
        if self.policy != policy {
            self.state.activity = Activity::default();
        }
        self.policy = policy;
        Ok(())
    }

    pub fn profile(&self) -> &CpuProfile {
        &self.profile
    }

    pub fn set_damping(&mut self, damping: f32) -> Result<(), Error> {
        let config = WorldConfig { damping, ..self.config };
        config.validate()?;
        if self.config != config {
            self.state.activity = Activity::default();
        }
        self.config = config;
        Ok(())
    }

    /// Set the iterations of the rigid solver, 1 to the most a world allows.
    pub fn set_iterations(&mut self, iterations: u32) -> Result<(), Error> {
        let config = WorldConfig { iterations, ..self.config };
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Budget of the exchange between rigid and soft solvers, 1 to 256. A zero
    /// tolerance always spends all of it.
    pub fn set_coupling_iterations(
        &mut self,
        iterations: u32,
        tolerance: f32,
    ) -> Result<(), Error> {
        if !(1..=256).contains(&iterations) || !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(Error::InvalidInput("invalid coupling iterations or tolerance"));
        }
        self.coupling_iterations = iterations;
        self.coupling_tolerance = tolerance;
        Ok(())
    }

    /// Reuse contact forces of the substep before. On by default.
    pub fn set_surface_warm_starting(&mut self, enabled: bool) {
        self.surface_warm_starting = enabled;
    }

    pub fn coupling(&self) -> CouplingStatus {
        self.state.coupling
    }

    pub fn collision_statistics(&self) -> CollisionStatistics {
        self.state.statistics
    }

    // Rigid bodies.

    pub fn create_body(&mut self, desc: &BodyDesc) -> Result<BodyId, Error> {
        desc.validate()?;
        let density = if desc.motion == Motion::Dynamic { desc.density } else { 0.0 };
        let mut body = Rigid::new(desc.shape, desc.size, density, desc.friction);
        body.position = desc.position;
        body.rotation = normalize(desc.rotation);
        body.velocity = desc.velocity;
        body.previous_velocity = desc.velocity;
        body.spin = desc.angular_velocity;
        body.motion = desc.motion;
        body.filter = desc.filter;
        body.rest();
        let slot = self.state.bodies.slots.insert(body);
        self.state.bodies.order.push(slot);
        Ok(self.body_id(slot))
    }

    pub(super) fn body_id(&self, slot: u32) -> BodyId {
        let generation = self.state.bodies.slots.generation(slot);
        BodyId { world: self.identity, slot, generation }
    }

    fn mesh_id(&self, slot: u32) -> MeshId {
        MeshId { world: self.identity, slot, generation: self.state.meshes.generation(slot) }
    }

    fn grain_id(&self, slot: u32) -> GrainId {
        GrainId { world: self.identity, slot, generation: self.state.grains.slots.generation(slot) }
    }

    fn material_id(&self, slot: u32) -> MpmId {
        MpmId { world: self.identity, slot, generation: self.materials.generation(slot) }
    }

    pub(super) fn rigid(&self, id: BodyId) -> Option<&Rigid> {
        let body = self.state.bodies.slots.get(id.slot)?;
        (self.body_id(id.slot) == id).then_some(body)
    }

    /// State of a body, or `None` once it was removed.
    pub fn body(&self, id: BodyId) -> Option<BodyState> {
        self.rigid(id).map(|body| BodyState {
            position: body.position,
            velocity: body.velocity,
            angular_velocity: body.spin,
            rotation: body.rotation,
            mass: body.mass,
            inertia: body.moment,
        })
    }

    /// The description that would create a body in its present state. The
    /// density of fixed and kinematic bodies reads as zero.
    pub fn body_description(&self, id: BodyId) -> Option<BodyDesc> {
        self.rigid(id).map(|body| {
            let fill = if body.shape == Shape::Sphere { std::f32::consts::FRAC_PI_6 } else { 1.0 };
            BodyDesc {
                motion: body.motion,
                shape: body.shape,
                size: body.size,
                density: body.mass / (fill * body.size.x * body.size.y * body.size.z),
                friction: body.friction,
                position: body.position,
                velocity: body.velocity,
                angular_velocity: body.spin,
                rotation: body.rotation,
                filter: body.filter,
            }
        })
    }

    pub fn bodies(&self) -> Vec<BodyId> {
        self.state.bodies.slots.iter().map(|(slot, _)| self.body_id(slot)).collect()
    }

    /// Remove a body with everything attached to it.
    pub fn remove_body(&mut self, id: BodyId) -> bool {
        if self.rigid(id).is_none() {
            return false;
        }
        let State { forces, constraints, bodies, surface_contacts, attachments, .. } =
            &mut self.state;
        surface_contacts.retain(|contact| contact.body != id.slot);
        let removed: Vec<_> = constraints
            .iter()
            .filter(|(_, force)| {
                find_force(forces, **force).is_some_and(|index| forces[index].touches(id.slot))
            })
            .map(|(slot, _)| slot)
            .collect();
        for slot in removed {
            constraints.remove(slot);
        }
        forces.retain(|force| !force.touches(id.slot));
        attachments.retain(|attachment| find_force(forces, attachment.force).is_some());
        bodies.slots.remove(id.slot);
        bodies.order.retain(|slot| *slot != id.slot);
        self.prune();
        true
    }

    /// Set how strongly a body rubs against others from the next step on.
    pub fn set_body_friction(&mut self, id: BodyId, friction: f32) -> Result<(), Error> {
        if !(friction.is_finite() && friction >= 0.0) {
            return Err(Error::InvalidInput("invalid friction"));
        }
        self.rigid(id).ok_or(STALE)?;
        let body = self.state.bodies.get_mut(id.slot);
        if body.friction != friction {
            body.friction = friction;
            self.state.activity = Activity::default();
        }
        Ok(())
    }

    /// Move a body at once, with new velocities. Everything attached to it
    /// stays attached.
    pub fn set_body_state(
        &mut self,
        id: BodyId,
        [position, velocity, angular_velocity]: [Vec3; 3],
        rotation: Quat,
    ) -> Result<(), Error> {
        let body = self.rigid(id).ok_or(STALE)?;
        let moves = velocity != Vec3::ZERO || angular_velocity != Vec3::ZERO;
        if (body.motion == Motion::Fixed && moves)
            || !within_extent(position)
            || !finite(velocity)
            || !finite(angular_velocity)
            || !(rotation.is_finite() && rotation.length_squared() > 1.0e-12)
        {
            return Err(Error::InvalidInput("invalid body state"));
        }
        let body = self.state.bodies.get_mut(id.slot);
        if body.rotation != rotation {
            body.rotation = normalize(rotation);
        }
        body.position = position;
        body.velocity = velocity;
        body.spin = angular_velocity;
        self.state.activity = Activity::default();
        Ok(())
    }

    pub fn body_filter(&self, id: BodyId) -> Option<CollisionFilter> {
        self.rigid(id).map(|body| body.filter)
    }

    /// Change what a body collides with and drop contacts it no longer allows.
    pub fn set_body_filter(&mut self, id: BodyId, filter: CollisionFilter) -> Result<(), Error> {
        self.rigid(id).ok_or(STALE)?;
        self.state.bodies.get_mut(id.slot).filter = filter;
        self.state.activity = Activity::default();
        self.prune();
        Ok(())
    }

    // Soft bodies.

    /// Soft bodies cannot share a world with material points.
    pub fn create_mesh(&mut self, description: SoftBodyDesc) -> Result<MeshId, Error> {
        if self.materials.count() > 0 {
            return Err(Error::InvalidInput("soft bodies and material points cannot interact"));
        }
        let slot = self.state.meshes.insert(SoftBody::new(description)?);
        self.surface_trees.resize_with(self.state.meshes.len(), BoundsTree::default);
        Ok(self.mesh_id(slot))
    }

    pub fn mesh(&self, id: MeshId) -> Option<&SoftBody> {
        let mesh = self.state.meshes.get(id.slot)?;
        (self.mesh_id(id.slot) == id).then_some(mesh)
    }

    pub fn meshes(&self) -> Vec<MeshId> {
        self.state.meshes.iter().map(|(slot, _)| self.mesh_id(slot)).collect()
    }

    /// Remove a soft body with its attachments and targets.
    pub fn remove_mesh(&mut self, id: MeshId) -> bool {
        if self.mesh(id).is_none() {
            return false;
        }
        let state = &mut self.state;
        let contacts = std::mem::take(&mut state.surface_contacts);
        let (gone, kept) = contacts.into_iter().partition(|contact| contact.mesh == id.slot);
        state.surface_contacts = kept;
        for contact in Vec::<SurfaceContact>::from(gone) {
            state.remove_force(contact.force);
        }
        let attached = |attachment: &&Attachment| attachment.mesh == id.slot;
        let forces: Vec<_> = state.attachments.iter().filter(attached).map(|a| a.force).collect();
        for force in forces {
            let slot = state.constraints.iter().find(|(_, id)| **id == force).map(|(slot, _)| slot);
            if let Some(slot) = slot {
                state.constraints.remove(slot);
            }
            state.remove_force(force);
        }
        state.meshes.remove(id.slot);
        self.node_targets.retain(|target| target.mesh != id);
        self.prune();
        true
    }

    pub fn mesh_filter(&self, id: MeshId) -> Option<CollisionFilter> {
        self.mesh(id).map(|mesh| mesh.description.filter)
    }

    pub fn set_mesh_filter(&mut self, id: MeshId, filter: CollisionFilter) -> Result<(), Error> {
        self.mesh(id).ok_or(STALE)?;
        if let Some(mesh) = self.state.meshes.get_mut(id.slot) {
            Arc::make_mut(&mut mesh.description).filter = filter;
        }
        self.prune();
        Ok(())
    }

    /// Fasten a movable node to a point of a body.
    pub fn attach(
        &mut self,
        mesh: MeshId,
        node: u32,
        body: BodyId,
        local_anchor: Vec3,
    ) -> Result<ConstraintId, Error> {
        let domain = self.mesh(mesh).ok_or(STALE)?;
        let rigid = self.rigid(body).ok_or(STALE)?;
        let state = domain.nodes.get(node as usize).filter(|node| node.inverse_mass > 0.0);
        let (Some(state), true) = (state, finite(local_anchor)) else {
            return Err(Error::InvalidInput("attachments need a movable node and finite anchor"));
        };
        let dt = self.config.timestep as f32;
        let penalty = Attachment::penalty(state.inverse_mass, rigid.mass, dt)?;
        let anchors = [rigid.to_world(local_anchor), local_anchor];
        let joint = Joint::new(anchors, [penalty, 0.0], None, rigid);
        let id = self.add_constraint(None, body.slot, ForceKind::Attachment(joint));
        let force = self.state.next_force;
        self.state.attachments.push(Attachment {
            force,
            mesh: mesh.slot,
            node,
            dual: Vec3::ZERO,
            penalty,
        });
        Ok(id)
    }

    /// Replace the springs that pull soft body nodes.
    pub fn set_node_targets(&mut self, targets: &[MeshNodeTarget]) -> Result<(), Error> {
        let valid = |target: &MeshNodeTarget| {
            self.mesh(target.mesh)
                .and_then(|mesh| mesh.nodes.get(target.node as usize))
                .is_some_and(|node| node.inverse_mass > 0.0)
                && within_extent(target.position)
                && (0.0..=1.0e10).contains(&target.stiffness)
        };
        if targets.len() > MAX_TARGETS
            || !targets.iter().all(valid)
            || has_duplicates(targets.iter().map(|target| (target.mesh, target.node)))
        {
            return Err(Error::InvalidInput("invalid or repeated node target"));
        }
        self.node_targets = targets.to_vec();
        Ok(())
    }

    pub fn surface_contacts(&self) -> Vec<SurfaceContactState> {
        self.state
            .surface_contacts
            .iter()
            .map(|contact| {
                let index = find_force(&self.state.forces, contact.force);
                let Some(ForceKind::Surface(force)) =
                    index.map(|index| &self.state.forces[index].kind)
                else {
                    unreachable!("surface contacts own a surface force")
                };
                SurfaceContactState {
                    id: contact.id,
                    body: self.body_id(contact.body),
                    mesh: self.mesh_id(contact.mesh),
                    feature: contact.feature.map(|node| (node != u32::MAX).then_some(node)),
                    side: contact.side,
                    age: contact.age,
                    point: force.surface,
                    normal: force.normal,
                    tangential_force: force.tangent_dual * -force.penalty,
                    normal_force: -force.dual * force.penalty,
                    active: force.dual < 0.0,
                    rigid_feature: contact.rigid_feature,
                }
            })
            .collect()
    }

    // Grains.

    pub fn create_grain(&mut self, desc: &GrainDesc) -> Result<GrainId, Error> {
        if self.materials.iter().any(|(_, material)| desc.radius < material.grid().spacing) {
            return Err(Error::InvalidInput("grains must be at least as large as a material cell"));
        }
        let state = desc.state()?;
        let slots = &mut self.state.grains.slots;
        let slot = slots.insert(Grain { state, material: desc.material, filter: desc.filter });
        if slot >= self.config.grains.grains {
            slots.remove(slot);
            return Err(Error::InvalidInput("too many grains"));
        }
        Ok(self.grain_id(slot))
    }

    fn grain_entry(&self, id: GrainId) -> Option<&Grain> {
        let grain = self.state.grains.slots.get(id.slot)?;
        (self.grain_id(id.slot) == id).then_some(grain)
    }

    pub fn grain(&self, id: GrainId) -> Option<GrainState> {
        self.grain_entry(id).map(|grain| grain.state)
    }

    pub fn grain_material(&self, id: GrainId) -> Option<GrainMaterial> {
        self.grain_entry(id).map(|grain| grain.material)
    }

    pub fn grains(&self) -> Vec<GrainId> {
        self.state.grains.slots.iter().map(|(slot, _)| self.grain_id(slot)).collect()
    }

    pub fn remove_grain(&mut self, id: GrainId) -> bool {
        if self.grain_entry(id).is_none() {
            return false;
        }
        self.state.grains.targets.retain(|target| target.grain != id);
        self.state.grains.slots.remove(id.slot);
        self.prune();
        true
    }

    pub fn grain_filter(&self, id: GrainId) -> Option<CollisionFilter> {
        self.grain_entry(id).map(|grain| grain.filter)
    }

    pub fn set_grain_filter(&mut self, id: GrainId, filter: CollisionFilter) -> Result<(), Error> {
        self.grain_entry(id).ok_or(STALE)?;
        if let Some(grain) = self.state.grains.slots.get_mut(id.slot) {
            grain.filter = filter;
        }
        self.prune();
        Ok(())
    }

    /// Replace the springs that pull grains.
    pub fn set_grain_targets(&mut self, targets: &[GrainTarget]) -> Result<(), Error> {
        let coefficient = |value: f32| (0.0..=1.0e10).contains(&value);
        let valid = |target: &GrainTarget| {
            self.grain(target.grain)
                .is_some_and(|grain| target.local_anchor.length() <= grain.radius * 1.00001)
                && within_extent(target.position)
                && coefficient(target.stiffness)
                && coefficient(target.damping)
        };
        if !targets.iter().all(valid) || has_duplicates(targets.iter().map(|target| target.grain)) {
            return Err(Error::InvalidInput("invalid or repeated grain target"));
        }
        self.state.grains.targets = targets.to_vec();
        Ok(())
    }

    pub fn grain_contacts(&self) -> Vec<GrainContactState> {
        let contacts = &self.state.grains.contacts;
        contacts.iter().map(|contact| contact.report(self.grain_id(contact.key.grain[0]))).collect()
    }

    pub fn grain_statistics(&self) -> GrainStatistics {
        self.state.grains.statistics
    }

    // Material points.

    /// Material points cannot share a world with soft bodies.
    pub fn create_mpm(&mut self, grid: MpmGrid, points: Vec<MpmPoint>) -> Result<MpmId, Error> {
        if self.state.meshes.count() > 0 {
            return Err(Error::InvalidInput("soft bodies and material points cannot interact"));
        }
        let small = |(_, grain): (u32, &Grain)| grain.state.radius < grid.spacing;
        if self.state.grains.slots.iter().any(small) {
            return Err(Error::InvalidInput("grains must be at least as large as a material cell"));
        }
        let slot = self.materials.insert(MpmBody::new(grid, points)?);
        Ok(self.material_id(slot))
    }

    pub fn mpm(&self, id: MpmId) -> Option<&MpmBody> {
        let material = self.materials.get(id.slot)?;
        (self.material_id(id.slot) == id).then_some(material)
    }

    pub fn mpm_bodies(&self) -> Vec<MpmId> {
        self.materials.iter().map(|(slot, _)| self.material_id(slot)).collect()
    }

    pub fn remove_mpm(&mut self, id: MpmId) -> bool {
        if self.mpm(id).is_none() {
            return false;
        }
        self.mpm_targets.retain(|target| target.material != id);
        self.materials.remove(id.slot);
        self.prune();
        true
    }

    /// Replace the pulls on material points.
    pub fn set_mpm_targets(&mut self, targets: &[MpmTarget]) -> Result<(), Error> {
        let bounded = |value: f32| value > 0.0 && value <= 100.0;
        let valid = |target: &MpmTarget| {
            self.mpm(target.material).is_some_and(|m| (target.point as usize) < m.points.len())
                && within_extent(target.position)
                && bounded(target.frequency)
                && bounded(target.max_acceleration)
        };
        if targets.len() > MAX_TARGETS
            || !targets.iter().all(valid)
            || has_duplicates(targets.iter().map(|target| (target.material, target.point)))
        {
            return Err(Error::InvalidInput("invalid or repeated material target"));
        }
        self.mpm_targets = targets.to_vec();
        Ok(())
    }

    pub fn mpm_contacts(&self) -> &[MpmBoundaryContact] {
        &self.state.mpm_contacts
    }

    pub fn mpm_statistics(&self) -> MpmBoundaryStatistics {
        self.state.mpm_statistics
    }

    // Constraints.

    fn add_constraint(&mut self, a: Option<u32>, b: u32, kind: ForceKind) -> ConstraintId {
        let force = self.state.add_force(a, b, kind);
        let slot = self.state.constraints.insert(force);
        let generation = self.state.constraints.generation(slot);
        ConstraintId { world: self.identity, slot, generation }
    }

    /// The bodies of a constraint, if they are live and distinct.
    fn ends(&self, a: Option<BodyId>, b: BodyId) -> Result<(Option<&Rigid>, &Rigid), Error> {
        if a == Some(b) {
            return Err(Error::InvalidInput("a constraint needs two different bodies"));
        }
        let a = a.map(|a| self.rigid(a).ok_or(STALE)).transpose()?;
        Ok((a, self.rigid(b).ok_or(STALE)?))
    }

    pub fn create_joint(&mut self, desc: &JointDesc) -> Result<ConstraintId, Error> {
        let (a, b) = self.ends(desc.a, desc.b)?;
        let stiffness = [desc.linear_stiffness, desc.angular_stiffness];
        // This also refuses NaN.
        if !finite(desc.anchor_a)
            || !finite(desc.anchor_b)
            || !stiffness.iter().all(|stiffness| *stiffness >= 0.0)
        {
            return Err(Error::InvalidInput("invalid joint"));
        }
        let joint = Joint::new([desc.anchor_a, desc.anchor_b], stiffness, a, b);
        Ok(self.add_constraint(desc.a.map(|a| a.slot), desc.b.slot, ForceKind::Joint(joint)))
    }

    fn spring(&self, desc: &SpringDesc) -> Result<Spring, Error> {
        let (a, b) = self.ends(desc.a, desc.b)?;
        if !finite(desc.anchor_a)
            || !finite(desc.anchor_b)
            || !(desc.stiffness.is_finite() && desc.stiffness > 0.0)
            || !desc.rest_length.is_none_or(|rest| rest.is_finite() && rest >= 0.0)
        {
            return Err(Error::InvalidInput("invalid spring"));
        }
        let start = a.map_or(desc.anchor_a, |a| a.to_world(desc.anchor_a));
        let length = (start - b.to_world(desc.anchor_b)).length();
        Ok(Spring {
            anchors: [desc.anchor_a, desc.anchor_b],
            rest: desc.rest_length.unwrap_or(length),
            stiffness: desc.stiffness,
        })
    }

    pub fn create_spring(&mut self, desc: &SpringDesc) -> Result<ConstraintId, Error> {
        let spring = self.spring(desc)?;
        Ok(self.add_constraint(desc.a.map(|a| a.slot), desc.b.slot, ForceKind::Spring(spring)))
    }

    /// A coil on a fixed base that also resists shear and damps the platform.
    pub fn create_mounted_spring(
        &mut self,
        desc: &SpringDesc,
        shear: f32,
        damping: f32,
    ) -> Result<ConstraintId, Error> {
        let spring = self.spring(desc)?;
        let (base, platform) = self.ends(desc.a, desc.b)?;
        let base = base
            .filter(|base| base.motion == Motion::Fixed)
            .ok_or(Error::InvalidInput("a mounted spring needs a fixed base"))?;
        if ![shear, damping].iter().all(|value| value.is_finite() && *value >= 0.0) {
            return Err(Error::InvalidInput("invalid mounted spring"));
        }
        let mount = Mount::new(spring.anchors, base, platform, shear, damping);
        let kind = ForceKind::MountedSpring(spring, mount);
        Ok(self.add_constraint(desc.a.map(|a| a.slot), desc.b.slot, kind))
    }

    /// Mesh two bodies that turn about world Z.
    pub fn create_gear(&mut self, a: BodyId, b: BodyId, ratio: f32) -> Result<ConstraintId, Error> {
        let (Some(first), second) = self.ends(Some(a), b)? else { return Err(STALE) };
        if !(ratio > 0.0 && ratio <= 1024.0) {
            return Err(Error::InvalidInput("invalid gear ratio"));
        }
        let gear = Gear::new(ratio, first, second);
        Ok(self.add_constraint(Some(a.slot), b.slot, ForceKind::Gear(gear)))
    }

    pub(super) fn constraint(&self, id: ConstraintId) -> Option<&Force> {
        let force = *self.state.constraints.get(id.slot)?;
        let current = id.world == self.identity
            && self.state.constraints.generation(id.slot) == id.generation;
        let index = find_force(&self.state.forces, force).filter(|_| current)?;
        Some(&self.state.forces[index])
    }

    pub fn contains_constraint(&self, id: ConstraintId) -> bool {
        self.constraint(id).is_some()
    }

    pub fn remove_constraint(&mut self, id: ConstraintId) -> bool {
        let Some(force) = self.constraint(id).map(|force| force.id) else { return false };
        self.state.constraints.remove(id.slot);
        self.state.attachments.retain(|attachment| attachment.force != force);
        self.state.remove_force(force);
        true
    }

    /// Move the world end of a joint.
    pub fn set_joint_world_anchor(&mut self, id: ConstraintId, anchor: Vec3) -> Result<(), Error> {
        let force = self.constraint(id).ok_or(STALE)?.id;
        let index = find_force(&self.state.forces, force).ok_or(STALE)?;
        match &mut self.state.forces[index] {
            Force { a: None, kind: ForceKind::Joint(joint), .. } if within_extent(anchor) => {
                joint.anchors[0] = anchor;
                Ok(())
            }
            _ => Err(Error::InvalidInput("not a world joint, or an invalid anchor")),
        }
    }

    // Commands and time.

    /// Queue an impulse for the start of a step.
    pub fn enqueue_impulse(&mut self, command: ImpulseCommand) -> Result<(), Error> {
        let body = self.rigid(command.body).ok_or(STALE)?;
        if body.motion != Motion::Dynamic
            || !finite(command.impulse)
            || !finite(command.point)
            || command.step < self.state.step
        {
            return Err(Error::InvalidInput("invalid impulse command"));
        }
        let queue = &mut self.state.impulses;
        queue.insert(queue.partition_point(|other| other.step <= command.step), command);
        self.impulse_log.push(command);
        Ok(())
    }

    /// Queue a velocity change of a kinematic body.
    pub fn enqueue_velocity(&mut self, command: KinematicCommand) -> Result<(), Error> {
        let body = self.rigid(command.body).ok_or(STALE)?;
        if body.motion != Motion::Kinematic
            || !finite(command.velocity)
            || !finite(command.angular_velocity)
            || command.step < self.state.step
        {
            return Err(Error::InvalidInput("invalid velocity command"));
        }
        let queue = &mut self.state.velocities;
        queue.insert(queue.partition_point(|other| other.step <= command.step), command);
        Ok(())
    }

    /// Every impulse that was queued, in order.
    pub fn impulse_log(&self) -> &[ImpulseCommand] {
        &self.impulse_log
    }

    /// Commands whose body was gone when they were due.
    pub fn rejected_commands(&self) -> u64 {
        self.state.rejected_commands
    }

    pub fn step_count(&self) -> u64 {
        self.state.step
    }

    pub fn time(&self) -> f64 {
        self.state.step as f64 * self.config.timestep
    }

    pub fn pending_time(&self) -> f64 {
        self.pending
    }

    pub fn last_step_report(&self) -> StepReport {
        self.report
    }

    /// Remove everything and restart the clock. Old handles stay invalid.
    pub fn clear(&mut self) {
        fn empty<T>(slots: &mut Slots<T>) {
            for slot in 0..slots.len() as u32 {
                slots.remove(slot);
            }
        }
        let mut old = std::mem::take(&mut self.state);
        empty(&mut old.bodies.slots);
        empty(&mut old.constraints);
        empty(&mut old.meshes);
        empty(&mut old.grains.slots);
        empty(&mut self.materials);
        self.state.bodies.slots = old.bodies.slots;
        self.state.constraints = old.constraints;
        self.state.meshes = old.meshes;
        self.state.grains.slots = old.grains.slots;
        self.state.next_force = old.next_force;
        self.state.next_contact = old.next_contact;
        self.node_targets.clear();
        self.mpm_targets.clear();
        self.impulse_log.clear();
        self.pending = 0.0;
        self.report = StepReport::default();
        self.profile = CpuProfile::default();
    }

    /// Advance by elapsed real time. Time beyond the step budget stays pending.
    pub fn advance(&mut self, elapsed: f64, paused: bool) -> Result<AdvanceResult, Error> {
        let mut steps = 0;
        if !paused {
            let interval = self.config.timestep;
            if !(elapsed >= 0.0 && (self.pending + elapsed).is_finite()) {
                return Err(Error::InvalidInput("invalid elapsed time"));
            }
            self.pending += elapsed;
            while steps < self.config.max_substeps && self.pending + interval * 1e-10 >= interval {
                self.step()?;
                self.pending = (self.pending - interval).max(0.0);
                steps += 1;
            }
        }
        Ok(AdvanceResult { steps, simulated_time: self.time(), pending_time: self.pending })
    }

    /// Advance by one timestep. On an error nothing has changed.
    pub fn step(&mut self) -> Result<(), Error> {
        self.report = StepReport::default();
        self.profile = CpuProfile::default();
        let start = self.clock();
        let first = self.preflight_level();
        self.profile.preflight_level = first;
        let mut level = first;
        loop {
            self.report.attempts += 1;
            self.report.subdivision_level = level;
            let checkpoint = self.clock();
            let state = self.state.clone();
            let points: Vec<_> =
                self.materials.iter().map(|(slot, body)| (slot, body.points.clone())).collect();
            self.profile.checkpoint += since(checkpoint);
            let Err(fault) = self.attempt(level) else { break };
            self.state = state;
            for (slot, points) in points {
                if let Some(material) = self.materials.get_mut(slot) {
                    material.points = points;
                }
            }
            match fault {
                Fault::Fatal(error) => return Err(error),
                Fault::Rejected(reason, message) => {
                    self.report.last_rejection = Some(reason);
                    if level == self.config.max_step_halvings {
                        return Err(Error::InvalidInput(message));
                    }
                }
            }
            level += 1;
        }
        self.report.accepted = true;
        self.report.committed_substeps = 1 << level;
        let state = &mut self.state;
        state.activity.accept(self.config.timestep, &state.bodies, &state.forces);
        let dynamic = state.bodies.iter().filter(|(_, body)| body.mass > 0.0).count();
        let awake =
            if state.activity.is_enabled() { state.activity.awake_count() } else { dynamic };
        self.profile.awake_bodies = awake;
        self.profile.bodies = state.bodies.order.len();
        self.profile.forces = state.forces.len();
        self.profile.contacts = state
            .forces
            .iter()
            .map(|force| match &force.kind {
                ForceKind::Manifold(manifold) => manifold.contacts.len(),
                _ => 0,
            })
            .sum();
        self.profile.total = since(start);
        let known = self.profile.checkpoint + self.profile.collision + self.profile.solve;
        self.profile.domains = self.profile.total.saturating_sub(known);
        Ok(())
    }

    pub(super) fn clock(&self) -> Option<Instant> {
        self.policy.profiling.then(Instant::now)
    }

    /// Smallest subdivision that known velocities allow.
    fn preflight_level(&self) -> u32 {
        if !self.policy.preflight {
            return 0;
        }
        let bodies = &self.state.bodies;
        let mut spins: Vec<_> =
            bodies.slots.values().map(|body| body.map_or(Vec3::ZERO, |body| body.spin)).collect();
        for command in self.due_impulses() {
            if let Some(body) = self.rigid(command.body) {
                let moment = command.arm(body).cross(command.impulse);
                spins[command.body.slot as usize] +=
                    inverse_inertia_multiply(body.moment, body.rotation, moment);
            }
        }
        let gravity = f64::from(self.config.gravity.abs());
        let travel = f64::from(self.config.grains.travel);
        let needs_smaller = |dt: f64| {
            bodies.slots.iter().any(|(slot, body)| {
                let speed = spins[slot as usize].as_dvec3().length();
                body.mass > 0.0 && speed.is_finite() && dt * speed > 0.5
            }) || self.state.grains.slots.iter().any(|(_, grain)| {
                let state = &grain.state;
                let shift = dt * (f64::from(state.velocity.length()) + gravity * dt);
                shift.is_finite() && shift > travel * f64::from(state.radius)
            })
        };
        let mut level = 0;
        while level < self.config.max_step_halvings
            && needs_smaller(self.config.timestep / f64::from(1u32 << level))
        {
            level += 1;
        }
        level
    }

    fn due_impulses(&self) -> impl Iterator<Item = &ImpulseCommand> {
        self.state.impulses.iter().take_while(|command| command.step == self.state.step)
    }

    fn attempt(&mut self, level: u32) -> Result<(), Fault> {
        let dt = (self.config.timestep / f64::from(1u32 << level)) as f32;
        self.apply_commands();
        for _ in 0..1u32 << level {
            self.report.attempted_substeps += 1;
            self.substep(dt)?;
        }
        self.state.step += 1;
        Ok(())
    }

    fn apply_commands(&mut self) {
        let step = self.state.step;
        while let Some(command) = self.state.velocities.pop_front_if(|c| c.step == step) {
            if self.rigid(command.body).is_none() {
                self.state.rejected_commands += 1;
                continue;
            }
            let body = self.state.bodies.get_mut(command.body.slot);
            body.velocity = command.velocity;
            body.spin = command.angular_velocity;
        }
        while let Some(command) = self.state.impulses.pop_front_if(|c| c.step == step) {
            if self.rigid(command.body).is_none() {
                self.state.rejected_commands += 1;
                continue;
            }
            let body = self.state.bodies.get_mut(command.body.slot);
            let moment = command.arm(body).cross(command.impulse);
            body.apply_impulse(command.impulse, moment);
        }
    }

    fn substep(&mut self, dt: f32) -> Result<(), Fault> {
        for (_, body) in self.state.bodies.slots.iter_mut() {
            if body.motion == Motion::Kinematic {
                body.position += body.velocity * dt;
                body.rotation = turned(body.rotation, body.spin * dt);
            }
        }
        let gravity = self.config.gravity;
        let limits = self.config.grains;
        let State { bodies, meshes, grains, .. } = &mut self.state;
        let around = Surroundings { bodies, meshes };
        if let Some(reactions) = grains.prepare(&around, &limits, gravity, dt)? {
            for (slot, impulse, angular) in reactions.bodies {
                bodies.get_mut(slot).apply_impulse(impulse, angular);
            }
            for (slot, mesh) in meshes.iter_mut() {
                for (node, impulse) in mesh.nodes.iter_mut().zip(&reactions.meshes[slot as usize]) {
                    node.velocity += *impulse * node.inverse_mass;
                }
            }
        }
        self.prepare_materials(dt)?;
        self.solve_domains(dt)?;
        let State { bodies, meshes, grains, activity, .. } = &mut self.state;
        let around = Surroundings { bodies, meshes };
        grains.finish(&around, &limits, gravity, self.config.damping, dt)?;
        let decay = (-self.config.damping * dt).exp();
        for (slot, body) in bodies.slots.iter_mut() {
            if body.motion == Motion::Dynamic && activity.is_active(slot) {
                body.velocity *= decay;
                body.spin *= decay;
            }
        }
        for (_, material) in self.materials.iter_mut() {
            material.grid_to_points(self.config.damping).map_err(unstable_material)?;
        }
        self.validate_step()
    }

    fn validate_step(&self) -> Result<(), Fault> {
        let state = &self.state;
        let nonfinite = |message| Err(Fault::Rejected(StepFailure::Nonfinite, message));
        if !state.bodies.iter().all(|(_, body)| body.is_finite()) {
            return nonfinite("a rigid body became nonfinite");
        }
        if !state.meshes.iter().all(|(_, mesh)| mesh.is_finite()) {
            return nonfinite("a soft body became nonfinite");
        }
        if !state.forces.iter().all(Force::is_finite) {
            return nonfinite("a constraint became nonfinite");
        }
        let limit = self.config.max_interface_residual;
        if limit > 0.0 && state.coupling.error.max(state.coupling.update_error) > limit {
            return Err(Fault::Rejected(
                StepFailure::InterfaceResidual,
                "the coupled solvers disagree by more than the limit",
            ));
        }
        Ok(())
    }

    /// Add manifolds for rigid pairs that start to touch.
    pub(super) fn find_rigid_contacts(&mut self) {
        let State { bodies, forces, activity, statistics, next_force, .. } = &mut self.state;
        let order: Vec<_> = bodies.iter().collect();
        let spheres: Vec<_> = order
            .iter()
            .map(|(_, body)| Sphere {
                center: body.position,
                radius: body.radius + COLLISION_MARGIN,
                fixed: body.mass == 0.0,
            })
            .collect();
        self.neighbors.update(&spheres);
        let bounds: Vec<_> =
            spheres.iter().map(|s| Bounds::moving_sphere(s.center, s.center, s.radius)).collect();
        let boxes: Vec<_> = order.iter().map(|(_, body)| Obb::new(body)).collect();
        statistics.bodies = order.len();
        statistics.candidates = 0;
        // Pairs that a force joins, in the order of the neighbors.
        let mut places = vec![0u32; bodies.slots.len()];
        for (place, (slot, _)) in (0..).zip(&order) {
            places[*slot as usize] = place;
        }
        let mut joined: Vec<_> = forces
            .iter()
            .filter_map(|force| {
                let [a, b] = [force.a?, force.b].map(|slot| places[slot as usize]);
                Some([a.min(b), a.max(b)])
            })
            .collect();
        joined.sort_unstable();
        let mut joined = joined.into_iter().peekable();
        for pair in &mut self.neighbors.pairs {
            while joined.next_if(|joined| *joined < pair.items).is_some() {}
            let [first, second] = pair.items.map(|item| item as usize);
            let ((slot_a, a), (slot_b, b)) = (order[first], order[second]);
            if !bounds[first].overlaps(&bounds[second]) || !a.filter.allows(b.filter) {
                continue;
            }
            statistics.candidates += 1;
            let awake = [slot_a, slot_b].map(|slot| activity.is_active(slot));
            let reach = a.radius + b.radius;
            if awake == [false; 2]
                || (a.position - b.position).length_squared() > reach * reach
                || joined.peek() == Some(&pair.items)
            {
                continue;
            }
            if a.shape == Shape::Box && b.shape == Shape::Box {
                let axis = separating_axis([&boxes[first], &boxes[second]], pair.axis);
                if let Some(axis) = axis {
                    pair.axis = axis;
                    continue;
                }
            }
            if collide(a, b).is_none() {
                continue;
            }
            activity.link(slot_a, slot_b);
            if awake[0] != awake[1] {
                let (slot, sleeper) = if awake[0] { (slot_b, b) } else { (slot_a, a) };
                // Waking an anchor would wake everything that rests on it.
                if sleeper.mass > 0.0 {
                    activity.wake(slot, false);
                }
            }
            *next_force += 1;
            let kind = ForceKind::Manifold(Manifold::default());
            forces.push(Force { id: *next_force, a: Some(slot_a), b: slot_b, kind });
        }
    }

    pub(super) fn tuning(&self) -> Tuning {
        Tuning::new(self.config.gravity, self.config.iterations)
    }

    /// The rigid solve of a world without soft bodies.
    pub(super) fn solve_rigid(&mut self, dt: f32) -> Result<(), Fault> {
        let policy = self.policy;
        let only_rigid = self.materials.count() == 0 && self.state.grains.is_empty();
        let start = self.clock();
        let tuning = self.tuning();
        let rules = (policy.sleeping && only_rigid).then_some(Rules {
            tuning,
            dt,
            linear_velocity: policy.sleep_linear_velocity,
            angular_velocity: policy.sleep_angular_velocity,
            delay: policy.sleep_delay,
        });
        self.state.activity.prepare(rules, &self.state.bodies, &self.state.forces);
        self.find_rigid_contacts();
        let State { bodies, forces, activity, .. } = &mut self.state;
        let mut step =
            RigidStep::begin(tuning, dt, bodies, forces, &|slot| activity.is_active(slot))?;
        self.profile.collision += since(start);
        let start = policy.profiling.then(Instant::now);
        let mut converged = 0;
        for iteration in 1..=tuning.iterations {
            step.iterate();
            self.profile.iterations += 1;
            if policy.adaptive_iterations && only_rigid && iteration >= policy.minimum_iterations {
                let holds = step.converged(policy.linear_tolerance, policy.angular_tolerance);
                converged = if holds { converged + 1 } else { 0 };
                if converged >= policy.converged_iterations {
                    break;
                }
            }
        }
        step.finish();
        self.profile.solve += since(start);
        Ok(())
    }

    /// Move material to its grids and exchange impulses with solids there.
    fn prepare_materials(&mut self, dt: f32) -> Result<(), Fault> {
        let mut contacts = std::mem::take(&mut self.state.mpm_contacts);
        contacts.clear();
        let mut statistics = MpmBoundaryStatistics { timestep: dt, ..Default::default() };
        let gravity = Vec3::new(0.0, 0.0, self.config.gravity);
        let slots: Vec<_> = self.materials.iter().map(|(slot, _)| slot).collect();
        for slot in slots {
            let id = self.material_id(slot);
            let Some(material) = self.materials.get_mut(slot) else { continue };
            material.points_to_grid(dt).map_err(unstable_material)?;
            material.update_grid(gravity).map_err(unstable_material)?;
            for target in self.mpm_targets.iter().filter(|target| target.material == id) {
                let point = material.points[target.point as usize];
                let stiffness = target.frequency * target.frequency;
                let mut pull = (target.position - point.position) * stiffness
                    - point.velocity * (2.0 * target.frequency);
                let length = pull.length();
                if length > target.max_acceleration {
                    pull *= target.max_acceleration / length;
                }
                material
                    .push_point(target.point, pull * (point.mass * dt))
                    .map_err(unstable_material)?;
            }
            self.find_material_contacts(slot, &mut contacts, &mut statistics)?;
        }
        for _ in 0..4 {
            for contact in &mut contacts {
                let Some(material) = self.materials.get_mut(contact.material.slot) else {
                    continue;
                };
                let node = material.nodes[contact.node as usize];
                let grain = contact.grain.and_then(|id| self.state.grains.slots.get_mut(id.slot));
                let body = contact.body.and_then(|id| self.state.bodies.slots.get_mut(id.slot));
                let solid = match (&grain, &body) {
                    (Some(grain), _) => Obstacle {
                        mass: grain.state.mass,
                        inertia: Vec3::splat(grain.state.inertia),
                        center: grain.state.position,
                        rotation: grain.state.rotation,
                        velocity: grain.state.velocity + gravity * dt,
                        spin: grain.state.angular_velocity,
                        friction: grain.material.friction,
                    },
                    (_, Some(body)) => Obstacle {
                        mass: body.mass,
                        inertia: body.moment,
                        center: body.position,
                        rotation: body.rotation,
                        velocity: if body.mass > 0.0 {
                            body.velocity + gravity * dt
                        } else {
                            body.velocity
                        },
                        spin: body.spin,
                        friction: body.friction,
                    },
                    _ => continue,
                };
                let result = exchange(node, contact.point, contact.normal, &solid)?;
                material.push_node(contact.node, result.impulse).map_err(unstable_material)?;
                if let Some(grain) = grain {
                    grain.state.velocity -= result.impulse / grain.state.mass;
                    grain.state.angular_velocity += result.angular / grain.state.inertia;
                } else if let Some(body) = body.filter(|body| body.mass > 0.0) {
                    body.apply_impulse(-result.impulse, result.angular);
                }
                contact.grid_impulse += result.impulse;
                contact.solid_angular_impulse += result.angular;
                statistics.dissipation += result.dissipation;
                statistics.boundary_work += result.boundary_work;
            }
        }
        self.state.mpm_contacts = contacts;
        self.state.mpm_statistics = statistics;
        Ok(())
    }

    fn find_material_contacts(
        &self,
        slot: u32,
        contacts: &mut Vec<MpmBoundaryContact>,
        statistics: &mut MpmBoundaryStatistics,
    ) -> Result<(), Fault> {
        let Some(material) = self.materials.get(slot) else { return Ok(()) };
        let id = self.material_id(slot);
        let spacing = material.grid().spacing;
        let filter = CollisionFilter::default();
        let mut add = |node, point, (distance, normal): (f32, Vec3), body, grain| {
            if distance > 0.5 * spacing {
                return Ok(());
            }
            if distance < -2.0 * spacing {
                return Err(unstable_material("material reaches deep into a solid"));
            }
            if contacts.len() >= MAX_MATERIAL_CONTACTS {
                return Err(Fault::Fatal(Error::InvalidInput("too many material contacts")));
            }
            contacts.push(MpmBoundaryContact {
                material: id,
                body,
                grain,
                node,
                point,
                normal,
                grid_impulse: Vec3::ZERO,
                solid_angular_impulse: Vec3::ZERO,
            });
            Ok(())
        };
        // Far bodies count as visited, but only near ones are looked at.
        let mut visit = |count: usize| {
            statistics.visits += count;
            if statistics.visits > MAX_MATERIAL_VISITS {
                return Err(Fault::Fatal(Error::InvalidInput("too many material contact tests")));
            }
            Ok(())
        };
        let used = material.used.start as u32..material.used.end as u32;
        let nodes: Vec<_> = used
            .filter(|&index| material.nodes[index as usize].mass > 0.0)
            .map(|index| (index, material.grid().node_position(index)))
            .collect();
        let [low, high] =
            nodes.iter().fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[low, high], (_, p)| {
                [low.min(*p), high.max(*p)]
            });
        let bodies = self.state.bodies.slots.iter();
        let mut bodies: Vec<_> = bodies.filter(|(_, body)| filter.allows(body.filter)).collect();
        let body_count = bodies.len();
        bodies.retain(|(_, body)| {
            let reach = 1.001 * (body.radius + 0.5 * spacing);
            let gap = body.position - body.position.clamp(low, high);
            !(gap.length_squared() > reach * reach)
        });
        for (index, point) in nodes {
            visit(body_count)?;
            for &(slot, body) in &bodies {
                let reach = body.radius + 0.5 * spacing;
                if (point - body.position).length_squared() <= reach * reach {
                    let surface = surface_distance(body, point);
                    add(index, point, surface, Some(self.body_id(slot)), None)?;
                }
            }
            let grains = self.state.grains.slots.iter();
            for (slot, grain) in grains.filter(|(_, grain)| filter.allows(grain.filter)) {
                visit(1)?;
                let delta = point - grain.state.position;
                let radius = delta.length();
                let normal = if radius > 1e-8 { delta / radius } else { Vec3::Z };
                let surface = (radius - grain.state.radius, normal);
                add(index, point, surface, None, Some(self.grain_id(slot)))?;
            }
        }
        Ok(())
    }

    /// Drop contacts of removed objects and ones that filters now forbid.
    fn prune(&mut self) {
        let (grains, bodies) = (&self.state.grains.slots, &self.state.bodies.slots);
        let meshes = &self.state.meshes;
        let filter = CollisionFilter::default();
        let live = |partner: Partner, [slot, generation]: [u32; 2]| {
            let (current, filter) = match partner {
                Partner::Grain => (grains.generation(slot), grains.get(slot).map(|g| g.filter)),
                Partner::Body => (bodies.generation(slot), bodies.get(slot).map(|b| b.filter)),
                Partner::Mesh => {
                    (meshes.generation(slot), meshes.get(slot).map(|m| m.description.filter))
                }
            };
            filter.filter(|_| current == generation)
        };
        let mut contacts = self.state.grains.contacts.clone();
        contacts.retain(|contact| {
            let key = &contact.key;
            let ends = (live(Partner::Grain, key.grain), live(key.partner, key.other));
            matches!(ends, (Some(a), Some(b)) if a.allows(b))
        });
        let mut material_contacts = self.state.mpm_contacts.clone();
        material_contacts.retain(|contact| {
            let solid = match (contact.body, contact.grain) {
                (Some(body), _) => live(Partner::Body, [body.slot, body.generation]),
                (_, Some(grain)) => live(Partner::Grain, [grain.slot, grain.generation]),
                _ => None,
            };
            self.mpm(contact.material).is_some() && solid.is_some_and(|other| filter.allows(other))
        });
        let state = &mut self.state;
        state.grains.statistics.contacts = contacts.len() as u32;
        state.grains.contacts = contacts;
        state.mpm_contacts = material_contacts;
        let State { bodies, meshes, forces, surface_contacts, .. } = state;
        surface_contacts.retain(|contact| {
            meshes
                .get(contact.mesh)
                .is_some_and(|m| bodies.get(contact.body).filter.allows(m.description.filter))
        });
        let kept: HashSet<_> = surface_contacts.iter().map(|contact| contact.force).collect();
        forces.retain(|force| match (&force.kind, force.a) {
            (ForceKind::Manifold(_), Some(a)) => {
                bodies.get(a).filter.allows(bodies.get(force.b).filter)
            }
            (ForceKind::Surface(_), _) => kept.contains(&force.id),
            _ => true,
        });
    }

    /// Objects that touch or are joined, with the fixed things that hold them.
    pub fn interaction_groups(&self) -> Vec<InteractionGroup> {
        /// Everything that can take part, in the order of the result.
        #[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
        enum Node {
            World,
            Body(u32),
            Mesh(u32),
            Grain(u32),
            Material(u32),
        }
        let state = &self.state;
        let bodies = state.bodies.slots.iter().filter(|(_, body)| body.mass > 0.0);
        let meshes = state.meshes.iter();
        let mut nodes: Vec<_> = bodies.map(|(slot, _)| Node::Body(slot)).collect();
        let movable = |mesh: &SoftBody| mesh.nodes.iter().any(|node| node.inverse_mass > 0.0);
        nodes.extend(meshes.filter(|(_, m)| movable(m)).map(|(slot, _)| Node::Mesh(slot)));
        nodes.extend(state.grains.slots.iter().map(|(slot, _)| Node::Grain(slot)));
        nodes.extend(self.materials.iter().map(|(slot, _)| Node::Material(slot)));

        let mut edges = Vec::new();
        for (slot, mesh) in state.meshes.iter() {
            if mesh.nodes.iter().any(|node| node.inverse_mass == 0.0) {
                edges.push((Node::Mesh(slot), Node::World));
            }
        }
        for force in &state.forces {
            let idle = match &force.kind {
                ForceKind::Attachment(_) | ForceKind::Surface(_) => true,
                ForceKind::Manifold(manifold) => manifold.contacts.is_empty(),
                _ => false,
            };
            if !idle {
                edges.push((force.a.map_or(Node::World, Node::Body), Node::Body(force.b)));
            }
        }
        for attachment in &state.attachments {
            if let Some(index) = find_force(&state.forces, attachment.force) {
                edges.push((Node::Body(state.forces[index].b), Node::Mesh(attachment.mesh)));
            }
        }
        for contact in &state.surface_contacts {
            let index = find_force(&state.forces, contact.force);
            if let Some(ForceKind::Surface(force)) = index.map(|index| &state.forces[index].kind) {
                if force.dual < 0.0 {
                    edges.push((Node::Body(contact.body), Node::Mesh(contact.mesh)));
                }
            }
        }
        for target in self.node_targets.iter().filter(|target| target.stiffness > 0.0) {
            edges.push((Node::World, Node::Mesh(target.mesh.slot)));
        }
        for target in &state.grains.targets {
            if target.stiffness > 0.0 || target.damping > 0.0 {
                edges.push((Node::World, Node::Grain(target.grain.slot)));
            }
        }
        for contact in &state.grains.contacts {
            let other = contact.key.other[0];
            let other = match contact.key.partner {
                Partner::Grain => Node::Grain(other),
                Partner::Body => Node::Body(other),
                Partner::Mesh => Node::Mesh(other),
            };
            edges.push((Node::Grain(contact.key.grain[0]), other));
        }
        for contact in &state.mpm_contacts {
            let grain = contact.grain.map(|grain| Node::Grain(grain.slot));
            let body = contact.body.map(|body| Node::Body(body.slot));
            if let Some(solid) = grain.or(body) {
                edges.push((Node::Material(contact.material.slot), solid));
            }
        }

        fn root(parents: &mut [usize], mut index: usize) -> usize {
            while parents[index] != index {
                parents[index] = parents[parents[index]];
                index = parents[index];
            }
            index
        }
        let mut parents: Vec<_> = (0..nodes.len()).collect();
        let mut boundaries = BTreeSet::new();
        for (a, b) in edges {
            match (nodes.binary_search(&a), nodes.binary_search(&b)) {
                (Ok(a), Ok(b)) => {
                    let [a, b] = [root(&mut parents, a), root(&mut parents, b)];
                    parents[a.max(b)] = a.min(b);
                }
                (Ok(inside), Err(_)) => {
                    boundaries.insert((inside, b));
                }
                (Err(_), Ok(inside)) => {
                    boundaries.insert((inside, a));
                }
                _ => {}
            }
        }
        // A root is the first node of its group.
        let mut indices = vec![usize::MAX; nodes.len()];
        let mut groups: Vec<InteractionGroup> = Vec::new();
        for index in 0..nodes.len() {
            let root = root(&mut parents, index);
            if indices[root] == usize::MAX {
                indices[root] = groups.len();
                groups.push(InteractionGroup::default());
            }
            let group = &mut groups[indices[root]];
            match nodes[index] {
                Node::World => {}
                Node::Body(slot) => group.bodies.push(self.body_id(slot)),
                Node::Mesh(slot) => group.meshes.push(self.mesh_id(slot)),
                Node::Grain(slot) => group.grains.push(self.grain_id(slot)),
                Node::Material(slot) => group.materials.push(self.material_id(slot)),
            }
        }
        for (inside, boundary) in boundaries {
            let group = &mut groups[indices[root(&mut parents, inside)]];
            match boundary {
                Node::World => group.world_anchor = true,
                Node::Body(slot) => group.boundary_bodies.push(self.body_id(slot)),
                Node::Mesh(slot) => group.boundary_meshes.push(self.mesh_id(slot)),
                Node::Grain(_) | Node::Material(_) => {}
            }
        }
        for group in &mut groups {
            group.boundary_bodies.sort_unstable();
            group.boundary_bodies.dedup();
            group.boundary_meshes.sort_unstable();
            group.boundary_meshes.dedup();
        }
        groups
    }
}

impl ImpulseCommand {
    /// Lever arm from the center of mass.
    fn arm(&self, body: &Rigid) -> Vec3 {
        match self.space {
            PointSpace::World => self.point - body.position,
            PointSpace::Local => rotate(body.rotation, self.point),
        }
    }
}

fn unstable_material(message: &'static str) -> Fault {
    Fault::Rejected(StepFailure::MaterialStability, message)
}

pub(super) fn since(start: Option<Instant>) -> Duration {
    start.map_or(Duration::ZERO, |start| start.elapsed())
}
