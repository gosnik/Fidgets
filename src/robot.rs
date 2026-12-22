use std::{
    collections::{BTreeMap, HashSet},
    mem::size_of,
    sync::{Arc, OnceLock},
};

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use wgpu::{util::DeviceExt, BufferUsages as Usage};

use crate::{
    gpu::{readback, rigid_shader},
    large::{self, Filter, LargeGraph, LargeInputs, LargePipelines},
    robot_constraint::{Constraint, ConstraintSettings, ConstraintState},
    robot_hull::CookedHull,
    robot_interval::{
        Activity, Impulse, Interval, IntervalInputs, IntervalPipelines, Sleeping, Stage, StepReport,
        MAX_HALVINGS, REPORT_BYTES,
    },
    world::{lane, valid_wrench, xyz, BodyRecord},
    Body, Error, GpuContext, GpuWorld, Settings, Snapshot, WorldStatus,
};

#[path = "robot_transfer.rs"]
pub(crate) mod transfer;

pub(crate) const NONE: u32 = u32::MAX;
const WORKGROUP_SIZE: u32 = 64;
const MAX_PAIR_COUNT: usize = 16_384;
const MAX_JOINT_COUNT: usize = 128;
// Match the workgroup capacities compiled into LOCAL_SOLVER.
const LOCAL_SOLVE_LIMIT: usize = 16;
const MAX_GRAPH_BODIES: usize = 256;
const MANIFOLD_CAPACITY: usize = 8;
const MICROSTEP_FRAMES: usize = 5;
// Large enough for typical foot contact, with a full snapshot fallback.
const COMPACT_CONTACT_CAPACITY: usize = 32;
pub(crate) const CONTACT_BYTES: usize = size_of::<ContactRecord>();
pub(crate) const BODY_BYTES: usize = size_of::<BodyRecord>();
// Targets and vertex colors precede the schedule header. Its last two
// words invalidate the coloring and the manifold worklist on reset.
const COLOR_CACHE_DIRTY_WORD: usize = MAX_GRAPH_BODIES * (BODY_BYTES / size_of::<u32>() + 1) + 2;
// Accepted constraint history follows the vertex colors, schedule header,
// joint initials, contact work and color starts. A trial copy comes after it.
const HISTORY_WORDS: usize = size_of::<HistoryRecord>() / size_of::<u32>();
const HISTORY_WORD: usize =
    COLOR_CACHE_DIRTY_WORD + 2 + MAX_JOINT_COUNT * 8 + MAX_GRAPH_BODIES * 4 + 68;
const JOINT_ARC: u32 = 1 << 31;
const HEIGHT_CONTACT_CELLS: u32 = 64;
const PREPARE: &str = rigid_shader!(
    include_str!("robot_collision.wgsl"),
    include_str!("robot_soil_data.wgsl"),
    include_str!("robot_soil.wgsl"),
    include_str!("robot_contact.wgsl"),
    include_str!("robot_scratch.wgsl"),
    include_str!("robot_manifold.wgsl"),
    include_str!("robot_convex.wgsl"),
    include_str!("robot_prepare_pairs.wgsl"),
    include_str!("robot_reach.wgsl"),
    include_str!("robot_prepare_fixed.wgsl"),
    include_str!("robot_prepare.wgsl"),
);
const PREPARE_TERRAIN: &str = rigid_shader!(
    include_str!("robot_collision.wgsl"),
    include_str!("robot_soil_data.wgsl"),
    include_str!("robot_soil.wgsl"),
    include_str!("robot_heightfield.wgsl"),
    include_str!("robot_contact.wgsl"),
    include_str!("robot_scratch.wgsl"),
    include_str!("robot_manifold.wgsl"),
    include_str!("robot_convex.wgsl"),
    include_str!("robot_height_manifold.wgsl"),
    include_str!("robot_prepare_terrain.wgsl"),
    include_str!("robot_reach.wgsl"),
    include_str!("robot_prepare_fixed.wgsl"),
    include_str!("robot_prepare.wgsl"),
);
const COLOR: &str = rigid_shader!(
    "const ROBOT_COLOR_BODY_CAPACITY: u32 = 256u;",
    include_str!("robot_collision.wgsl"),
    include_str!("robot_contact.wgsl"),
    include_str!("robot_scratch.wgsl"),
    include_str!("robot_schedule.wgsl"),
);
macro_rules! robot_solve_shader {
    ($config:literal $(, $schedule:expr)?) => {
        rigid_shader!(
            $config,
            $($schedule,)?
            include_str!("robot_collision.wgsl"),
            include_str!("robot_contact.wgsl"),
            include_str!("robot_scratch.wgsl"),
            include_str!("robot_primal.wgsl"),
            include_str!("robot_joint.wgsl"),
            include_str!("robot_constraint.wgsl"),
            include_str!("robot_rows.wgsl"),
            include_str!("robot_solve.wgsl"),
            include_str!("robot_feedback.wgsl"),
        )
    };
}
const SOLVER: &str = robot_solve_shader!("
    const CACHE_SOLVE_POSES: bool = false;
    fn solve_schedule(lane: u32) {}
    const SOLVE_JOINT_CAPACITY: u32 = 128u;
    const CONTACT_BATCH: u32 = 64u;
    fn load_solve_joint(id: u32) {}
    fn solve_joint(id: u32) -> JointRecord { return robot_joints[id]; }
    fn solve_joint_initial(id: u32) -> JointInitial { return robot_scratch.joint_initial[id]; }
    fn write_solve_joint_initial(id: u32, initial: JointInitial) {
        robot_scratch.joint_initial[id] = initial;
    }
    fn load_solve_pose(id: u32) {}
    fn solve_candidate(id: u32) -> Body { return candidates[id]; }
    fn valid_solve_body(id: u32, body: Body) -> bool { return valid_body(body); }
    fn solve_rotation(id: u32, orientation: vec4<f32>) -> mat3x3<f32> {
        return rotation_matrix(orientation);
    }
    fn solve_inertial_target(id: u32) -> Body { return robot_scratch.targets[id]; }
    fn write_solve_candidate(id: u32, body: Body) { candidates[id] = body; }
");
const LOCAL_SOLVER: &str = robot_solve_shader!("
    const CACHE_SOLVE_POSES: bool = true;
    const SOLVE_BODY_CAPACITY: u32 = 16u;
    const ROBOT_COLOR_BODY_CAPACITY: u32 = SOLVE_BODY_CAPACITY;
    fn solve_schedule(lane: u32) { color_robot_group(lane, true); }
    const SOLVE_JOINT_CAPACITY: u32 = 16u;
    // The local path evaluates rows directly, without staging.
    const CONTACT_BATCH: u32 = 32u;
    var<workgroup> solve_joints: array<JointRecord, SOLVE_JOINT_CAPACITY>;
    var<workgroup> solve_joint_initials: array<JointInitial, SOLVE_JOINT_CAPACITY>;
    fn load_solve_joint(id: u32) { solve_joints[id] = robot_joints[id]; }
    fn solve_joint(id: u32) -> JointRecord { return solve_joints[id]; }
    fn solve_joint_initial(id: u32) -> JointInitial { return solve_joint_initials[id]; }
    fn write_solve_joint_initial(id: u32, initial: JointInitial) {
        solve_joint_initials[id] = initial;
    }
    var<workgroup> solve_poses: array<Body, SOLVE_BODY_CAPACITY>;
    var<workgroup> solve_targets: array<Body, SOLVE_BODY_CAPACITY>;
    var<workgroup> solve_rotations: array<mat3x3<f32>, SOLVE_BODY_CAPACITY>;
    var<workgroup> solve_pose_valid: array<u32, SOLVE_BODY_CAPACITY>;
    fn load_solve_pose(id: u32) {
        write_solve_candidate(id, candidates[id]);
        solve_targets[id] = robot_scratch.targets[id];
    }
    fn solve_candidate(id: u32) -> Body { return solve_poses[id]; }
    fn solve_inertial_target(id: u32) -> Body { return solve_targets[id]; }
    fn valid_solve_body(id: u32, body: Body) -> bool { return solve_pose_valid[id] != 0u; }
    fn solve_rotation(id: u32, orientation: vec4<f32>) -> mat3x3<f32> {
        if (id == ROBOT_STATIC_BODY) { return rotation_matrix(orientation); }
        return solve_rotations[id];
    }
    fn write_solve_candidate(id: u32, body: Body) {
        solve_poses[id] = body;
        solve_rotations[id] = rotation_matrix(body.orientation);
        solve_pose_valid[id] = u32(valid_body(body));
    }
", include_str!("robot_schedule.wgsl"));
const QUERY: &str = rigid_shader!(
    include_str!("robot_collision.wgsl"),
    include_str!("robot_heightfield.wgsl"),
    include_str!("robot_manifold.wgsl"),
    include_str!("robot_convex.wgsl"),
    include_str!("robot_query.wgsl"),
    include_str!("robot_height_query.wgsl"),
);

/// Convex link and terrain shapes. Capsules extend along local Y.
#[derive(Clone, Debug, PartialEq)]
pub enum ColliderShape {
    Capsule {
        radius: f32,
        half_length: f32,
    },
    Box {
        half_extents: [f32; 3],
    },
    /// A three-dimensional point cloud in collider-local coordinates.
    /// The outer hull is cooked once before its GPU upload.
    ConvexHull {
        points: Arc<[[f32; 3]]>,
    },
    /// Static half-space. Rotate local +Y to set its outward normal.
    HalfSpace,
    /// Static grid with row-major heights along local +Z and columns along +X.
    /// Collider center is the world location of the local grid origin.
    HeightField {
        rows: u32,
        columns: u32,
        spacing: [f32; 2],
        heights: Arc<[f32]>,
    },
}

/// Bekker and viscoplastic parameters for a deformable terrain collider.
///
/// The contact solver stores displaced depth and creep for every accepted
/// manifold point. All values use SI units. Leaving [`Collider::soil`] unset
/// selects rigid Coulomb contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Soil {
    pub cohesive_modulus: f32,
    pub frictional_modulus: f32,
    pub sinkage_exponent: f32,
    pub viscous_damping: f32,
    pub creep_velocity: f32,
    pub max_sinkage: f32,
    pub min_contact_radius: f32,
    pub bulldozing_friction_gain: f32,
}

impl Soil {
    fn is_valid(self) -> bool {
        let values = [
            self.cohesive_modulus,
            self.frictional_modulus,
            self.sinkage_exponent,
            self.viscous_damping,
            self.creep_velocity,
            self.max_sinkage,
            self.min_contact_radius,
            self.bulldozing_friction_gain,
        ];
        values
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
            && self.sinkage_exponent > 0.0
            && self.max_sinkage > 0.0
            && self.min_contact_radius > 0.0
            && self.cohesive_modulus + self.frictional_modulus > 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainMaterial {
    pub id: u32,
    pub friction: f32,
    pub friction_limit: f32,
    pub restitution: f32,
    pub soil: Option<Soil>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TerrainMaterialMap {
    pub columns: u32,
    pub rows: u32,
    pub cells: Arc<[u16]>,
    pub materials: Arc<[TerrainMaterial]>,
}

/// A collision shape in a body's local frame, or in world space for terrain.
/// Multiple colliders with the same body represent a compound link.
#[derive(Clone, Debug, PartialEq)]
pub struct Collider {
    pub body: Option<usize>,
    pub shape: ColliderShape,
    pub center: [f32; 3],
    pub orientation: [f32; 4],
    pub friction: f32,
    /// Upper bound for the combined Coulomb coefficient. Infinity leaves it uncapped.
    pub friction_limit: f32,
    /// Restitution used by rigid terrain contact. Deformable soil suppresses bounce.
    pub restitution: f32,
    /// Optional deformable terrain model. Dynamic colliders must leave this unset.
    pub soil: Option<Soil>,
    /// Stable terrain material identifier. Zero means an ordinary rigid collider.
    pub terrain_material_id: u32,
    /// Optional nearest-sampled material map for a static terrain collider.
    pub terrain_map: Option<TerrainMaterialMap>,
    /// Both sides must accept the other's membership through their masks.
    pub membership: u32,
    pub collision_mask: u32,
}

impl Collider {
    pub fn new(body: Option<usize>, shape: ColliderShape) -> Self {
        Self {
            body,
            shape,
            center: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
            friction: 0.5,
            friction_limit: f32::INFINITY,
            restitution: 0.0,
            soil: None,
            terrain_material_id: 0,
            terrain_map: None,
            membership: u32::MAX,
            collision_mask: u32::MAX,
        }
    }
}

/// Position drive around the positive hinge axis. SI units and radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PositionMotor {
    pub target: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_torque: f32,
}

/// A torque drive evaluated from the last accepted joint state on every GPU
/// solver dispatch. The feedback correction is capped before baseline torque
/// is added, keeping shaft torque within the final `max_torque` cap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JointFeedbackDrive {
    pub torque: f32,
    pub max_torque: f32,
    pub reference_angle: f32,
    pub reference_velocity: f32,
    pub target_velocity: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub max_correction: f32,
}

/// Inputs uploaded before one fixed GPU microstep. A batched call requires
/// exactly five frames, preserving the 1 ms host-exchange cadence.
#[derive(Clone, Copy, Debug)]
pub struct RobotMicrostep<'a> {
    pub drives: &'a [JointFeedbackDrive],
    pub wrenches: &'a [([f32; 3], [f32; 3])],
}

/// Accepted articulated state captured after an interior microstep of a
/// five-phase host batch. The fifth state is the returned `RobotSnapshot`.
#[derive(Clone, Debug, PartialEq)]
pub struct RobotMicrostepState {
    pub bodies: Vec<Body>,
    pub joints: Vec<JointState>,
}

/// A revolute joint between body indices. Axes and zero-angle reference
/// directions are unit vectors in the corresponding local body frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevoluteJoint {
    pub bodies: [usize; 2],
    pub anchors: [[f32; 3]; 2],
    pub axes: [[f32; 3]; 2],
    pub references: [[f32; 3]; 2],
    /// Inclusive limits around the zero reference, in [-π, π] radians.
    pub limits: [f32; 2],
    pub motor: PositionMotor,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointState {
    pub angle: f32,
    pub angular_velocity: f32,
}

/// Contact sample from the last accepted interval. Collider IDs use scene order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactSample {
    pub colliders: [usize; 2],
    pub bodies: [Option<usize>; 2],
    /// Point order within this accepted manifold. Features can change between intervals.
    pub manifold_point: u32,
    pub point: [f32; 3],
    pub normal_a_to_b: [f32; 3],
    pub separation: f32,
    /// Separation generated by collision detection, before the constraint solve.
    pub generation_separation: f32,
    pub relative_velocity_b_to_a: [f32; 3],
    pub normal_impulse: f32,
    pub normal_force: f32,
    pub friction: f32,
    /// Selected terrain material, when the manifold touches marked ground.
    pub terrain_material_id: Option<u32>,
    /// Deformable-terrain state for this manifold point, when either collider is soil.
    pub soil: Option<SoilContact>,
}

/// Device-reported deformable terrain state for an accepted manifold point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilContact {
    /// Instantaneous penetration into the authored terrain surface.
    pub sinkage: f32,
    /// Permanent reference-surface displacement used by the contact solve.
    pub reference_sinkage: f32,
    /// Additional viscoplastic displacement accumulated under load.
    pub creep: f32,
    /// Normal force cap used by the accepted solve.
    pub bearing_capacity: f32,
    /// Friction added by displaced material ahead of the contact patch.
    pub bulldozing_friction: f32,
}

#[derive(Debug)]
pub struct RobotSnapshot {
    pub state: Snapshot,
    pub contacts: Vec<ContactSample>,
    pub joints: Vec<JointState>,
    pub schedule: RobotSchedule,
}

/// Device statistics for the last accepted constraint schedule.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RobotSchedule {
    pub colors: u32,
    pub assignment_rounds: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayQuery {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub max_distance: f32,
    pub ignore_body: Option<usize>,
    pub terrain_only: bool,
    pub membership_mask: u32,
}

impl RayQuery {
    pub fn new(origin: [f32; 3], direction: [f32; 3], max_distance: f32) -> Self {
        Self {
            origin,
            direction,
            max_distance,
            ignore_body: None,
            terrain_only: false,
            membership_mask: u32::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub collider: usize,
    pub body: Option<usize>,
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColliderRecord {
    ids: [u32; 4],
    center_radius: [f32; 4],
    rotation: [f32; 4],
    half_friction: [f32; 4],
    material: [f32; 4],
    terrain: [u32; 4],
    soil_a: [f32; 4],
    soil_b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct JointRecord {
    /// Body A, body B, constraint kind and flags. Zero is a revolute joint.
    pub(crate) ids: [u32; 4],
    pub(crate) anchor_a: [f32; 4],
    pub(crate) anchor_b: [f32; 4],
    pub(crate) axis_a: [f32; 4],
    axis_b: [f32; 4],
    pub(crate) reference_a: [f32; 4],
    pub(crate) reference_b: [f32; 4],
    limits: [f32; 4],
    motor: [f32; 4],
    feedback: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HistoryRecord {
    flags: [u32; 4],
    lambda_linear: [f32; 4],
    lambda_angular: [f32; 4],
    penalty_linear: [f32; 4],
    penalty_angular: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactRecord {
    ids: [u32; 4],
    point_gap: [f32; 4],
    normal_force: [f32; 4],
    relative_friction: [f32; 4],
    tangent_force: [f32; 4],
    anchor_a: [f32; 4],
    anchor_b: [f32; 4],
    terrain: [u32; 4],
    soil: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RayRecord {
    origin_max: [f32; 4],
    direction: [f32; 4],
    options: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HitRecord {
    point_distance: [f32; 4],
    normal: [f32; 4],
    ids: [u32; 4],
}

/// Articulation and collision pipelines shared between worlds on one device.
#[derive(Clone)]
pub struct RobotGpuContext {
    pub(crate) base: GpuContext,
    state_layout: wgpu::BindGroupLayout,
    layout: wgpu::BindGroupLayout,
    prepare: wgpu::ComputePipeline,
    prepare_terrain: wgpu::ComputePipeline,
    color: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    solve_local: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    feedback: wgpu::ComputePipeline,
    feedback_aggregate: wgpu::ComputePipeline,
    publish_aggregate: wgpu::ComputePipeline,
    raycast: wgpu::ComputePipeline,
    microstep_predict: Option<wgpu::ComputePipeline>,
    pipeline_layout: wgpu::PipelineLayout,
    // Compiled for the first world that has constraints beyond cold revolutes.
    extended: Arc<OnceLock<ExtendedPipelines>>,
    // Compiled for the first world with commands, retries or sleeping.
    interval: Arc<OnceLock<IntervalPipelines>>,
    // Compiled for the first world beyond the small-graph limits.
    large: Arc<OnceLock<LargePipelines>>,
}

struct ExtendedPipelines {
    prepare: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    solve_local: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    publish_aggregate: wgpu::ComputePipeline,
}

impl RobotGpuContext {
    pub async fn new(base: &GpuContext) -> Result<Self, Error> {
        let device = &base.device;
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 8
            || limits.max_bind_groups < 3
            || limits.max_compute_invocations_per_workgroup < MAX_GRAPH_BODIES as u32
            || limits.max_compute_workgroup_size_x < MAX_GRAPH_BODIES as u32
        {
            return Err(Error::DeviceLimits);
        }
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries = [true, true, false, false, false];
        let entries: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(index, read_only)| wgpu::BindGroupLayoutEntry {
                binding: index as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fidgets articulation bindings"),
            entries: &entries,
        });
        let state_entries = [0, 1, 3, 4].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 1 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: false }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let state_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fidgets articulation state bindings"),
            entries: &state_entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets articulation pipeline layout"),
            bind_group_layouts: &[Some(&state_layout), Some(&layout)],
            immediate_size: 0,
        });
        let shader = |label, source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let prepare_shader = shader("Fidgets contact preparation", PREPARE);
        let terrain_shader = shader("Fidgets terrain contact preparation", PREPARE_TERRAIN);
        let color_shader = shader("Fidgets constraint coloring", COLOR);
        let solver = shader("Fidgets articulation", SOLVER);
        let query = shader("Fidgets rays", QUERY);
        let pipeline = |entry, module: &wgpu::ShaderModule, layout: Option<&wgpu::PipelineLayout>| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let prepare = pipeline("robot_prepare", &prepare_shader, Some(&pipeline_layout));
        let prepare_terrain = pipeline("robot_prepare", &terrain_shader, Some(&pipeline_layout));
        let color = pipeline("robot_color", &color_shader, Some(&pipeline_layout));
        let solve = pipeline("robot_solve", &solver, Some(&pipeline_layout));
        let local_solver = shader("Fidgets articulation with local trial poses", LOCAL_SOLVER);
        let solve_local = pipeline("robot_solve", &local_solver, Some(&pipeline_layout));
        let finalize = pipeline("robot_finalize", &solver, Some(&pipeline_layout));
        let publish = pipeline("robot_publish", &solver, Some(&pipeline_layout));
        let feedback = pipeline("robot_feedback", &solver, Some(&pipeline_layout));
        let feedback_aggregate =
            pipeline("robot_feedback_aggregate", &solver, Some(&pipeline_layout));
        let publish_aggregate = pipeline("robot_publish_aggregate", &solver, Some(&pipeline_layout));
        let raycast = pipeline("raycast", &query, None);
        // The fused dispatch needs both the rigid and phase uniforms. A
        // device requested with just one can still use the copy-based path.
        let microstep_predict = (limits.max_uniform_buffers_per_shader_stage >= 2).then(|| {
            let microstep = shader("Fidgets staged prediction", rigid_shader!(include_str!("microstep.wgsl")));
            let microstep_entries = [
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Uniform,
            ];
            let microstep_entries = core::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: microstep_entries[i],
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            let microstep_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Fidgets microstep inputs and history"),
                entries: &microstep_entries,
            });
            let microstep_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Fidgets staged prediction layout"),
                bind_group_layouts: &[Some(&base.layout), Some(&microstep_layout)],
                immediate_size: 0,
            });

            pipeline("microstep_predict", &microstep, Some(&microstep_pipeline_layout))
        });
        if let Some(error) = error_scope.pop().await {
            return Err(Error::Pipeline(error));
        }
        Ok(Self {
            base: base.clone(),
            state_layout,
            layout,
            prepare,
            prepare_terrain,
            color,
            solve,
            solve_local,
            finalize,
            publish,
            feedback,
            feedback_aggregate,
            publish_aggregate,
            raycast,
            microstep_predict,
            pipeline_layout,
            extended: Arc::default(),
            interval: Arc::default(),
            large: Arc::default(),
        })
    }

    fn large(&self) -> &LargePipelines {
        self.large
            .get_or_init(|| LargePipelines::new(&self.base.device, &self.state_layout, &self.layout))
    }

    fn extended(&self) -> &ExtendedPipelines {
        self.extended.get_or_init(|| {
            let device = &self.base.device;
            let shader = |label, source: &'static str| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            };
            let prepare = shader("Fidgets jointed contact preparation", PREPARE);
            let solver = shader("Fidgets constrained articulation", SOLVER);
            let local = shader(
                "Fidgets constrained articulation with local trial poses",
                LOCAL_SOLVER,
            );
            let pipeline = |entry, module: &wgpu::ShaderModule| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.pipeline_layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("EXTENDED_WORLD", 1.0)],
                        ..Default::default()
                    },
                    cache: None,
                })
            };
            ExtendedPipelines {
                prepare: pipeline("robot_prepare", &prepare),
                solve: pipeline("robot_solve", &solver),
                solve_local: pipeline("robot_solve", &local),
                publish: pipeline("robot_publish", &solver),
                publish_aggregate: pipeline("robot_publish_aggregate", &solver),
            }
        })
    }
}

/// Everything that describes a [`RobotWorld`]. Fill in what a scene needs and
/// take the rest from `Default`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotScene<'a> {
    pub settings: Settings,
    pub bodies: &'a [Body],
    pub colliders: &'a [Collider],
    pub joints: &'a [RevoluteJoint],
    pub constraints: &'a [Constraint],
    pub constraint_settings: ConstraintSettings,
    pub disabled_body_pairs: &'a [[usize; 2]],
    /// Bodies of zero inverse mass that move at their given velocity.
    pub kinematic_bodies: &'a [usize],
    /// One group per collider, or empty. Colliders that share a nonzero group
    /// always collide if it is positive and never if it is negative. Zero and
    /// differing groups leave the decision to the membership masks. A group
    /// doesn't override joints, constraints or `disabled_body_pairs`.
    pub collision_groups: &'a [i32],
    /// Decay rate of every dynamic body's velocities, in 1/s.
    pub damping: f32,
    /// How often a rejected interval may be halved and tried again, up to 8.
    pub max_step_halvings: u32,
    /// Let resting groups of bodies fall asleep. An impulse, a new contact or
    /// joint, a moving support and any setter of the world wake them.
    pub sleeping: Option<Sleeping>,
    /// Collider pairs whose bounds may overlap at once in a world beyond the
    /// small-graph limits. Zero reserves 16 per dynamic collider. An interval
    /// that finds more is rejected, and `pair_usage` reports the need.
    pub pair_capacity: usize,
}

/// Pairs found by the device broad phase of a large world.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PairUsage {
    /// Pairs in the last accepted interval.
    pub active: usize,
    /// The most pairs that any interval needed since creation or reset.
    pub peak: usize,
    pub capacity: usize,
}

struct MicrostepPass {
    phases: [wgpu::BindGroup; MICROSTEP_FRAMES],
    history: wgpu::Buffer,
}

const EMPTY_JOINT: JointRecord = JointRecord {
    ids: [NONE, NONE, 0, 0],
    anchor_a: [0.0; 4],
    anchor_b: [0.0; 4],
    axis_a: [0.0; 4],
    axis_b: [0.0; 4],
    reference_a: [0.0; 4],
    reference_b: [0.0; 4],
    limits: [0.0; 4],
    motor: [0.0; 4],
    feedback: [0.0; 4],
};

// The GPU record retains the validated geometry. Joint observation
// uses the original references, as supplied by the caller.
struct HostJoint {
    record: JointRecord,
    observation_references: [Vec3; 2],
}

/// A fixed-topology GPU robot scene. Body radii belong to the simpler
/// `GpuWorld` and have no effect on this world's explicit collision shapes.
pub struct RobotWorld {
    context: RobotGpuContext,
    pub(crate) base: GpuWorld,
    joint_buffer: wgpu::Buffer,
    pair_buffer: wgpu::Buffer,
    microstep_joint_buffer: wgpu::Buffer,
    microstep_wrench_buffer: wgpu::Buffer,
    microstep_pass: Option<MicrostepPass>,
    microstep_prefix: usize,
    microstep_checkpoint: Option<wgpu::Buffer>,
    observation_buffer: wgpu::Buffer,
    observation_staging: wgpu::Buffer,
    microstep_history_staging: Option<wgpu::Buffer>,
    compact_feedback: bool,
    averaged_contacts: bool,
    aggregate_offset: u32,
    state_bindings: wgpu::BindGroup,
    bindings: wgpu::BindGroup,
    ray_body_bindings: wgpu::BindGroup,
    ray_collider_bindings: wgpu::BindGroup,
    collider_buffer: wgpu::Buffer,
    pub(crate) scratch: wgpu::Buffer,
    pair_count: u32,
    /// Colliders of every pair of a small graph.
    pairs: Vec<[u32; 2]>,
    contact_slots: u32,
    terrain_pairs: bool,
    body_count: usize,
    dynamic: Vec<bool>,
    collider_bodies: Vec<Option<usize>>,
    joints: Vec<HostJoint>,
    constraint_count: usize,
    point_joints: Vec<bool>,
    extended: bool,
    max_step_halvings: u32,
    sleeping: Option<Sleeping>,
    interval: Option<Box<Interval>>,
    large: Option<Box<LargeGraph>>,
    // Contact pairs that the next large snapshot copies without asking first.
    large_report_pairs: usize,
    microstep_joint_upload: Vec<JointRecord>,
    microstep_wrench_upload: Vec<[f32; 4]>,
    submitted_steps: u32,
    timestep_ranges: Vec<(u32, f32)>,
}

impl RobotWorld {
    /// Build stable collision candidates from masks, body ownership and explicit
    /// body-pair exclusions. Directly jointed links are also excluded.
    pub fn new(
        context: &RobotGpuContext,
        settings: Settings,
        bodies: &[Body],
        colliders: &[Collider],
        joints: &[RevoluteJoint],
        disabled_body_pairs: &[[usize; 2]],
    ) -> Result<Self, Error> {
        Self::from_scene(
            context,
            &RobotScene {
                settings,
                bodies,
                colliders,
                joints,
                disabled_body_pairs,
                ..Default::default()
            },
        )
    }

    /// Build a world that may also contain point joints, welds, springs and
    /// gears, or warm-started revolute joints.
    pub fn from_scene(context: &RobotGpuContext, scene: &RobotScene<'_>) -> Result<Self, Error> {
        Self::build(context, scene, false)
    }

    /// A coupled world adds terms to the bodies, for which only the large-graph
    /// path has room.
    pub(crate) fn build(
        context: &RobotGpuContext,
        scene: &RobotScene<'_>,
        coupled: bool,
    ) -> Result<Self, Error> {
        let &RobotScene {
            settings,
            bodies,
            colliders,
            joints,
            constraints,
            constraint_settings,
            disabled_body_pairs,
            kinematic_bodies,
            collision_groups,
            damping,
            max_step_halvings,
            sleeping,
            pair_capacity: _,
        } = scene;
        constraint_settings.validate()?;
        let extended = !constraints.is_empty()
            || constraint_settings.revolute_warm_start > 0.0
            || sleeping.is_some();
        if !collision_groups.is_empty() && collision_groups.len() != colliders.len() {
            return Err(Error::InvalidInput("collision groups must match the colliders"));
        }
        if max_step_halvings > MAX_HALVINGS {
            return Err(Error::InvalidInput("a step can be halved at most eight times"));
        }
        check_finest_step(settings.dt, max_step_halvings)?;
        if !valid_damping(damping) {
            return Err(Error::InvalidInput(INVALID_DAMPING));
        }
        if let Some(policy) = sleeping {
            let limits = [policy.linear_velocity, policy.angular_velocity];
            if !limits.into_iter().all(|limit| (0.0..=1.0e6).contains(&limit))
                || !(policy.delay > 0.0 && policy.delay <= 1.0e6)
            {
                return Err(Error::InvalidInput("invalid sleeping thresholds"));
            }
        }
        let mut kinematic = Vec::new();
        if !kinematic_bodies.is_empty() {
            kinematic.resize(bodies.len(), false);
            for &index in kinematic_bodies {
                if bodies.get(index).is_none_or(|body| body.inverse_mass != 0.0) {
                    return Err(Error::InvalidBody(index));
                }
                kinematic[index] = true;
            }
        }
        let device = &context.base.device;
        let hulls = colliders
            .iter()
            .enumerate()
            .map(|(index, collider)| match &collider.shape {
                ColliderShape::ConvexHull { points } => CookedHull::build(points)
                    .map(Some)
                    .ok_or(Error::InvalidCollider(index)),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let shape_records = colliders.iter().zip(&hulls).try_fold(
            colliders.len() + 1,
            |count, (collider, hull)| {
                let extra = match &collider.shape {
                    ColliderShape::HeightField { heights, .. } => heights.len().div_ceil(16),
                    _ => hull.as_ref().map_or(0, CookedHull::record_count),
                } + collider.terrain_map.as_ref().map_or(0, terrain_map_records);
                count.checked_add(extra).ok_or(Error::DeviceLimits)
            },
        )?;
        check_storage(device, shape_records, size_of::<ColliderRecord>(), false)?;
        let mut shapes = vec![ColliderRecord::zeroed(); colliders.len() + 1];
        shapes.reserve_exact(shape_records - shapes.len());
        shapes[0].ids[0] = colliders.len() as u32;
        shapes[0].center_radius = [
            constraint_settings.alpha,
            constraint_settings.beta_linear,
            constraint_settings.beta_angular,
            constraint_settings.gamma,
        ];
        shapes[0].rotation[0] = constraint_settings.revolute_warm_start;
        for (index, (collider, hull)) in colliders.iter().zip(&hulls).enumerate() {
            shapes[index + 1] =
                pack_collider(collider, bodies.len(), shapes.len() as u32, hull.as_ref())
                    .ok_or(Error::InvalidCollider(index))?;
            if let ColliderShape::HeightField { heights, .. } = &collider.shape {
                shapes.extend(heights.chunks(16).map(pack_height_samples));
            }
            if let Some(hull) = hull {
                pack_hull_records(hull, &mut shapes);
            }
            if let Some(map) = &collider.terrain_map {
                let offset = shapes.len() as u32;
                shapes[index + 1].terrain[1..].copy_from_slice(&[map.rows, map.columns, offset]);
                shapes[index + 1].material[2] = map
                    .materials
                    .iter()
                    .filter_map(|material| material.soil.map(|soil| soil.max_sinkage))
                    .fold(0.0, f32::max);
                shapes.extend(pack_terrain_map(map).ok_or(Error::InvalidCollider(index))?);
            }
        }
        let mut joint_records = joints
            .iter()
            .enumerate()
            .map(|(index, joint)| {
                pack_joint(*joint, bodies.len()).ok_or(Error::InvalidJoint(index))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let slot_count = joints.len().max(1) + constraints.len();
        // Small graphs list their pairs here. Others leave that to the device.
        let small_pairs = if coupled
            || bodies.len() > MAX_GRAPH_BODIES
            || slot_count > MAX_JOINT_COUNT
        {
            None
        } else {
            collision_pairs(
                colliders,
                &hulls,
                bodies.len(),
                joints,
                constraints,
                collision_groups,
                disabled_body_pairs,
            )?
        };
        let is_large = small_pairs.is_none();
        let mut pair_records = small_pairs.unwrap_or_default();
        let pair_count = pair_records.len() as u32;
        let pairs: Vec<_> = pair_records.iter().map(|pair| [pair.ids[0], pair.ids[1]]).collect();
        let terrain_pairs = pair_records.iter().any(|pair| {
            pair.ids[..2].iter().any(|&id| {
                matches!(
                    colliders[id as usize].shape,
                    ColliderShape::HeightField { .. }
                )
            })
        });
        let scratch_records = if is_large {
            Vec::new()
        } else {
            graph_scratch(bodies.len(), &pair_records, colliders, joints, constraints)
        };
        if joint_records.is_empty() {
            joint_records.push(EMPTY_JOINT);
        }
        let revolute_records = joint_records.len();
        for (index, constraint) in constraints.iter().enumerate() {
            joint_records.push(
                constraint
                    .pack(bodies)
                    .ok_or(Error::InvalidConstraint(index))?,
            );
        }
        let mut base = GpuWorld::new(&context.base, settings, bodies, &[])?;
        let large = is_large
            .then(|| {
                let inputs = LargeInputs {
                    coupled,
                    direct: context.base.direct_dispatches,
                    ..large_inputs(scene, &hulls, slot_count, extended)?
                };
                LargeGraph::new(device, &context.base.queue, context.large(), &base.status, inputs)
            })
            .transpose()?;
        if pair_records.is_empty() {
            pair_records.push(ContactRecord {
                ids: [NONE; 4],
                ..ContactRecord::zeroed()
            });
        }
        check_storage(device, joint_records.len(), size_of::<JointRecord>(), false)?;
        let contact_slots = large
            .as_ref()
            .map_or(pair_records.len() * MANIFOLD_CAPACITY, |(graph, _)| {
                graph.contact_slots()
            });
        // A large graph keeps its report header in the scratch buffer.
        let history_records = contact_slots + usize::from(!is_large);
        let history_bytes = check_storage(device, history_records, CONTACT_BYTES, true)?;
        let compact_bytes = check_storage(
            device,
            contact_slots + 2 + COMPACT_CONTACT_CAPACITY,
            CONTACT_BYTES,
            false,
        );
        // Small worlds already have a short report. Large worlds near the
        // device's buffer limit can keep using the original full snapshot.
        let compact_feedback =
            !is_large && contact_slots > COMPACT_CONTACT_CAPACITY && compact_bytes.is_ok();
        let normal_records = if compact_feedback {
            contact_slots + 2 + COMPACT_CONTACT_CAPACITY
        } else {
            contact_slots + 1
        };
        let aggregate_offset = normal_records as u32;
        let aggregate_bytes = check_storage(
            device,
            normal_records + contact_slots + 1,
            CONTACT_BYTES,
            true,
        );
        let averaged_contacts = !is_large && aggregate_bytes.is_ok();
        let observation_bytes = if compact_feedback {
            if averaged_contacts {
                aggregate_bytes?
            } else {
                compact_bytes?
            }
        } else if averaged_contacts {
            aggregate_bytes?
        } else {
            history_bytes
        };
        if averaged_contacts {
            shapes[0].ids[1] = aggregate_offset;
        }
        check_storage(device, scratch_records.len(), size_of::<u32>(), false)?;
        if !kinematic.is_empty() {
            base.set_kinematic(kinematic, bodies)?;
        }
        if damping != 0.0 {
            base.set_field(settings.gravity, damping)?;
        }
        // Large worlds read back only the contacts in use.
        let staging_bytes = base.snapshot_bytes() + if is_large { 0 } else { history_bytes };
        if staging_bytes > device.limits().max_buffer_size {
            return Err(Error::DeviceLimits);
        }
        let collider_buffer = upload(
            device,
            "Fidgets colliders",
            &shapes,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let joint_buffer = upload(
            device,
            "Fidgets joints",
            &joint_records,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let microstep_joint_buffer = allocate(
            device,
            "Fidgets microstep joints",
            (MICROSTEP_FRAMES * revolute_records * size_of::<JointRecord>()) as u64,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let microstep_wrench_buffer = allocate(
            device,
            "Fidgets microstep wrenches",
            (MICROSTEP_FRAMES * bodies.len().max(1) * 2 * size_of::<[f32; 4]>()) as u64,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let pair_usage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let pair_buffer = if is_large {
            allocate(device, "Fidgets trial contacts", history_bytes, pair_usage)
        } else {
            let contact_records: Vec<_> = pair_records
                .iter()
                .flat_map(|pair| [*pair; MANIFOLD_CAPACITY])
                .collect();
            upload(device, "Fidgets trial contact pairs", &contact_records, pair_usage)
        };
        let observation_buffer = allocate(
            device,
            "Fidgets accepted contacts",
            observation_bytes,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let observation_staging = allocate(
            device,
            "Fidgets robot snapshot",
            staging_bytes,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let history_staging_bytes =
            staging_bytes + (MICROSTEP_FRAMES - 1) as u64 * bodies.len() as u64 * BODY_BYTES as u64;
        let microstep_history_staging = (history_staging_bytes <= device.limits().max_buffer_size)
            .then(|| {
                allocate(
                    device,
                    "Fidgets microstep history",
                    history_staging_bytes,
                    Usage::MAP_READ | Usage::COPY_DST,
                )
            });
        let device_history_size = ((MICROSTEP_FRAMES - 1) * bodies.len() * BODY_BYTES)
            .max(BODY_BYTES) as u64;
        let storage_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        let microstep_pass = context.microstep_predict.as_ref()
            .filter(|_| {
                averaged_contacts
                    && microstep_history_staging.is_some()
                    && microstep_joint_buffer.size() <= storage_limit
                    && microstep_wrench_buffer.size() <= storage_limit
                    && device_history_size <= storage_limit
                    && device_history_size <= device.limits().max_buffer_size
            })
            .map(|pipeline| {
                let history = allocate(
                    device,
                    "Fidgets device microstep history",
                    device_history_size,
                    Usage::STORAGE | Usage::COPY_SRC,
                );
                let layout = pipeline.get_bind_group_layout(1);
                let phases = core::array::from_fn(|phase| {
                    let parameters = upload(
                        device,
                        "Fidgets microstep parameters",
                        &[
                            phase as u32,
                            bodies.len() as u32,
                            revolute_records as u32,
                            0,
                        ],
                        Usage::UNIFORM,
                    );
                    bind(
                        device,
                        &layout,
                        &[
                            &joint_buffer,
                            &microstep_joint_buffer,
                            &microstep_wrench_buffer,
                            &history,
                            &parameters,
                        ],
                    )
                });
                MicrostepPass { phases, history }
            });
        let (large, scratch) = match large {
            Some((graph, scratch)) => {
                graph.reset(&context.base.queue, &scratch);
                (Some(Box::new(graph)), scratch)
            }
            None => {
                let scratch = upload(
                    device,
                    "Fidgets inertial targets and constraint graph",
                    &scratch_records,
                    Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
                );
                (None, scratch)
            }
        };
        let state_bindings = bind_slots(
            device,
            &context.state_layout,
            [
                (0, &base.bodies),
                (1, &base.params),
                (3, &base.candidates),
                (4, &base.status),
            ],
        );
        let bindings = bind(
            device,
            &context.layout,
            &[
                &collider_buffer,
                &joint_buffer,
                &pair_buffer,
                &observation_buffer,
                &scratch,
            ],
        );
        let ray_body_bindings = bind(
            device,
            &context.raycast.get_bind_group_layout(0),
            &[&base.bodies],
        );
        let ray_collider_bindings = bind(
            device,
            &context.raycast.get_bind_group_layout(1),
            &[&collider_buffer],
        );
        let mut world = Self {
            context: context.clone(),
            base,
            joint_buffer,
            pair_buffer,
            microstep_joint_buffer,
            microstep_wrench_buffer,
            microstep_pass,
            microstep_prefix: 0,
            microstep_checkpoint: None,
            observation_buffer,
            observation_staging,
            microstep_history_staging,
            compact_feedback,
            averaged_contacts,
            aggregate_offset,
            state_bindings,
            bindings,
            ray_body_bindings,
            ray_collider_bindings,
            collider_buffer,
            scratch,
            pair_count,
            pairs,
            contact_slots: contact_slots as u32,
            terrain_pairs,
            body_count: bodies.len(),
            dynamic: bodies.iter().map(|body| body.inverse_mass > 0.0).collect(),
            collider_bodies: colliders.iter().map(|collider| collider.body).collect(),
            joints: joints
                .iter()
                .zip(joint_records)
                .map(|(joint, record)| HostJoint {
                    record,
                    observation_references: joint.references.map(Vec3::from_array),
                })
                .collect(),
            constraint_count: constraints.len(),
            point_joints: constraints.iter().map(|c| matches!(c, Constraint::Point(_))).collect(),
            extended,
            max_step_halvings,
            sleeping,
            interval: None,
            large,
            large_report_pairs: 0,
            microstep_joint_upload: Vec::new(),
            microstep_wrench_upload: Vec::new(),
            submitted_steps: 0,
            timestep_ranges: Vec::new(),
        };
        if sleeping.is_some() || max_step_halvings > 0 {
            world.interval()?;
        }
        Ok(world)
    }

    /// The solver of a coupled world with its bindings.
    pub(crate) fn coupled_parts(&self) -> (&LargeGraph, [&wgpu::BindGroup; 2]) {
        let large = self.large.as_deref().expect("coupled worlds use the large-graph path");
        (large, [&self.state_bindings, &self.bindings])
    }

    /// Count steps that a coupled world has queued.
    pub(crate) fn count_steps(&mut self, steps: u32) -> Result<(), Error> {
        self.base.count_steps(steps)?;
        self.record_steps(self.submitted_steps + steps);
        Ok(())
    }

    /// Continue from the last of `completed` accepted steps after a rejection.
    pub(crate) fn clear_fault(&mut self, completed: u32) {
        self.context.base.queue.write_buffer(&self.base.status, 0, &[0; 4]);
        self.base.rewind_submissions(self.submitted_steps - completed);
        self.submitted_steps = completed;
        self.timestep_ranges.retain(|&(end, _)| end < completed);
        self.timestep_ranges.push((completed, self.base.settings().dt));
    }

    fn interval(&mut self) -> Result<&mut Interval, Error> {
        if self.interval.is_none() {
            let device = &self.context.base.device;
            let slots = self.joint_slots() as u32;
            let record_bytes = CONTACT_BYTES as u64;
            let contact_records = if self.averaged_contacts {
                self.aggregate_offset + self.contact_slots + 1
            } else {
                (self.observation_buffer.size() / record_bytes) as u32
            };
            let interval = Interval::new(
                device,
                self.context
                    .interval
                    .get_or_init(|| IntervalPipelines::new(device)),
                &self.context.state_layout,
                &self.base,
                self.max_step_halvings,
                self.sleeping,
                &IntervalInputs {
                    contacts: &self.observation_buffer,
                    graph: &self.scratch,
                    joints: &self.joint_buffer,
                    trial_contacts: &self.pair_buffer,
                    colliders: &self.collider_buffer,
                    contact_records,
                    aggregate_record: if self.averaged_contacts {
                        self.aggregate_offset + self.contact_slots
                    } else {
                        0
                    },
                    history_records: if self.extended { slots } else { 0 },
                    history_word: self.history_word(),
                    dirty_word: self.large.as_ref().map_or(COLOR_CACHE_DIRTY_WORD - 2, |large| {
                        4 * large.schedule_lane() as usize
                    }),
                    pair_lanes: self
                        .large
                        .as_ref()
                        .map(|large| (large.schedule_lane() + 1, large.accepted_lanes())),
                    body_count: self.body_count as u32,
                    joint_count: slots,
                    first_constraint: self.joints.len().max(1) as u32,
                    edge_count: slots + self.contact_slots / MANIFOLD_CAPACITY as u32,
                },
            )?;
            self.interval = Some(Box::new(interval));
        }
        Ok(self.interval.as_mut().expect("interval stages were just built"))
    }

    // Edits that can set resting bodies in motion wake all of them.
    fn wake(&self) {
        if let Some(interval) = self.interval.as_deref().filter(|interval| interval.sleeping()) {
            interval.wake(&self.context.base.queue);
        }
    }

    fn check_command(&self, step: u32, body: usize, kinematic: bool) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        if step < self.submitted_steps {
            return Err(Error::InvalidInput("the step of a command is already submitted"));
        }
        let valid = body < self.body_count
            && if kinematic { self.base.is_kinematic(body) } else { self.dynamic[body] };
        valid.then_some(()).ok_or(Error::InvalidBody(body))
    }

    /// Steps submitted since creation or the last reset. Scheduled commands
    /// use this count.
    pub fn submitted_steps(&self) -> u32 {
        self.submitted_steps
    }

    /// Apply an impulse to a dynamic body at the start of the next step.
    pub fn apply_impulse(&mut self, body: usize, impulse: Impulse) -> Result<(), Error> {
        self.schedule_impulse(self.submitted_steps, body, impulse)
    }

    /// Apply an impulse at the start of the given step. World points are
    /// measured from the body's pose at that time.
    pub fn schedule_impulse(&mut self, step: u32, body: usize, impulse: Impulse) -> Result<(), Error> {
        self.check_command(step, body, false)?;
        self.interval()?.push_impulse(step, body, impulse)
    }

    /// Change a kinematic body's prescribed velocity from the next step on.
    pub fn set_kinematic_velocity(
        &mut self,
        body: usize,
        linear: [f32; 3],
        angular: [f32; 3],
    ) -> Result<(), Error> {
        self.schedule_kinematic_velocity(self.submitted_steps, body, linear, angular)
    }

    /// Change a kinematic body's prescribed velocity from the given step on.
    pub fn schedule_kinematic_velocity(
        &mut self,
        step: u32,
        body: usize,
        linear: [f32; 3],
        angular: [f32; 3],
    ) -> Result<(), Error> {
        self.check_command(step, body, true)?;
        self.interval()?.push_kinematic(step, body, linear, angular)
    }

    /// Replace the decay rate of all dynamic velocities, in 1/s.
    pub fn set_damping(&mut self, damping: f32) -> Result<(), Error> {
        if !valid_damping(damping) {
            return Err(Error::InvalidInput(INVALID_DAMPING));
        }
        self.set_field(self.base.settings().gravity, damping)
    }

    pub fn set_gravity(&mut self, gravity: [f32; 3]) -> Result<(), Error> {
        self.set_field(gravity, self.base.damping())
    }

    fn set_field(&mut self, gravity: [f32; 3], damping: f32) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        self.base.set_field(gravity, damping)?;
        self.update_interval_settings();
        Ok(())
    }

    fn update_interval_settings(&self) {
        if let Some(interval) = &self.interval {
            interval.update_settings(&self.context.base.queue, &self.base);
        }
        self.wake();
    }

    fn interval_report(&mut self) -> Result<Option<(StepReport, Activity)>, Error> {
        self.require_closed_microstep_batch()?;
        let Some(interval) = &self.interval else {
            return Ok(None);
        };
        let staging = allocate(
            &self.context.base.device,
            "Fidgets interval report",
            REPORT_BYTES,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let mut commands = self.base.encoder();
        commands.copy_buffer_to_buffer(interval.state(), 0, &staging, 0, REPORT_BYTES);
        readback(&self.context.base, commands, &staging, REPORT_BYTES, |bytes| {
            Some(Interval::unpack_report(bytes))
        })
    }

    /// Read how the last interval was subdivided. Worlds without
    /// `max_step_halvings` report one attempt at most.
    pub fn step_report(&mut self) -> Result<StepReport, Error> {
        Ok(self.interval_report()?.unwrap_or_default().0)
    }

    /// Count awake and sleeping bodies, or `None` if the world never sleeps.
    pub fn activity(&mut self) -> Result<Option<Activity>, Error> {
        if self.sleeping.is_none() {
            return Ok(None);
        }
        Ok(self.interval_report()?.map(|(_, activity)| activity))
    }

    /// Queue simulation steps using device-resident body, joint and contact state.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        if steps == 0 {
            return Ok(());
        }
        let mut commands = self.base.encoder();
        self.encode_advance(&mut commands, steps, false, false)?;
        self.context.base.queue.submit([commands.finish()]);
        Ok(())
    }

    fn encode_advance(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        steps: u32,
        compact_feedback: bool,
        aggregate_contacts: bool,
    ) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        self.encode_steps(commands, steps, compact_feedback, aggregate_contacts, None)
    }

    fn encode_steps(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        steps: u32,
        compact_feedback: bool,
        aggregate_contacts: bool,
        microstep_offset: Option<usize>,
    ) -> Result<(), Error> {
        let submitted_steps =
            self.submitted_steps
                .checked_add(steps)
                .ok_or(Error::InvalidInput(
                    "submitted step count exceeds u32; reset the world to clear it",
                ))?;
        let contact_groups = self.pair_count.max(1).div_ceil(WORKGROUP_SIZE);
        let slots = self.joint_slots();
        let report_items = if self.extended {
            self.contact_slots.max(slots as u32)
        } else {
            self.contact_slots
        };
        let report_groups = report_items.div_ceil(WORKGROUP_SIZE);
        let body_groups = (self.body_count as u32).max(1).div_ceil(WORKGROUP_SIZE);
        let context = &self.context;
        let extended = self.extended.then(|| context.extended());
        let prepare = extended.map_or(&context.prepare, |pipelines| &pipelines.prepare);
        let bindings = &self.bindings;
        let state = &self.state_bindings;
        let terrain_pairs = self.terrain_pairs;
        let microstep = self.microstep_pass.as_ref().zip(microstep_offset);
        let stage_groups =
            body_groups.max((self.joints.len().max(1) as u32).div_ceil(WORKGROUP_SIZE));
        let publish = match (extended, aggregate_contacts) {
            (None, false) => &context.publish,
            (None, true) => &context.publish_aggregate,
            (Some(pipelines), false) => &pipelines.publish,
            (Some(pipelines), true) => &pipelines.publish_aggregate,
        };
        let large = self.large.as_deref();
        let local_solve =
            large.is_none() && self.body_count <= LOCAL_SOLVE_LIMIT && slots <= LOCAL_SOLVE_LIMIT;
        let solve = match (extended, local_solve) {
            (None, true) => &context.solve_local,
            (None, false) => &context.solve,
            (Some(pipelines), true) => &pipelines.solve_local,
            (Some(pipelines), false) => &pipelines.solve,
        };
        let solve_step = |pass: &mut wgpu::ComputePass<'_>, state: &wgpu::BindGroup, activity: &[&Stage]| {
            if let Some(large) = large {
                large.solve(pass, [state, bindings], activity);
                return;
            }
            pass.set_pipeline(prepare);
            pass.set_bind_group(0, state, &[]);
            pass.set_bind_group(1, bindings, &[]);
            pass.dispatch_workgroups(contact_groups.max(body_groups), 1, 1);
            if terrain_pairs {
                pass.set_pipeline(&context.prepare_terrain);
                pass.dispatch_workgroups(contact_groups, 1, 1);
            }
            if !activity.is_empty() {
                for stage in activity {
                    stage.run(pass);
                }
                pass.set_bind_group(0, state, &[]);
                pass.set_bind_group(1, bindings, &[]);
            }
            if !local_solve {
                pass.set_pipeline(&context.color);
                pass.dispatch_workgroups(1, 1, 1);
            }
            pass.set_pipeline(solve);
            pass.dispatch_workgroups(1, 1, 1);
            if !local_solve {
                pass.set_pipeline(&context.finalize);
                pass.dispatch_workgroups(body_groups, 1, 1);
            }
        };
        let publish_step = |pass: &mut wgpu::ComputePass<'_>, state: &wgpu::BindGroup| {
            if let Some(large) = large {
                large.publish(pass, [state, bindings]);
                return;
            }
            pass.set_pipeline(publish);
            pass.set_bind_group(0, state, &[]);
            pass.set_bind_group(1, bindings, &[]);
            pass.dispatch_workgroups(report_groups, 1, 1);
        };
        let report = |pass: &mut wgpu::ComputePass<'_>| {
            if compact_feedback {
                let feedback = if aggregate_contacts {
                    &context.feedback_aggregate
                } else {
                    &context.feedback
                };
                pass.set_pipeline(feedback);
                pass.set_bind_group(0, state, &[]);
                pass.set_bind_group(1, bindings, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        };
        let range = self.submitted_steps..submitted_steps;
        if let Some(interval) = self
            .interval
            .as_deref_mut()
            .filter(|interval| interval.always() || interval.has_commands(range.clone()))
        {
            interval.upload_commands(&context.base.device, range.clone());
            self.base.count_steps(steps)?;
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fidgets guarded intervals"),
                timestamp_writes: None,
            });
            let base = &self.base;
            let mut substep = |pass: &mut wgpu::ComputePass<'_>,
                               predict: &wgpu::BindGroup,
                               state: &wgpu::BindGroup,
                               activity: &[&Stage]| {
                pass.set_pipeline(&context.base.step);
                pass.set_bind_group(0, predict, &[]);
                pass.dispatch_workgroups(body_groups, 1, 1);
                solve_step(pass, state, activity);
                if !local_solve {
                    pass.set_pipeline(&context.base.commit);
                    pass.set_bind_group(0, predict, &[]);
                    pass.dispatch_workgroups(body_groups, 1, 1);
                }
                publish_step(pass, state);
            };
            for step in range {
                let whole = (base.state_bind_group(), state);
                if interval.needed(step) {
                    interval.encode(&mut pass, step, whole, &mut substep);
                } else {
                    substep(&mut pass, whole.0, whole.1, &[]);
                }
            }
            report(&mut pass);
            drop(pass);
            self.record_steps(submitted_steps);
            return Ok(());
        }
        let mut remaining = steps;
        self.base.encode_steps(
            commands,
            steps,
            local_solve,
            |pass, phase, rigid_state| {
                let Some((microstep, offset)) = microstep else { return false };
                let pipeline = context.microstep_predict.as_ref()
                    .expect("staged microstep bindings require the fused pipeline");
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, rigid_state, &[]);
                pass.set_bind_group(1, &microstep.phases[offset + phase as usize], &[]);
                pass.dispatch_workgroups(stage_groups, 1, 1);
                true
            },
            |pass| solve_step(pass, state, &[]),
            |pass| {
                publish_step(pass, state);
                remaining -= 1;
                if remaining == 0 {
                    report(pass);
                }
            },
        )?;
        if steps != 0 {
            self.record_steps(submitted_steps);
        }
        Ok(())
    }

    fn record_steps(&mut self, submitted_steps: u32) {
        let dt = self.base.settings().dt;
        match self.timestep_ranges.last_mut() {
            Some((end, previous_dt)) if *previous_dt == dt => *end = submitted_steps,
            _ => self.timestep_ranges.push((submitted_steps, dt)),
        }
        self.submitted_steps = submitted_steps;
    }

    fn history_word(&self) -> usize {
        if self.large.is_some() { large::HISTORY_WORD } else { HISTORY_WORD }
    }

    // Joint records, with a placeholder where constraints follow no joints.
    fn joint_slots(&self) -> usize {
        self.joints.len().max(1) + self.constraint_count
    }

    /// Let go of the two ends of a [`PointJoint`](crate::PointJoint) for good, as
    /// if it had broken. The bodies still don't collide with each other.
    pub fn release_constraint(&mut self, index: usize) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        if !self.point_joints.get(index).copied().unwrap_or(false) {
            return Err(Error::InvalidConstraint(index));
        }
        let slot = self.joints.len().max(1) + index;
        let flag = std::mem::offset_of!(HistoryRecord, flags) + size_of::<u32>();
        let offset = (self.history_word() + slot * HISTORY_WORDS) * size_of::<u32>() + flag;
        self.context.base.queue.write_buffer(&self.scratch, offset as u64, &1u32.to_ne_bytes());
        Ok(())
    }

    /// Read the accepted state of every constraint, in creation order.
    pub fn constraint_states(&mut self) -> Result<Vec<ConstraintState>, Error> {
        self.require_closed_microstep_batch()?;
        if self.constraint_count == 0 {
            return Ok(Vec::new());
        }
        let first = self.joints.len().max(1);
        let size = (self.constraint_count * size_of::<HistoryRecord>()) as u64;
        let staging = allocate(
            &self.context.base.device,
            "Fidgets constraint readback",
            size,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let mut commands = self.base.encoder();
        let offset = (self.history_word() + first * HISTORY_WORDS) * size_of::<u32>();
        commands.copy_buffer_to_buffer(&self.scratch, offset as u64, &staging, 0, size);
        readback(&self.context.base, commands, &staging, size, |bytes| {
            records::<HistoryRecord, { size_of::<HistoryRecord>() }>(bytes)
                .map(|state| ConstraintState {
                    broken: state.flags[1] != 0,
                    linear_multiplier: xyz(state.lambda_linear),
                    angular_multiplier: xyz(state.lambda_angular),
                    gear_angles: [state.lambda_linear[2], state.lambda_linear[3]],
                })
                .collect()
        })
    }

    pub fn set_wrench(
        &mut self,
        body: usize,
        force: [f32; 3],
        torque: [f32; 3],
    ) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        self.base.set_wrench(body, force, torque)?;
        self.wake();
        Ok(())
    }

    /// Replace one collider's Coulomb coefficient without changing scene topology.
    pub fn set_collider_friction(&mut self, index: usize, friction: f32) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        if index >= self.collider_bodies.len() || !(0.0..=4.0).contains(&friction) {
            return Err(Error::InvalidCollider(index));
        }
        let offset = (index + 1) * size_of::<ColliderRecord>()
            + std::mem::offset_of!(ColliderRecord, half_friction)
            + 3 * size_of::<f32>();
        self.context.base.queue.write_buffer(
            &self.collider_buffer,
            offset as u64,
            bytemuck::bytes_of(&friction),
        );
        self.wake();
        Ok(())
    }

    /// Replace the fixed interval used by subsequently submitted simulation steps.
    pub fn set_timestep(&mut self, dt: f32) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        check_finest_step(dt, self.max_step_halvings)?;
        self.base.set_timestep(dt)?;
        self.update_interval_settings();
        Ok(())
    }

    /// Replace a joint position drive for subsequent intervals.
    pub fn set_motor(&mut self, joint: usize, motor: PositionMotor) -> Result<(), Error> {
        self.set_drive(
            joint,
            0.0,
            pack_motor(motor).ok_or(Error::InvalidJoint(joint))?,
            [0.0; 4],
        )
    }

    /// Replace a position drive with a persistent, torque-limited joint effort.
    /// Positive torque acts on B along the hinge axis and on A in opposition.
    pub fn set_joint_effort(
        &mut self,
        joint: usize,
        torque: f32,
        max_torque: f32,
    ) -> Result<(), Error> {
        if torque.abs() > 1.0e6 || !torque.is_finite() || !(0.0..=1.0e6).contains(&max_torque) {
            return Err(Error::InvalidJoint(joint));
        }
        self.set_drive(joint, 1.0, [torque, 0.0, 0.0, max_torque], [0.0; 4])
    }

    /// Replace a drive with GPU-evaluated joint feedback. `reference_angle` is
    /// advanced by `target_velocity` from this call's submitted-step anchor.
    pub fn set_joint_feedback(
        &mut self,
        joint: usize,
        drive: JointFeedbackDrive,
    ) -> Result<(), Error> {
        if !valid_feedback_drive(drive) {
            return Err(Error::InvalidJoint(joint));
        }
        self.set_drive(
            joint,
            2.0,
            [
                drive.torque,
                drive.stiffness,
                drive.damping,
                drive.max_torque,
            ],
            [
                drive.reference_angle,
                drive.reference_velocity,
                drive.target_velocity,
                drive.max_correction,
            ],
        )
    }

    fn set_drive(
        &mut self,
        index: usize,
        mode: f32,
        parameters: [f32; 4],
        feedback: [f32; 4],
    ) -> Result<(), Error> {
        self.require_closed_microstep_batch()?;
        let joint = self.joints.get(index).ok_or(Error::InvalidJoint(index))?;
        let [lower, upper, _, _] = joint.record.limits;
        let data = [
            [lower, upper, mode, f32::from_bits(self.submitted_steps)],
            parameters,
            feedback,
        ];
        let offset = index * size_of::<JointRecord>() + std::mem::offset_of!(JointRecord, limits);
        self.context.base.queue.write_buffer(
            &self.joint_buffer,
            offset as u64,
            bytemuck::bytes_of(&data),
        );
        self.wake();
        Ok(())
    }

    /// Restore body state and clear accepted contacts, preserving topology and drive settings.
    pub fn reset(&mut self, bodies: &[Body]) -> Result<(), Error> {
        self.cancel_microstep_batch();
        self.base.reset(bodies)?;
        if let Some(large) = &self.large {
            large.reset(&self.context.base.queue, &self.scratch);
        } else {
            self.context.base.queue.write_buffer(
                &self.scratch,
                (COLOR_CACHE_DIRTY_WORD * size_of::<u32>()) as u64,
                bytemuck::bytes_of(&[1u32, 1]),
            );
        }
        if self.extended && self.large.is_none() {
            self.context.base.queue.write_buffer(
                &self.scratch,
                (HISTORY_WORD * size_of::<u32>()) as u64,
                bytemuck::cast_slice(&vec![HistoryRecord::zeroed(); self.joint_slots()]),
            );
        }
        if let Some(interval) = &mut self.interval {
            interval.reset(&self.context.base.queue);
        }
        let mut commands = self.base.encoder();
        if self.large.is_none() {
            commands.clear_buffer(&self.observation_buffer, 0, None);
        }
        self.context.base.queue.submit([commands.finish()]);
        let anchor = 0.0f32;
        let offset = std::mem::offset_of!(JointRecord, limits) + 3 * size_of::<f32>();
        for index in 0..self.joints.len() {
            self.context.base.queue.write_buffer(
                &self.joint_buffer,
                (index * size_of::<JointRecord>() + offset) as u64,
                bytemuck::bytes_of(&anchor),
            );
        }
        self.submitted_steps = 0;
        self.timestep_ranges.clear();
        Ok(())
    }

    /// Submit the intervals and request their accepted feedback in the same
    /// command buffer. Returns the same ordered contacts as a full snapshot.
    pub fn advance_and_snapshot(&mut self, steps: u32) -> Result<RobotSnapshot, Error> {
        if steps == 0 {
            return self.snapshot();
        }
        let mut commands = self.base.encoder();
        self.encode_advance(&mut commands, steps, self.compact_feedback, false)?;
        if self.large.is_some() {
            return self.large_snapshot(commands);
        }
        if !self.compact_feedback {
            return self.full_snapshot(commands);
        }
        let extra = Some((
            &self.observation_buffer,
            (self.contact_slots as u64 + 1) * CONTACT_BYTES as u64,
            &self.observation_staging,
            ((COMPACT_CONTACT_CAPACITY + 1) * CONTACT_BYTES) as u64,
        ));
        let compact = self
            .base
            .snapshot_from_encoder(commands, extra, |state, bytes| {
                let (header, points) = bytes.split_at(CONTACT_BYTES);
                let [count, colors, assignment_rounds, _] =
                    bytemuck::pod_read_unaligned::<ContactRecord>(header).ids;
                if count as usize > COMPACT_CONTACT_CAPACITY {
                    return None;
                }
                let valid_bytes = count as usize * CONTACT_BYTES;
                let mut contacts: Vec<_> =
                    records::<ContactRecord, CONTACT_BYTES>(&points[..valid_bytes]).collect();
                // Atomic append order is unspecified. Restore the collision pair
                // and manifold order of the public full snapshot.
                contacts.sort_unstable_by_key(|contact| {
                    [contact.ids[0], contact.ids[1], contact.ids[3]]
                });
                Some(self.unpack_snapshot(
                    state,
                    contacts.into_iter(),
                    RobotSchedule {
                        colors,
                        assignment_rounds,
                    },
                ))
            })?;
        match compact {
            Some(snapshot) => Ok(snapshot),
            None => self.snapshot(),
        }
    }

    /// Advance a fixed batch and report contacts accumulated over every
    /// accepted substep. Normal force is averaged over accepted elapsed time;
    /// normal impulse is summed. Available only when the world's small
    /// aggregate contact tail fits the device buffer limits.
    pub fn advance_and_snapshot_averaged_contacts(
        &mut self,
        steps: u32,
    ) -> Result<RobotSnapshot, Error> {
        if steps == 0 {
            return self.snapshot();
        }
        if self.large.is_some() {
            return self.averaged_large_contacts(steps);
        }
        if !self.averaged_contacts {
            return Err(Error::DeviceLimits);
        }
        let mut commands = self.base.encoder();
        let point_bytes = self.contact_slots as u64 * CONTACT_BYTES as u64;
        commands.clear_buffer(
            &self.observation_buffer,
            u64::from(self.aggregate_offset) * CONTACT_BYTES as u64,
            Some(point_bytes + CONTACT_BYTES as u64),
        );
        self.encode_advance(&mut commands, steps, false, true)?;
        self.averaged_snapshot(commands)
    }

    /// Submit one to four phases of a five-phase batch without reading feedback.
    ///
    /// A successful submission opens a batch. Extend or finish it with the
    /// remaining phases, cancel it to restore the preceding state, or reset
    /// the world.
    /// Other observations and world updates are unavailable until then.
    /// Returns false when the world cannot stage an overlapping batch.
    pub fn submit_microstep_prefix(&mut self, frames: &[RobotMicrostep<'_>]) -> Result<bool, Error> {
        self.require_closed_microstep_batch()?;
        if frames.is_empty() || frames.len() >= MICROSTEP_FRAMES {
            return Err(Error::InvalidInput("microstep prefix requires one to four frames"));
        }
        if self.microstep_pass.is_none() {
            return Ok(false);
        }
        if self.microstep_checkpoint.is_none() {
            let size = self.microstep_checkpoint_buffers().iter().map(|buffer| buffer.size()).sum();
            let device = &self.context.base.device;
            if size > device.limits().max_buffer_size {
                return Ok(false);
            }
            self.microstep_checkpoint = Some(allocate(
                device,
                "Fidgets microstep checkpoint",
                size,
                Usage::COPY_SRC | Usage::COPY_DST,
            ));
        }
        self.submitted_steps
            .checked_add(MICROSTEP_FRAMES as u32)
            .ok_or(Error::InvalidInput(
                "submitted step count exceeds u32; reset the world to clear it",
            ))?;
        self.upload_microstep_frames(frames, 0)?;
        let mut commands = self.base.encoder();
        self.copy_microstep_checkpoint(&mut commands, false);
        self.clear_microstep_aggregate(&mut commands);
        self.encode_steps(&mut commands, frames.len() as u32, false, true, Some(0))?;
        self.context.base.queue.submit([commands.finish()]);
        self.microstep_prefix = frames.len();
        Ok(true)
    }

    /// Queue additional phases of an open batch without reading feedback.
    /// At least one phase remains for the final feedback submission. An
    /// invalid extension leaves the batch available to retry or cancel.
    pub fn extend_microstep_batch(&mut self, frames: &[RobotMicrostep<'_>]) -> Result<(), Error> {
        let offset = self.microstep_prefix;
        if !(1..MICROSTEP_FRAMES).contains(&offset)
            || frames.is_empty()
            || frames.len() >= MICROSTEP_FRAMES - offset
        {
            return Err(Error::InvalidInput(
                "append requires an open batch and must leave a final phase",
            ));
        }
        self.upload_microstep_frames(frames, offset)?;
        let mut commands = self.base.encoder();
        self.encode_steps(&mut commands, frames.len() as u32, false, true, Some(offset))?;
        self.context.base.queue.submit([commands.finish()]);
        self.microstep_prefix += frames.len();
        Ok(())
    }

    /// Finish an open batch with its remaining phases and read feedback once.
    /// Invalid input leaves the prefix open so it can be retried or cancelled.
    /// If the final readback fails, cancel the batch before submitting more work.
    pub fn finish_microstep_batch(
        &mut self,
        remaining: &[RobotMicrostep<'_>],
    ) -> Result<(RobotSnapshot, Vec<RobotMicrostepState>), Error> {
        let offset = self.microstep_prefix;
        if !(1..MICROSTEP_FRAMES).contains(&offset) || remaining.len() != MICROSTEP_FRAMES - offset {
            return Err(Error::InvalidInput("microstep suffix must complete an open batch"));
        }
        self.advance_microstep_frames(remaining, offset)
    }

    /// Queue restoration of the state from before an open prefix.
    pub fn cancel_microstep_batch(&mut self) {
        let prefix = self.microstep_prefix as u32;
        if prefix == 0 {
            return;
        }
        let mut commands = self.base.encoder();
        self.copy_microstep_checkpoint(&mut commands, true);
        self.context.base.queue.submit([commands.finish()]);
        self.base.rewind_submissions(prefix);
        self.submitted_steps -= prefix;
        let previous = self.timestep_ranges.iter().rev().nth(1).map_or(0, |range| range.0);
        if previous == self.submitted_steps {
            self.timestep_ranges.pop();
        } else if let Some((end, _)) = self.timestep_ranges.last_mut() {
            *end = self.submitted_steps;
        }
        self.microstep_prefix = 0;
    }

    fn require_closed_microstep_batch(&self) -> Result<(), Error> {
        if self.microstep_prefix != 0 {
            return Err(Error::InvalidInput("finish or cancel the open microstep batch first"));
        }
        Ok(())
    }

    fn microstep_checkpoint_buffers(&self) -> [&wgpu::Buffer; 6] {
        // Candidate poses and interior history are transient. A new batch
        // replaces them before the solver or reader uses them.
        [
            &self.base.bodies,
            &self.base.status,
            &self.joint_buffer,
            &self.pair_buffer,
            &self.observation_buffer,
            &self.scratch,
        ]
    }

    fn copy_microstep_checkpoint(&self, commands: &mut wgpu::CommandEncoder, restore: bool) {
        let checkpoint = self.microstep_checkpoint.as_ref().expect("open batch checkpoint");
        let mut offset = 0;
        for buffer in self.microstep_checkpoint_buffers() {
            if restore {
                commands.copy_buffer_to_buffer(checkpoint, offset, buffer, 0, buffer.size());
            } else {
                commands.copy_buffer_to_buffer(buffer, 0, checkpoint, offset, buffer.size());
            }
            offset += buffer.size();
        }
    }

    fn clear_microstep_aggregate(&self, commands: &mut wgpu::CommandEncoder) {
        commands.clear_buffer(
            &self.observation_buffer,
            u64::from(self.aggregate_offset) * CONTACT_BYTES as u64,
            Some((self.contact_slots as u64 + 1) * CONTACT_BYTES as u64),
        );
    }

    fn upload_microstep_frames(
        &mut self,
        frames: &[RobotMicrostep<'_>],
        offset: usize,
    ) -> Result<(), Error> {
        let steps = self.submitted_steps..self.submitted_steps.saturating_add(MICROSTEP_FRAMES as u32);
        if self
            .interval
            .as_deref()
            .is_some_and(|interval| interval.always() || interval.has_commands(steps))
        {
            return Err(Error::InvalidInput(
                "microstep batches don't support sleeping, step halving or scheduled commands",
            ));
        }
        let record_count = self.joints.len().max(1);
        let joint_phases = &mut self.microstep_joint_upload;
        let wrench_phases = &mut self.microstep_wrench_upload;
        joint_phases.clear();
        wrench_phases.clear();
        joint_phases.reserve(frames.len() * record_count);
        wrench_phases.reserve(frames.len() * self.body_count * 2);
        for (phase, frame) in frames.iter().enumerate() {
            if frame.drives.len() != self.joints.len() || frame.wrenches.len() != self.body_count {
                return Err(Error::InvalidInput(
                    "microstep inputs must match world joints and bodies",
                ));
            }
            for (joint, drive) in self.joints.iter().zip(frame.drives) {
                joint_phases.push(
                    pack_joint_feedback(joint.record, *drive, self.submitted_steps + phase as u32)
                        .ok_or(Error::InvalidInput("invalid microstep joint feedback"))?,
                );
            }
            if self.joints.is_empty() {
                joint_phases.push(EMPTY_JOINT);
            }
            for &(force, torque) in frame.wrenches {
                if !valid_wrench(force, torque) {
                    return Err(Error::InvalidInput("invalid microstep wrench"));
                }
                wrench_phases.extend([lane(force, 0.0), lane(torque, 0.0)]);
            }
        }
        self.context.base.queue.write_buffer(
            &self.microstep_joint_buffer,
            (offset * record_count * size_of::<JointRecord>()) as u64,
            bytemuck::cast_slice(joint_phases),
        );
        if !wrench_phases.is_empty() {
            self.context.base.queue.write_buffer(
                &self.microstep_wrench_buffer,
                (offset * self.body_count * 2 * size_of::<[f32; 4]>()) as u64,
                bytemuck::cast_slice(wrench_phases),
            );
        }
        Ok(())
    }

    /// Execute five drive and wrench phases in one GPU submission. Return
    /// the final state with averaged contacts and the four accepted interior
    /// states from the same readback. A rejected batch has no history.
    pub fn advance_microsteps_and_snapshot(
        &mut self,
        frames: &[RobotMicrostep<'_>],
    ) -> Result<(RobotSnapshot, Vec<RobotMicrostepState>), Error> {
        self.require_closed_microstep_batch()?;
        if frames.len() != MICROSTEP_FRAMES {
            return Err(Error::InvalidInput(
                "microstep batches require exactly five frames",
            ));
        }
        self.advance_microstep_frames(frames, 0)
    }

    fn advance_microstep_frames(
        &mut self,
        frames: &[RobotMicrostep<'_>],
        offset: usize,
    ) -> Result<(RobotSnapshot, Vec<RobotMicrostepState>), Error> {
        if !self.averaged_contacts {
            return Err(Error::DeviceLimits);
        }
        let staging = self
            .microstep_history_staging
            .clone()
            .ok_or(Error::DeviceLimits)?;
        self.submitted_steps
            .checked_add(frames.len() as u32)
            .ok_or(Error::InvalidInput(
                "submitted step count exceeds u32; reset the world to clear it",
            ))?;
        let record_count = self.joints.len().max(1);
        self.upload_microstep_frames(frames, offset)?;
        let mut commands = self.base.encoder();
        let point_bytes = self.contact_slots as u64 * CONTACT_BYTES as u64;
        if offset == 0 {
            self.clear_microstep_aggregate(&mut commands);
        }
        let joint_bytes = (record_count * size_of::<JointRecord>()) as u64;
        let wrench_bytes = (2 * size_of::<[f32; 4]>()) as u64;
        let state_bytes = self.base.snapshot_bytes();
        let aggregate_bytes = point_bytes + CONTACT_BYTES as u64;
        let feedback_bytes = if self.compact_feedback {
            (COMPACT_CONTACT_CAPACITY as u64 + 1) * CONTACT_BYTES as u64
        } else {
            aggregate_bytes
        };
        let history_base = state_bytes + feedback_bytes;
        if self.microstep_pass.is_some() {
            self.encode_steps(
                &mut commands,
                (MICROSTEP_FRAMES - offset) as u32,
                self.compact_feedback,
                true,
                Some(offset),
            )?;
            let history_bytes = ((MICROSTEP_FRAMES - 1) * self.body_count * BODY_BYTES) as u64;
            if history_bytes != 0 {
                let device_history = &self.microstep_pass.as_ref().unwrap().history;
                commands.copy_buffer_to_buffer(device_history, 0, &staging, history_base, history_bytes);
            }
            if offset != 0 {
                // The readback submits all remaining phases, even when the
                // mapping fails. Keep the full batch open for rollback.
                self.microstep_prefix = MICROSTEP_FRAMES;
            }
            let feedback = self.microstep_history_snapshot(commands, &staging);
            if feedback.is_ok() {
                self.microstep_prefix = 0;
            }
            return feedback;
        }
        for phase in 0..MICROSTEP_FRAMES {
            commands.copy_buffer_to_buffer(
                &self.microstep_joint_buffer,
                phase as u64 * joint_bytes,
                &self.joint_buffer,
                0,
                joint_bytes,
            );
            for body in 0..self.body_count {
                let index = (phase * self.body_count + body) * 2;
                if phase > 0 {
                    let previous = index - self.body_count * 2;
                    // The integrator and commit retain the wrench lanes.
                    // Compare bits so even a signed-zero update is preserved.
                    if bytemuck::cast_slice::<_, u8>(&self.microstep_wrench_upload[index..index + 2])
                        == bytemuck::cast_slice::<_, u8>(&self.microstep_wrench_upload[previous..previous + 2])
                    {
                        continue;
                    }
                }
                commands.copy_buffer_to_buffer(
                    &self.microstep_wrench_buffer,
                    (phase * self.body_count + body) as u64 * wrench_bytes,
                    &self.base.bodies,
                    (body * BODY_BYTES + BodyRecord::WRENCH_OFFSET) as u64,
                    wrench_bytes,
                );
            }
            self.encode_advance(
                &mut commands,
                1,
                self.compact_feedback && phase + 1 == MICROSTEP_FRAMES,
                true,
            )?;
            if phase + 1 < MICROSTEP_FRAMES && self.body_count != 0 {
                commands.copy_buffer_to_buffer(
                    &self.base.bodies,
                    0,
                    &staging,
                    history_base + phase as u64 * self.body_count as u64 * BODY_BYTES as u64,
                    self.body_count as u64 * BODY_BYTES as u64,
                );
            }
        }
        self.microstep_history_snapshot(commands, &staging)
    }

    fn microstep_history_snapshot(
        &self,
        mut commands: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
    ) -> Result<(RobotSnapshot, Vec<RobotMicrostepState>), Error> {
        let body_bytes = self.body_count * BODY_BYTES;
        let state_bytes = self.base.snapshot_bytes();
        let aggregate_bytes = self.contact_slots as usize * CONTACT_BYTES + CONTACT_BYTES;
        let feedback_bytes = if self.compact_feedback {
            (COMPACT_CONTACT_CAPACITY + 1) * CONTACT_BYTES
        } else {
            aggregate_bytes
        };
        let feedback_source = if self.compact_feedback {
            (u64::from(self.contact_slots) + 1) * CONTACT_BYTES as u64
        } else {
            u64::from(self.aggregate_offset) * CONTACT_BYTES as u64
        };
        if body_bytes != 0 {
            commands.copy_buffer_to_buffer(&self.base.bodies, 0, staging, 0, body_bytes as u64);
        }
        commands.copy_buffer_to_buffer(
            &self.base.status,
            0,
            staging,
            body_bytes as u64,
            state_bytes - body_bytes as u64,
        );
        commands.copy_buffer_to_buffer(
            &self.observation_buffer,
            feedback_source,
            staging,
            state_bytes,
            feedback_bytes as u64,
        );
        let total = state_bytes
            + feedback_bytes as u64
            + (MICROSTEP_FRAMES - 1) as u64 * body_bytes as u64;
        let (snapshot, history) = readback(&self.context.base, commands, staging, total, |bytes| {
            let (state_bytes, remaining) = bytes.split_at(state_bytes as usize);
            let (body_data, status) = state_bytes.split_at(body_bytes);
            let bodies = body_data
                .chunks_exact(BODY_BYTES)
                .map(bytemuck::pod_read_unaligned::<BodyRecord>)
                .map(BodyRecord::unpack)
                .collect::<Vec<_>>();
            let [fault, completed_steps] = bytemuck::pod_read_unaligned::<[u32; 2]>(status);
            let state = Snapshot {
                bodies,
                completed_steps,
                status: if fault == 0 {
                    WorldStatus::Ready
                } else {
                    WorldStatus::Rejected
                },
            };
            let (feedback, history) = remaining.split_at(feedback_bytes);
            let rejected = state.status == WorldStatus::Rejected;
            let snapshot = if self.compact_feedback {
                self.unpack_compact_averaged_snapshot(state, feedback)
            } else {
                Some(self.unpack_averaged_snapshot(state, feedback))
            };
            let decode_phase = |phase: &[u8]| {
                let bodies = phase
                    .chunks_exact(BODY_BYTES)
                    .map(bytemuck::pod_read_unaligned::<BodyRecord>)
                    .map(BodyRecord::unpack)
                    .collect::<Vec<_>>();
                let joints = self
                    .joints
                    .iter()
                    .map(|joint| observe_joint(joint, &bodies, &self.base))
                    .collect();
                RobotMicrostepState { bodies, joints }
            };
            let history = if rejected {
                Vec::new()
            } else if body_bytes == 0 {
                (1..MICROSTEP_FRAMES).map(|_| decode_phase(&[])).collect()
            } else {
                history.chunks_exact(body_bytes).map(decode_phase).collect()
            };
            (snapshot, history)
        })?;
        match snapshot {
            Some(snapshot) => Ok((snapshot, history)),
            // The full aggregate slots were never overwritten by compaction.
            // Keep the already decoded accepted body history while reading them.
            None => Ok((self.averaged_snapshot(self.base.encoder())?, history)),
        }
    }

    /// Pairs move between slots in a large world, so its report is averaged
    /// here from one snapshot per step.
    fn averaged_large_contacts(&mut self, steps: u32) -> Result<RobotSnapshot, Error> {
        let dt = self.base.settings().dt;
        let mut merged = BTreeMap::<([usize; 2], u32), ContactSample>::new();
        let mut accepted = 0;
        loop {
            let snapshot = self.advance_and_snapshot(1)?;
            if snapshot.state.status == WorldStatus::Ready {
                accepted += 1;
                for mut contact in snapshot.contacts {
                    contact.normal_impulse = contact.normal_force * dt;
                    let key = (contact.colliders, contact.manifold_point);
                    if let Some(previous) = merged.insert(key, contact) {
                        let latest = merged.get_mut(&key).expect("just inserted");
                        latest.normal_impulse += previous.normal_impulse;
                        latest.generation_separation =
                            latest.generation_separation.min(previous.generation_separation);
                    }
                }
            }
            if accepted == steps || snapshot.state.status == WorldStatus::Rejected {
                let mut contacts: Vec<_> = merged.into_values().collect();
                for contact in &mut contacts {
                    contact.normal_force = contact.normal_impulse / (accepted.max(1) as f32 * dt);
                }
                return Ok(RobotSnapshot { contacts, ..snapshot });
            }
        }
    }

    fn averaged_snapshot(&self, commands: wgpu::CommandEncoder) -> Result<RobotSnapshot, Error> {
        let point_bytes = self.contact_slots as usize * CONTACT_BYTES;
        let extra = Some((
            &self.observation_buffer,
            u64::from(self.aggregate_offset) * CONTACT_BYTES as u64,
            &self.observation_staging,
            (point_bytes + CONTACT_BYTES) as u64,
        ));
        self.base
            .snapshot_from_encoder(commands, extra, |state, bytes| {
                self.unpack_averaged_snapshot(state, bytes)
            })
    }

    fn unpack_compact_averaged_snapshot(
        &self,
        state: Snapshot,
        bytes: &[u8],
    ) -> Option<RobotSnapshot> {
        let (header, points) = bytes.split_at(CONTACT_BYTES);
        let [count, accepted, colors, assignment_rounds] =
            bytemuck::pod_read_unaligned::<ContactRecord>(header).ids;
        if count as usize > COMPACT_CONTACT_CAPACITY {
            return None;
        }
        let valid_bytes = count as usize * CONTACT_BYTES;
        let mut contacts: Vec<_> =
            records::<ContactRecord, CONTACT_BYTES>(&points[..valid_bytes]).collect();
        // GPU atomics compact in arbitrary lane order. Collider pairs are
        // built in deterministic order, so this established pair/manifold key
        // restores the source aggregate-slot order without altering a record.
        contacts.sort_unstable_by_key(|contact| {
            [contact.ids[0], contact.ids[1], contact.ids[3]]
        });
        Some(self.unpack_averaged_contacts(
            state,
            accepted,
            RobotSchedule {
                colors,
                assignment_rounds,
            },
            contacts.into_iter(),
        ))
    }

    fn unpack_averaged_snapshot(&self, state: Snapshot, bytes: &[u8]) -> RobotSnapshot {
        let point_bytes = self.contact_slots as usize * CONTACT_BYTES;
        let (points, header) = bytes.split_at(point_bytes);
        let [accepted, colors, assignment_rounds, _] =
            bytemuck::pod_read_unaligned::<ContactRecord>(header).ids;
        self.unpack_averaged_contacts(
            state,
            accepted,
            RobotSchedule {
                colors,
                assignment_rounds,
            },
            records::<ContactRecord, CONTACT_BYTES>(points).filter(|contact| contact.ids[2] != 0),
        )
    }

    fn unpack_averaged_contacts(
        &self,
        state: Snapshot,
        accepted: u32,
        schedule: RobotSchedule,
        contacts: impl Iterator<Item = ContactRecord>,
    ) -> RobotSnapshot {
        let elapsed = accepted as f32 * self.base.settings().dt;
        let mut impulses = Vec::new();
        let contacts = contacts.map(|mut contact| {
            impulses.push(contact.anchor_a[3]);
            if elapsed > 0.0 {
                contact.normal_force[3] = contact.anchor_a[3] / elapsed;
            }
            contact
        });
        let mut snapshot = self.unpack_snapshot(state, contacts, schedule);
        for (contact, impulse) in snapshot.contacts.iter_mut().zip(impulses) {
            contact.normal_impulse = impulse;
        }
        snapshot
    }

    pub(crate) fn body_buffer(&self) -> &wgpu::Buffer {
        &self.base.bodies
    }

    /// Read body state, accepted contacts, and joint angle/rate together.
    pub fn snapshot(&mut self) -> Result<RobotSnapshot, Error> {
        self.require_closed_microstep_batch()?;
        if self.large.is_some() {
            return self.large_snapshot(self.base.encoder());
        }
        self.full_snapshot(self.base.encoder())
    }

    /// Copy the state and as many contacts as the last report held, and ask
    /// again only when there are more.
    fn large_snapshot(&mut self, mut commands: wgpu::CommandEncoder) -> Result<RobotSnapshot, Error> {
        let large = self.large.as_ref().expect("only large worlds use this report");
        let pair_bytes = MANIFOLD_CAPACITY * CONTACT_BYTES;
        let [header, schedule] = large.report_offsets();
        let guess = (self.large_report_pairs * 5 / 4 + 64).min(large.pair_capacity);
        let state_bytes = self.base.snapshot_bytes();
        let device = &self.context.base.device;
        let usage = Usage::MAP_READ | Usage::COPY_DST;
        let extra = 32 + (guess * pair_bytes) as u64;
        let staging = allocate(device, "Fidgets large snapshot", state_bytes + extra, usage);
        // Contacts go first in the copy order, behind the reserved header.
        commands.copy_buffer_to_buffer(&self.scratch, header, &staging, state_bytes, 16);
        commands.copy_buffer_to_buffer(&self.scratch, schedule + 16, &staging, state_bytes + 16, 16);
        commands.copy_buffer_to_buffer(
            &self.observation_buffer,
            0,
            &staging,
            state_bytes + 32,
            extra - 32,
        );
        let (state, [pairs, colors, rounds, _], mut contacts) =
            self.base.read_state(commands, &staging, extra, |state, bytes| {
                let header = bytemuck::pod_read_unaligned::<[u32; 4]>(&bytes[..16]);
                let used = (header[0] as usize).min(guess) * pair_bytes;
                (state, header, touching_contacts(&bytes[32..32 + used]))
            })?;
        let pairs = pairs as usize;
        if pairs > guess {
            let size = ((pairs - guess) * pair_bytes) as u64;
            let staging = allocate(device, "Fidgets further contacts", size, usage);
            let mut commands = self.base.encoder();
            let offset = (guess * pair_bytes) as u64;
            commands.copy_buffer_to_buffer(&self.observation_buffer, offset, &staging, 0, size);
            contacts.extend(readback(&self.context.base, commands, &staging, size, touching_contacts)?);
        }
        self.large_report_pairs = pairs;
        // The broad phase lists pairs in tree order.
        contacts.sort_unstable_by_key(|contact| [contact.ids[0], contact.ids[1], contact.ids[3]]);
        let schedule = RobotSchedule { colors, assignment_rounds: rounds };
        Ok(self.unpack_snapshot(state, contacts.into_iter(), schedule))
    }

    /// Read how full the pair storage of a large world is. Small worlds list
    /// their pairs in advance and return `None`.
    pub fn pair_usage(&mut self) -> Result<Option<PairUsage>, Error> {
        self.require_closed_microstep_batch()?;
        let Some(large) = &self.large else {
            return Ok(None);
        };
        let staging = allocate(
            &self.context.base.device,
            "Fidgets pair usage",
            48,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let [header, schedule] = large.report_offsets();
        let mut commands = self.base.encoder();
        commands.copy_buffer_to_buffer(&self.scratch, header, &staging, 0, 16);
        commands.copy_buffer_to_buffer(&self.scratch, schedule, &staging, 16, 32);
        let words = readback(&self.context.base, commands, &staging, 48, |bytes| {
            bytemuck::pod_read_unaligned::<[u32; 12]>(bytes)
        })?;
        Ok(Some(PairUsage {
            active: words[0] as usize,
            peak: words[9] as usize,
            capacity: large.pair_capacity,
        }))
    }

    fn full_snapshot(&self, commands: wgpu::CommandEncoder) -> Result<RobotSnapshot, Error> {
        let point_bytes = self.contact_slots as usize * CONTACT_BYTES;
        let extra = Some((
            &self.observation_buffer,
            0,
            &self.observation_staging,
            (point_bytes + CONTACT_BYTES) as u64,
        ));
        self.base
            .snapshot_from_encoder(commands, extra, |state, bytes| {
                let (points, counters) = bytes.split_at(point_bytes);
                let [colors, assignment_rounds, _, _] =
                    bytemuck::pod_read_unaligned::<ContactRecord>(counters).ids;
                self.unpack_snapshot(
                    state,
                    touching_contacts(points).into_iter(),
                    RobotSchedule {
                        colors,
                        assignment_rounds,
                    },
                )
            })
    }

    fn unpack_snapshot(
        &self,
        state: Snapshot,
        contacts: impl Iterator<Item = ContactRecord>,
        schedule: RobotSchedule,
    ) -> RobotSnapshot {
        let accepted_dt = self
            .timestep_ranges
            .iter()
            .find(|(end, _)| state.completed_steps <= *end)
            .map_or(self.base.settings().dt, |(_, dt)| *dt);
        let contacts = contacts
            .map(|contact| {
                let colliders = [contact.ids[0] as usize, contact.ids[1] as usize];
                let normal_force = contact.normal_force[3];
                ContactSample {
                    colliders,
                    bodies: colliders.map(|index| self.collider_bodies[index]),
                    manifold_point: contact.ids[3],
                    point: xyz(contact.point_gap),
                    normal_a_to_b: xyz(contact.normal_force),
                    separation: contact.point_gap[3],
                    generation_separation: contact.tangent_force[3],
                    relative_velocity_b_to_a: xyz(contact.relative_friction),
                    normal_impulse: normal_force * accepted_dt,
                    normal_force,
                    friction: contact.relative_friction[3],
                    terrain_material_id: (contact.terrain[0] != 0).then_some(contact.terrain[0]),
                    soil: (contact.terrain[3] != 0).then_some(SoilContact {
                        sinkage: (-contact.point_gap[3]).max(0.0),
                        reference_sinkage: contact.soil[0],
                        creep: contact.soil[1],
                        bearing_capacity: (contact.soil[2] >= 1.0e13)
                            .then_some(f32::INFINITY)
                            .unwrap_or(contact.soil[2]),
                        bulldozing_friction: contact.soil[3],
                    }),
                }
            })
            .collect();
        let joints = self
            .joints
            .iter()
            .map(|joint| observe_joint(joint, &state.bodies, &self.base))
            .collect();
        RobotSnapshot {
            state,
            contacts,
            joints,
            schedule,
        }
    }

    /// Return the nearest accepted-scene hit for each ray, in input order.
    pub fn raycast_batch(&mut self, queries: &[RayQuery]) -> Result<Vec<Option<RayHit>>, Error> {
        self.require_closed_microstep_batch()?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let device = &self.context.base.device;
        check_storage(device, queries.len(), size_of::<RayRecord>(), true)?;
        let size = check_storage(device, queries.len(), size_of::<HitRecord>(), true)?;
        let rays = queries
            .iter()
            .enumerate()
            .map(|(index, ray)| pack_ray(*ray, self.body_count).ok_or(Error::InvalidRay(index)))
            .collect::<Result<Vec<_>, _>>()?;
        let inputs = upload(device, "Fidgets ray queries", &rays, Usage::STORAGE);
        let output = allocate(
            device,
            "Fidgets ray hits",
            size,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let staging = allocate(
            device,
            "Fidgets ray readback",
            size,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let pipeline = &self.context.raycast;
        let bindings = bind(
            device,
            &pipeline.get_bind_group_layout(2),
            &[&inputs, &output],
        );
        let mut commands = self.base.encoder();
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.ray_body_bindings, &[]);
            pass.set_bind_group(1, &self.ray_collider_bindings, &[]);
            pass.set_bind_group(2, &bindings, &[]);
            pass.dispatch_workgroups((rays.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        commands.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        readback(&self.context.base, commands, &staging, size, |bytes| {
            records::<HitRecord, { size_of::<HitRecord>() }>(bytes)
                .map(|hit| {
                    (hit.ids[0] != NONE).then_some(RayHit {
                        collider: hit.ids[0] as usize,
                        body: (hit.ids[1] != NONE).then_some(hit.ids[1] as usize),
                        point: xyz(hit.point_distance),
                        normal: xyz(hit.normal),
                        distance: hit.point_distance[3],
                    })
                })
                .collect()
        })
    }

    /// Return one nearest surface hit per collider for each ray, sorted by distance.
    /// Equal distances retain collider scene order.
    pub fn raycast_all_batch(&mut self, queries: &[RayQuery]) -> Result<Vec<Vec<RayHit>>, Error> {
        self.require_closed_microstep_batch()?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let rays = queries
            .iter()
            .enumerate()
            .map(|(index, ray)| pack_ray(*ray, self.body_count).ok_or(Error::InvalidRay(index)))
            .collect::<Result<Vec<_>, _>>()?;
        let collider_count = self.collider_bodies.len();
        if collider_count == 0 {
            return Ok(vec![Vec::new(); queries.len()]);
        }
        let count = rays
            .len()
            .checked_mul(collider_count)
            .ok_or(Error::DeviceLimits)?;
        let device = &self.context.base.device;
        check_storage(device, count, size_of::<RayRecord>(), true)?;
        let size = check_storage(device, count, size_of::<HitRecord>(), true)?;
        let mut inputs = Vec::with_capacity(count);
        for ray in rays {
            for collider in 0..collider_count {
                let mut ray = ray;
                ray.options[3] = collider as u32;
                inputs.push(ray);
            }
        }
        let input = upload(device, "Fidgets all ray queries", &inputs, Usage::STORAGE);
        let output = allocate(
            device,
            "Fidgets all ray hits",
            size,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let staging = allocate(
            device,
            "Fidgets all ray readback",
            size,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let pipeline = &self.context.raycast;
        let bindings = bind(
            device,
            &pipeline.get_bind_group_layout(2),
            &[&input, &output],
        );
        let mut commands = self.base.encoder();
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.ray_body_bindings, &[]);
            pass.set_bind_group(1, &self.ray_collider_bindings, &[]);
            pass.set_bind_group(2, &bindings, &[]);
            pass.dispatch_workgroups((count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        commands.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        readback(&self.context.base, commands, &staging, size, |bytes| {
            let mut hits = vec![Vec::new(); queries.len()];
            for (index, hit) in records::<HitRecord, { size_of::<HitRecord>() }>(bytes).enumerate()
            {
                if hit.ids[0] != NONE {
                    hits[index / collider_count].push(RayHit {
                        collider: hit.ids[0] as usize,
                        body: (hit.ids[1] != NONE).then_some(hit.ids[1] as usize),
                        point: xyz(hit.point_distance),
                        normal: xyz(hit.normal),
                        distance: hit.point_distance[3],
                    });
                }
            }
            for query_hits in &mut hits {
                query_hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            }
            hits
        })
    }
}

fn graph_scratch(
    count: usize,
    pairs: &[ContactRecord],
    colliders: &[Collider],
    joints: &[RevoluteJoint],
    constraints: &[Constraint],
) -> Vec<u32> {
    let mut incident = vec![Vec::new(); count];
    let mut add = |constraint, endpoints: [Option<usize>; 2]| {
        for side in 0..2 {
            if let Some(body) = endpoints[side] {
                let neighbor = endpoints[1 - side].map_or(NONE, |index| index as u32);
                // Validation reports a missing body once the graph is built.
                if let Some(arcs) = incident.get_mut(body) {
                    arcs.push([constraint, neighbor]);
                }
            }
        }
    };
    for (index, joint) in joints.iter().enumerate() {
        add(JOINT_ARC | index as u32, joint.bodies.map(Some));
    }
    for (index, constraint) in constraints.iter().enumerate() {
        add(
            JOINT_ARC | (joints.len().max(1) + index) as u32,
            constraint.endpoints(),
        );
    }
    for (index, pair) in pairs.iter().enumerate() {
        add(
            index as u32,
            [pair.ids[0], pair.ids[1]].map(|id| colliders[id as usize].body),
        );
    }
    // The WGSL scratch header has targets, colors, the schedule, two vec4s
    // of accepted-pose data per joint and cached contact work before the CSR.
    // Color starts cover 64 colors plus the end, padded to vec4 alignment.
    let header_words = HISTORY_WORD + 2 * MAX_JOINT_COUNT * HISTORY_WORDS;
    let mut words = vec![0; header_words + MAX_GRAPH_BODIES + 1];
    words[COLOR_CACHE_DIRTY_WORD..COLOR_CACHE_DIRTY_WORD + 2].copy_from_slice(&[1, 1]);
    let first_arc_word = words.len();
    for body in 0..=MAX_GRAPH_BODIES {
        words[header_words + body] = ((words.len() - first_arc_word) / 2) as u32;
        if let Some(arcs) = incident.get(body) {
            words.extend(arcs.iter().flatten().copied());
        }
    }
    // GPU contact worklist, partitioned by color. Each incident contact arc
    // contributes at most one manifold; joint arcs need no point slots.
    let contact_arcs = incident
        .iter()
        .flatten()
        .filter(|arc| arc[0] & JOINT_ARC == 0)
        .count();
    words.resize(words.len() + MANIFOLD_CAPACITY * contact_arcs, 0);
    words
}

fn pack_collider(
    collider: &Collider,
    body_count: usize,
    sample_offset: u32,
    hull: Option<&CookedHull>,
) -> Option<ColliderRecord> {
    let owner = optional_body(collider.body, body_count)?;
    let rotation = Quat::from_array(collider.orientation);
    if !valid_vector(collider.center)
        || !(0.999..=1.001).contains(&rotation.length_squared())
        || !(0.0..=4.0).contains(&collider.friction)
        || (!(0.0..=4.0).contains(&collider.friction_limit)
            && collider.friction_limit != f32::INFINITY)
        || !(0.0..=1.0).contains(&collider.restitution)
        || collider.soil.is_some_and(|soil| !soil.is_valid())
        || (collider.soil.is_some() && owner != NONE)
        || (collider.terrain_material_id != 0 && owner != NONE)
        || collider
            .terrain_map
            .as_ref()
            .is_some_and(|map| !valid_terrain_map(map))
        || (collider.terrain_map.is_some()
            && (owner != NONE
                || !matches!(
                    collider.shape,
                    ColliderShape::Box { .. } | ColliderShape::HeightField { .. }
                )))
    {
        return None;
    }
    let valid_extent = |x: f32| (1.0e-5..=1.0e5).contains(&x);
    let (kind, radius, shape, offset) = match &collider.shape {
        ColliderShape::Capsule {
            radius,
            half_length,
        } if valid_extent(*radius) && (0.0..=1.0e5).contains(half_length) => {
            (0, *radius, [0.0, *half_length, 0.0], 0)
        }
        ColliderShape::Box { half_extents } if half_extents.iter().copied().all(valid_extent) => {
            (1, 0.0, *half_extents, 0)
        }
        ColliderShape::ConvexHull { .. } => {
            let hull = hull?;
            (
                4,
                hull.radius,
                [
                    hull.vertices.len() as f32,
                    hull.faces.len() as f32,
                    hull.edges.len() as f32,
                ],
                sample_offset,
            )
        }
        ColliderShape::HalfSpace if owner == NONE => (2, 0.0, [0.0; 3], 0),
        ColliderShape::HeightField {
            rows,
            columns,
            spacing,
            heights,
        } if owner == NONE
            && (2..=16384).contains(rows)
            && (2..=16384).contains(columns)
            && u64::from(*rows) * u64::from(*columns) == heights.len() as u64
            && spacing.iter().copied().all(valid_extent)
            && heights.iter().all(|height| height.abs() <= 1.0e5) =>
        {
            (
                3,
                *rows as f32,
                [spacing[0], *columns as f32, spacing[1]],
                sample_offset,
            )
        }
        _ => return None,
    };
    let soil = collider.soil.unwrap_or(Soil {
        cohesive_modulus: 0.0,
        frictional_modulus: 0.0,
        sinkage_exponent: 0.0,
        viscous_damping: 0.0,
        creep_velocity: 0.0,
        max_sinkage: 0.0,
        min_contact_radius: 0.0,
        bulldozing_friction_gain: 0.0,
    });
    Some(ColliderRecord {
        ids: [owner, kind, collider.membership, offset],
        center_radius: lane(collider.center, radius),
        rotation: rotation.normalize().to_array(),
        half_friction: lane(shape, collider.friction),
        material: [collider.friction_limit, collider.restitution, 0.0, 0.0],
        terrain: [
            if collider.soil.is_some() {
                collider.terrain_material_id.max(1)
            } else {
                collider.terrain_material_id
            },
            0,
            0,
            u32::from(collider.soil.is_some()),
        ],
        soil_a: [
            soil.cohesive_modulus,
            soil.frictional_modulus,
            soil.sinkage_exponent,
            soil.viscous_damping,
        ],
        soil_b: [
            soil.creep_velocity,
            soil.max_sinkage,
            soil.min_contact_radius,
            soil.bulldozing_friction_gain,
        ],
    })
}

fn pack_hull_records(hull: &CookedHull, records: &mut Vec<ColliderRecord>) {
    records.extend(hull.vertices.iter().map(|vertex| ColliderRecord {
        center_radius: vertex.extend(0.0).to_array(),
        ..ColliderRecord::zeroed()
    }));
    records.extend(hull.faces.iter().map(|(vertices, normal)| ColliderRecord {
        ids: [vertices[0], vertices[1], vertices[2], 0],
        center_radius: normal.extend(0.0).to_array(),
        ..ColliderRecord::zeroed()
    }));
    records.extend(hull.edges.iter().map(|edge| ColliderRecord {
        ids: [edge[0], edge[1], 0, 0],
        ..ColliderRecord::zeroed()
    }));
}

fn pack_height_samples(heights: &[f32]) -> ColliderRecord {
    // Height-field shader addressing deliberately treats the first four vec4
    // lanes of every record as sixteen packed samples. Keep that legacy prefix
    // explicit as ColliderRecord grows with terrain material data.
    let mut samples = [0.0; 16];
    samples[..heights.len()].copy_from_slice(heights);
    ColliderRecord {
        ids: bytemuck::cast::<[f32; 4], [u32; 4]>(samples[..4].try_into().unwrap()),
        center_radius: samples[4..8].try_into().unwrap(),
        rotation: samples[8..12].try_into().unwrap(),
        half_friction: samples[12..16].try_into().unwrap(),
        ..ColliderRecord::zeroed()
    }
}

fn valid_terrain_map(map: &TerrainMaterialMap) -> bool {
    let mut ids = HashSet::new();
    (1..=16_384).contains(&map.rows)
        && (1..=16_384).contains(&map.columns)
        && !map.materials.is_empty()
        && map.materials.len() <= u16::MAX as usize
        && map.cells.len() == map.rows as usize * map.columns as usize
        && map
            .cells
            .iter()
            .all(|&index| (index as usize) < map.materials.len())
        && map.materials.iter().all(|material| {
            material.id != 0
                && ids.insert(material.id)
                && (0.0..=4.0).contains(&material.friction)
                && ((0.0..=4.0).contains(&material.friction_limit)
                    || material.friction_limit == f32::INFINITY)
                && (0.0..=1.0).contains(&material.restitution)
                && material.soil.is_none_or(Soil::is_valid)
        })
}

fn terrain_map_records(map: &TerrainMaterialMap) -> usize {
    map.cells.len().div_ceil(32) + map.materials.len()
}

fn pack_terrain_map(map: &TerrainMaterialMap) -> Option<Vec<ColliderRecord>> {
    if !valid_terrain_map(map) {
        return None;
    }
    let mut records = Vec::with_capacity(terrain_map_records(map));
    for chunk in map.cells.chunks(32) {
        let mut words = [0u32; 32];
        for (index, &cell) in chunk.iter().enumerate() {
            words[index / 2] |= u32::from(cell) << (16 * (index % 2));
        }
        records.push(ColliderRecord {
            ids: words[..4].try_into().unwrap(),
            center_radius: bytemuck::cast::<[u32; 4], [f32; 4]>(words[4..8].try_into().unwrap()),
            rotation: bytemuck::cast::<[u32; 4], [f32; 4]>(words[8..12].try_into().unwrap()),
            half_friction: bytemuck::cast::<[u32; 4], [f32; 4]>(words[12..16].try_into().unwrap()),
            material: bytemuck::cast::<[u32; 4], [f32; 4]>(words[16..20].try_into().unwrap()),
            terrain: words[20..24].try_into().unwrap(),
            soil_a: bytemuck::cast::<[u32; 4], [f32; 4]>(words[24..28].try_into().unwrap()),
            soil_b: bytemuck::cast::<[u32; 4], [f32; 4]>(words[28..32].try_into().unwrap()),
        });
    }
    for material in map.materials.iter().copied() {
        let soil = material.soil.unwrap_or(Soil {
            cohesive_modulus: 0.0,
            frictional_modulus: 0.0,
            sinkage_exponent: 0.0,
            viscous_damping: 0.0,
            creep_velocity: 0.0,
            max_sinkage: 0.0,
            min_contact_radius: 0.0,
            bulldozing_friction_gain: 0.0,
        });
        records.push(ColliderRecord {
            ids: [material.id, 0, 0, u32::from(material.soil.is_some())],
            center_radius: [
                material.friction,
                material.friction_limit,
                material.restitution,
                0.0,
            ],
            rotation: [
                soil.cohesive_modulus,
                soil.frictional_modulus,
                soil.sinkage_exponent,
                soil.viscous_damping,
            ],
            half_friction: [
                soil.creep_velocity,
                soil.max_sinkage,
                soil.min_contact_radius,
                soil.bulldozing_friction_gain,
            ],
            ..ColliderRecord::zeroed()
        });
    }
    Some(records)
}

fn valid_feedback_drive(drive: JointFeedbackDrive) -> bool {
    [
        drive.torque,
        drive.max_torque,
        drive.reference_angle,
        drive.reference_velocity,
        drive.target_velocity,
        drive.stiffness,
        drive.damping,
        drive.max_correction,
    ]
    .into_iter()
    .all(f32::is_finite)
        && drive.torque.abs() <= 1.0e6
        && (0.0..=1.0e6).contains(&drive.max_torque)
        && drive.reference_angle.abs() <= 1.0e6
        && drive.reference_velocity.abs() <= 1.0e6
        && drive.target_velocity.abs() <= 1.0e6
        && (0.0..=1.0e6).contains(&drive.stiffness)
        && (0.0..=1.0e6).contains(&drive.damping)
        && (0.0..=1.0e6).contains(&drive.max_correction)
}

fn pack_joint_feedback(
    mut record: JointRecord,
    drive: JointFeedbackDrive,
    submitted_steps: u32,
) -> Option<JointRecord> {
    if !valid_feedback_drive(drive) {
        return None;
    }
    record.limits[2] = 2.0;
    record.limits[3] = f32::from_bits(submitted_steps);
    record.motor = [
        drive.torque,
        drive.stiffness,
        drive.damping,
        drive.max_torque,
    ];
    record.feedback = [
        drive.reference_angle,
        drive.reference_velocity,
        drive.target_velocity,
        drive.max_correction,
    ];
    Some(record)
}

/// Whether a world accepts this collider when its body, if any, is body zero.
pub(crate) fn check_collider(collider: &Collider) -> bool {
    let hull = match &collider.shape {
        ColliderShape::ConvexHull { points } => match CookedHull::build(points) {
            Some(hull) => Some(hull),
            None => return false,
        },
        _ => None,
    };
    pack_collider(collider, 1, 0, hull.as_ref()).is_some()
        && collider.terrain_map.as_ref().is_none_or(|map| pack_terrain_map(map).is_some())
}

/// Whether a world accepts this joint between bodies zero and one.
pub(crate) fn check_joint(joint: RevoluteJoint) -> bool {
    pack_joint(joint, 2).is_some()
}

fn pack_joint(joint: RevoluteJoint, body_count: usize) -> Option<JointRecord> {
    let [a, b] = joint.bodies;
    let axis_a = unit(joint.axes[0])?;
    let axis_b = unit(joint.axes[1])?;
    let reference_a = perpendicular(axis_a, joint.references[0])?;
    let reference_b = perpendicular(axis_b, joint.references[1])?;
    let [lower, upper] = joint.limits;
    let angle_range = -std::f32::consts::PI..=std::f32::consts::PI;
    if a == b
        || a >= body_count
        || b >= body_count
        || a.max(b) >= NONE as usize
        || !joint.anchors.into_iter().all(valid_vector)
        || !angle_range.contains(&lower)
        || !angle_range.contains(&upper)
        || lower > upper
    {
        return None;
    }
    Some(JointRecord {
        ids: [a as u32, b as u32, 0, 0],
        anchor_a: lane(joint.anchors[0], 0.0),
        anchor_b: lane(joint.anchors[1], 0.0),
        axis_a: lane(axis_a.to_array(), 0.0),
        axis_b: lane(axis_b.to_array(), 0.0),
        reference_a: lane(reference_a.to_array(), 0.0),
        reference_b: lane(reference_b.to_array(), 0.0),
        limits: [lower, upper, 0.0, 0.0],
        motor: pack_motor(joint.motor)?,
        feedback: [0.0; 4],
    })
}

fn pack_motor(motor: PositionMotor) -> Option<[f32; 4]> {
    let pi = std::f32::consts::PI;
    let gains = [motor.stiffness, motor.damping, motor.max_torque];
    if !(-pi..=pi).contains(&motor.target)
        || !gains.into_iter().all(|gain| (0.0..=1.0e6).contains(&gain))
    {
        return None;
    }
    Some([
        motor.target,
        motor.stiffness,
        motor.damping,
        motor.max_torque,
    ])
}

fn observe_joint(joint: &HostJoint, bodies: &[Body], base: &GpuWorld) -> JointState {
    let [a_id, b_id, _, _] = joint.record.ids;
    let [a, b] = [bodies[a_id as usize], bodies[b_id as usize]];
    let qa = Quat::from_array(a.orientation);
    let qb = Quat::from_array(b.orientation);
    let [x, y, z, _] = joint.record.axis_a;
    let axis = qa * Vec3::new(x, y, z);
    let reference_a = qa * joint.observation_references[0];
    let reference_b = qb * joint.observation_references[1];
    let reference_b = reference_b - axis * reference_b.dot(axis);
    let velocity = |id: u32| {
        let body = bodies[id as usize];
        if body.inverse_mass == 0.0 && !base.is_kinematic(id as usize) {
            Vec3::ZERO
        } else {
            Vec3::from_array(body.angular_velocity)
        }
    };
    JointState {
        angle: axis
            .dot(reference_a.cross(reference_b))
            .atan2(reference_a.dot(reference_b)),
        angular_velocity: axis.dot(velocity(b_id) - velocity(a_id)),
    }
}

fn pack_ray(ray: RayQuery, body_count: usize) -> Option<RayRecord> {
    if !valid_vector(ray.origin) || !(0.0..=1.0e9).contains(&ray.max_distance) {
        return None;
    }
    Some(RayRecord {
        origin_max: lane(ray.origin, ray.max_distance),
        direction: lane(unit(ray.direction)?.to_array(), 0.0),
        options: [
            optional_body(ray.ignore_body, body_count)?,
            u32::from(ray.terrain_only),
            ray.membership_mask,
            NONE,
        ],
    })
}

pub(crate) fn valid_vector(vector: [f32; 3]) -> bool {
    vector.into_iter().all(|value| value.abs() <= 1.0e9)
}

pub(crate) fn unit(values: [f32; 3]) -> Option<Vec3> {
    let vector = Vec3::from_array(values);
    (0.999..=1.001)
        .contains(&vector.length_squared())
        .then(|| vector.normalize())
}

fn perpendicular(axis: Vec3, reference: [f32; 3]) -> Option<Vec3> {
    let reference = unit(reference)?;
    let tangent = axis.dot(reference);
    (tangent.abs() < 0.001).then(|| (reference - axis * tangent).normalize())
}

pub(crate) fn optional_body(body: Option<usize>, body_count: usize) -> Option<u32> {
    match body {
        Some(index) if index < body_count && index < NONE as usize => Some(index as u32),
        Some(_) => None,
        None => Some(NONE),
    }
}

fn touching_contacts(bytes: &[u8]) -> Vec<ContactRecord> {
    records::<ContactRecord, CONTACT_BYTES>(bytes)
        .filter(|contact| {
            contact.ids[2] != 0 && (contact.normal_force[3] > 0.0 || contact.point_gap[3] <= 0.0)
        })
        .collect()
}

/// Describe the scene to the device broad phase.
fn large_inputs(
    scene: &RobotScene<'_>,
    hulls: &[Option<CookedHull>],
    joint_slots: usize,
    extended: bool,
) -> Result<LargeInputs, Error> {
    let bodies = scene.bodies;
    let dynamic = |collider: &Collider| {
        collider.body.is_some_and(|body| bodies[body].inverse_mass > 0.0)
    };
    let mut globals = Vec::new();
    let mut terrain = false;
    let mut extent = [Vec3::INFINITY, Vec3::NEG_INFINITY];
    for (index, collider) in scene.colliders.iter().enumerate() {
        let is_field = matches!(collider.shape, ColliderShape::HeightField { .. });
        terrain |= is_field;
        if is_field || matches!(collider.shape, ColliderShape::HalfSpace) {
            globals.push(index as u32);
            continue;
        }
        let center = collider.body.map_or(Vec3::ZERO, |body| bodies[body].position.into())
            + Vec3::from(collider.center);
        extent = [extent[0].min(center), extent[1].max(center)];
    }
    for (terrain_index, field) in scene.colliders.iter().enumerate() {
        if !matches!(field.shape, ColliderShape::HeightField { .. }) {
            continue;
        }
        for (index, collider) in scene.colliders.iter().enumerate().filter(|(_, c)| dynamic(c)) {
            if height_footprint_exceeds_window(&collider.shape, &field.shape, hulls[index].as_ref()) {
                return Err(Error::HeightFieldFootprint { collider: index, terrain: terrain_index });
            }
        }
    }
    if !(extent[0].is_finite() && extent[1].is_finite()) {
        extent = [Vec3::ZERO; 2];
    }
    let mut joint_arcs = vec![Vec::new(); bodies.len()];
    let mut add_arcs = |slot: usize, endpoints: [Option<usize>; 2]| {
        for side in 0..2 {
            if let Some(arcs) = endpoints[side].and_then(|body| joint_arcs.get_mut(body)) {
                let neighbor = endpoints[1 - side].map_or(NONE, |body| body as u32);
                arcs.push([JOINT_ARC | slot as u32, neighbor]);
            }
        }
    };
    let excluded = excluded_bodies(
        bodies.len(),
        scene.joints,
        scene.constraints,
        scene.disabled_body_pairs,
    )?;
    for (slot, joint) in scene.joints.iter().enumerate() {
        add_arcs(slot, joint.bodies.map(Some));
    }
    for (index, constraint) in scene.constraints.iter().enumerate() {
        add_arcs(scene.joints.len().max(1) + index, constraint.endpoints());
    }
    let mut exclusions: Vec<_> = excluded.into_iter().map(|pair| pair.map(|id| id as u32)).collect();
    exclusions.sort_unstable();
    let filters = scene
        .colliders
        .iter()
        .enumerate()
        .map(|(index, collider)| Filter {
            membership: collider.membership,
            mask: collider.collision_mask,
            group: scene.collision_groups.get(index).copied().unwrap_or(0),
        })
        .collect();
    Ok(LargeInputs {
        body_count: bodies.len(),
        joint_slots,
        filters,
        globals,
        terrain,
        joint_arcs,
        exclusions,
        extent: extent.map(|corner| corner.to_array()),
        pair_capacity: match scene.pair_capacity {
            0 => LargeGraph::automatic_capacity(scene.colliders.iter().filter(|c| dynamic(c)).count()),
            capacity => capacity,
        },
        iterations: scene.settings.iterations,
        extended,
        coupled: false,
        direct: false,
    })
}

/// Body pairs that never collide.
fn excluded_bodies(
    body_count: usize,
    joints: &[RevoluteJoint],
    constraints: &[Constraint],
    disabled: &[[usize; 2]],
) -> Result<HashSet<[usize; 2]>, Error> {
    let mut excluded = HashSet::with_capacity(disabled.len() + joints.len());
    for constraint in constraints {
        // The device filters pairs with an intact breakable joint.
        if let ([Some(a), Some(b)], false) = (constraint.endpoints(), constraint.can_break()) {
            excluded.insert([a.min(b), a.max(b)]);
        }
    }
    for joint in joints {
        let [a, b] = joint.bodies;
        excluded.insert([a.min(b), a.max(b)]);
    }
    for &[a, b] in disabled {
        if a == b || a >= body_count || b >= body_count {
            return Err(Error::InvalidInput(
                "disabled collision pairs require two distinct body indices",
            ));
        }
        excluded.insert([a.min(b), a.max(b)]);
    }
    Ok(excluded)
}

fn allows_collision(a: &Collider, b: &Collider, [left, right]: [i32; 2]) -> bool {
    if left != 0 && left == right {
        return left > 0;
    }
    a.membership & b.collision_mask != 0 && b.membership & a.collision_mask != 0
}

fn check_finest_step(dt: f32, halvings: u32) -> Result<(), Error> {
    if halvings > 0 && dt / ((1u32 << halvings) as f32) < 2.0_f32.powi(-20) {
        return Err(Error::InvalidInput("the finest retry must be at least 2^-20 seconds"));
    }
    Ok(())
}

const INVALID_DAMPING: &str = "damping must be between zero and 1e6 per second";

fn valid_damping(damping: f32) -> bool {
    (0.0..=1.0e6).contains(&damping)
}

/// List every eligible pair, or `None` past the small-graph limit.
fn collision_pairs(
    colliders: &[Collider],
    hulls: &[Option<CookedHull>],
    body_count: usize,
    joints: &[RevoluteJoint],
    constraints: &[Constraint],
    groups: &[i32],
    disabled: &[[usize; 2]],
) -> Result<Option<Vec<ContactRecord>>, Error> {
    let excluded = excluded_bodies(body_count, joints, constraints, disabled)?;
    let mut pairs = Vec::new();
    for (a_index, a) in colliders
        .iter()
        .enumerate()
        .filter(|(_, shape)| shape.body.is_some())
    {
        for (b_index, b) in colliders.iter().enumerate() {
            if a.body == b.body
                || (b.body.is_some() && b_index < a_index)
                || !allows_collision(a, b, [a_index, b_index].map(|i| groups.get(i).copied().unwrap_or(0)))
            {
                continue;
            }
            if let (Some(left), Some(right)) = (a.body, b.body) {
                if excluded.contains(&[left.min(right), left.max(right)]) {
                    continue;
                }
            }
            if height_footprint_exceeds_window(&a.shape, &b.shape, hulls[a_index].as_ref()) {
                return Err(Error::HeightFieldFootprint {
                    collider: a_index,
                    terrain: b_index,
                });
            }
            if pairs.len() == MAX_PAIR_COUNT {
                return Ok(None);
            }
            let ids = [
                a_index.min(b_index) as u32,
                a_index.max(b_index) as u32,
                0,
                0,
            ];
            pairs.push(ContactRecord {
                ids,
                ..ContactRecord::zeroed()
            });
        }
    }
    pairs.sort_unstable_by_key(|pair| pair.ids);
    Ok(Some(pairs))
}

fn height_footprint_exceeds_window(
    shape: &ColliderShape,
    terrain: &ColliderShape,
    hull: Option<&CookedHull>,
) -> bool {
    let ColliderShape::HeightField {
        rows,
        columns,
        spacing,
        ..
    } = terrain
    else {
        return false;
    };
    let radius = match shape {
        ColliderShape::Capsule {
            radius,
            half_length,
        } => radius + half_length,
        ColliderShape::Box { half_extents } => Vec3::from_array(*half_extents).length(),
        ColliderShape::ConvexHull { .. } => hull.map_or(0.0, |hull| hull.centered_radius),
        _ => return false,
    };
    // Include the shader's initial contact margin on both sides; say up front
    // if the rest footprint could already exceed the bounded GPU dispatch work.
    let width = 2.0 * radius + 0.004;
    [columns - 1, rows - 1]
        .into_iter()
        .zip(spacing)
        .any(|(cells, cell_width)| {
            cells > HEIGHT_CONTACT_CELLS && width > (HEIGHT_CONTACT_CELLS - 1) as f32 * cell_width
        })
}

fn check_storage(
    device: &wgpu::Device,
    count: usize,
    record_size: usize,
    dispatch: bool,
) -> Result<u64, Error> {
    let count = u32::try_from(count).map_err(|_| Error::DeviceLimits)?;
    let size = u64::from(count) * record_size as u64;
    let limits = device.limits();
    if size > u64::from(limits.max_storage_buffer_binding_size)
        || size > limits.max_buffer_size
        || (dispatch
            && count.div_ceil(WORKGROUP_SIZE) > limits.max_compute_workgroups_per_dimension)
    {
        return Err(Error::DeviceLimits);
    }
    Ok(size)
}

pub(crate) fn allocate(device: &wgpu::Device, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

pub(crate) fn upload<T: Pod>(device: &wgpu::Device, label: &str, records: &[T], usage: Usage) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(records),
        usage,
    })
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    bind_slots(device, layout, (0..).zip(buffers.iter().copied()))
}

pub(crate) fn bind_slots<'a>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    slots: impl IntoIterator<Item = (u32, &'a wgpu::Buffer)>,
) -> wgpu::BindGroup {
    let entries: Vec<_> = slots
        .into_iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

fn records<T: Pod, const N: usize>(bytes: &[u8]) -> impl Iterator<Item = T> + '_ {
    bytes
        .as_chunks::<N>()
        .0
        .iter()
        .map(|byte| bytemuck::pod_read_unaligned(byte))
}
