//! A world that stays on the GPU, for many bodies of simple shapes.

use super::{
    hull::{self, Hull, Hulls},
    joint::{self, JOINT, JointLive, JointShape},
    matter,
    readback::Readback,
    solve::{
        COLORS, GpuMotion, GpuSettings, Numbers, Row, SimBody, Sizes, Solve, group, layout,
        storage, uniform,
    },
};
use crate::{
    Body, BodyKind, Collider, Error, Joint, JointKind, Motor, Pose, Quat, Settings, Vec3,
    body::{ColliderState, RigidBody},
    solver::{Softness, StepSettings},
};
use bytemuck::{Pod, Zeroable};
use parry3d::{
    bounding_volume::{Aabb, BoundingVolume},
    mass_properties::MassProperties,
    shape::SharedShape,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
use wgpu::BufferUsages as Usage;

pub(super) const DYNAMIC: u32 = 1;
const LARGE: u32 = 2;
const CONTINUOUS: u32 = 4;
pub(super) const PRESENT: u32 = 8;
const ROUND: u32 = 16;
const CENTERED: u32 = 32;
const CAN_SLEEP: u32 = 64;
const SENSOR: u32 = 128;
const EVENTS: u32 = 256;
const KINEMATIC: u32 = 512;
const PART: u32 = 1024;
const LOOSE: u32 = 2048;
const GHOST: u32 = 4096;

/// The numbers of some shapes in shapes.wgsl.
const HALF_SPACE: u32 = 3;
const TRIANGLE: u32 = 4;
const HULL: u32 = 5;

const NEIGHBORS: u64 = 96;
/// Rounds in which all contacts look for a color, before the few that found
/// none go on by themselves.
const ROUNDS: usize = 4;
/// `SPREAD` in world.wgsl.
const SPREAD: usize = 16;
/// Bodies this much larger than the middle one are tested against all.
const MUCH_LARGER: f32 = 4.0;

/// `World` in world.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Params {
    gravity: [f32; 3],
    dt: f32,
    cell: f32,
    cell_mask: u32,
    bodies: u32,
    large: u32,
    pair_capacity: u32,
    row_capacity: u32,
    carry: f32,
    sleep_speed: f32,
    sleep_spin: f32,
    step: u32,
    sleep_delay: f32,
    touch_capacity: u32,
    tree: u32,
    tree_nodes: u32,
    joints: u32,
    joined: u32,
    parts: u32,
    padding: [u32; 3],
}

/// `Shape` in world.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct GpuShape {
    size: [f32; 3],
    radius: f32,
    offset: [f32; 3],
    kind: u32,
    turn: [f32; 4],
    own: [f32; 4],
    inverse_mass: f32,
    flags: u32,
    friction: f32,
    restitution: f32,
    inverse_moments: [f32; 3],
    damping: f32,
    moments: [f32; 3],
    spin_damping: f32,
    gravity_scale: f32,
    outer: f32,
    inner: f32,
    body: u32,
    groups: u32,
    mask: u32,
    hull: u32,
    far: f32,
}

/// How a body moves, as it lies in the buffer on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct State {
    /// The center of mass.
    pub center: [f32; 3],
    /// Seconds since the body last moved faster than the limits for sleep.
    pub idle: f32,
    /// A quaternion, with its real part last.
    pub rotation: [f32; 4],
    /// The last part is 1 while the body sleeps, and otherwise 0.
    pub velocity: [f32; 4],
    /// The last part is for the world itself.
    pub spin: [f32; 4],
}

impl State {
    pub fn is_sleeping(&self) -> bool {
        self.velocity[3] != 0.0
    }
}

/// What the GPU tells about a step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuStatus {
    /// Bodies that are near each other.
    pub pairs: u32,
    /// Pairs that touch, or are about to.
    pub contacts: u32,
    /// Neighbors of a body, pairs and contacts that found no place in this
    /// step. Bodies can sink into each other when these aren't zero.
    pub lost_neighbors: u32,
    pub lost_pairs: u32,
    pub lost_contacts: u32,
    pub colors: u32,
    pub(crate) wide_colors: u32,
    /// Bodies whose motion was no number any more, and which stayed in place.
    pub broken: u32,
    /// Bodies that aren't slow enough to rest.
    pub moving: u32,
    /// Fast bodies that were stopped where they hit something.
    pub stopped: u32,
    pub(crate) late: u32,
    pub asleep: u32,
    /// Shapes that points of matter may touch.
    pub touches: u32,
    /// Shapes near a point, neighbors of a point, and parts of the grid of
    /// slime that found no place. Matter can sink into things when these aren't
    /// zero.
    pub lost_touches: u32,
    pub lost_links: u32,
    pub lost_blocks: u32,
    /// Points whose motion was no number any more, and which went back.
    pub broken_points: u32,
    /// Pieces of matter that sleep.
    pub asleep_pieces: u32,
    /// How often neighbors of points were sought in this step.
    pub searches: u32,
    pub(crate) cycles: u32,
    /// How often slime was too stiff for the work that was planned. The next
    /// steps do more.
    pub strained: u32,
    /// Bodies that moved further than a quarter of a cell.
    pub fast: u32,
    /// Fast bodies beyond the first 2,048. In flight they only notice what is
    /// near the start of either.
    pub lost_fast: u32,
    unused: u32,
}

/// How much fits in a [`GpuWorld`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Capacity {
    pub bodies: u32,
    /// Pairs of bodies whose boxes overlap, 16 bytes each.
    pub pairs: u32,
    /// Pairs that touch, or are about to, 512 bytes each.
    pub contacts: u32,
    /// Touching pairs that a step can report, 48 bytes each: contacts of
    /// colliders with [`Collider::events`], and bodies in sensors.
    pub touches: u32,
    /// 448 bytes each.
    pub joints: u32,
    /// Points of sand, slime and soft bodies, 700 bytes each.
    pub points: u32,
    /// Those of them that are slime, 400 bytes more.
    pub slime: u32,
    /// Tetrahedra and springs of soft bodies, 132 bytes each.
    pub elements: u32,
    /// Points held by bodies or in the world.
    pub pins: u32,
}

impl Capacity {
    /// Enough for this many bodies in a heap.
    pub fn bodies(bodies: u32) -> Self {
        let times = |each: u32| bodies.saturating_mul(each).saturating_add(1024);
        Self {
            bodies,
            pairs: times(20),
            contacts: times(7),
            touches: times(1),
            joints: bodies.saturating_add(64),
            points: 0,
            slime: 0,
            elements: 0,
            pins: 0,
        }
    }

    /// With room for this many points of matter, whatever it is.
    pub fn with_points(self, points: u32) -> Self {
        Self { points, slime: points, elements: points.saturating_mul(6), pins: 1024, ..self }
    }
}

/// Names a body of a [`GpuWorld`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GpuBody {
    /// Where the body is in the buffer of states.
    pub index: u32,
    generation: u32,
}

/// Names a joint of a [`GpuWorld`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GpuJoint {
    index: u32,
    generation: u32,
}

impl GpuJoint {
    pub(crate) fn index(self) -> u32 {
        self.index
    }
}

/// What a joint does, read back from the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointReading {
    /// The angle of a hinge in rad, which counts full turns, or the distance of
    /// a slider or between anchors in m.
    pub position: f32,
    /// The force in N and torque in N·m at the end of the step.
    pub load: [f32; 2],
}

/// Two bodies that press against each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuContact {
    pub bodies: [GpuBody; 2],
    /// Where they touch, weighted by the push.
    pub point: Vec3,
    /// From the first body to the second.
    pub normal: Vec3,
    /// The push over the whole step, in N·s. Zero while both sleep.
    pub impulse: f32,
}

/// Something that happened in a [`GpuWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum GpuEvent {
    /// Only for colliders with [`Collider::events`], like the next two.
    ContactBegan(GpuContact),
    ContactStayed(GpuContact),
    ContactEnded {
        bodies: [GpuBody; 2],
    },
    /// A body entered a sensor.
    SensorEntered {
        sensor: GpuBody,
        other: GpuBody,
    },
    SensorLeft {
        sensor: GpuBody,
        other: GpuBody,
    },
    /// A joint broke and is gone.
    JointBroke {
        joint: GpuJoint,
        bodies: [GpuBody; 2],
        force: f32,
        torque: f32,
    },
}

/// `Touch` in world.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Touch {
    a: u32,
    b: u32,
    impulse: f32,
    sensed: u32,
    point: [f32; 3],
    shape_a: u32,
    normal: [f32; 3],
    shape_b: u32,
}

/// `Touch::sensed` for a joint that broke.
const BROKEN: u32 = 2;

/// The size of what comes before the list in `Touches`.
const TOUCHES_START: u64 = 16;

/// What touched in the last step that arrived, and whether in a sensor.
type Touching = BTreeSet<([GpuBody; 2], bool)>;

/// Two shapes that touch, with the numbers of their colliders on each body.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Met {
    pub bodies: [GpuBody; 2],
    pub colliders: [u32; 2],
    pub point: Vec3,
    pub normal: Vec3,
    pub impulse: f32,
}

/// What touched in a step, or some of it if not all had room.
#[derive(Clone, Debug)]
pub(crate) struct Report {
    pub complete: bool,
    pub met: Vec<Met>,
}

/// Who moves a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Role {
    /// The GPU, or nobody.
    Own,
    /// The CPU by forces, and the GPU has to follow. Shapes that it doesn't
    /// know may be rough.
    Ghost,
}

/// A stage and the bindings that it uses.
pub(super) struct Stage {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
    pub bindings: &'static [u32],
}

/// What all worlds on a device share.
pub struct Pipelines {
    device: wgpu::Device,
    /// `find_contacts` and `sweep` for worlds with hulls, once there is one.
    with_hulls: OnceLock<[Stage; 2]>,
    with_matter: OnceLock<matter::Stages>,
    pub(super) numbers: Numbers,
    direct: AtomicBool,
    solve: Solve,
    place: Stage,
    fill_cells: Stage,
    find_neighbors: Stage,
    list_pairs: Stage,
    find_contacts: Stage,
    keep_colors: Stage,
    find_movers: Stage,
    spread_wake: Stage,
    put_to_sleep: Stage,
    bid_for_color: Stage,
    take_color: Stage,
    list_late: Stage,
    color_late: Stage,
    count_colors: Stage,
    place_colors: Stage,
    sort_colors: Stage,
    sweep: Stage,
    finish: Stage,
    list_touches: Stage,
    ready_joints: Stage,
    wake_joined: Stage,
    list_fast: Stage,
    halt: Stage,
    report_joints: Stage,
    pub(super) guide: [Stage; 5],
    pub(super) scan: [wgpu::ComputePipeline; 3],
    pub(super) scan_layout: wgpu::BindGroupLayout,
}

// The bindings of world.wgsl.
pub(super) const PARAMS: u32 = 0;
pub(super) const SHAPES: u32 = 1;
pub(super) const STATES: u32 = 2;
pub(super) const CELLS: u32 = 3;
pub(super) const MEMBERS: u32 = 4;
const NEIGHBOR_LISTS: u32 = 5;
const STARTS: u32 = 6;
const PAIRS: u32 = 7;
const ROWS: u32 = 8;
const OLD_STARTS: u32 = 9;
const OLD_PAIRS: u32 = 10;
const OLD_ROWS: u32 = 11;
const MARKS: u32 = 12;
const TALLY: u32 = 13;
const ORDER: u32 = 14;
const COLOR_RANGES: u32 = 15;
const SIZES: u32 = 16;
pub(super) const BODIES: u32 = 17;
pub(super) const MOTIONS: u32 = 18;
pub(super) const STATUS: u32 = 19;
pub(super) const LARGE_LIST: u32 = 20;
const SHARES: u32 = 21;
pub(super) const COMPANY: u32 = 22;
const TOUCHES: u32 = 23;
const JOINTS: u32 = 24;
const JOINED: u32 = 25;
pub(super) const HULLS: u32 = 26;
pub(super) const ORDERS: u32 = 27;
pub(super) const ECHOES: u32 = 28;
pub(super) const MET: u32 = 29;

const FIND_CONTACTS: &[u32] =
    &[PARAMS, SHAPES, STATES, PAIRS, ROWS, OLD_STARTS, OLD_PAIRS, OLD_ROWS, STATUS];
const SWEEP: &[u32] =
    &[PARAMS, SHAPES, STATES, CELLS, MEMBERS, MOTIONS, LARGE_LIST, SHARES, JOINED];

fn binding(number: u32) -> (u32, wgpu::BindingType) {
    let kind = match number {
        PARAMS => uniform(false, size_of::<Params>() as u64),
        HULLS => wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        matter::MATTER => uniform(false, matter::PARAMS_SIZE),
        matter::OLD_CONTACTS | matter::ELEMENT_ORDER => storage(true),
        SHAPES | OLD_STARTS | OLD_PAIRS | OLD_ROWS | LARGE_LIST | JOINED | ORDERS => storage(true),
        _ => storage(false),
    };
    (number, kind)
}

pub(super) fn world_module(device: &wgpu::Device, hulls: &str) -> wgpu::ShaderModule {
    let source = format!(
        "const COLORS: u32 = {COLORS}u;\n{}{}{}{hulls}{}{}",
        include_str!("types.wgsl"),
        include_str!("shapes.wgsl"),
        include_str!("triangles.wgsl"),
        include_str!("world.wgsl"),
        include_str!("guide.wgsl")
    );
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Fidgets world"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: layouts,
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Stage {
    pub fn new(
        device: &wgpu::Device,
        numbers: &Numbers,
        module: &wgpu::ShaderModule,
        entry: &str,
        bindings: &'static [u32],
        hulls: bool,
    ) -> Self {
        let bindings_and_hulls = bindings.iter().copied().chain(hulls.then_some(HULLS));
        let kinds: Vec<_> = bindings_and_hulls.map(binding).collect();
        let layout = layout(device, &kinds);
        let pipeline = pipeline(device, module, entry, &[Some(&layout), Some(&numbers.layout)]);
        Self { pipeline, layout, bindings }
    }
}

impl Pipelines {
    /// Get ready for convex hulls. Otherwise the first world to hold one does
    /// this, and the driver can take seconds for it on the first run on a
    /// machine. Any thread can call this.
    pub fn prepare_hulls(&self) {
        self.with_hulls();
    }

    /// Get ready for sand, slime and soft bodies, like
    /// [`prepare_hulls`](Self::prepare_hulls).
    pub fn prepare_matter(&self) {
        self.with_matter();
    }

    /// Whether to start as many workgroups as there may ever be, of which some
    /// find nothing to do, or to let the GPU count them. Browsers check each
    /// count before they use it, which takes longer than most of the work, so
    /// that this is on there. The results are the same.
    pub fn set_direct(&self, direct: bool) {
        self.direct.store(direct, Ordering::Relaxed);
    }

    pub(super) fn is_direct(&self) -> bool {
        self.direct.load(Ordering::Relaxed)
    }

    pub(super) fn with_matter(&self) -> &matter::Stages {
        self.with_matter.get_or_init(|| matter::Stages::new(&self.device, &self.numbers))
    }

    /// The stages that know hulls.
    fn with_hulls(&self) -> &[Stage; 2] {
        self.with_hulls.get_or_init(|| {
            let module = world_module(&self.device, include_str!("hulls.wgsl"));
            let stage = |entry, bindings| {
                Stage::new(&self.device, &self.numbers, &module, entry, bindings, true)
            };
            #[cfg(not(target_family = "wasm"))]
            return std::thread::scope(|threads| {
                let sweep = threads.spawn(|| stage("sweep", SWEEP));
                let contacts = stage("find_contacts", FIND_CONTACTS);
                [contacts, sweep.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))]
            });
            #[cfg(target_family = "wasm")]
            [stage("find_contacts", FIND_CONTACTS), stage("sweep", SWEEP)]
        })
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let numbers = Numbers::new(device);
        let module = world_module(device, include_str!("no_hulls.wgsl"));
        let stage = |entry, bindings| Stage::new(device, &numbers, &module, entry, bindings, false);
        let scan_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets sums"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scan.wgsl").into()),
        });
        let scan_layout = layout(device, &[(0, storage(false)), (1, storage(false))]);
        Self {
            place: stage("place", &[PARAMS, SHAPES, STATES, CELLS, BODIES, MOTIONS, SHARES]),
            fill_cells: stage("fill_cells", &[PARAMS, SHAPES, STATES, CELLS, MEMBERS]),
            find_neighbors: stage(
                "find_neighbors",
                &[
                    PARAMS,
                    SHAPES,
                    STATES,
                    CELLS,
                    MEMBERS,
                    NEIGHBOR_LISTS,
                    STARTS,
                    STATUS,
                    LARGE_LIST,
                ],
            ),
            list_pairs: stage(
                "list_pairs",
                &[PARAMS, SHAPES, NEIGHBOR_LISTS, STARTS, PAIRS, SIZES, STATUS, JOINED],
            ),
            find_contacts: stage("find_contacts", FIND_CONTACTS),
            keep_colors: stage("keep_colors", &[SHAPES, PAIRS, MARKS, STATUS, COMPANY]),
            find_movers: stage("find_movers", &[PARAMS, SHAPES, STATES, COMPANY]),
            spread_wake: stage("spread_wake", &[SHAPES, PAIRS, STATUS, COMPANY]),
            put_to_sleep: stage(
                "put_to_sleep",
                &[PARAMS, SHAPES, STATES, BODIES, MOTIONS, STATUS, COMPANY],
            ),
            bid_for_color: stage("bid_for_color", &[SHAPES, PAIRS, MARKS, STATUS]),
            take_color: stage("take_color", &[SHAPES, PAIRS, MARKS, STATUS]),
            list_late: stage("list_late", &[PAIRS, ORDER, STATUS]),
            color_late: stage("color_late", &[SHAPES, PAIRS, MARKS, ORDER, STATUS]),
            count_colors: stage("count_colors", &[PAIRS, TALLY, STATUS, BODIES]),
            place_colors: stage("place_colors", &[TALLY, COLOR_RANGES, SIZES, STATUS]),
            sort_colors: stage("sort_colors", &[PAIRS, TALLY, ORDER, STATUS, BODIES]),
            sweep: stage("sweep", SWEEP),
            list_touches: stage(
                "list_touches",
                &[PARAMS, SHAPES, STATES, PAIRS, ROWS, MOTIONS, STATUS, TOUCHES],
            ),
            ready_joints: stage("ready_joints", &[PARAMS, STATES, BODIES, COMPANY, JOINTS]),
            wake_joined: stage("wake_joined", &[PARAMS, SHAPES, COMPANY, JOINTS]),
            list_fast: stage("list_fast", &[PARAMS, SHAPES, CELLS, MEMBERS, MOTIONS, STATUS]),
            halt: stage("halt", &[PARAMS, SHAPES, STATES, BODIES, MOTIONS, STATUS, SHARES, JOINED]),
            report_joints: stage("report_joints", &[PARAMS, TOUCHES, JOINTS]),
            finish: stage("finish", &[PARAMS, SHAPES, STATES, MOTIONS, STATUS, COMPANY]),
            guide: [
                stage("guide", &[PARAMS, SHAPES, STATES, ORDERS, ECHOES]),
                stage("burden", &[PARAMS, BODIES, ORDERS, MET]),
                stage("meet", &[PARAMS, SHAPES, PAIRS, ROWS, STATUS, MET]),
                stage("meet_joined", &[PARAMS, SHAPES, JOINTS, MET]),
                stage(
                    "echo_ghosts",
                    &[PARAMS, BODIES, MOTIONS, SHARES, JOINED, ORDERS, ECHOES, MET],
                ),
            ],
            scan: ["sum_blocks", "sum_sums", "spread_sums"].map(|entry| {
                let layouts = [Some(&scan_layout), Some(&numbers.layout)];
                pipeline(device, &scan_module, entry, &layouts)
            }),
            scan_layout,
            solve: Solve::new(device, &numbers),
            direct: AtomicBool::new(cfg!(target_family = "wasm")),
            numbers,
            device: device.clone(),
            with_hulls: OnceLock::new(),
            with_matter: OnceLock::new(),
        }
    }
}

/// The bind groups of a step. Two of them take turns, as the contacts of a
/// step start from those of the last one.
struct Groups {
    place: wgpu::BindGroup,
    fill_cells: wgpu::BindGroup,
    find_neighbors: wgpu::BindGroup,
    list_pairs: wgpu::BindGroup,
    find_contacts: wgpu::BindGroup,
    keep_colors: wgpu::BindGroup,
    find_movers: wgpu::BindGroup,
    spread_wake: wgpu::BindGroup,
    put_to_sleep: wgpu::BindGroup,
    /// For the bids and what they win.
    colors: wgpu::BindGroup,
    list_late: wgpu::BindGroup,
    color_late: wgpu::BindGroup,
    count_colors: wgpu::BindGroup,
    place_colors: wgpu::BindGroup,
    sort_colors: wgpu::BindGroup,
    solve: wgpu::BindGroup,
    sweep: wgpu::BindGroup,
    finish: wgpu::BindGroup,
    list_touches: wgpu::BindGroup,
    ready_joints: wgpu::BindGroup,
    wake_joined: wgpu::BindGroup,
    list_fast: wgpu::BindGroup,
    halt: wgpu::BindGroup,
    report_joints: wgpu::BindGroup,

    scan_starts: wgpu::BindGroup,
}

struct HullGroups {
    texture: wgpu::Texture,
    /// `find_contacts` and `sweep`, for both turns.
    groups: [[wgpu::BindGroup; 2]; 2],
}

/// What a body is made of, on the CPU.
struct Entry {
    generation: u32,
    /// The last step without the body.
    since: u64,
    /// Where the center of mass is on the body.
    local_center: Vec3,
    present: bool,
    /// The body that a triangle or another part belongs to.
    owner: u32,
    /// The triangles of meshes, and all colliders but the first.
    parts: Vec<u32>,
    /// Whether there is a mesh among the parts.
    mesh: bool,
    /// Which of the body's colliders this is.
    collider: u32,
}

struct JointEntry {
    generation: u32,
    /// The last step without the joint.
    since: u64,
    present: bool,
    desc: Joint<GpuBody>,
}

/// A world of many bodies that is computed on a GPU and stays there.
///
/// Bodies are made of balls, capsules, cuboids and convex hulls of up to 64
/// corners, one or several of them. Half-spaces, meshes and height fields can
/// be scenery. Each triangle of a mesh, and each collider of a body after the
/// first, counts as one more body in the [`Capacity`]. A body touches at least
/// 128 others or triangles at once; what is beyond that shows up as lost in the
/// [`GpuStatus`]. Cylinders, cones and locked axes are for a
/// [`World`](crate::World).
pub struct GpuWorld {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pipelines: Arc<Pipelines>,
    settings: Settings,
    capacity: Capacity,
    entries: Vec<Entry>,
    shapes: Vec<GpuShape>,
    free: Vec<u32>,
    /// Slots that are free after the next step.
    removed: Vec<u32>,
    joints: Vec<JointEntry>,
    free_joints: Vec<u32>,
    /// The joints of each body that has some.
    joints_of: HashMap<u32, Vec<u32>>,
    /// Whether the joints need new colors.
    joints_changed: bool,
    /// How many joints each color has, the largest first.
    joint_colors: Vec<u32>,
    /// Whether there are joints.
    parted: bool,
    /// Whether fast bodies may have to stop early.
    sweeps: bool,

    /// Whether the list of large bodies has to be made again.
    changed: bool,
    /// Bodies whose shape has to be sent.
    unsent: Vec<u32>,
    large: Vec<u32>,
    hulls: Hulls,
    /// Whether any body has several colliders.
    loose: bool,
    /// Whether the tree has to be made again.
    meshes_changed: bool,
    tree_nodes: u32,
    cell: f32,
    cells: u32,
    last_substep: f32,
    steps: u64,
    status: GpuStatus,
    status_step: u64,
    status_readback: Readback,
    params_buffer: wgpu::Buffer,
    settings_buffer: wgpu::Buffer,
    shape_buffer: wgpu::Buffer,
    state_buffer: wgpu::Buffer,
    large_buffer: wgpu::Buffer,
    cell_buffer: wgpu::Buffer,
    start_buffers: [wgpu::Buffer; 2],
    mark_buffer: wgpu::Buffer,
    company_buffer: wgpu::Buffer,
    tally_buffer: wgpu::Buffer,
    size_buffer: wgpu::Buffer,
    status_buffer: wgpu::Buffer,
    touch_buffer: wgpu::Buffer,
    joint_buffer: wgpu::Buffer,
    joint_order_buffer: wgpu::Buffer,
    joined_buffer: wgpu::Buffer,

    touch_readback: Readback,
    /// Whether any collider has something to report.
    reports: bool,
    touching: Touching,
    events: Vec<(u64, GpuEvent)>,
    groups: [Groups; 2],
    /// What `find_contacts` and `sweep` read, for both turns.
    buffers: [Vec<(u32, wgpu::Buffer)>; 2],
    /// For the stages that know hulls, and how many of them there is room for.
    hull_groups: Option<HullGroups>,
    /// Sand, slime and soft bodies, once there are some.
    pub(super) matter: Option<Box<matter::GpuMatter>>,
    /// The bodies that the CPU cares about, if it shares the world.
    pub(super) guide: Option<Box<super::guide::Guide>>,
    /// What touched, for a world that knows the colliders.
    reported: Option<Vec<Report>>,
    scan_cells: wgpu::BindGroup,
}

impl std::fmt::Debug for GpuWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWorld")
            .field("bodies", &self.entries.len())
            .field("steps", &self.steps)
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

impl GpuWorld {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Arc<Pipelines>,
        settings: Settings,
        capacity: Capacity,
    ) -> Result<Self, Error> {
        settings.validate()?;
        let limits = device.limits();
        let largest = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let rows = u64::from(capacity.contacts) * size_of::<Row>() as u64;
        if !(1..=65_535).contains(&capacity.bodies)
            || capacity.pairs.min(capacity.contacts) == 0
            || rows > largest
        {
            return Err(Error::InvalidInput("a GPU world of this size is not supported"));
        }
        let buffer = |size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Fidgets world"),
                size,
                usage: usage | Usage::COPY_DST | Usage::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let bodies = u64::from(capacity.bodies);
        let pairs = u64::from(capacity.pairs);
        let cells = capacity.bodies.next_power_of_two().max(256);
        let on_gpu = |size: u64| buffer(size, Usage::STORAGE);
        let params = buffer(size_of::<Params>() as u64, Usage::UNIFORM);
        let settings_buffer = buffer(size_of::<GpuSettings>() as u64, Usage::UNIFORM);
        let shape_buffer = on_gpu(bodies * size_of::<GpuShape>() as u64);
        let state_buffer =
            buffer(bodies * size_of::<State>() as u64, Usage::STORAGE | Usage::VERTEX);
        let cell_buffer = on_gpu((u64::from(cells) + 1) * 4);
        let members = on_gpu((bodies + 2048) * 16);
        let neighbors = on_gpu(bodies * 4 * NEIGHBORS);
        let start_buffers = [(); 2].map(|()| on_gpu((bodies + 2) * 4));
        let pair_buffers = [(); 2].map(|()| on_gpu(pairs * 16));
        let row_buffers = [(); 2].map(|()| on_gpu(rows));
        let marks = on_gpu(bodies * 8);
        let tally = on_gpu(COLORS as u64 * 4);
        let order = on_gpu(pairs * 4);
        let colors = on_gpu((COLORS as u64 + 1) * 8);
        let sizes = buffer((1 + COLORS as u64) * 12, Usage::STORAGE | Usage::INDIRECT);
        let sims = on_gpu(bodies * size_of::<SimBody>() as u64);
        let motions = on_gpu(bodies * size_of::<GpuMotion>() as u64);
        let status_buffer = on_gpu(size_of::<GpuStatus>() as u64);
        // Also for the tree of triangles, with less than two nodes for each.
        let large_buffer = on_gpu(bodies * (4 + 2 * size_of::<Node>() as u64));
        let shares = on_gpu(bodies * 4);
        let company = on_gpu(bodies * 8);
        let met = on_gpu(bodies * 8);
        let touch = size_of::<Touch>() as u64;
        // Every joint that breaks has to find room.
        let capacity =
            Capacity { touches: capacity.touches.max(capacity.joints).max(1), ..capacity };
        let touches = on_gpu(TOUCHES_START + u64::from(capacity.touches) * touch);
        let most_joints = u64::from(capacity.joints.max(1));
        let joints = on_gpu(most_joints * JOINT);
        let joint_order = on_gpu((1 + 3 * most_joints) * 4);
        let joined = on_gpu((2 * bodies + 1 + 2 * most_joints) * 4);
        let sums = on_gpu(256 * 4);
        let p = &**pipelines;
        let pick = |now: usize, number: u32| {
            let old = 1 - now;
            match number {
                PARAMS => &params,
                SHAPES => &shape_buffer,
                STATES => &state_buffer,
                CELLS => &cell_buffer,
                MEMBERS => &members,
                NEIGHBOR_LISTS => &neighbors,
                STARTS => &start_buffers[now],
                PAIRS => &pair_buffers[now],
                ROWS => &row_buffers[now],
                OLD_STARTS => &start_buffers[old],
                OLD_PAIRS => &pair_buffers[old],
                OLD_ROWS => &row_buffers[old],
                MARKS => &marks,
                TALLY => &tally,
                ORDER => &order,
                COLOR_RANGES => &colors,
                SIZES => &sizes,
                BODIES => &sims,
                MOTIONS => &motions,
                STATUS => &status_buffer,
                LARGE_LIST => &large_buffer,
                SHARES => &shares,
                COMPANY => &company,
                MET => &met,
                JOINTS => &joints,
                JOINED => &joined,
                _ => &touches,
            }
        };
        let groups = [0, 1].map(|now| {
            let bind = |stage: &Stage| {
                let buffers: Vec<_> =
                    stage.bindings.iter().map(|&number| (number, pick(now, number))).collect();
                group(device, &stage.layout, &buffers)
            };
            Groups {
                place: bind(&p.place),
                fill_cells: bind(&p.fill_cells),
                find_neighbors: bind(&p.find_neighbors),
                list_pairs: bind(&p.list_pairs),
                find_contacts: bind(&p.find_contacts),
                keep_colors: bind(&p.keep_colors),
                find_movers: bind(&p.find_movers),
                spread_wake: bind(&p.spread_wake),
                put_to_sleep: bind(&p.put_to_sleep),
                colors: bind(&p.bid_for_color),
                list_late: bind(&p.list_late),
                color_late: bind(&p.color_late),
                count_colors: bind(&p.count_colors),
                place_colors: bind(&p.place_colors),
                sort_colors: bind(&p.sort_colors),
                solve: group(
                    device,
                    &p.solve.layout,
                    &[
                        (0, &settings_buffer),
                        (1, &sims),
                        (2, &motions),
                        (3, &row_buffers[now]),
                        (4, &colors),
                        (5, &order),
                        (6, &joints),
                        (7, &joint_order),
                    ],
                ),
                sweep: bind(&p.sweep),
                finish: bind(&p.finish),
                list_touches: bind(&p.list_touches),
                ready_joints: bind(&p.ready_joints),
                wake_joined: bind(&p.wake_joined),
                list_fast: bind(&p.list_fast),
                halt: bind(&p.halt),
                report_joints: bind(&p.report_joints),
                scan_starts: group(device, &p.scan_layout, &[(0, &start_buffers[now]), (1, &sums)]),
            }
        });
        let buffers = [0, 1].map(|now| {
            let needed = FIND_CONTACTS.iter().chain(SWEEP).chain(&[BODIES, COMPANY, JOINTS, MET]);
            // The guide needs no more than these.
            needed.map(|&number| (number, pick(now, number).clone())).collect()
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipelines: pipelines.clone(),
            settings,
            capacity,
            entries: Vec::new(),
            shapes: Vec::new(),
            free: Vec::new(),
            removed: Vec::new(),
            joints: Vec::new(),
            free_joints: Vec::new(),
            joints_of: HashMap::new(),
            joints_changed: false,
            joint_colors: Vec::new(),
            parted: false,
            sweeps: false,

            changed: false,
            unsent: Vec::new(),
            large: Vec::new(),
            hulls: Hulls::default(),
            loose: false,
            meshes_changed: false,
            tree_nodes: 0,
            cell: 1.0,
            cells,
            last_substep: 0.0,
            steps: 0,
            status: GpuStatus::default(),
            status_step: 0,
            status_readback: Readback::default(),
            scan_cells: group(device, &p.scan_layout, &[(0, &cell_buffer), (1, &sums)]),
            params_buffer: params,
            settings_buffer,
            shape_buffer,
            state_buffer,
            large_buffer,
            cell_buffer,
            start_buffers,
            mark_buffer: marks,
            company_buffer: company,
            tally_buffer: tally,
            size_buffer: sizes,
            status_buffer,
            touch_buffer: touches,
            joint_buffer: joints,
            joint_order_buffer: joint_order,
            joined_buffer: joined,

            touch_readback: Readback::default(),
            reports: false,
            touching: Touching::new(),
            events: Vec::new(),
            groups,
            buffers,
            hull_groups: None,
            matter: None,
            guide: None,
            reported: None,
        })
    }

    /// Add a body with one collider. See [`GpuWorld`] for the shapes that it
    /// can have.
    pub fn add(&mut self, body: Body, collider: Collider) -> Result<GpuBody, Error> {
        self.add_with(body, &[collider])
    }

    /// Add a body with several colliders. Its sensors go along with it.
    pub fn add_with(&mut self, body: Body, colliders: &[Collider]) -> Result<GpuBody, Error> {
        if colliders.is_empty() {
            return Err(Error::InvalidInput("a body on the GPU needs a collider"));
        }
        self.enter(body, colliders, Role::Own, false)
    }

    /// Add a body in some role. Shapes that the GPU doesn't know can be rough
    /// if the body doesn't move by forces here. Without colliders it touches
    /// nothing.
    pub(crate) fn enter(
        &mut self,
        body: Body,
        colliders: &[Collider],
        role: Role,
        rough: bool,
    ) -> Result<GpuBody, Error> {
        body.validate()?;
        let unsupported = |what| Err(Error::InvalidInput(what));
        let ghost = role == Role::Ghost;
        if !ghost && (body.lock_movement != [false; 3] || body.lock_turning != [false; 3]) {
            return unsupported("a GPU world has no locked axes");
        }
        let dynamic = body.kind == BodyKind::Dynamic;
        let (mut shapes, mut meshes) = (Vec::new(), Vec::new());
        let outline = |shape: &SharedShape, pose| match Outline::new(shape, pose) {
            Err(_) if rough => Outline::rough(shape, pose),
            outline => outline,
        };
        for (at, collider) in (0..).zip(colliders) {
            collider.validate()?;
            if let Some(mesh) = collider.shape.triangles() {
                if body.kind != BodyKind::Fixed {
                    return unsupported("a mesh on the GPU has to stay fixed");
                }
                meshes.push((at, collider, mesh));
            } else if let Some(compound) = collider.shape.0.as_compound() {
                for (pose, shape) in compound.shapes() {
                    shapes.push((outline(shape, collider.pose * *pose)?, collider, at));
                }
            } else {
                shapes.push((outline(&collider.shape.0, collider.pose)?, collider, at));
            }
        }
        // So that joints and pins find something to hold on to.
        let nothing = Collider::new(crate::Shape::ball(1.0e-3)?).filter(crate::Filter::NONE);
        let bare = shapes.is_empty();
        if bare {
            shapes.push((outline(&nothing.shape.0, Pose::IDENTITY)?, &nothing, 0));
        }
        if dynamic && shapes.iter().any(|(shape, ..)| shape.kind == HALF_SPACE) {
            return unsupported("a half-space can't move by forces");
        }
        // The first one also stands for the body.
        shapes.sort_by_key(|(_, collider, _)| collider.sensor);
        if dynamic && shapes[0].1.sensor {
            return unsupported("a sensor alone has no mass for forces to move");
        }
        let triangles: usize = meshes.iter().map(|(_, _, (_, triangles))| triangles.len()).sum();
        let needed = shapes.len() + triangles;
        if needed > self.capacity.bodies as usize - self.entries.len() + self.free.len() {
            return unsupported("the GPU world has too little room for the body");
        }

        let mut state = RigidBody::new(body);
        // The size of a sensor counts here as well if it is alone.
        let alone = shapes.first().is_some_and(|(_, collider, _)| collider.sensor);
        let attached: Vec<ColliderState> = colliders
            .iter()
            .filter(|collider| collider.shape.triangles().is_none())
            .map(|collider| ColliderState {
                pose: state.desc.pose * collider.pose,
                bounds: Aabb::new_invalid(),
                body: 0,
                contacts: Vec::new(),
                desc: Collider { sensor: collider.sensor && !alone, ..collider.clone() },
            })
            .collect();
        state.weigh(attached.iter());
        let desc = &state.desc;
        let mass = MassProperties::with_inertia_matrix(Vec3::ZERO, 1.0, state.inertia);
        let moments = mass.principal_inertia();
        let mean = moments.element_sum() / 3.0;
        let round = (moments - mean).abs().max_element() <= 1.0e-4 * mean;
        let loose = shapes.len() > 1;
        let mut flags = PRESENT;
        for (flag, set) in [
            (DYNAMIC, dynamic),
            (CONTINUOUS, desc.continuous),
            (ROUND, round),
            (CAN_SLEEP, desc.can_sleep),
            (KINEMATIC, desc.kind == BodyKind::Kinematic),
            (LOOSE, loose),
            (GHOST, ghost),
        ] {
            flags |= if set { flag } else { 0 };
        }
        let whole = GpuShape {
            own: mass.principal_inertia_local_frame.to_array(),
            inverse_mass: state.inverse_mass,
            inverse_moments: moments.to_array().map(|m| if m > 0.0 { m.recip() } else { 0.0 }),
            damping: desc.damping,
            moments: moments.to_array(),
            spin_damping: desc.spin_damping,
            // The CPU sends all that pulls at a ghost.
            gravity_scale: if ghost { 0.0 } else { desc.gravity_scale },
            ..GpuShape::default()
        };
        // Hulls that find no room leave nothing behind.
        let mut parts = Vec::with_capacity(shapes.len());
        for (outline, collider, _) in &shapes {
            let hull = match outline.hull.as_ref().map(|hull| self.hulls.add(hull)).transpose() {
                Ok(hull) => hull.unwrap_or(0),
                Err(error) => {
                    self.drop_hulls(&parts);
                    return Err(error);
                }
            };
            let offset = outline.place.translation - state.local_center;
            let half_space = outline.kind == HALF_SPACE;
            let mut flags = flags;
            for (flag, set) in [
                (SENSOR, collider.sensor),
                (EVENTS, collider.events),
                (CENTERED, offset.length() <= 1.0e-4 * outline.inner),
                (PART, !parts.is_empty()),
            ] {
                flags |= if set { flag } else { 0 };
            }
            // A sensor goes along, but no force acts on it.
            flags &= if dynamic && collider.sensor { !DYNAMIC } else { !0 };
            parts.push(GpuShape {
                size: outline.size.to_array(),
                radius: outline.radius,
                kind: outline.kind,
                offset: offset.to_array(),
                turn: outline.place.rotation.to_array(),
                flags,
                friction: collider.friction,
                restitution: collider.restitution,
                outer: if half_space { 1.0e6 } else { offset.length() + outline.far },
                far: if half_space {
                    1.0e6
                } else {
                    outline.far + if loose { 0.0 } else { offset.length() }
                },
                inner: outline.inner.min(1.0e6),
                groups: collider.filter.groups,
                mask: collider.filter.mask,
                hull,
                ..whole
            });
        }
        let fixed = desc.kind == BodyKind::Fixed;
        let start = State {
            center: state.center().to_array(),
            idle: 0.0,
            rotation: desc.pose.rotation.normalize().to_array(),
            velocity: if fixed { [0.0; 4] } else { desc.velocity.extend(0.0).to_array() },
            spin: if fixed { [0.0; 4] } else { desc.spin.extend(0.0).to_array() },
        };
        let since = self.steps;
        let entry = |owner, local_center| Entry {
            generation: 0,
            since,
            local_center,
            present: true,
            owner,
            parts: Vec::new(),
            mesh: false,
            collider: 0,
        };
        let (pose, local_center) = (desc.pose, state.local_center);
        for shape in &parts {
            self.reports |= shape.flags & (SENSOR | EVENTS) != 0;
            self.sweeps |= shape.flags & CONTINUOUS != 0;
        }
        let index = self.place(entry(0, local_center), parts[0], &start)?;
        self.entries[index as usize].collider = shapes[0].2;
        let mut added = Vec::with_capacity(needed - 1);
        for (&shape, &(.., collider)) in parts.iter().zip(&shapes).skip(1) {
            let still = State { velocity: [0.0; 4], spin: [0.0; 4], ..start };
            let shape = GpuShape { body: index, ..shape };
            let entry = Entry { collider, ..entry(index, local_center) };
            added.push(self.place(entry, shape, &still)?);
        }
        for (at, collider, (vertices, triangles)) in &meshes {
            self.reports |= collider.sensor || collider.events;
            for (shape, center) in triangles_of(pose, collider, vertices, triangles) {
                let state = State {
                    center: center.to_array(),
                    rotation: Quat::IDENTITY.to_array(),
                    ..State::default()
                };
                let shape = GpuShape { hull: index, ..shape };
                let entry = Entry { collider: *at, ..entry(index, center) };
                added.push(self.place(entry, shape, &state)?);
            }
        }
        let mesh = !meshes.is_empty();
        self.entries[index as usize].mesh = mesh;
        self.entries[index as usize].parts = added;
        self.meshes_changed |= mesh;
        self.loose |= loose;
        Ok(GpuBody { index, generation: self.entries[index as usize].generation })
    }

    fn drop_hulls(&mut self, shapes: &[GpuShape]) {
        for shape in shapes.iter().filter(|shape| shape.kind == HULL) {
            self.hulls.remove(shape.hull);
        }
    }

    /// Give a body, or a triangle of one, a place in the buffers.
    fn place(&mut self, entry: Entry, own: GpuShape, start: &State) -> Result<u32, Error> {
        let index = if let Some(index) = self.free.pop() {
            let old = &mut self.entries[index as usize];
            *old = Entry { generation: old.generation + 1, ..entry };
            self.shapes[index as usize] = own;
            index
        } else if self.entries.len() < self.capacity.bodies as usize {
            self.entries.push(entry);
            self.shapes.push(own);
            self.entries.len() as u32 - 1
        } else {
            return Err(Error::InvalidInput("the GPU world is full"));
        };
        let shape = &mut self.shapes[index as usize];
        if shape.flags & PART == 0 && shape.kind != TRIANGLE {
            self.entries[index as usize].owner = index;
        }
        // Triangles move on their own, which is not at all.
        if shape.flags & PART == 0 {
            shape.body = index;
        }
        self.unsent.push(index);
        self.changed = true;
        self.write_state(index, 0, bytemuck::bytes_of(start));
        Ok(index)
    }

    pub fn remove(&mut self, body: GpuBody) -> Result<(), Error> {
        let index = self.check(body)?;
        for joint in self.joints_of.get(&index).cloned().unwrap_or_default() {
            self.take_joint(joint);
        }
        let parts = std::mem::take(&mut self.entries[index as usize].parts);
        self.meshes_changed |= self.entries[index as usize].mesh;
        for index in parts.into_iter().chain([index]) {
            self.drop_hulls(&[self.shapes[index as usize]]);
            self.entries[index as usize].present = false;
            self.shapes[index as usize].flags = 0;
            self.unsent.push(index);
            self.removed.push(index);
        }
        self.changed = true;
        if let Some(matter) = &mut self.matter {
            matter.forget(&self.queue, index);
        }
        if let Some(guide) = &mut self.guide {
            guide.forget(index);
        }
        Ok(())
    }

    /// Whether bodies of this shape can move by forces here.
    pub(crate) fn knows(shape: &crate::Shape) -> Result<(), Error> {
        if let Some(compound) = shape.0.as_compound() {
            let mut parts = compound.shapes().iter();
            return parts.try_for_each(|(_, part)| Outline::new(part, Pose::IDENTITY).map(|_| ()));
        }
        Outline::new(&shape.0, Pose::IDENTITY).map(|_| ())
    }

    /// Let a new body take the place of another, with its joints and pins. If
    /// `stay` is set, it also takes over how that moves, which only the GPU
    /// knows.
    pub(crate) fn replace(&mut self, old: GpuBody, new: GpuBody, stay: bool) -> Result<(), Error> {
        let (from, to) = (self.check(old)?, self.check(new)?);
        for joint in self.joints_of.remove(&from).unwrap_or_default() {
            for body in &mut self.joints[joint as usize].desc.bodies {
                *body = if *body == old { new } else { *body };
            }
            self.joints_of.entry(to).or_default().push(joint);
            self.joints_changed = true;
            self.write_joint(joint);
        }
        if let Some(matter) = &mut self.matter {
            let centers = [from, to].map(|body| self.entries[body as usize].local_center);
            matter.move_pins(&self.queue, [from, to], centers[0] - centers[1]);
        }
        if let Some(guide) = self.guide.as_mut().filter(|_| stay) {
            guide.take(from, to);
        }
        self.remove(old)
    }

    /// Change the settings. Wakes everything.
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Error> {
        settings.validate()?;
        self.settings = settings;
        for index in 0..self.entries.len() as u32 {
            if self.entries[index as usize].present {
                self.wake(index);
            }
        }
        if let Some(matter) = &mut self.matter {
            matter.wake();
        }
        Ok(())
    }

    pub fn set_gravity_scale(&mut self, body: GpuBody, scale: f32) -> Result<(), Error> {
        let index = self.check(body)?;
        if !scale.is_finite() {
            return Err(Error::InvalidInput("invalid gravity scale"));
        }
        self.shapes[index as usize].gravity_scale = scale;
        self.unsent.push(index);
        self.changed = true;
        self.wake(index);
        Ok(())
    }

    /// Continue an angle and the impulses of a joint from another world.
    pub(crate) fn warm_joint(&self, joint: GpuJoint, live: &JointLive) {
        if let Ok(index) = self.check_joint(joint) {
            self.write_live(index, live);
        }
    }

    /// How many bodies and parts of bodies there are.
    pub(crate) fn places(&self) -> u32 {
        (self.entries.len() - self.free.len()) as u32
    }

    /// Where the states of bodies end.
    pub(super) fn bodies(&self) -> u32 {
        self.shapes.len() as u32
    }

    /// The joints, and how many places they take.
    pub(super) fn joint_buffer(&self) -> (&wgpu::Buffer, u32) {
        (&self.joint_buffer, self.joints.len() as u32)
    }

    /// Make room for more. Everything goes on where it was.
    pub(crate) fn grow(&mut self, capacity: Capacity) -> Result<(), Error> {
        let old = self.capacity;
        let capacity = Capacity {
            bodies: capacity.bodies.max(old.bodies),
            pairs: capacity.pairs.max(old.pairs),
            contacts: capacity.contacts.max(old.contacts),
            touches: capacity.touches.max(old.touches),
            joints: capacity.joints.max(old.joints),
            points: capacity.points.max(old.points),
            slime: capacity.slime.max(old.slime),
            elements: capacity.elements.max(old.elements),
            pins: capacity.pins.max(old.pins),
        };
        if capacity == old {
            return Ok(());
        }
        let (device, queue) = (self.device.clone(), self.queue.clone());
        let mut new = Self::new(&device, &queue, &self.pipelines, self.settings, capacity)?;
        let mut copies = Vec::new();
        if let Some(matter) = &self.matter {
            let (grown, more) = matter.grown(&new)?;
            new.matter = Some(Box::new(grown));
            copies.extend(more);
        }
        copies.push((self.state_buffer.clone(), new.state_buffer.clone()));
        copies.push((self.joint_buffer.clone(), new.joint_buffer.clone()));
        for turn in 0..2 {
            let [from, to] = [&*self, &new].map(|world| world.start_buffers[turn].clone());
            copies.push((from, to));
            for number in [PAIRS, ROWS] {
                let find = |world: &Self| {
                    let mut buffers = world.buffers[turn].iter();
                    buffers.find(|(other, _)| *other == number).map(|(_, buffer)| buffer.clone())
                };
                copies.extend(find(self).zip(find(&new)));
            }
        }
        // What was written so far arrives before these commands.
        let mut encoder = device.create_command_encoder(&Default::default());
        for (from, to) in &copies {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size().min(to.size()));
        }
        queue.submit([encoder.finish()]);
        macro_rules! keep {
            ($($name:ident),+ $(,)?) => { $(std::mem::swap(&mut new.$name, &mut self.$name);)+ };
        }
        keep!(
            entries,
            shapes,
            free,
            removed,
            joints,
            free_joints,
            joints_of,
            hulls,
            loose,
            sweeps,
            last_substep,
            steps,
            status,
            status_step,
            status_readback,
            touch_readback,
            reports,
            touching,
            events,
            reported,
            guide,
        );
        new.joints_changed = !new.joints.is_empty();
        new.changed = true;
        new.meshes_changed = true;
        new.hulls.changed = !new.hulls.texels.is_empty();
        new.unsent = (0..new.shapes.len() as u32).collect();
        if let Some(guide) = &mut new.guide {
            guide.forget_groups();
        }
        *self = new;
        Ok(())
    }

    pub fn capacity(&self) -> &Capacity {
        &self.capacity
    }

    pub(super) fn pipelines(&self) -> &Pipelines {
        &self.pipelines
    }

    pub(super) fn hull_texture(&self) -> Option<&wgpu::Texture> {
        self.hull_groups.as_ref().map(|hulls| &hulls.texture)
    }

    /// Buffers that matter uses as well.
    /// The workgroups for all pairs.
    pub(super) fn pair_sizes(&self) -> Sizes<'_> {
        let most = self.capacity.pairs.div_ceil(64);
        let limit = self.device.limits().max_compute_workgroups_per_dimension;
        let most = (self.pipelines.is_direct() && most <= limit).then_some(most);
        Sizes { buffer: &self.size_buffer, offset: 0, most }
    }

    pub(super) fn shared_buffers(&self, now: usize) -> &[(u32, wgpu::Buffer)] {
        &self.buffers[now]
    }

    pub(super) fn center_on(&self, index: u32) -> Vec3 {
        self.entries[index as usize].local_center
    }

    /// The places of a body and its triangles.
    pub(crate) fn with_parts(&self, index: u32) -> Vec<u32> {
        let parts = &self.entries[index as usize].parts;
        std::iter::once(index).chain(parts.iter().copied()).collect()
    }

    pub(super) fn check(&self, body: GpuBody) -> Result<u32, Error> {
        self.entries
            .get(body.index as usize)
            .filter(|entry| entry.present && entry.generation == body.generation)
            .map(|_| body.index)
            .ok_or(Error::Stale)
    }

    fn write_state(&self, index: u32, offset: usize, bytes: &[u8]) {
        let at = index as usize * size_of::<State>() + offset;
        self.queue.write_buffer(&self.state_buffer, at as u64, bytes);
    }

    /// Join two bodies, at least one of which moves by forces.
    pub fn add_joint(&mut self, joint: Joint<GpuBody>) -> Result<GpuJoint, Error> {
        joint.validate()?;
        let bodies = [self.check(joint.bodies[0])?, self.check(joint.bodies[1])?];
        if bodies[0] == bodies[1] {
            return Err(Error::InvalidInput("a joint needs two different bodies"));
        }
        let has = |body: u32, flag: u32| self.shapes[body as usize].flags & flag != 0;
        if !bodies.iter().any(|&body| has(body, DYNAMIC)) {
            return Err(Error::InvalidInput("a joint needs a dynamic body"));
        }
        let entry = JointEntry { generation: 0, since: self.steps, present: true, desc: joint };
        let index = if let Some(index) = self.free_joints.pop() {
            let old = &mut self.joints[index as usize];
            *old = JointEntry { generation: old.generation + 1, ..entry };
            index
        } else if self.joints.len() < self.capacity.joints as usize {
            self.joints.push(entry);
            self.joints.len() as u32 - 1
        } else {
            return Err(Error::InvalidInput("the GPU world has no room for another joint"));
        };
        for body in bodies {
            self.joints_of.entry(body).or_default().push(index);
        }
        self.reports |= joint.break_force.min(joint.break_torque) < f32::INFINITY;
        self.joints_changed = true;
        self.write_live(index, &JointLive::new());
        self.write_joint(index);
        Ok(GpuJoint { index, generation: self.joints[index as usize].generation })
    }

    pub fn remove_joint(&mut self, joint: GpuJoint) -> Result<(), Error> {
        let index = self.check_joint(joint)?;
        self.take_joint(index);
        Ok(())
    }

    /// The joint, as long as it didn't break. The news of that take some steps.
    pub fn joint(&self, joint: GpuJoint) -> Option<&Joint<GpuBody>> {
        self.check_joint(joint).ok().map(|index| &self.joints[index as usize].desc)
    }

    /// Change what a joint does, for example its motor. The kind must stay.
    pub fn set_joint(&mut self, joint: GpuJoint, kind: JointKind) -> Result<(), Error> {
        let index = self.check_joint(joint)?;
        let old = self.joints[index as usize].desc;
        let desc = Joint { kind, ..old };
        desc.validate()?;
        if std::mem::discriminant(&kind) != std::mem::discriminant(&old.kind) {
            return Err(Error::InvalidInput("a joint keeps its kind"));
        }
        if desc != old {
            self.joints[index as usize].desc = desc;
            self.write_joint(index);
        }
        Ok(())
    }

    /// Change the motor of a hinge or slider.
    pub fn set_motor(&mut self, joint: GpuJoint, new: Option<Motor>) -> Result<(), Error> {
        let mut kind = self.joint(joint).ok_or(Error::Stale)?.kind;
        match &mut kind {
            JointKind::Hinge { motor, .. } | JointKind::Slider { motor, .. } => *motor = new,
            _ => return Err(Error::InvalidInput("only hinges and sliders have motors")),
        }
        self.set_joint(joint, kind)
    }

    fn check_joint(&self, joint: GpuJoint) -> Result<u32, Error> {
        self.joints
            .get(joint.index as usize)
            .filter(|entry| entry.present && entry.generation == joint.generation)
            .map(|_| joint.index)
            .ok_or(Error::Stale)
    }

    fn take_joint(&mut self, index: u32) {
        self.joints[index as usize].present = false;
        for body in self.joints[index as usize].desc.bodies {
            if let Some(list) = self.joints_of.get_mut(&body.index) {
                list.retain(|&other| other != index);
                if list.is_empty() {
                    self.joints_of.remove(&body.index);
                }
            }
            self.wake(body.index);
        }
        self.write_live(index, &JointLive::none());
        self.free_joints.push(index);
        self.joints_changed = true;
    }

    /// Send what a joint does, and wake its bodies.
    fn write_joint(&self, index: u32) {
        let desc = &self.joints[index as usize].desc;
        let frames = [0, 1].map(|side| {
            let body = desc.bodies[side].index as usize;
            let own = Quat::from_array(self.shapes[body].own);
            joint::seen_from(desc.frames[side], self.entries[body].local_center, own)
        });
        let shape = JointShape::new(desc, frames);
        let at = u64::from(index) * JOINT;
        self.queue.write_buffer(&self.joint_buffer, at, bytemuck::bytes_of(&shape));
        desc.bodies.iter().for_each(|body| self.wake(body.index));
    }

    fn write_live(&self, index: u32, live: &JointLive) {
        let at = u64::from(index) * JOINT + size_of::<JointShape>() as u64;
        self.queue.write_buffer(&self.joint_buffer, at, bytemuck::bytes_of(live));
    }

    pub(crate) fn wake(&self, index: u32) {
        self.write_state(index, std::mem::offset_of!(State, idle), bytemuck::bytes_of(&0.0f32));
    }

    /// Color the joints, and list which bodies they keep from touching.
    fn send_joints(&mut self) {
        if !std::mem::take(&mut self.joints_changed) {
            return;
        }
        let present = || (0..).zip(&self.joints).filter(|(_, joint)| joint.present);
        let bodies = |joint: &JointEntry| joint.desc.bodies.map(|body| body.index);
        let moves = |body: u32| self.shapes[body as usize].flags & DYNAMIC != 0;
        let (order, colors) = joint::color(present().map(|(at, joint)| (at, bodies(joint))), moves);
        self.queue.write_buffer(&self.joint_order_buffer, 0, bytemuck::cast_slice(&order));
        let mut apart: BTreeSet<[u32; 2]> = BTreeSet::new();
        for (_, joint) in present().filter(|(_, joint)| !joint.desc.collide) {
            let [a, b] = bodies(joint);
            apart.extend([[a, b], [b, a]]);
        }
        // The smallest of all bodies that joints connect through moving ones.
        let mut groups: Vec<u32> = (0..self.capacity.bodies).collect();
        for (_, joint) in present() {
            let [a, b] = bodies(joint);
            if moves(a) && moves(b) {
                let [a, b] = [a, b].map(|body| crate::world::root(&mut groups, body));
                groups[a.max(b) as usize] = a.min(b);
            }
        }
        for body in 0..self.capacity.bodies {
            groups[body as usize] = crate::world::root(&mut groups, body);
        }
        let most = self.capacity.bodies as usize + 1;
        let mut lists = vec![apart.len() as u32; most];
        let mut next = 0;
        for (at, &[body, _]) in (0..).zip(&apart) {
            while next <= body as usize {
                lists[next] = at;
                next += 1;
            }
        }
        lists.extend(apart.iter().map(|[_, other]| other));
        groups.append(&mut lists);
        self.queue.write_buffer(&self.joined_buffer, 0, bytemuck::cast_slice(&groups));
        self.parted = present().next().is_some();
        self.joint_colors = colors;
    }

    /// Set how fast a body moves and turns. Kinematic bodies keep to it.
    pub fn set_velocity(&mut self, body: GpuBody, velocity: Vec3, spin: Vec3) -> Result<(), Error> {
        let index = self.check(body)?;
        if self.entries[index as usize].mesh {
            return Err(Error::InvalidInput("a mesh on the GPU has to stay fixed"));
        }
        if !velocity.is_finite() || !spin.is_finite() {
            return Err(Error::InvalidInput("a velocity is not finite"));
        }
        let both = [velocity.extend(0.0).to_array(), spin.extend(0.0).to_array()];
        self.write_state(index, std::mem::offset_of!(State, velocity), bytemuck::bytes_of(&both));
        Ok(())
    }

    /// Put a body somewhere else, without touching what is in between.
    pub fn set_pose(&mut self, body: GpuBody, pose: Pose) -> Result<(), Error> {
        let index = self.check(body)?;
        if self.entries[index as usize].mesh {
            return Err(Error::InvalidInput("a mesh on the GPU has to stay fixed"));
        }
        if !pose.is_finite() {
            return Err(Error::InvalidInput("a pose is not finite"));
        }
        let center = pose * self.entries[index as usize].local_center;
        let place = [center.extend(0.0).to_array(), pose.rotation.normalize().to_array()];
        self.write_state(index, 0, bytemuck::bytes_of(&place));
        if let Some(matter) = &mut self.matter {
            matter.wake();
        }
        Ok(())
    }

    /// Sort the bodies into small and large ones, and send what is new.
    fn send(&mut self) {
        if !self.changed {
            return;
        }
        self.changed = false;
        self.send_hulls();
        let small = |shape: &GpuShape| {
            shape.flags & PRESENT != 0 && !matches!(shape.kind, HALF_SPACE | TRIANGLE)
        };
        let mut sizes: Vec<f32> = self
            .shapes
            .iter()
            .filter(|shape| small(shape) && shape.flags & DYNAMIC != 0)
            .map(|shape| shape.far)
            .collect();
        sizes.sort_by(f32::total_cmp);
        let middle = sizes.get(sizes.len() / 2).copied().unwrap_or(0.5);
        let limit = MUCH_LARGER * middle;
        let largest = sizes.iter().copied().filter(|&size| size <= limit).fold(0.0, f32::max);
        let thickest = self
            .shapes
            .iter()
            .filter(|shape| small(shape) && shape.far <= largest)
            .map(|shape| shape.inner)
            .fold(0.0, f32::max);
        // Two bodies that may touch are in the same or in adjacent cells.
        let reach = 0.02 + 0.25 * thickest;
        self.cell = 2.0 * (largest.max(1.0e-3) + reach);
        self.large.clear();
        for (index, shape) in self.shapes.iter_mut().enumerate() {
            if shape.kind == TRIANGLE {
                continue;
            }
            let large =
                shape.flags & PRESENT != 0 && (shape.kind == HALF_SPACE || shape.far > largest);
            if large {
                self.large.push(index as u32);
            }
            let flags = if large { shape.flags | LARGE } else { shape.flags & !LARGE };
            if flags != shape.flags {
                shape.flags = flags;
                self.unsent.push(index as u32);
            }
        }
        self.queue.write_buffer(&self.large_buffer, 0, bytemuck::cast_slice(&self.large));
        if std::mem::take(&mut self.meshes_changed) {
            let nodes = tree(&self.shapes, &self.entries);
            self.tree_nodes = nodes.len() as u32;
            let start = 4 * u64::from(self.capacity.bodies);
            self.queue.write_buffer(&self.large_buffer, start, bytemuck::cast_slice(&nodes));
        }
        self.unsent.sort_unstable();
        self.unsent.dedup();
        // Runs of neighbors go at once.
        for run in self.unsent.chunk_by(|a, b| b - a <= 8) {
            let (first, last) = (run[0] as usize, run[run.len() - 1] as usize);
            let bytes = bytemuck::cast_slice(&self.shapes[first..=last]);
            let at = (first * size_of::<GpuShape>()) as u64;
            self.queue.write_buffer(&self.shape_buffer, at, bytes);
        }
        self.unsent.clear();
    }

    fn send_hulls(&mut self) {
        if !self.hulls.changed {
            return;
        }
        let moved = self.hulls.tidy();
        self.hulls.changed = false;
        for (index, shape) in (0..).zip(&mut self.shapes) {
            if shape.kind == HULL && shape.flags & PRESENT != 0 && !moved.is_empty() {
                shape.hull = moved[&shape.hull];
                self.unsent.push(index);
            }
        }
        let rows = (self.hulls.texels.len() as u32).div_ceil(hull::ROW).next_power_of_two();
        if self.hull_groups.as_ref().is_none_or(|hulls| hulls.texture.height() < rows) {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Fidgets hulls"),
                size: wgpu::Extent3d { width: hull::ROW, height: rows, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let stages = self.pipelines.with_hulls();
            let groups = [0, 1].map(|now| {
                [0, 1].map(|stage| {
                    let stage = &stages[stage];
                    let buffers = &self.buffers[now];
                    let mut entries: Vec<_> = buffers
                        .iter()
                        .filter(|(number, _)| stage.bindings.contains(number))
                        .map(|(number, buffer)| (*number, buffer.as_entire_binding()))
                        .collect();
                    entries.sort_by_key(|(number, _)| *number);
                    entries.dedup_by_key(|(number, _)| *number);
                    entries.push((HULLS, wgpu::BindingResource::TextureView(&view)));
                    let entries: Vec<_> = entries
                        .into_iter()
                        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                        .collect();
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Fidgets hulls"),
                        layout: &stage.layout,
                        entries: &entries,
                    })
                })
            });
            self.hull_groups = Some(HullGroups { texture, groups });
            if let Some(matter) = &mut self.matter {
                matter.forget_groups();
            }
        }
        let Some(hulls) = &self.hull_groups else { return };
        let mut texels = self.hulls.texels.clone();
        let rows = (texels.len() as u32).div_ceil(hull::ROW);
        texels.resize((rows * hull::ROW) as usize, [0.0; 4]);
        self.queue.write_texture(
            hulls.texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(hull::ROW * size_of::<hull::Texel>() as u32),
                rows_per_image: None,
            },
            wgpu::Extent3d { width: hull::ROW, height: rows, depth_or_array_layers: 1 },
        );
    }

    /// Move the world on by `dt` seconds. Returns once the work is submitted.
    pub fn step(&mut self, dt: f32) -> Result<(), Error> {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Fidgets step"),
        });
        self.encode(&mut encoder, dt)?;
        self.queue.submit([encoder.finish()]);
        self.submitted();
        Ok(())
    }

    /// Write the commands of a step, for an encoder of yours. Submit them
    /// before the next step, and then call [`submitted`](Self::submitted).
    pub fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, dt: f32) -> Result<(), Error> {
        if !(dt.is_finite() && dt > 0.0 && dt <= 1.0) {
            return Err(Error::InvalidInput("a step takes up to a second"));
        }
        self.events.clear();
        self.receive();
        self.send();
        self.send_joints();

        let bodies = self.shapes.len() as u32;
        let substeps = self.settings.substeps;
        let substep = dt / substeps as f32;
        let frequency = (0.125 / substep).min(60.0);
        let settings = StepSettings {
            substep,
            substeps,
            contact: Softness::new(frequency, 10.0, substep),
            fixed_contact: Softness::new(2.0 * frequency, 10.0, substep),
            joint: Softness::new(2.0 * frequency, 2.0, substep),
            push_speed: self.settings.push_speed,
            bounce_speed: self.settings.bounce_speed,
            carry: if self.last_substep > 0.0 { substep / self.last_substep } else { 1.0 },
        };
        let sleep = self.settings.sleep.unwrap_or_default();
        let params = Params {
            gravity: self.settings.gravity.to_array(),
            dt,
            cell: self.cell,
            cell_mask: self.cells - 1,
            bodies,
            large: self.large.len() as u32,
            pair_capacity: self.capacity.pairs,
            row_capacity: self.capacity.contacts,
            carry: settings.carry,
            sleep_speed: sleep.speed,
            sleep_spin: sleep.spin,
            step: self.steps as u32,
            sleep_delay: self.settings.sleep.map_or(1.0e30, |sleep| sleep.delay),
            touch_capacity: self.capacity.touches,
            tree: self.capacity.bodies,
            tree_nodes: self.tree_nodes,
            joints: self.joints.len() as u32,
            joined: if self.parted { 2 * self.capacity.bodies + 1 } else { 0 },
            parts: u32::from(self.loose),
            padding: [0; 3],
        };
        self.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
        let solver = GpuSettings::new(&settings, bodies as usize);
        self.queue.write_buffer(&self.settings_buffer, 0, bytemuck::bytes_of(&solver));
        let now = (self.steps % 2) as usize;
        let mut matter = self.matter.take();
        let has_matter = matter.as_mut().is_some_and(|matter| matter.prepare(self, &settings));
        self.matter = matter;
        for buffer in [
            &self.cell_buffer,
            &self.mark_buffer,
            &self.company_buffer,
            &self.tally_buffer,
            &self.status_buffer,
        ] {
            encoder.clear_buffer(buffer, 0, None);
        }
        // Bodies that were added since have no pairs in the last step.
        let known = 4 * u64::from(bodies + 1);
        encoder.clear_buffer(&self.start_buffers[now], known, None);
        encoder.clear_buffer(&self.touch_buffer, 0, Some(TOUCHES_START));
        let mut guide = self.guide.take();
        if let Some(guide) = &mut guide {
            guide.prepare(self, now);
        }
        self.guide = guide;
        let matter = self.matter.as_ref().filter(|_| has_matter);
        if let Some(matter) = matter {
            matter.clear(encoder);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fidgets step"),
                timestamp_writes: None,
            });
            let work = matter.map(|matter| matter.work(self, bodies));
            self.dispatch(&mut pass, &self.groups[now], bodies, work.as_ref());
        }
        let size = size_of::<GpuStatus>() as u64;
        self.steps += 1;
        self.status_readback.copy(&self.device, encoder, &self.status_buffer, size, self.steps);
        if self.reports {
            let size = self.touch_buffer.size();
            self.touch_readback.copy(&self.device, encoder, &self.touch_buffer, size, self.steps);
        }
        let mut guide = self.guide.take();
        if let Some(guide) = &mut guide {
            guide.copy(self, encoder);
        }
        self.guide = guide;
        self.last_substep = substep;
        self.free.append(&mut self.removed);
        Ok(())
    }

    fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        groups: &Groups,
        bodies: u32,
        matter: Option<&matter::Work<'_>>,
    ) {
        let p = &*self.pipelines;
        p.numbers.set(pass, 0);
        let run = |pass: &mut wgpu::ComputePass<'_>, stage: &Stage, group: &wgpu::BindGroup| {
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, group, &[]);
        };
        let each = |pass: &mut wgpu::ComputePass<'_>, stage, group, count: u32| {
            run(pass, stage, group);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        };
        let each_pair = |pass: &mut wgpu::ComputePass<'_>, stage, group| {
            run(pass, stage, group);
            self.pair_sizes().dispatch(pass, 0);
        };
        let scan = |pass: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup, count: u32| {
            p.numbers.set(pass, 1);
            for (at, pipeline) in p.scan.iter().enumerate() {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(if at == 1 { 1 } else { count.div_ceil(256) }, 1, 1);
            }
            p.numbers.set(pass, 0);
        };
        if let Some(guide) = &self.guide {
            guide.run(self, pass, 0);
        }
        each(pass, &p.place, &groups.place, bodies);
        if let Some(guide) = &self.guide {
            guide.run(self, pass, 1);
        }
        scan(pass, &self.scan_cells, self.cells);
        each(pass, &p.fill_cells, &groups.fill_cells, bodies);
        if let Some(matter) = matter {
            matter.start(pass);
        }
        each(pass, &p.find_neighbors, &groups.find_neighbors, bodies + 1);
        scan(pass, &groups.scan_starts, bodies + 1);
        each(pass, &p.list_pairs, &groups.list_pairs, bodies + 1);
        let now = (self.steps % 2) as usize;
        let hulls = self.hull_groups.as_ref().map(|hulls| (p.with_hulls(), &hulls.groups[now]));
        let (find_contacts, sweep) = match hulls {
            Some((stages, groups)) => ((&stages[0], &groups[0]), (&stages[1], &groups[1])),
            None => ((&p.find_contacts, &groups.find_contacts), (&p.sweep, &groups.sweep)),
        };
        each_pair(pass, find_contacts.0, find_contacts.1);
        each_pair(pass, &p.keep_colors, &groups.keep_colors);
        let joints = if self.joint_colors.is_empty() { 0 } else { self.joints.len() as u32 };
        if joints > 0 {
            each(pass, &p.ready_joints, &groups.ready_joints, joints);
        }

        each(pass, &p.find_movers, &groups.find_movers, bodies);
        if let Some(matter) = matter {
            matter.stir(pass);
        }
        for round in 0..SPREAD {
            p.numbers.set(pass, round);
            each_pair(pass, &p.spread_wake, &groups.spread_wake);
            if joints > 0 {
                each(pass, &p.wake_joined, &groups.wake_joined, joints);
            }
        }
        each(pass, &p.put_to_sleep, &groups.put_to_sleep, bodies);
        if let Some(matter) = matter {
            matter.settle(pass);
        }
        for round in 0..ROUNDS {
            p.numbers.set(pass, round);
            each_pair(pass, &p.bid_for_color, &groups.colors);
            each_pair(pass, &p.take_color, &groups.colors);
        }
        p.numbers.set(pass, ROUNDS);
        each_pair(pass, &p.list_late, &groups.list_late);
        run(pass, &p.color_late, &groups.color_late);
        pass.dispatch_workgroups(1, 1, 1);
        each_pair(pass, &p.count_colors, &groups.count_colors);
        run(pass, &p.place_colors, &groups.place_colors);
        pass.dispatch_workgroups(1, 1, 1);
        each_pair(pass, &p.sort_colors, &groups.sort_colors);
        // A guess until the first status arrives.
        let wide = if self.status_step == 0 { 8 } else { self.status.wide_colors };
        let counts = [bodies, self.settings.substeps, wide];
        // In a color no body comes twice, unless forces don't move it.
        let most = p.is_direct().then(|| bodies.div_ceil(64));
        let sizes = Sizes { buffer: &self.size_buffer, offset: 12, most };
        p.solve.run(pass, &p.numbers, &groups.solve, counts, sizes, &self.joint_colors, matter);
        if let Some(matter) = matter {
            matter.finish(pass);
            p.numbers.set(pass, 0);
        }
        if self.sweeps {
            each(pass, &p.list_fast, &groups.list_fast, bodies);
            each(pass, sweep.0, sweep.1, bodies);
            each(pass, &p.halt, &groups.halt, bodies);
        }
        if self.reports {
            if joints > 0 {
                each(pass, &p.report_joints, &groups.report_joints, joints);
            }
            each_pair(pass, &p.list_touches, &groups.list_touches);
        }
        if let Some(guide) = &self.guide {
            guide.spread(self, pass);
            guide.run(self, pass, 4);
        }
        each(pass, &p.finish, &groups.finish, bodies);
    }

    /// Tell that the commands of the last step were submitted.
    pub fn submitted(&mut self) {
        self.status_readback.request();
        self.touch_readback.request();
        if let Some(guide) = &mut self.guide {
            guide.submitted();
        }
    }

    fn receive(&mut self) {
        // An error here shows up in the next use of the device as well.
        let _ = self.device.poll(wgpu::PollType::Poll);
        let (status, step) = (&mut self.status, &mut self.status_step);
        self.status_readback.receive(|from, bytes| {
            *status = bytemuck::pod_read_unaligned(&bytes[..size_of::<GpuStatus>()]);
            *step = from;
        });
        if let Some(guide) = &mut self.guide {
            guide.receive();
        }
        let (entries, touching, events) = (&self.entries, &mut self.touching, &mut self.events);
        let reported = &mut self.reported;
        let joints = &mut self.joints;
        let mut broken = Vec::new();
        self.touch_readback.receive(|step, bytes| {
            let (count, list) = bytes.split_at(TOUCHES_START as usize);
            let count = bytemuck::pod_read_unaligned::<u32>(&count[..4]) as usize;
            let list: &[Touch] = bytemuck::cast_slice(list);
            // What had no room is not over.
            let complete = count <= list.len();
            let list = &list[..count.min(list.len())];
            for touch in list.iter().filter(|touch| touch.sensed == BROKEN) {
                let Some(entry) = joints.get_mut(touch.a as usize) else { continue };
                if !entry.present || entry.since >= step {
                    continue;
                }
                entry.present = false;
                let joint = GpuJoint { index: touch.a, generation: entry.generation };
                let [force, torque, _] = touch.point;
                let bodies = entry.desc.bodies;
                events.push((step, GpuEvent::JointBroke { joint, bodies, force, torque }));
                broken.push(touch.a);
            }
            if let Some(reported) = reported {
                let met = list.iter().filter_map(|touch| meet(entries, touch, step)).collect();
                reported.push(Report { complete, met });
                return;
            }
            compare(entries, touching, events, (step, complete), list);
        });
        broken.into_iter().for_each(|index| self.take_joint(index));
    }

    /// What the reports told that arrived in the last step, each with the step
    /// that it is about, counted from 1. Reports arrive in order, some steps
    /// late. If the GPU is far behind, some steps have no report, and the next
    /// one tells what began and ended since.
    ///
    /// Sensors see what is in them at the start of a step, but not what
    /// crosses them within one.
    pub fn events(&self) -> &[(u64, GpuEvent)] {
        &self.events
    }

    /// Tell about touching colliders in full from now on, instead of events.
    pub(crate) fn report(&mut self) {
        self.reported.get_or_insert_default();
    }

    /// What was told since the last call.
    pub(crate) fn take_reports(&mut self) -> Vec<Report> {
        self.reported.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Take in what arrived. `wait` for the news of the last step.
    pub(crate) fn hear(&mut self, wait: bool) {
        self.receive();
        #[cfg(not(target_family = "wasm"))]
        while wait
            && (self.status_readback.waits()
                || self.touch_readback.waits()
                || self.guide.as_ref().is_some_and(|guide| guide.waits()))
            && self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok()
        {
            self.receive();
            std::thread::yield_now();
        }
        #[cfg(target_family = "wasm")]
        let _ = wait;
    }

    /// The newest status that arrived, and the step that it is about. It is
    /// some steps old.
    pub fn status(&self) -> (&GpuStatus, u64) {
        (&self.status, self.status_step)
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The [`State`] of every body by its index, to draw them without going
    /// through the CPU.
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.state_buffer
    }

    /// Where the center of mass is on a body.
    pub fn local_center(&self, body: GpuBody) -> Result<Vec3, Error> {
        Ok(self.entries[self.check(body)? as usize].local_center)
    }

    /// The pose of a body with this state.
    pub fn pose(&self, body: GpuBody, state: &State) -> Result<Pose, Error> {
        let rotation = Quat::from_array(state.rotation);
        let center = Vec3::from_array(state.center);
        Ok(Pose::from_parts(center - rotation * self.local_center(body)?, rotation))
    }

    /// Wait for the GPU and read all states. Stalls a game; meant for tests
    /// and saving.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_states(&mut self) -> Vec<State> {
        let size = (self.shapes.len() * size_of::<State>()) as u64;
        bytemuck::pod_collect_to_vec(&self.read(&self.state_buffer.clone(), size))
    }

    /// Wait for the GPU and read what a joint does. Stalls a game as well.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_joint(&mut self, joint: GpuJoint) -> Result<JointReading, Error> {
        let index = self.check_joint(joint)? as usize;
        let size = self.joints.len() as u64 * JOINT;
        let bytes = self.read(&self.joint_buffer.clone(), size);
        let at = index * JOINT as usize + size_of::<JointShape>();
        let live = bytes.get(at..at + size_of::<JointLive>()).ok_or(Error::NoGpu)?;
        let live: JointLive = bytemuck::pod_read_unaligned(live);
        Ok(JointReading { position: live.position, load: [live.force, live.torque] })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read(&mut self, buffer: &wgpu::Buffer, size: u64) -> Vec<u8> {
        self.read_from(buffer, 0, size)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read_from(&mut self, buffer: &wgpu::Buffer, at: u64, size: u64) -> Vec<u8> {
        if size == 0 {
            return Vec::new();
        }
        let mut readback = Readback::default();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        readback.copy_from(&self.device, &mut encoder, (buffer, at), size, 0);
        self.queue.submit([encoder.finish()]);
        readback.request();
        let mut found = Vec::new();
        // The answer can also come through another thread that polls.
        while found.is_empty() && self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok() {
            readback.receive(|_, bytes| found = bytes.to_vec());
            std::thread::yield_now();
        }
        self.receive();
        found
    }
}

/// A shape as the GPU knows it.
struct Outline {
    kind: u32,
    size: Vec3,
    radius: f32,
    /// Where it is on its body.
    place: Pose,
    /// Radius of a ball around its place that holds it.
    far: f32,
    /// How thin it is.
    inner: f32,
    hull: Option<Hull>,
}

impl Outline {
    fn new(shape: &SharedShape, pose: Pose) -> Result<Self, Error> {
        let inner = shape.ccd_thickness();
        let plain = |kind, size: Vec3, radius: f32, far: f32| Self {
            kind,
            size,
            radius,
            place: pose,
            far,
            inner,
            hull: None,
        };
        if let Some(ball) = shape.as_ball() {
            Ok(plain(0, Vec3::ZERO, ball.radius, ball.radius))
        } else if let Some(capsule) = shape.as_capsule() {
            let half = capsule.half_height();
            // How far it is turned from one along Y.
            let place = pose * capsule.canonical_transform();
            Ok(Self { place, ..plain(1, Vec3::Y * half, capsule.radius, half + capsule.radius) })
        } else if let Some(cuboid) = shape.as_cuboid() {
            Ok(plain(2, cuboid.half_extents, 0.0, cuboid.half_extents.length()))
        } else if let Some(half_space) = shape.as_halfspace() {
            Ok(plain(HALF_SPACE, half_space.normal, 0.0, 0.0))
        } else if let Some(polyhedron) = shape.as_convex_polyhedron() {
            let hull = Hull::new(polyhedron)?;
            let place = pose * Pose::from_translation(hull.middle);
            let outline = plain(HULL, hull.size, 0.0, hull.radius);
            Ok(Self { place, hull: Some(hull), ..outline })
        } else {
            Err(Error::InvalidInput("a GPU world has no cylinders, cones and custom shapes"))
        }
    }

    /// A hull that is nearly the shape: 16 sides instead of a circle, at most
    /// a percent of the radius outside or inside it. Hulls with too many
    /// corners keep the outermost ones.
    fn rough(shape: &SharedShape, pose: Pose) -> Result<Self, Error> {
        let (half, radius, tip) = if let Some(cylinder) = shape.as_cylinder() {
            (cylinder.half_height, cylinder.radius, false)
        } else if let Some(cone) = shape.as_cone() {
            (cone.half_height, cone.radius, true)
        } else if let Some(polyhedron) = shape.as_convex_polyhedron() {
            let mut last = Err(Error::InvalidInput("a hull is too fine for the GPU"));
            for count in [60, 48, 36, 24, 16, 10] {
                last = Self::new(&fewer_corners(polyhedron.points(), count)?, pose);
                if last.is_ok() {
                    break;
                }
            }
            return last;
        } else {
            return Err(Error::InvalidInput("a GPU world has no such shape"));
        };
        let angle = std::f32::consts::TAU / 16.0;
        let radius = radius * 2.0 / (1.0 + (0.5 * angle).cos());
        let mut points = Vec::with_capacity(32);
        for (sin, cos) in (0..16).map(|k| (k as f32 * angle).sin_cos()) {
            points.push(Vec3::new(radius * cos, -half, radius * sin));
            if !tip {
                points.push(Vec3::new(radius * cos, half, radius * sin));
            }
        }
        if tip {
            points.push(Vec3::Y * half);
        }
        Self::new(&crate::Shape::convex_hull(&points)?.0, pose)
    }
}

/// The corners of a hull that reach farthest in some directions all around.
fn fewer_corners(points: &[Vec3], count: usize) -> Result<SharedShape, Error> {
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let mut kept: Vec<usize> = (0..count)
        .filter_map(|k| {
            let y = 1.0 - 2.0 * (k as f32 + 0.5) / count as f32;
            let (sin, cos) = (k as f32 * golden).sin_cos();
            let across = (1.0 - y * y).sqrt();
            let along = Vec3::new(across * cos, y, across * sin);
            let far =
                |a: &usize, b: &usize| points[*a].dot(along).total_cmp(&points[*b].dot(along));
            (0..points.len()).max_by(far)
        })
        .collect();
    kept.sort_unstable();
    kept.dedup();
    let kept: Vec<Vec3> = kept.into_iter().map(|at| points[at]).collect();
    Ok(crate::Shape::convex_hull(&kept)?.0)
}

/// The triangles of a mesh and the center of each.
fn triangles_of(
    body: Pose,
    collider: &Collider,
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
) -> Vec<(GpuShape, Vec3)> {
    let pose = body * collider.pose;
    let vertices: Vec<Vec3> = vertices.iter().map(|&vertex| pose * vertex).collect();
    let mut flags = PRESENT | LARGE;
    flags |= if collider.sensor { SENSOR } else { 0 };
    flags |= if collider.events { EVENTS } else { 0 };
    let seams = crate::seams::bends(&vertices, triangles);
    let shape = |(triangle, (bends, [x, y, z])): (&[u32; 3], ([f32; 3], [f32; 3]))| {
        let corners = triangle.map(|at| vertices[at as usize]);
        let center = (corners[0] + corners[1] + corners[2]) / 3.0;
        let [a, b, c] = corners.map(|corner| corner - center);
        let shape = GpuShape {
            kind: TRIANGLE,
            size: bends,
            offset: a.to_array(),
            own: b.extend(0.0).to_array(),
            moments: c.to_array(),
            turn: [x, y, z, 0.0],
            flags,
            friction: collider.friction,
            restitution: collider.restitution,
            outer: a.length().max(b.length()).max(c.length()),
            groups: collider.filter.groups,
            mask: collider.filter.mask,
            ..GpuShape::default()
        };
        (shape, center)
    };
    triangles.iter().zip(seams).map(shape).collect()
}

/// A node of the tree of triangles, in the order of a walk through it.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Node {
    low: [f32; 3],
    /// Where the triangle is, or `u32::MAX`.
    triangle: u32,
    high: [f32; 3],
    /// Where to go on from here if the box is not hit.
    skip: u32,
}

fn tree(shapes: &[GpuShape], entries: &[Entry]) -> Vec<Node> {
    let mut leaves: Vec<(Aabb, u32)> = Vec::new();
    for entry in entries.iter().filter(|entry| entry.present) {
        for &part in &entry.parts {
            let shape = &shapes[part as usize];
            if shape.kind != TRIANGLE {
                continue;
            }
            let center = entries[part as usize].local_center;
            let [x, y, z, _] = shape.own;
            let corners = [shape.offset, [x, y, z], shape.moments];
            let corners = corners.map(|corner| center + Vec3::from(corner));
            leaves.push((Aabb::from_points(corners), part));
        }
    }
    let mut nodes = Vec::with_capacity(2 * leaves.len());
    if !leaves.is_empty() {
        grow(&mut leaves, &mut nodes);
    }
    nodes
}

/// Split at the middle triangle along the longest side.
fn grow(leaves: &mut [(Aabb, u32)], nodes: &mut Vec<Node>) {
    let mut bounds = leaves[0].0;
    leaves.iter().for_each(|(leaf, _)| bounds.merge(leaf));
    let at = nodes.len();
    let triangle = if leaves.len() == 1 { leaves[0].1 } else { u32::MAX };
    let (low, high) = (bounds.mins.to_array(), bounds.maxs.to_array());
    nodes.push(Node { low, triangle, high, skip: 0 });
    if leaves.len() > 1 {
        let axis = bounds.extents().max_position();
        let middle = leaves.len() / 2;
        leaves.select_nth_unstable_by(middle, |a, b| {
            a.0.center()[axis].total_cmp(&b.0.center()[axis]).then(a.1.cmp(&b.1))
        });
        let (first, second) = leaves.split_at_mut(middle);
        grow(first, nodes);
        grow(second, nodes);
    }
    nodes[at].skip = nodes.len() as u32;
}

/// Who touched whom, unless a place belongs to someone else by now.
fn meet(entries: &[Entry], touch: &Touch, step: u64) -> Option<Met> {
    if touch.sensed != 0 {
        return None;
    }
    let mut bodies = [GpuBody { index: 0, generation: 0 }; 2];
    let mut colliders = [0; 2];
    for (side, shape) in [touch.shape_a, touch.shape_b].into_iter().enumerate() {
        let known = |index: u32| {
            entries.get(index as usize).filter(|entry| entry.present && entry.since < step)
        };
        let entry = known(shape)?;
        colliders[side] = entry.collider;
        bodies[side] = GpuBody { index: entry.owner, generation: known(entry.owner)?.generation };
    }
    let (point, normal) = (Vec3::from(touch.point), Vec3::from(touch.normal));
    Some(Met { bodies, colliders, point, normal, impulse: touch.impulse })
}

/// Find out what began and ended since the last report.
fn compare(
    entries: &[Entry],
    touching: &mut Touching,
    events: &mut Vec<(u64, GpuEvent)>,
    (step, complete): (u64, bool),
    list: &[Touch],
) {
    let mut now = Touching::new();
    // Two bodies can touch with several of their parts.
    let mut contacts: BTreeMap<([GpuBody; 2], bool), GpuContact> = BTreeMap::new();
    let mut list: Vec<&Touch> = list.iter().filter(|touch| touch.sensed != BROKEN).collect();
    list.sort_unstable_by_key(|touch| (touch.a, touch.b));
    let several = |body: GpuBody| {
        let entry = &entries[body.index as usize];
        !entry.parts.is_empty() && !entry.mesh
    };
    for touch in list {
        let name = |index: u32| {
            // The place may belong to a newer body by now.
            let known = |index: u32| entries.get(index as usize).filter(|entry| entry.present);
            let index = known(index).filter(|entry| entry.since < step)?.owner;
            known(index).map(|entry| GpuBody { index, generation: entry.generation })
        };
        let (Some(a), Some(b)) = (name(touch.a), name(touch.b)) else { continue };
        let (mut bodies, sensed) = ([a, b], touch.sensed != 0);
        let (point, mut normal) = (Vec3::from(touch.point), Vec3::from(touch.normal));
        // Which body comes first is up to the parts that touch.
        if !sensed && b < a && (several(a) || several(b)) {
            (bodies, normal) = ([b, a], -normal);
        }
        let impulse = touch.impulse;
        let contact = GpuContact { bodies, point, normal, impulse };
        contacts
            .entry((bodies, sensed))
            .and_modify(|all| {
                let total = all.impulse + impulse;
                if total > 0.0 {
                    all.point = (all.impulse * all.point + impulse * point) / total;
                    let sum = all.impulse * all.normal + impulse * normal;
                    all.normal = sum.try_normalize().unwrap_or(normal);
                    all.impulse = total;
                }
            })
            .or_insert(contact);
    }
    for (key, contact) in contacts {
        let (bodies, sensed) = key;
        now.insert(key);
        let known = touching.remove(&key);
        let event = match (sensed, known) {
            (true, true) => continue,
            (true, false) => GpuEvent::SensorEntered { sensor: bodies[1], other: bodies[0] },
            (false, false) => GpuEvent::ContactBegan(contact),
            (false, true) => GpuEvent::ContactStayed(contact),
        };
        events.push((step, event));
    }
    if !complete {
        touching.append(&mut now);
        return;
    }
    for (bodies, sensed) in std::mem::replace(touching, now) {
        let event = if sensed {
            GpuEvent::SensorLeft { sensor: bodies[1], other: bodies[0] }
        } else {
            GpuEvent::ContactEnded { bodies }
        };
        events.push((step, event));
    }
}
