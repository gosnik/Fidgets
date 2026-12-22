//! Rigid bodies, soft bodies, grains and material points in one GPU world.
//!
//! Every step is accepted or rejected by all of them together.

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{MpmGrid, MpmPoint, SoftBodyDesc, SoftCollision, StepFailure, Vec3},
    gpu::GpuContext,
    kernel::{dispatch, read_ranges, step_within, unpack_records, Subdivided},
    large::COUPLED_WORDS,
    material::unpack_points,
    robot::{allocate, bind_slots, upload},
    soft::unpack_nodes,
    solid::SolidRecord,
    world::{bounded, lane, valid_wrench, xyz, BodyRecord},
    BodyPose, ColliderShape, CoupledView, Error, GrainSettings, GrainSnapshot, GrainWorld, Impulse, ImpulsePoint,
    MaterialSettings, MaterialSnapshot, MaterialWorld, RobotGpuContext, RobotScene, RobotSnapshot,
    RobotWorld, SoftNodeState, SoftSettings, SoftWorld, StepError, StepReport, WorldStatus,
};

const NONE: u32 = u32::MAX;
const REPORT_WORDS: u64 = 12;
const SURFACE_CONTACT_BYTES: u64 = 176;
const MATERIAL_CONTACT_BYTES: u64 = 80;
/// Rounds of the contact solve between the material grid and solids.
const MATERIAL_ROUNDS: usize = 8;
/// Pairs of grid nodes and solids tested in one step.
const MAX_MATERIAL_VISITS: u64 = 1 << 26;
/// Reaches past everything, and has a finite square.
const EVERYWHERE: f32 = 1.0e18;

macro_rules! stages {
    ($($name:ident $entry:literal [$($binding:literal)*])*) => {
        #[derive(Clone, Copy)]
        enum Stage { $($name),* }
        /// Entry points and the bindings that each uses.
        const STAGES: &[(&str, &[u32])] = &[$(($entry, &[$($binding),*])),*];
    };
}

stages! {
    Begin "couple_begin" [0 1 3 8]
    Solids "couple_solids" [0 1 9 10]
    MovedSolids "couple_moved_solids" [0 1 2 9 10]
    Triangles "couple_triangles" [0 8 9 10 12]
    MovedTriangles "couple_moved_triangles" [0 8 9 10 12 13]
    KickBodies "couple_kick_bodies" [0 1 8 9 11]
    KickNodes "couple_kick_nodes" [0 8 11 13]
    Gate "couple_gate" [0 4 5 6 7 8]
    Restore "couple_restore" [0 1 3 8]
    ClearError "couple_clear_error" [8]
    Bodies "couple_bodies" [0 1 2 9 16 17 19 21 22]
    MaterialClear "material_clear" [25]
    FindSolids "material_find_solids" [0 1 8 9 10 23 24 25]
    FindGrains "material_find_grains" [0 8 23 24 25 26 27]
    MaterialDispatch "material_dispatch" [0 8 28]
    Exchange "material_exchange" [0 1 8 23 24 25 26]
    ApplyNodes "material_apply_nodes" [0 23 25]
    ApplyBodies "material_apply_bodies" [0 1 25]
    ApplyGrains "material_apply_grains" [0 25 26 27]
    CountPairs "surface_count_pairs" [0 1 2 9 12 13 16]
    PlacePairs "surface_place_pairs" [0 8 16 28]
    WritePairs "surface_write_pairs" [0 1 2 9 12 13 16]
    Touch "surface_touch" [0 1 2 8 9 12 13 16 17]
    Merge "surface_merge" [0 8 16 17]
    ClearSums "surface_clear_sums" [0 18]
    CountNodes "surface_count_nodes" [0 16 17 18]
    Look "surface_look" [0 13 16 17]
    Aim "surface_aim" [0 1 2 16 17]
    Project "surface_project" [0 8 13 16 17 18]
    Correct "surface_correct" [0 13 18]
    Measure "surface_measure" [0 1 2 8 13 16 17]
    AttachmentBegin "attachment_begin" [0 19]
    AttachmentLook "attachment_look" [0 13 19]
    AttachmentAim "attachment_aim" [0 2 14 19]
    AttachmentMeasure "attachment_measure" [0 2 8 13 19]
}

pub(crate) struct CoupledPipelines {
    stages: Vec<wgpu::ComputePipeline>,
    impulses: wgpu::ComputePipeline,
}

impl CoupledPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let source = concat!(
            include_str!("fixed.wgsl"),
            include_str!("solid.wgsl"),
            include_str!("triangle.wgsl"),
            include_str!("coupled.wgsl"),
            include_str!("coupled_solids.wgsl"),
            include_str!("coupled_material.wgsl"),
            include_str!("coupled_surface.wgsl"),
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets coupling"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            stages: STAGES.iter().map(|(entry, _)| pipeline(entry)).collect(),
            impulses: pipeline("couple_impulses"),
        }
    }
}

/// Fastens a soft body node to a point of a rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftAttachment {
    pub node: u32,
    pub body: usize,
    /// In coordinates of the body.
    pub local_anchor: Vec3,
}

/// One of the soft bodies of a [`CoupledScene`].
#[derive(Clone, Copy, Debug)]
pub struct CoupledSoftBody<'a> {
    /// `collision` tells what the surface touches. Colliders of every supported
    /// shape count as shapes, and capsules also as spheres.
    pub description: &'a SoftBodyDesc,
    /// Slots for [`CoupledWorld::set_soft_target`].
    pub target_nodes: &'a [u32],
    pub attachments: &'a [SoftAttachment],
}

impl<'a> CoupledSoftBody<'a> {
    pub fn new(description: &'a SoftBodyDesc) -> Self {
        Self { description, target_nodes: &[], attachments: &[] }
    }
}

/// The material points of a [`CoupledScene`].
#[derive(Clone, Copy, Debug)]
pub struct CoupledMaterial<'a> {
    /// The scene's step and gravity replace those here.
    pub settings: MaterialSettings,
    pub grid: MpmGrid,
    pub points: &'a [MpmPoint],
}

/// Everything in a [`CoupledWorld`].
#[derive(Clone, Copy, Debug)]
pub struct CoupledScene<'a> {
    /// Its settings give the step and gravity of every part. Coupled worlds
    /// support neither its `sleeping` nor its `max_step_halvings`.
    pub rigid: RobotScene<'a>,
    /// Colliders that only touch rigid bodies. Soft bodies, grains and material
    /// see boxes, capsules and half-spaces, so the others must be listed here.
    pub ignored_colliders: &'a [usize],
    /// Soft bodies pass through each other.
    pub soft: &'a [CoupledSoftBody<'a>],
    /// For all soft bodies. The scene's step and gravity replace those in `step`.
    pub soft_settings: SoftSettings,
    /// Makes room for grains. The scene's step and gravity replace those here.
    pub grains: Option<GrainSettings>,
    pub material: Option<CoupledMaterial<'a>>,
    /// How often rigid and soft bodies solve in turns, up to 128.
    pub coupling_iterations: u32,
    /// Largest accepted gap or slip between rigid and soft bodies after the
    /// last turn, in meters. Zero accepts any.
    pub max_interface_residual: f32,
    /// Pairs of a collider and a nearby triangle in one step. Zero reserves
    /// four per triangle, and 4096 at least.
    pub surface_pair_capacity: usize,
    /// Contacts of grid nodes with colliders and grains in one step.
    pub material_contact_capacity: usize,
}

impl<'a> CoupledScene<'a> {
    pub fn new(rigid: RobotScene<'a>) -> Self {
        Self {
            rigid,
            ignored_colliders: &[],
            soft: &[],
            soft_settings: SoftSettings::default(),
            grains: None,
            material: None,
            coupling_iterations: 16,
            max_interface_residual: 0.0,
            surface_pair_capacity: 0,
            material_contact_capacity: 65_536,
        }
    }
}

/// A contact of the soft surface in the last accepted step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceContactSample {
    pub collider: usize,
    /// Index of the soft body, which owns the triangle and the nodes.
    pub soft: usize,
    pub triangle: u32,
    pub nodes: [u32; 3],
    /// Barycentric weights of the touched point.
    pub weights: [f32; 3],
    pub point: Vec3,
    /// Points from the surface to the collider.
    pub normal: Vec3,
    /// Force on the collider.
    pub force: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledSoftState {
    pub nodes: Vec<SoftNodeState>,
    /// Force of each target slot on its node, averaged over the last step.
    pub target_forces: Vec<[f32; 3]>,
    /// Force of each attachment on its node, or zero while the world is
    /// rejected. The body feels the opposite.
    pub attachment_forces: Vec<Vec3>,
}

#[derive(Debug)]
pub struct CoupledSnapshot {
    pub rigid: RobotSnapshot,
    /// In the order of the scene.
    pub soft: Vec<CoupledSoftState>,
    pub grains: Option<GrainSnapshot>,
    pub material: Option<MaterialSnapshot>,
    /// Empty while the world is rejected.
    pub surface_contacts: Vec<SurfaceContactSample>,
    /// Largest gap or slip between rigid and soft bodies after the last turn.
    pub interface_residual: f32,
    /// Farthest move of the soft side in the last turn.
    pub interface_update: f32,
    /// Collider and triangle pairs that the last attempted step found.
    pub surface_pairs: u32,
    /// Material contacts that the last attempted step found.
    pub material_contacts: u32,
    pub status: WorldStatus,
    /// Why the last step was rejected.
    pub failure: Option<StepFailure>,
    pub completed_steps: u32,
}

/// Mirrors `Params` in coupled.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    counts: [u32; 4],
    sizes: [u32; 4],
    gravity_dt: [f32; 4],
    limits: [f32; 4],
    grid: [f32; 4],
    grid_size: [u32; 4],
    lanes: [u32; 4],
    places: [u32; 4],
    scales: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttachmentRecord {
    ids: [u32; 4],
    local_mass: [f32; 4],
    dual: [f32; 4],
    before: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactRecord {
    normal_penalty: [f32; 4],
    point_radius: [f32; 4],
    initial_friction: [f32; 4],
    local_dual: [f32; 4],
    center_bound: [f32; 4],
    tangent_dual: [f32; 4],
    weights_limit: [f32; 4],
    anchor: [f32; 4],
    multiplier: [f32; 4],
    nodes: [u32; 4],
    key: [u32; 4],
}

/// Words of the static scene buffer, in lanes of four.
#[derive(Default)]
struct SceneLanes(Vec<[u32; 4]>);

impl SceneLanes {
    fn floats(&mut self, lane: [f32; 4]) {
        self.0.push(lane.map(f32::to_bits));
    }
}

/// Rigid bodies with optional soft bodies, grains and material points that
/// push each other. A step that any part rejects changes none of them and
/// freezes the world until [`resume`](Self::resume).
pub struct CoupledWorld {
    context: RobotGpuContext,
    rigid: RobotWorld,
    soft: Option<SoftWorld>,
    grains: Option<GrainWorld>,
    material: Option<MaterialWorld>,
    params: Params,
    gravity: [f32; 3],
    dt: f32,
    max_interface_residual: f32,
    coupling_iterations: u32,
    /// Collider of every solid.
    solid_colliders: Vec<usize>,
    pub(crate) merged: Merged,
    pub(crate) bodies: Vec<BodyInfo>,
    uniform: wgpu::Buffer,
    report: wgpu::Buffer,
    /// Stand for the status of parts that the scene lacks.
    absent_status: Vec<wgpu::Buffer>,
    contacts: wgpu::Buffer,
    attachments: wgpu::Buffer,
    grabs: wgpu::Buffer,
    /// Bodies that a spring pulls.
    grabbed: std::collections::BTreeSet<usize>,
    dispatches: wgpu::Buffer,
    groups: Vec<wgpu::BindGroup>,
    restarts: u32,
    /// Of a step that `step` broke off.
    rest: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct BodyInfo {
    pub dynamic: bool,
    kinematic: bool,
}

impl CoupledWorld {
    pub fn new(context: &RobotGpuContext, scene: &CoupledScene<'_>) -> Result<Self, Error> {
        let rigid_scene = &scene.rigid;
        let step = rigid_scene.settings;
        if rigid_scene.sleeping.is_some() || rigid_scene.max_step_halvings > 0 {
            return Err(Error::InvalidInput(
                "coupled worlds support neither sleeping nor scheduled step halving",
            ));
        }
        if !(1..=128).contains(&scene.coupling_iterations)
            || !(0.0..=1.0e6).contains(&scene.max_interface_residual)
            // Every entry of a list is one invocation of a dispatch.
            || scene.surface_pair_capacity > 1 << 20
            || scene.material_contact_capacity > 1 << 22
        {
            return Err(Error::InvalidInput("invalid coupling settings"));
        }
        let rigid = RobotWorld::build(context, rigid_scene, true)?;
        let base = &context.base;
        let device = &base.device;
        let bodies = rigid_scene.bodies;

        let mut lanes = SceneLanes::default();
        let (solid_colliders, body_solids) = pack_shapes(scene, &mut lanes)?;
        let solids = solid_colliders.len();
        let mut merged = Merged::new(scene.soft)?;
        let first_filter = lanes.0.len();
        for soft in scene.soft {
            let SoftBodyDesc { filter, friction, collision, .. } = *soft.description;
            let friction = match collision {
                SoftCollision::FrictionlessSpheres => 0.0,
                _ => friction,
            };
            let round = collision != SoftCollision::FrictionalShapes;
            lanes.0.push([
                filter.category,
                filter.mask,
                filter.group as u32,
                (if round { -1.0 - friction } else { friction }).to_bits(),
            ]);
        }
        let first_triangle = lanes.0.len();
        lanes.0.extend(merged.touching.iter().map(|&index| {
            let face = &merged.surface[index];
            let [a, b, c] = face.nodes;
            [a, b, c, (first_filter + face.soft) as u32]
        }));
        // One triangle speaks for every node on a surface.
        let first_node = lanes.0.len();
        let mut listed = vec![false; merged.description.nodes.len()];
        for (triangle, &index) in (0..).zip(&merged.touching) {
            for (corner, &node) in (0..).zip(&merged.surface[index].nodes) {
                if !std::mem::replace(&mut listed[node as usize], true) {
                    lanes.0.push([triangle, corner, node, 0]);
                }
            }
        }
        let surface_nodes = lanes.0.len() - first_node;
        let (attachments, body_attachments) = merged.pack_attachments(bodies)?;
        let first_link = lanes.0.len();
        lanes.0.extend(body_solids.iter().zip(&body_attachments).map(|(&s, &a)| [s, a, 0, 0]));

        let nodes = merged.description.nodes.len();
        let soft = (nodes > 0)
            .then(|| {
                let iterations = scene.soft_settings.step.iterations;
                let settings = SoftSettings {
                    step: crate::Settings { iterations, ..step },
                    ..scene.soft_settings
                };
                let mut targets = merged.targets.clone();
                targets.extend(attachments.iter().map(|attachment| attachment.ids[1]));
                SoftWorld::with_pointer(base, settings, &merged.description, &targets, &[], true)
            })
            .transpose()?;
        let triangles = merged.touching.len();
        let solid_records = vec![SolidRecord::zeroed(); (2 * solids + triangles).max(1)];
        let grains = scene
            .grains
            .map(|settings| {
                let settings = GrainSettings { dt: step.dt, gravity: step.gravity, ..settings };
                let around = [triangles, if triangles > 0 { nodes } else { 0 }].map(|n| n as u32);
                GrainWorld::surrounded(base, settings, solid_records.clone(), solids, Some(around))
            })
            .transpose()?;
        let material = scene
            .material
            .map(|material| {
                let settings = MaterialSettings {
                    dt: step.dt,
                    acceleration: step.gravity,
                    ..material.settings
                };
                MaterialWorld::new(base, settings, material.grid, material.points, &[])
            })
            .transpose()?;

        let grid = material.as_ref().map(|material| *material.grid());
        let grid_nodes = grid.map_or(0, |grid| grid.node_count());
        if u64::from(grid_nodes) * solids as u64 > MAX_MATERIAL_VISITS {
            return Err(Error::InvalidInput("too many colliders for the material grid"));
        }
        let pair_capacity = match scene.surface_pair_capacity {
            _ if triangles == 0 => 1,
            0 => (4 * triangles).max(4096),
            capacity => capacity,
        };
        let material_contacts =
            if grid.is_some() { scene.material_contact_capacity.max(1) } else { 1 };
        let grain_capacity = grains.as_ref().map_or(0, GrainWorld::capacity);
        let (large, _) = rigid.coupled_parts();
        let [x, y, z] = grid.map_or([0; 3], |grid| grid.size);
        let params = Params {
            counts: [bodies.len(), solids, triangles, nodes].map(|n| n as u32),
            sizes: [attachments.len() as u32, pair_capacity as u32, grain_capacity, grid_nodes],
            grid: grid.map_or([0.0; 4], |grid| lane(grid.origin.to_array(), grid.spacing)),
            grid_size: [x, y, z, material_contacts as u32],
            lanes: [first_triangle, first_node, first_link, surface_nodes].map(|n| n as u32),
            places: [merged.targets.len() as u32, large.coupled_word as u32, 0, 0],
            ..Params::zeroed()
        };

        let limit = u64::from(device.limits().max_storage_buffer_binding_size)
            .min(device.limits().max_buffer_size);
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let buffer = |label, size: u64| {
            if size > limit {
                return Err(Error::DeviceLimits);
            }
            Ok(allocate(device, label, size.max(16), storage))
        };
        let body_bytes = size_of::<BodyRecord>() as u64;
        let backup = buffer("Fidgets coupled backup", bodies.len().max(1) as u64 * body_bytes)?;
        let report = buffer("Fidgets coupled report", 4 * REPORT_WORDS)?;
        let pairs =
            buffer("Fidgets surface pairs", 4 * (solids as u64 + 1 + 10 * pair_capacity as u64))?;
        let contacts =
            buffer("Fidgets surface contacts", 4 * pair_capacity as u64 * SURFACE_CONTACT_BYTES)?;
        let node_sums = buffer("Fidgets surface sums", 32 * nodes as u64)?;
        let grabs = buffer("Fidgets body grabs", 32 * bodies.len().max(1) as u64)?;
        let material_list =
            buffer("Fidgets material contacts", material_contacts as u64 * MATERIAL_CONTACT_BYTES)?;
        let material_partners = bodies.len() as u64 + u64::from(grain_capacity);
        let material_sum_words = 8 * u64::from(grid_nodes) + 16 * material_partners;
        let material_sums = buffer("Fidgets material contact sums", 4 * material_sum_words)?;
        let attachment_buffer = if attachments.is_empty() {
            buffer("Fidgets attachments", size_of::<AttachmentRecord>() as u64)?
        } else {
            upload(device, "Fidgets attachments", &attachments, storage)
        };
        let scene_buffer = upload(device, "Fidgets coupled scene", &lanes.0, storage);
        let uniform = upload(
            device,
            "Fidgets coupling settings",
            &[params],
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let dispatches =
            allocate(device, "Fidgets coupled dispatch sizes", 48, storage | Usage::INDIRECT);
        // Parts that the scene lacks still need something to bind.
        let absent = |label| allocate(device, label, 256, storage);
        let spare: [_; 12] = std::array::from_fn(|_| absent("Fidgets absent part"));
        let own_solids = upload(device, "Fidgets coupled solids", &solid_records, storage);
        let soft_part = |get: fn(&SoftWorld) -> &wgpu::Buffer, index: usize| {
            soft.as_ref().map_or(&spare[index], get)
        };
        let grain_part = |get: fn(&GrainWorld) -> &wgpu::Buffer, index: usize| {
            grains.as_ref().map_or(&spare[index], get)
        };
        let buffers: [(u32, &wgpu::Buffer); 28] = [
            (0, &uniform),
            (1, &rigid.base.bodies),
            (2, &rigid.base.candidates),
            (3, &backup),
            (4, &rigid.base.status),
            (5, soft_part(|world| &world.status, 0)),
            (6, grain_part(|world| &world.status, 1)),
            (7, material.as_ref().map_or(&spare[2], |world| &world.status)),
            (8, &report),
            (9, &scene_buffer),
            (10, grains.as_ref().map_or(&own_solids, |world| &world.solid_buffer)),
            (11, grain_part(|world| &world.reactions, 3)),
            (12, soft_part(|world| &world.accepted, 4)),
            (13, soft_part(|world| &world.work, 5)),
            (14, soft_part(|world| &world.targets, 6)),
            (16, &pairs),
            (17, &contacts),
            (18, &node_sums),
            (19, &attachment_buffer),
            (21, &grabs),
            (22, &rigid.scratch),
            (23, material.as_ref().map_or(&spare[7], |world| &world.nodes)),
            (24, &material_list),
            (25, &material_sums),
            (26, grain_part(|world| &world.states, 8)),
            (27, grain_part(|world| &world.records, 9)),
            (28, &dispatches),
            (29, &spare[10]),
        ];
        let groups = base
            .coupled()
            .stages
            .iter()
            .zip(STAGES)
            .map(|(pipeline, (_, used))| {
                let slots = buffers.iter().copied().filter(|(binding, _)| used.contains(binding));
                bind_slots(device, &pipeline.get_bind_group_layout(0), slots)
            })
            .collect();
        let mut world = Self {
            context: context.clone(),
            rigid,
            soft,
            grains,
            material,
            params,
            gravity: step.gravity,
            dt: step.dt,
            max_interface_residual: scene.max_interface_residual,
            coupling_iterations: scene.coupling_iterations,
            solid_colliders,
            merged,
            bodies: bodies
                .iter()
                .enumerate()
                .map(|(index, body)| BodyInfo {
                    dynamic: body.inverse_mass > 0.0,
                    kinematic: rigid_scene.kinematic_bodies.contains(&index),
                })
                .collect(),
            uniform,
            report,
            absent_status: spare[..3].to_vec(),
            contacts,
            attachments: attachment_buffer,
            grabs,
            grabbed: Default::default(),
            dispatches,
            groups,
            restarts: 0,
            rest: None,
        };
        world.use_step(step.dt);
        Ok(world)
    }

    /// The rigid part. Its setters, rays and snapshots work as in a world of its
    /// own. Do not step a part alone, or reset it: the others would not follow.
    pub fn rigid(&mut self) -> &mut RobotWorld {
        &mut self.rigid
    }

    /// All soft bodies in one world, for its buffers and
    /// [`soft_nodes`](Self::soft_nodes).
    pub fn soft(&mut self) -> Option<&mut SoftWorld> {
        self.soft.as_mut()
    }

    /// Where the nodes of a soft body are among those of all.
    pub fn soft_nodes(&self, soft: usize) -> Option<std::ops::Range<u32>> {
        self.merged.parts.get(soft).map(|part| part.nodes.clone())
    }

    /// Soft body and local index of a triangle that a grain touches.
    pub fn surface_owner(&self, triangle: u32) -> Option<(usize, u32)> {
        let face = &self.merged.surface[*self.merged.touching.get(triangle as usize)?];
        Some((face.soft, face.triangle))
    }

    /// Pull the node of a target slot toward a point with a spring in N/m, or
    /// let it go.
    pub fn set_soft_target(
        &mut self,
        soft: usize,
        slot: usize,
        target: Option<([f32; 3], f32)>,
    ) -> Result<(), Error> {
        let slots = self.merged.parts.get(soft).map(|part| part.targets.clone());
        let slot = slots.and_then(|mut slots| slots.nth(slot));
        match (slot, &mut self.soft) {
            (Some(slot), Some(world)) => world.set_target(slot, target),
            _ => Err(Error::InvalidInput("invalid soft body target")),
        }
    }

    /// The grains, which come and go between steps.
    pub fn grains(&mut self) -> Option<&mut GrainWorld> {
        self.grains.as_mut()
    }

    /// The material part, for its targets and buffers.
    pub fn material(&mut self) -> Option<&mut MaterialWorld> {
        self.material.as_mut()
    }

    /// Longest step that is stable for the material points, if there are any.
    pub fn timestep_limit(&self) -> f32 {
        self.material.as_ref().map_or(f32::INFINITY, MaterialWorld::timestep_limit)
    }

    fn body(&self, body: usize) -> Result<BodyInfo, Error> {
        self.bodies.get(body).copied().ok_or(Error::InvalidBody(body))
    }

    /// Change the momentum of a dynamic body at once, before any later step.
    pub fn apply_impulse(&mut self, body: usize, impulse: Impulse) -> Result<(), Error> {
        self.queue_impulse(body, impulse, false)
    }

    /// Unlike [`apply_impulse`](Self::apply_impulse) this can leave out worlds that
    /// turn out to be frozen when the GPU gets there.
    pub(crate) fn queue_impulse(
        &mut self,
        body: usize,
        impulse: Impulse,
        only_live: bool,
    ) -> Result<(), Error> {
        let (local, point) = match impulse.point {
            ImpulsePoint::Local(point) => (1.0, point),
            ImpulsePoint::World(point) => (0.0, point),
        };
        if !self.body(body)?.dynamic
            || !valid_wrench(impulse.linear, impulse.angular)
            || !bounded(point, 1.0e6)
        {
            return Err(Error::InvalidBody(body));
        }
        let base = &self.context.base;
        let records = [
            lane(impulse.linear, local),
            lane(point, f32::from_bits(body as u32)),
            lane(impulse.angular, f32::from(u8::from(only_live))),
        ];
        let buffer = upload(&base.device, "Fidgets impulses", &records, Usage::STORAGE);
        let pipeline = &base.coupled().impulses;
        let group = bind_slots(
            &base.device,
            &pipeline.get_bind_group_layout(0),
            [(1, &self.rigid.base.bodies), (8, &self.report), (29, &buffer)],
        );
        let mut commands = base.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &group, &[]);
            dispatch(&mut pass, pipeline, 1);
        }
        base.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Change how a kinematic body moves in later steps.
    pub fn set_kinematic_velocity(
        &mut self,
        body: usize,
        linear: [f32; 3],
        angular: [f32; 3],
    ) -> Result<(), Error> {
        if !self.body(body)?.kinematic || !valid_wrench(linear, angular) {
            return Err(Error::InvalidBody(body));
        }
        let queue = &self.context.base.queue;
        for (field, velocity) in [(2, linear), (3, angular)] {
            let offset = (body * size_of::<BodyRecord>() + 16 * field) as u64;
            queue.write_buffer(&self.rigid.base.bodies, offset, bytemuck::bytes_of(&velocity));
        }
        Ok(())
    }

    /// Pull a point of a body toward a target with a spring in N/m, or let it go.
    pub fn set_body_target(
        &mut self,
        body: usize,
        pull: Option<(Vec3, Vec3, f32)>,
    ) -> Result<(), Error> {
        let (local, target, stiffness) = pull.unwrap_or_default();
        if !self.body(body)?.dynamic
            || !bounded(local.to_array(), 1.0e6)
            || !bounded(target.to_array(), 1.0e6)
            || !(0.0..=1.0e12).contains(&stiffness)
        {
            return Err(Error::InvalidBody(body));
        }
        let record = [lane(target.to_array(), stiffness), lane(local.to_array(), 0.0)];
        let queue = &self.context.base.queue;
        queue.write_buffer(&self.grabs, 32 * body as u64, bytemuck::bytes_of(&record));
        if stiffness > 0.0 {
            self.grabbed.insert(body);
        } else {
            self.grabbed.remove(&body);
        }
        Ok(())
    }

    /// Queue fixed steps.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.rest = None;
        self.queue(steps)
    }

    fn queue(&mut self, steps: u32) -> Result<(), Error> {
        if self.params.gravity_dt[3] > self.timestep_limit() {
            return Err(Error::InvalidInput("timestep exceeds the material's stability bound"));
        }
        // New grains change the limits and scales.
        self.write_params();
        self.rigid.count_steps(steps)?;
        let base = &self.context.base;
        let mut rest = steps;
        while rest > 0 {
            // Long command lists take disproportionately long to submit.
            let part = rest.min(4);
            let mut commands = base.device.create_command_encoder(&Default::default());
            {
                let mut pass = commands.begin_compute_pass(&Default::default());
                for _ in 0..part {
                    self.encode_step(&mut pass, &|_, _| ());
                }
            }
            base.queue.submit([commands.finish()]);
            rest -= part;
        }
        Ok(())
    }

    /// Queue fixed steps that are divided into `2^level` parts each. Together
    /// with [`resume_in_view`](Self::resume_in_view) it gets past rejected steps
    /// without waiting for the GPU.
    pub fn advance_divided(&mut self, steps: u32, level: u32) -> Result<(), Error> {
        self.check_level(level)?;
        let parts = steps.checked_mul(1 << level).ok_or(Error::InvalidInput("too many steps"))?;
        self.rest = None;
        self.queue_parts(parts, level)
    }

    pub(crate) fn check_level(&self, level: u32) -> Result<(), Error> {
        if level > 16 || self.dt / ((1u32 << level) as f32) < 2.0f32.powi(-20) {
            return Err(Error::InvalidInput("too many subdivisions of the step"));
        }
        Ok(())
    }

    /// Queue parts of `2^-level` of a step.
    pub(crate) fn queue_parts(&mut self, parts: u32, level: u32) -> Result<(), Error> {
        let dt = self.dt;
        self.use_step(dt / (1u32 << level) as f32);
        let queued = self.queue(parts);
        self.use_step(dt);
        queued
    }

    /// Fault word and number of accepted steps. Waits for the GPU.
    pub(crate) fn progress_now(&self) -> Result<[u32; 2], Error> {
        self.progress()
    }

    /// Number of steps that the GPU will have accepted unless it rejects one.
    pub(crate) fn queued_steps(&self) -> u32 {
        self.rigid.submitted_steps()
    }

    /// What is left of a step that was broken off.
    pub(crate) fn unfinished(&mut self) -> &mut Option<u32> {
        &mut self.rest
    }

    /// Cover the scene's step once. After a rejection, the rest of the interval
    /// continues in steps of half the size, up to `2^levels` smaller. Waits for
    /// the GPU. If even those steps are rejected, this returns
    /// [`StepError::Rejected`] and keeps the accepted ones. The next call tries
    /// the rest of the interval again, with or without `resume`, while
    /// `advance` gives it up.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, StepError> {
        self.check_level(levels)?;
        step_within(self, self.dt, self.timestep_limit(), levels)
    }

    /// Continue from the last accepted step after a rejection.
    pub fn resume(&mut self) -> Result<(), Error> {
        self.clear_fault_after(self.progress()?[1]);
        Ok(())
    }

    /// Like [`resume`](Self::resume) after the rejection that a view shows, but
    /// without waiting for the GPU. A view without a failure changes nothing.
    pub fn resume_in_view(&mut self, view: &CoupledView) {
        if view.failure.is_some() {
            self.clear_fault_after(view.completed_steps);
        }
    }

    fn clear_fault_after(&mut self, completed: u32) {
        let queue = &self.context.base.queue;
        // Fault and the mark of a refused step.
        queue.write_buffer(&self.report, 0, &[0; 4]);
        queue.write_buffer(&self.report, 36, &[0; 4]);
        for status in &self.absent_status {
            queue.write_buffer(status, 0, &[0; 4]);
        }
        self.rigid.clear_fault(completed);
        if let Some(soft) = &self.soft {
            soft.clear_fault();
        }
        if let Some(grains) = &mut self.grains {
            grains.resume();
        }
        if let Some(material) = &mut self.material {
            material.resume();
        }
    }

    fn write_params(&mut self) {
        let grains = self.grains.as_ref();
        let limits = grains.map_or([0.0, f32::MAX, 1.0], |grains| {
            [grains.settings().limits.stability, grains.boundary_travel(), grains.impulse_scale()]
        });
        self.params.limits = lane(limits, self.max_interface_residual);
        let scale = self.material.as_ref().map_or(1.0, MaterialWorld::impulse_scale);
        self.params.scales = [scale, 0.0, 0.0, 0.0];
        let queue = &self.context.base.queue;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    /// `mark` runs after each named part of the step.
    fn encode_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        mark: &dyn Fn(&mut wgpu::ComputePass<'_>, &'static str),
    ) {
        let base = &self.context.base;
        let pipelines = base.coupled();
        let bind = |pass: &mut wgpu::ComputePass<'_>, stage: Stage| {
            pass.set_pipeline(&pipelines.stages[stage as usize]);
            pass.set_bind_group(0, &self.groups[stage as usize], &[]);
        };
        let run = |pass: &mut wgpu::ComputePass<'_>, stage: Stage, items: u32| {
            bind(pass, stage);
            pass.dispatch_workgroups(items.max(1).div_ceil(64), 1, 1);
        };
        // Dispatches of the pairs, of their contacts and of the material's.
        let run_listed = |pass: &mut wgpu::ComputePass<'_>, stage: Stage, list: u64| {
            bind(pass, stage);
            let capacity = match list {
                0 => self.params.sizes[1],
                1 => 4 * self.params.sizes[1],
                _ => self.params.grid_size[3],
            };
            let groups = capacity.div_ceil(64);
            if base.direct_dispatches && groups <= 65_535 {
                pass.dispatch_workgroups(groups, 1, 1);
            } else {
                pass.dispatch_workgroups_indirect(&self.dispatches, 16 * list);
            }
        };
        let [bodies, solids, triangles, nodes] = self.params.counts;
        let [attachments, _, grain_count, grid_nodes] = self.params.sizes;

        run(pass, Stage::Begin, bodies);
        if let Some(grains) = &self.grains {
            grains.begin(pass);
        }
        run(pass, Stage::Solids, solids);
        if let Some(grains) = &self.grains {
            if triangles > 0 {
                run(pass, Stage::Triangles, triangles);
            }
            grains.kick(pass);
            run(pass, Stage::KickBodies, bodies);
        }
        mark(pass, "grain contacts");
        if let Some(material) = &self.material {
            material.to_grid(pass);
            mark(pass, "material grid");
            run(pass, Stage::MaterialClear, 8 * grid_nodes + 16 * (bodies + grain_count));
            run(pass, Stage::FindSolids, grid_nodes);
            if self.grains.is_some() {
                run(pass, Stage::FindGrains, grain_count);
            }
            run(pass, Stage::MaterialDispatch, 1);
            for _ in 0..MATERIAL_ROUNDS {
                run_listed(pass, Stage::Exchange, 2);
                run(pass, Stage::ApplyNodes, grid_nodes);
                run(pass, Stage::ApplyBodies, bodies);
                if self.grains.is_some() {
                    run(pass, Stage::ApplyGrains, grain_count);
                }
            }
            mark(pass, "material exchange");
        }

        pass.set_pipeline(&base.step);
        pass.set_bind_group(0, self.rigid.base.state_bind_group(), &[]);
        pass.dispatch_workgroups(bodies.max(1).div_ceil(64), 1, 1);
        let (large, groups) = self.rigid.coupled_parts();
        large.begin(pass, groups, &[]);
        mark(pass, "body contacts");
        let mut turns = 1;
        if let Some(soft) = &self.soft {
            soft.predict(pass);
            if self.grains.is_some() && triangles > 0 {
                run(pass, Stage::KickNodes, nodes);
            }
            if triangles > 0 {
                run(pass, Stage::CountPairs, solids);
                run(pass, Stage::PlacePairs, 1);
                run(pass, Stage::WritePairs, solids);
                run_listed(pass, Stage::Touch, 0);
                run(pass, Stage::Merge, solids);
                run(pass, Stage::ClearSums, nodes);
                run_listed(pass, Stage::CountNodes, 1);
            }
            if attachments > 0 {
                run(pass, Stage::AttachmentBegin, attachments);
            }
            if (triangles > 0 && solids > 0) || attachments > 0 {
                turns = self.coupling_iterations;
            }
            mark(pass, "surface contacts");
        }
        for _ in 0..turns {
            if triangles > 0 {
                run_listed(pass, Stage::Look, 1);
            }
            if attachments > 0 {
                run(pass, Stage::AttachmentLook, attachments);
            }
            if bodies > 0 {
                let terms = |pass: &mut wgpu::ComputePass<'_>| run(pass, Stage::Bodies, bodies);
                // Only these terms depend on where the bodies are.
                if triangles > 0 || attachments > 0 || !self.grabbed.is_empty() {
                    large.iterate(pass, groups, Some(terms));
                } else {
                    terms(pass);
                    large.iterate(pass, groups, None::<fn(&mut wgpu::ComputePass<'_>)>);
                }
            }
            mark(pass, "body iterations");
            let Some(soft) = &self.soft else { continue };
            if triangles > 0 {
                run_listed(pass, Stage::Aim, 1);
            }
            if attachments > 0 {
                run(pass, Stage::AttachmentAim, attachments);
            }
            soft.solve(pass, |pass| {
                if triangles > 0 {
                    run_listed(pass, Stage::Project, 1);
                    run(pass, Stage::Correct, nodes);
                }
            });
            run(pass, Stage::ClearError, 1);
            if triangles > 0 {
                run_listed(pass, Stage::Measure, 1);
            }
            if attachments > 0 {
                run(pass, Stage::AttachmentMeasure, attachments);
            }
            mark(pass, "soft iterations");
        }
        large.finish(pass, groups);
        if let Some(soft) = &self.soft {
            soft.check(pass);
        }
        if let Some(material) = &self.material {
            material.to_points(pass);
            mark(pass, "material points");
        }
        if let Some(grains) = &self.grains {
            run(pass, Stage::MovedSolids, solids);
            if triangles > 0 {
                run(pass, Stage::MovedTriangles, triangles);
            }
            grains.drift(pass);
            mark(pass, "grain motion");
        }

        run(pass, Stage::Gate, 1);
        run(pass, Stage::Restore, bodies);
        pass.set_pipeline(&base.commit);
        pass.set_bind_group(0, self.rigid.base.state_bind_group(), &[]);
        pass.dispatch_workgroups(bodies.max(1).div_ceil(64), 1, 1);
        large.publish(pass, groups);
        if let Some(soft) = &self.soft {
            soft.publish(pass);
        }
        if let Some(grains) = &self.grains {
            grains.commit(pass);
        }
        if let Some(material) = &self.material {
            material.commit(pass);
        }
        mark(pass, "commit");
    }

    /// Take a step and return how long the GPU spent on its parts, in s. Needs a
    /// device with timestamps inside passes.
    pub fn profile_step(&mut self) -> Result<Vec<(&'static str, f64)>, Error> {
        const MARKS: u32 = 1024;
        let base = &self.context.base;
        let needed =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
        if !base.device.features().contains(needed) {
            return Err(Error::InvalidInput("the device has no timestamps inside passes"));
        }
        if self.params.gravity_dt[3] > self.timestep_limit() {
            return Err(Error::InvalidInput("timestep exceeds the material's stability bound"));
        }
        self.rest = None;
        self.write_params();
        self.rigid.count_steps(1)?;
        let base = &self.context.base;
        let queries = base.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("Fidgets step times"),
            ty: wgpu::QueryType::Timestamp,
            count: MARKS,
        });
        let usage = Usage::QUERY_RESOLVE | Usage::COPY_SRC;
        let times = allocate(&base.device, "Fidgets step times", 8 * u64::from(MARKS), usage);
        let names = std::cell::RefCell::new(Vec::new());
        let mut commands = base.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.write_timestamp(&queries, 0);
            self.encode_step(&mut pass, &|pass, name| {
                let mut names = names.borrow_mut();
                if (names.len() as u32) < MARKS - 1 {
                    names.push(name);
                    pass.write_timestamp(&queries, names.len() as u32);
                }
            });
        }
        let names = names.into_inner();
        let count = names.len() as u32 + 1;
        commands.resolve_query_set(&queries, 0..count, &times, 0);
        base.queue.submit([commands.finish()]);
        let times: Vec<u64> =
            read_ranges(base, &[(&times, 0, 8 * u64::from(count))], |parts| unpack_records(parts[0]))?;
        let unit = f64::from(base.queue.get_timestamp_period()) * 1.0e-9;
        let mut costs: Vec<(&'static str, f64)> = Vec::new();
        for (name, times) in names.into_iter().zip(times.windows(2)) {
            let cost = times[1].wrapping_sub(times[0]) as f64 * unit;
            match costs.iter_mut().find(|(known, _)| *known == name) {
                Some((_, sum)) => *sum += cost,
                None => costs.push((name, cost)),
            }
        }
        Ok(costs)
    }

    pub fn snapshot(&mut self) -> Result<CoupledSnapshot, Error> {
        let words: [u32; REPORT_WORDS as usize] =
            read_ranges(&self.context.base, &[(&self.report, 0, 4 * REPORT_WORDS)], |parts| {
                bytemuck::pod_read_unaligned(parts[0])
            })?;
        let [fault, completed_steps, residual, update, _, _, surface_pairs, _, material_contacts, ..] =
            words;
        let mut surface_contacts = Vec::new();
        if fault == 0 && completed_steps > 0 && self.params.counts[2] > 0 && surface_pairs > 0 {
            let size = 4 * u64::from(surface_pairs) * SURFACE_CONTACT_BYTES;
            let records: Vec<ContactRecord> =
                read_ranges(&self.context.base, &[(&self.contacts, 0, size)], |parts| {
                    unpack_records(parts[0])
                })?;
            surface_contacts.extend(
                records
                    .iter()
                    .filter(|record| record.key[3] != 0)
                    .map(|record| self.sample(record)),
            );
        }
        Ok(CoupledSnapshot {
            rigid: self.rigid.snapshot()?,
            soft: self.soft_states(fault == 0)?,
            grains: self.grains.as_mut().map(|grains| grains.snapshot(true)).transpose()?,
            material: self.material.as_mut().map(MaterialWorld::snapshot).transpose()?,
            surface_contacts,
            interface_residual: f32::from_bits(residual),
            interface_update: f32::from_bits(update),
            surface_pairs,
            material_contacts,
            status: if fault == 0 { WorldStatus::Ready } else { WorldStatus::Rejected },
            failure: failure(fault, self.material.is_some() && self.grains.is_none()),
            completed_steps,
        })
    }

    pub(crate) fn gpu(&self) -> &GpuContext {
        &self.context.base
    }

    pub(crate) fn view_ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        let soft = self.soft.as_ref().map(SoftWorld::accepted_buffer);
        let grains = self.grains.as_ref().map(GrainWorld::accepted_buffer);
        // Something has to stand for a missing part.
        let none = (&self.report, 0, 0);
        let parts = [
            soft.map_or(none, |buffer| (buffer, 0, buffer.size())),
            grains.map_or(none, |buffer| (buffer, 0, buffer.size())),
            self.material.as_ref().map_or(none, MaterialWorld::point_range),
        ];
        let bodies = (self.bodies.len() * size_of::<BodyRecord>()) as u64;
        let mut ranges = vec![(&self.report, 0, 8), (self.rigid.body_buffer(), 0, bodies)];
        ranges.extend(parts);
        ranges
    }

    pub(crate) fn unpack_view(&self, parts: &[&[u8]]) -> CoupledView {
        let [fault, completed_steps]: [u32; 2] = bytemuck::pod_read_unaligned(parts[0]);
        let records: Vec<BodyRecord> = unpack_records(parts[1]);
        let bodies = records.iter().map(|record| {
            let body = record.unpack();
            BodyPose { position: body.position, orientation: body.orientation }
        });
        let nodes = unpack_nodes(parts[2]);
        let soft = self.merged.parts.iter().map(|part| {
            nodes[part.nodes.start as usize..part.nodes.end as usize].to_vec()
        });
        CoupledView {
            bodies: bodies.collect(),
            soft: soft.collect(),
            grains: self.grains.as_ref().map_or(Vec::new(), |grains| grains.unpack_states(parts[3])),
            material: unpack_points(parts[4]),
            completed_steps,
            failure: failure(fault, self.material.is_some() && self.grains.is_none()),
        }
    }

    fn soft_states(&mut self, accepted: bool) -> Result<Vec<CoupledSoftState>, Error> {
        let Some(world) = &mut self.soft else { return Ok(Vec::new()) };
        let snapshot = world.snapshot()?;
        let order = &self.merged.attachment_places;
        let mut forces = vec![Vec3::ZERO; order.len()];
        if accepted && !order.is_empty() {
            let size = self.attachments.size();
            let records: Vec<AttachmentRecord> =
                read_ranges(&self.context.base, &[(&self.attachments, 0, size)], |parts| {
                    unpack_records(parts[0])
                })?;
            let dt = self.params.gravity_dt[3];
            for (force, &place) in forces.iter_mut().zip(order) {
                let record = records[place];
                *force = Vec3::from(xyz(record.dual)) * (record.local_mass[3] / (dt * dt));
            }
        }
        let part = |part: &Part| CoupledSoftState {
            nodes: snapshot.nodes[part.nodes.start as usize..part.nodes.end as usize].to_vec(),
            target_forces: snapshot.target_forces[part.targets.clone()].to_vec(),
            attachment_forces: forces[part.attachments.clone()].to_vec(),
        };
        Ok(self.merged.parts.iter().map(part).collect())
    }

    fn sample(&self, record: &ContactRecord) -> SurfaceContactSample {
        let normal = Vec3::from(xyz(record.normal_penalty));
        let pull = normal * record.local_dual[3] + Vec3::from(xyz(record.tangent_dual));
        let [a, b, c, _] = record.nodes;
        let face = &self.merged.surface[self.merged.touching[record.key[1] as usize]];
        let first = self.merged.parts[face.soft].nodes.start;
        SurfaceContactSample {
            collider: self.solid_colliders[record.key[0] as usize],
            soft: face.soft,
            triangle: face.triangle,
            nodes: [a, b, c].map(|node| node - first),
            weights: xyz(record.weights_limit),
            point: xyz(record.point_radius).into(),
            normal,
            force: -pull * record.normal_penalty[3],
        }
    }

    /// Number of surface pairs that fit.
    pub fn surface_pair_capacity(&self) -> usize {
        self.params.sizes[1] as usize
    }
}

impl Subdivided for CoupledWorld {
    fn use_step(&mut self, dt: f32) {
        self.rigid.set_timestep(dt).expect("the step was checked");
        if let Some(soft) = &mut self.soft {
            soft.use_dt(dt);
        }
        if let Some(grains) = &mut self.grains {
            grains.use_step(dt);
        }
        if let Some(material) = &mut self.material {
            material.use_step(dt);
        }
        self.params.gravity_dt = lane(self.gravity, dt);
        self.write_params();
    }

    fn queue_steps(&mut self, steps: u32) -> Result<(), Error> {
        self.queue(steps)
    }

    fn progress(&self) -> Result<[u32; 2], Error> {
        read_ranges(&self.context.base, &[(&self.report, 0, 8)], |parts| {
            bytemuck::pod_read_unaligned(parts[0])
        })
    }

    fn clear_fault(&mut self, completed: u32) {
        self.clear_fault_after(completed);
    }

    fn restarts(&mut self) -> &mut u32 {
        &mut self.restarts
    }

    fn rest(&mut self) -> &mut Option<u32> {
        &mut self.rest
    }

    fn reason(&self, fault: u32) -> StepFailure {
        let only_material = self.material.is_some() && self.grains.is_none();
        failure(fault, only_material).unwrap_or(StepFailure::Nonfinite)
    }
}

/// The most fundamental reason of a fault word.
fn failure(fault: u32, only_material: bool) -> Option<StepFailure> {
    let unstable =
        if only_material { StepFailure::MaterialStability } else { StepFailure::GrainStability };
    [
        StepFailure::Nonfinite,
        StepFailure::CollisionSearch,
        StepFailure::AngularPrediction,
        unstable,
        StepFailure::InterfaceResidual,
    ]
    .into_iter()
    .zip(0..)
    .find_map(|(reason, bit)| (fault >> bit & 1 == 1).then_some(reason))
}

/// Append the shapes that others than rigid bodies see, sorted by body. Returns
/// their colliders and the first shape of every body.
fn pack_shapes(
    scene: &CoupledScene<'_>,
    lanes: &mut SceneLanes,
) -> Result<(Vec<usize>, Vec<u32>), Error> {
    let RobotScene { bodies, colliders, collision_groups, .. } = scene.rigid;
    if let Some(&index) = scene.ignored_colliders.iter().find(|&&index| index >= colliders.len()) {
        return Err(Error::InvalidCollider(index));
    }
    let mut order: Vec<_> =
        (0..colliders.len()).filter(|index| !scene.ignored_colliders.contains(index)).collect();
    order.sort_by_key(|&index| colliders[index].body.unwrap_or(usize::MAX));
    for &index in &order {
        let collider = &colliders[index];
        let (kind, half) = match &collider.shape {
            ColliderShape::Box { half_extents: [x, y, z] } => {
                (0.0, [*x, *y, *z, Vec3::new(*x, *y, *z).length()])
            }
            ColliderShape::Capsule { radius, half_length } if *half_length == 0.0 => {
                (1.0, [*radius; 4])
            }
            ColliderShape::Capsule { radius, half_length } => {
                (3.0, [*radius, *half_length, *radius, radius + half_length])
            }
            ColliderShape::HalfSpace => (2.0, [0.0, 0.0, 0.0, EVERYWHERE]),
            _ => {
                return Err(Error::InvalidInput(
                    "list hulls and height fields of a coupled scene as ignored colliders",
                ))
            }
        };
        let body = collider.body.map_or(NONE, |body| body as u32);
        lanes.floats(lane(collider.center, kind));
        lanes.floats(collider.orientation);
        lanes.floats(half);
        lanes.floats([collider.friction, 0.0, 0.0, 0.0]);
        let group = collision_groups.get(index).copied().unwrap_or(0);
        lanes.0.push([collider.membership, collider.collision_mask, group as u32, body]);
    }
    let firsts = (0..=bodies.len())
        .map(|body| {
            order.partition_point(|&index| colliders[index].body.is_some_and(|b| b < body)) as u32
        })
        .collect();
    Ok((order, firsts))
}

/// What one soft body owns of the merged lists.
pub(crate) struct Part {
    pub nodes: std::ops::Range<u32>,
    targets: std::ops::Range<usize>,
    attachments: std::ops::Range<usize>,
}

/// A triangle with merged nodes, its soft body and its index there.
pub(crate) struct Face {
    pub nodes: [u32; 3],
    pub soft: usize,
    pub triangle: u32,
}

/// All soft bodies as one.
pub(crate) struct Merged {
    /// Without surface or collision.
    description: SoftBodyDesc,
    pub parts: Vec<Part>,
    pub surface: Vec<Face>,
    /// Triangles that touch things.
    touching: Vec<usize>,
    targets: Vec<u32>,
    attachments: Vec<SoftAttachment>,
    /// Place of every attachment among those sorted by body.
    attachment_places: Vec<usize>,
}

impl Merged {
    fn new(soft: &[CoupledSoftBody<'_>]) -> Result<Self, Error> {
        let mut merged = Self {
            description: SoftBodyDesc::default(),
            parts: Vec::new(),
            surface: Vec::new(),
            touching: Vec::new(),
            targets: Vec::new(),
            attachments: Vec::new(),
            attachment_places: Vec::new(),
        };
        let all = &mut merged.description;
        for (index, soft) in soft.iter().enumerate() {
            let description = soft.description;
            description.validate()?;
            let first = all.nodes.len() as u32;
            let last = first + description.nodes.len() as u32;
            let known = |node: &u32| *node < last - first;
            if !soft.target_nodes.iter().chain(soft.attachments.iter().map(|a| &a.node)).all(known)
            {
                return Err(Error::InvalidInput("a target or attachment lacks its soft node"));
            }
            all.nodes.extend_from_slice(&description.nodes);
            all.edges.extend(description.edges.iter().map(|edge| edge.map(|node| node + first)));
            all.tetrahedra
                .extend(description.tetrahedra.iter().map(|cell| cell.map(|node| node + first)));
            let spread = |values: &[f32], value: f32, count: usize| match values {
                [] => vec![value; count],
                _ => values.to_vec(),
            };
            all.edge_compliances.extend(spread(
                &description.edge_compliances,
                description.edge_compliance,
                description.edges.len(),
            ));
            all.volume_compliances.extend(spread(
                &description.volume_compliances,
                description.volume_compliance,
                description.tetrahedra.len(),
            ));
            let faces = merged.surface.len();
            merged.surface.extend((0..).zip(&description.surface).map(|(triangle, nodes)| Face {
                nodes: nodes.map(|node| node + first),
                soft: index,
                triangle,
            }));
            if description.collision != SoftCollision::Disabled {
                merged.touching.extend(faces..merged.surface.len());
            }
            let [targets, attachments] = [merged.targets.len(), merged.attachments.len()];
            merged.targets.extend(soft.target_nodes.iter().map(|node| node + first));
            merged.attachments.extend(
                soft.attachments.iter().map(|a| SoftAttachment { node: a.node + first, ..*a }),
            );
            merged.parts.push(Part {
                nodes: first..last,
                targets: targets..merged.targets.len(),
                attachments: attachments..merged.attachments.len(),
            });
        }
        Ok(merged)
    }

    /// Sort the attachments by body. Also returns the first of every body.
    fn pack_attachments(
        &mut self,
        bodies: &[crate::Body],
    ) -> Result<(Vec<AttachmentRecord>, Vec<u32>), Error> {
        let mut order: Vec<_> = (0..self.attachments.len()).collect();
        order.sort_by_key(|&index| self.attachments[index].body);
        self.attachment_places = vec![0; order.len()];
        let mut records = Vec::with_capacity(order.len());
        for (place, &index) in order.iter().enumerate() {
            self.attachment_places[index] = place;
            let SoftAttachment { node, body, local_anchor } = self.attachments[index];
            let mass = self.description.nodes[node as usize].mass;
            if !(mass > 0.0 && bounded(local_anchor.to_array(), 1.0e6)) {
                return Err(Error::InvalidInput(
                    "attachments need a movable node and finite anchor",
                ));
            }
            let inverse_mass = bodies.get(body).ok_or(Error::InvalidBody(body))?.inverse_mass;
            let mass = if inverse_mass > 0.0 { (mass / inverse_mass).sqrt() } else { mass };
            records.push(AttachmentRecord {
                ids: [body as u32, node, 0, 0],
                local_mass: lane(local_anchor.to_array(), mass),
                ..AttachmentRecord::zeroed()
            });
        }
        let firsts = (0..=bodies.len())
            .map(|body| records.partition_point(|record| (record.ids[0] as usize) < body) as u32)
            .collect();
        Ok((records, firsts))
    }
}

const _: () = {
    assert!(size_of::<ContactRecord>() as u64 == SURFACE_CONTACT_BYTES);
    // couple_bodies writes this many words per body.
    assert!(COUPLED_WORDS == 33);
};
