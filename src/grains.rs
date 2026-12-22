//! GPU grains with friction and contact history (DEM).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{
        CollisionFilter, GrainDesc, GrainId, GrainLimits, GrainState, Quat, Shape, Slots,
        StepFailure, Vec3,
    },
    gpu::readback,
    robot::{allocate, upload},
    world::{lane, xyz},
    Error, GpuContext, StepReport, WorldStatus,
};

const WORKGROUP_SIZE: u32 = 64;
const SCAN_RUN: u32 = 64;
const MAX_SOLIDS: usize = 4096;
const CONTACT_BYTES: usize = size_of::<ContactRecord>();
const STATE_BYTES: u64 = size_of::<StateRecord>() as u64;
const STATUS_WORDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainSettings {
    pub dt: f32,
    pub gravity: [f32; 3],
    /// Velocity decay rate in 1/s.
    pub damping: f32,
    /// Capacities and stability limits. Every grain tests every solid, so
    /// `boundary_visits` bounds the product of their numbers.
    pub limits: GrainLimits,
}

impl Default for GrainSettings {
    fn default() -> Self {
        Self {
            dt: 1.0 / 960.0,
            gravity: [0.0, 0.0, -9.81],
            damping: 0.0,
            limits: GrainLimits { contacts: 65_536, ..GrainLimits::default() },
        }
    }
}

impl GrainSettings {
    fn validate(&self) -> Result<(), Error> {
        self.limits.validate()?;
        if self.dt > 0.0
            && self.dt <= 1.0
            && self.gravity.iter().all(|x| x.abs() <= 1.0e6)
            && (0.0..=1.0e6).contains(&self.damping)
        {
            Ok(())
        } else {
            Err(Error::InvalidInput("invalid grain settings"))
        }
    }
}

/// A fixed or prescribed box or sphere that grains touch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainSolid {
    pub shape: Shape,
    /// Edge lengths of a box. A sphere takes its diameter from X.
    pub size: Vec3,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub friction: f32,
    pub filter: CollisionFilter,
}

impl Default for GrainSolid {
    fn default() -> Self {
        Self {
            shape: Shape::Box,
            size: Vec3::ONE,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            friction: 0.5,
            filter: CollisionFilter::default(),
        }
    }
}

/// A persistent force on one grain, with an optional spring and damper that
/// pull a point of it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GrainLoad {
    pub force: Vec3,
    pub torque: Vec3,
    pub target: Vec3,
    pub local_anchor: Vec3,
    pub stiffness: f32,
    pub damping: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrainPartner {
    Grain(GrainId),
    /// Index of a solid.
    Solid(u32),
}

/// A contact of the last accepted step, seen from one grain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrainContactSample {
    pub grain: GrainId,
    pub partner: GrainPartner,
    pub point: Vec3,
    /// Points to the first grain of a pair or away from the solid.
    pub normal: Vec3,
    pub overlap: f32,
    /// Impulse on the grain.
    pub impulse: Vec3,
    /// Stretch of the shear spring.
    pub displacement: Vec3,
}

/// Impulse on a solid since the world began, with its moment about the
/// center of the solid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GrainReaction {
    pub impulse: Vec3,
    pub angular_impulse: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GrainSnapshot {
    pub grains: Vec<(GrainId, GrainState)>,
    /// Ordered by grain. Two touching grains each report the contact.
    pub contacts: Vec<GrainContactSample>,
    /// One per solid.
    pub reactions: Vec<GrainReaction>,
    /// Pairs in contact in the last attempted step.
    pub contact_count: u32,
    /// Contacts that continue from the step before, once per grain.
    pub retained_histories: u32,
    /// Energy of the contact springs.
    pub elastic_energy: f32,
    /// Largest overlap relative to the smaller radius.
    pub maximum_overlap: f32,
    pub status: WorldStatus,
    /// Why the last step was rejected.
    pub failure: Option<StepFailure>,
    pub completed_steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct GrainRecord {
    radius: f32,
    mass: f32,
    inertia: f32,
    generation: u32,
    coefficients: [f32; 4],
    friction: f32,
    category: u32,
    mask: u32,
    group: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StateRecord {
    position: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
    rotation: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SolidRecord {
    position_shape: [f32; 4],
    half_radius: [f32; 4],
    rotation: [f32; 4],
    velocity_mass: [f32; 4],
    spin_friction: [f32; 4],
    inertia: [f32; 4],
    filter: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactRecord {
    key: [u32; 4],
    normal: [f32; 4],
    displacement: [f32; 4],
    point: [f32; 4],
    impulse: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LoadRecord {
    target_stiffness: [f32; 4],
    anchor_damping: [f32; 4],
    force: [f32; 4],
    torque: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Params {
    gravity_dt: [f32; 4],
    counts: [u32; 4],
    limits: [f32; 4],
    radii: [f32; 4],
    more: [u32; 4],
}

pub(crate) struct GrainPipelines {
    layouts: [wgpu::BindGroupLayout; 2],
    begin: wgpu::ComputePipeline,
    clear_cells: wgpu::ComputePipeline,
    count_cells: wgpu::ComputePipeline,
    fill_cells: wgpu::ComputePipeline,
    scan_up: wgpu::ComputePipeline,
    scan_down: wgpu::ComputePipeline,
    count_contacts: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    kick_solids: wgpu::ComputePipeline,
    drift: wgpu::ComputePipeline,
    check: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    accept: wgpu::ComputePipeline,
}

impl GrainPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets grains"),
            source: wgpu::ShaderSource::Wgsl(include_str!("grains.wgsl").into()),
        });
        let entry = |binding, ty, has_dynamic_offset| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let state: Vec<_> = [true, false, false, false, false, false, true, false]
            .into_iter()
            .zip(0..)
            .map(|(read_only, binding)| entry(binding, storage(read_only), false))
            .chain([entry(8, wgpu::BufferBindingType::Uniform, false)])
            .collect();
        let batch = [entry(0, wgpu::BufferBindingType::Uniform, true)];
        let layouts = [&state[..], &batch].map(|entries| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Fidgets grains"),
                entries,
            })
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets grains"),
            bind_group_layouts: &[Some(&layouts[0]), Some(&layouts[1])],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            begin: pipeline("grain_begin"),
            clear_cells: pipeline("grain_clear_cells"),
            count_cells: pipeline("grain_count_cells"),
            fill_cells: pipeline("grain_fill_cells"),
            scan_up: pipeline("grain_scan_up"),
            scan_down: pipeline("grain_scan_down"),
            count_contacts: pipeline("grain_count_contacts"),
            kick: pipeline("grain_kick"),
            kick_solids: pipeline("grain_kick_solids"),
            drift: pipeline("grain_move"),
            check: pipeline("grain_check"),
            commit: pipeline("grain_commit"),
            accept: pipeline("grain_accept"),
            layouts,
        }
    }
}

/// One pass over runs of a prefix sum.
#[derive(Clone, Copy)]
struct ScanPass {
    up: bool,
    /// Index of its uniform slot.
    slot: u32,
    runs: u32,
}

/// Append the passes that sum `count` words from `base` in place.
fn plan_scan(batches: &mut Vec<[u32; 4]>, base: u32, count: u32, half: u32) -> Vec<ScanPass> {
    let mut passes = Vec::new();
    let mut level = [base, count, 1, half];
    loop {
        let slot = batches.len() as u32;
        batches.push(level);
        passes.push(ScanPass { up: true, slot, runs: level[1].div_ceil(SCAN_RUN) });
        if level[1] <= SCAN_RUN {
            break;
        }
        level = [base, level[1] / SCAN_RUN, level[2] * SCAN_RUN, half];
    }
    for index in (0..passes.len()).rev() {
        let pass = passes[index];
        if pass.runs > 1 {
            passes.push(ScanPass { up: false, runs: pass.runs - 1, ..pass });
        }
    }
    passes
}

/// Compliant grains in GPU storage, with boxes and spheres around them. A step
/// that breaks a stability limit is rejected as a whole and freezes the world
/// until [`resume`](Self::resume).
pub struct GrainWorld {
    context: GpuContext,
    settings: GrainSettings,
    params: Params,
    grains: Slots<GrainDesc>,
    solids: Vec<GrainSolid>,
    world: u32,
    records: wgpu::Buffer,
    states: wgpu::Buffer,
    index: wgpu::Buffer,
    contacts: wgpu::Buffer,
    solid_buffer: wgpu::Buffer,
    reactions: wgpu::Buffer,
    loads: wgpu::Buffer,
    status: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bindings: [wgpu::BindGroup; 2],
    batch_stride: u32,
    cell_scan: Vec<ScanPass>,
    range_scans: [Vec<ScanPass>; 2],
    /// Rejected attempts of [`step`](Self::step).
    restarts: u32,
}

impl GrainWorld {
    /// Reserve room for `settings.limits.grains` grains.
    pub fn new(
        context: &GpuContext,
        settings: GrainSettings,
        solids: &[GrainSolid],
    ) -> Result<Self, Error> {
        settings.validate()?;
        let limits = settings.limits;
        let capacity = limits.grains;
        if solids.len() > MAX_SOLIDS
            || solids.len() as u64 * u64::from(capacity) > u64::from(limits.boundary_visits)
        {
            return Err(Error::InvalidInput("too many solids for the grain boundary limit"));
        }
        let mut solid_records = solids.iter().map(pack_solid).collect::<Result<Vec<_>, _>>()?;
        solid_records.extend_from_within(..);
        if solid_records.is_empty() {
            solid_records.push(SolidRecord::zeroed());
        }

        let device = &context.device;
        let device_limits = device.limits();
        // Each contact counts for both of its grains.
        let directed = 2 * limits.contacts;
        let cells = (2 * capacity).next_power_of_two().max(64);
        let contact_bytes = 2 * u64::from(directed) * CONTACT_BYTES as u64;
        let largest = contact_bytes.max(2 * STATE_BYTES * u64::from(capacity));
        if device_limits.max_storage_buffers_per_shader_stage < 8
            || device_limits.max_uniform_buffers_per_shader_stage < 2
            || largest > device_limits.max_buffer_size
            || largest > u64::from(device_limits.max_storage_buffer_binding_size)
        {
            return Err(Error::DeviceLimits);
        }
        let mut batches = Vec::new();
        let cell_scan = plan_scan(&mut batches, 0, cells + 1, 0);
        let ranges = cells + 1 + capacity;
        let range_scans = [0, 1]
            .map(|half| plan_scan(&mut batches, ranges + half * capacity, capacity, half + 1));
        let batch_stride = device_limits.min_uniform_buffer_offset_alignment.max(16);
        let mut batch_bytes = vec![0u8; batches.len() * batch_stride as usize];
        for (slot, batch) in batch_bytes.chunks_exact_mut(batch_stride as usize).zip(&batches) {
            slot[..16].copy_from_slice(bytemuck::bytes_of(batch));
        }

        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let buffer = |label, size| allocate(device, label, size, storage);
        let count = u64::from(capacity);
        let records = buffer("Fidgets grain records", count * size_of::<GrainRecord>() as u64);
        let states = buffer("Fidgets grain states", 2 * count * STATE_BYTES);
        let index = buffer("Fidgets grain index", 4 * u64::from(ranges + 2 * capacity));
        let contacts = buffer("Fidgets grain contacts", contact_bytes);
        let solid_buffer = upload(device, "Fidgets grain solids", &solid_records, storage);
        let reactions = buffer("Fidgets grain reactions", 4 * (24 * solids.len() as u64 + 2));
        let loads = buffer("Fidgets grain loads", count * size_of::<LoadRecord>() as u64);
        let status = buffer("Fidgets grain status", 4 * STATUS_WORDS as u64);
        let params = Params {
            counts: [capacity, solids.len() as u32, cells, directed],
            more: [limits.neighbors, 0, 0, 0],
            ..Params::zeroed()
        };
        let uniform =
            upload(device, "Fidgets grain settings", &[params], Usage::UNIFORM | Usage::COPY_DST);
        let batch_buffer = upload(device, "Fidgets grain scans", &batch_bytes, Usage::UNIFORM);
        let pipelines = context.grains();
        let buffers = [
            &records,
            &states,
            &index,
            &contacts,
            &solid_buffer,
            &reactions,
            &loads,
            &status,
            &uniform,
        ];
        let state = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets grain world"),
            layout: &pipelines.layouts[0],
            entries: &buffers
                .into_iter()
                .zip(0..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let batch = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets grain scans"),
            layout: &pipelines.layouts[1],
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &batch_buffer,
                    offset: 0,
                    size: NonZeroU64::new(16),
                }),
            }],
        });
        let mut world = Self {
            context: context.clone(),
            settings,
            params,
            grains: Slots::default(),
            solids: solids.to_vec(),
            world: crate::cpu::next_world_id(),
            records,
            states,
            index,
            contacts,
            solid_buffer,
            reactions,
            loads,
            status,
            uniform,
            bindings: [state, batch],
            batch_stride,
            cell_scan,
            range_scans,
            restarts: 0,
        };
        world.write_params(settings.dt);
        Ok(world)
    }

    pub fn settings(&self) -> GrainSettings {
        self.settings
    }

    /// Live grains by increasing slot.
    pub fn grains(&self) -> Vec<GrainId> {
        self.grains.iter().map(|(slot, _)| self.id(slot)).collect()
    }

    pub fn contains(&self, grain: GrainId) -> bool {
        grain.world == self.world
            && self.grains.get(grain.slot).is_some()
            && self.grains.generation(grain.slot) == grain.generation
    }

    fn id(&self, slot: u32) -> GrainId {
        GrainId { world: self.world, slot, generation: self.grains.generation(slot) }
    }

    fn find(&self, grain: GrainId) -> Result<u32, Error> {
        if self.contains(grain) {
            Ok(grain.slot)
        } else {
            Err(Error::InvalidInput("no such grain"))
        }
    }

    fn write_params(&mut self, dt: f32) {
        let settings = &self.settings;
        let limits = &settings.limits;
        let mut radii = [f32::MAX, 0.0f32];
        let mut stiffest = 1.0e-6f32;
        for (_, grain) in self.grains.iter() {
            radii = [radii[0].min(grain.radius), radii[1].max(grain.radius)];
            stiffest = stiffest.max(grain.material.normal_stiffness);
        }
        if radii[1] == 0.0 {
            radii = [1.0; 2];
        }
        // Fixed-point sums leave room for many contacts at the overlap limit.
        let depth = limits.overlap * radii[1];
        let scale = |value: f32| (1024.0 / value).log2().floor().clamp(-60.0, 60.0).exp2();
        self.params.gravity_dt = lane(settings.gravity, dt);
        self.params.limits =
            [limits.stability, limits.overlap, limits.travel, (-settings.damping * dt).exp()];
        self.params.radii =
            [radii[0], radii[1], scale(stiffest * depth * dt), scale(stiffest * depth * depth)];
        self.context.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    fn write_slot<T: Pod>(&self, buffer: &wgpu::Buffer, slot: u32, value: &T) {
        let offset = u64::from(slot) * size_of::<T>() as u64;
        self.context.queue.write_buffer(buffer, offset, bytemuck::bytes_of(value));
    }

    /// Add a grain between steps.
    pub fn create_grain(&mut self, desc: &GrainDesc) -> Result<GrainId, Error> {
        Ok(self.create_grains(std::slice::from_ref(desc))?[0])
    }

    /// Add grains between steps, or none if one is invalid.
    pub fn create_grains(&mut self, descs: &[GrainDesc]) -> Result<Vec<GrainId>, Error> {
        let states = descs.iter().map(GrainDesc::state).collect::<Result<Vec<_>, _>>()?;
        if self.grains.count() + descs.len() > self.settings.limits.grains as usize {
            return Err(Error::InvalidInput("the grain world is full"));
        }
        let mut ids = Vec::with_capacity(descs.len());
        for (desc, state) in descs.iter().zip(states) {
            let slot = self.grains.insert(*desc);
            let material = desc.material;
            let record = GrainRecord {
                radius: state.radius,
                mass: state.mass,
                inertia: state.inertia,
                generation: self.grains.generation(slot),
                coefficients: [
                    material.normal_stiffness,
                    material.tangent_stiffness,
                    material.normal_damping,
                    material.tangent_damping,
                ],
                friction: material.friction,
                category: desc.filter.category,
                mask: desc.filter.mask,
                group: desc.filter.group,
            };
            self.write_slot(&self.records, slot, &record);
            self.write_slot(&self.states, slot, &pack_state(&state));
            self.write_slot(&self.loads, slot, &LoadRecord::zeroed());
            ids.push(self.id(slot));
        }
        self.write_params(self.settings.dt);
        Ok(ids)
    }

    /// Remove a grain between steps.
    pub fn remove_grain(&mut self, grain: GrainId) -> Result<(), Error> {
        let slot = self.find(grain)?;
        self.grains.remove(slot);
        self.write_slot(&self.records, slot, &GrainRecord::zeroed());
        self.write_params(self.settings.dt);
        Ok(())
    }

    /// Replace the external load of a grain. Loads persist.
    pub fn set_load(&mut self, grain: GrainId, load: GrainLoad) -> Result<(), Error> {
        let slot = self.find(grain)?;
        let vectors = [load.force, load.torque, load.target, load.local_anchor];
        if !vectors.iter().all(|v| v.abs().max_element() <= 1.0e9 && !v.is_nan())
            || !(0.0..=1.0e10).contains(&load.stiffness)
            || !(0.0..=1.0e10).contains(&load.damping)
        {
            return Err(Error::InvalidInput("invalid grain load"));
        }
        let record = LoadRecord {
            target_stiffness: lane(load.target.to_array(), load.stiffness),
            anchor_damping: lane(load.local_anchor.to_array(), load.damping),
            force: lane(load.force.to_array(), 0.0),
            torque: lane(load.torque.to_array(), 0.0),
        };
        self.write_slot(&self.loads, slot, &record);
        Ok(())
    }

    /// Place a solid and prescribe its motion from there on.
    pub fn set_solid(&mut self, index: usize, solid: GrainSolid) -> Result<(), Error> {
        let record = pack_solid(&solid)?;
        *self.solids.get_mut(index).ok_or(Error::InvalidInput("no such solid"))? = solid;
        self.write_slot(&self.solid_buffer, index as u32, &record);
        Ok(())
    }

    /// Queue fixed steps.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        for _ in 0..steps {
            self.encode_step(&mut commands);
        }
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Cover `settings.dt` once. After a rejection, the rest of the interval
    /// continues in steps of half the size, up to `2^levels` smaller. Waits for
    /// the GPU. If even those steps are rejected, the accepted ones stay and the
    /// world is frozen.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, Error> {
        if levels > 16 {
            return Err(Error::InvalidInput("at most 16 grain subdivisions"));
        }
        let mut report = StepReport { attempts: 0, subdivision_level: 0, restarts: self.restarts };
        let mut rest = 1;
        let [_, mut completed, ..] = self.read_status()?;
        loop {
            report.attempts += 1;
            self.write_params(self.settings.dt / (1u32 << report.subdivision_level) as f32);
            self.advance(rest)?;
            let [fault, now, ..] = self.read_status()?;
            rest -= now.wrapping_sub(completed);
            completed = now;
            if fault == 0 || report.subdivision_level == levels {
                if fault != 0 {
                    self.restarts += 1;
                }
                break;
            }
            self.restarts += 1;
            report.subdivision_level += 1;
            rest *= 2;
            self.resume();
        }
        self.write_params(self.settings.dt);
        report.restarts = self.restarts;
        Ok(report)
    }

    /// Continue from the last accepted step after a rejection.
    pub fn resume(&mut self) {
        self.context.queue.write_buffer(&self.status, 0, &[0; 4]);
    }

    /// Change the size of later steps.
    pub fn set_dt(&mut self, dt: f32) -> Result<(), Error> {
        let settings = GrainSettings { dt, ..self.settings };
        settings.validate()?;
        self.settings = settings;
        self.write_params(dt);
        Ok(())
    }

    fn encode_step(&self, commands: &mut wgpu::CommandEncoder) {
        let mut pass = commands.begin_compute_pass(&Default::default());
        let pipelines = self.context.grains();
        let [capacity, solids, cells, _] = self.params.counts;
        pass.set_bind_group(0, &self.bindings[0], &[]);
        pass.set_bind_group(1, &self.bindings[1], &[0]);
        let run = |pass: &mut wgpu::ComputePass<'_>, pipeline, items: u32| {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(items.max(1).div_ceil(WORKGROUP_SIZE), 1, 1);
        };
        let scan = |pass: &mut wgpu::ComputePass<'_>, scans: &[ScanPass]| {
            for scan in scans {
                pass.set_bind_group(1, &self.bindings[1], &[scan.slot * self.batch_stride]);
                run(
                    pass,
                    if scan.up { &pipelines.scan_up } else { &pipelines.scan_down },
                    scan.runs,
                );
            }
        };
        let build_cells = |pass: &mut wgpu::ComputePass<'_>| {
            run(pass, &pipelines.clear_cells, cells + 1);
            run(pass, &pipelines.count_cells, capacity);
            scan(pass, &self.cell_scan);
            run(pass, &pipelines.fill_cells, capacity);
        };
        run(&mut pass, &pipelines.begin, capacity.max(solids));
        build_cells(&mut pass);
        run(&mut pass, &pipelines.count_contacts, capacity);
        // Only the GPU knows which half holds the new counts. It skips the other.
        for scans in &self.range_scans {
            scan(&mut pass, scans);
        }
        run(&mut pass, &pipelines.kick, capacity);
        if solids > 0 {
            run(&mut pass, &pipelines.kick_solids, solids);
        }
        run(&mut pass, &pipelines.drift, capacity);
        build_cells(&mut pass);
        run(&mut pass, &pipelines.check, capacity);
        run(&mut pass, &pipelines.commit, capacity.max(solids));
        run(&mut pass, &pipelines.accept, 1);
    }

    fn read_status(&self) -> Result<[u32; STATUS_WORDS], Error> {
        let device = &self.context.device;
        let size = 4 * STATUS_WORDS as u64;
        let staging =
            allocate(device, "Fidgets grain status", size, Usage::MAP_READ | Usage::COPY_DST);
        let mut commands = device.create_command_encoder(&Default::default());
        commands.copy_buffer_to_buffer(&self.status, 0, &staging, 0, size);
        readback(&self.context, commands, &staging, size, bytemuck::pod_read_unaligned)
    }

    /// Four vec4 lanes per slot: position, velocity, angular velocity and
    /// rotation. Working copies follow the accepted states.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.states
    }

    /// Read the accepted state. Contacts are read only if `contacts` is set.
    pub fn snapshot(&mut self, contacts: bool) -> Result<GrainSnapshot, Error> {
        let status = self.read_status()?;
        let [fault, completed_steps, half, contact_count, _, retained_histories, overlap, _] =
            status;
        let device = &self.context.device;
        let [capacity, solids, cells, directed] = self.params.counts;
        let used = self.grains.len() as u64;
        let state_bytes = used * STATE_BYTES;
        let reaction_bytes = self.reactions.size();
        let range_bytes = 4 * used;
        let mut size = state_bytes + reaction_bytes + range_bytes;
        let read = |size| {
            allocate(device, "Fidgets grain snapshot", size, Usage::MAP_READ | Usage::COPY_DST)
        };
        let staging = read(size);
        let mut commands = device.create_command_encoder(&Default::default());
        if used > 0 {
            commands.copy_buffer_to_buffer(&self.states, 0, &staging, 0, state_bytes);
            let ranges = 4 * u64::from(cells + 1 + (1 + half) * capacity);
            let to = state_bytes + reaction_bytes;
            commands.copy_buffer_to_buffer(&self.index, ranges, &staging, to, range_bytes);
        }
        commands.copy_buffer_to_buffer(&self.reactions, 0, &staging, state_bytes, reaction_bytes);
        let scale = self.params.radii[3];
        let (grains, reactions, elastic_energy, ends) =
            readback(&self.context, commands, &staging, size, |bytes| {
                let (states, rest) = bytes.split_at(state_bytes as usize);
                let (reactions, ranges) = rest.split_at(reaction_bytes as usize);
                let states: Vec<StateRecord> = states
                    .chunks_exact(STATE_BYTES as usize)
                    .map(bytemuck::pod_read_unaligned)
                    .collect();
                let grains: Vec<_> = self
                    .grains
                    .iter()
                    .map(|(slot, desc)| (self.id(slot), unpack_state(&states[slot as usize], desc)))
                    .collect();
                let words: Vec<u32> =
                    reactions.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect();
                let (solid_words, energy) = words.split_at(24 * solids as usize);
                let reactions: Vec<_> = solid_words[16 * solids as usize..]
                    .chunks_exact(8)
                    .map(|row| {
                        let at = |i: usize| f32::from_bits(row[i]);
                        GrainReaction {
                            impulse: Vec3::new(at(0), at(1), at(2)),
                            angular_impulse: Vec3::new(at(3), at(4), at(5)),
                        }
                    })
                    .collect();
                let energy = (u64::from(energy[1]) << 32 | u64::from(energy[0])) as i64;
                let energy = (energy as f64 / 2f64.powi(32) / f64::from(scale)) as f32;
                let ends: Vec<u32> =
                    ranges.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect();
                (grains, reactions, energy, ends)
            })?;
        let count = ends.last().copied().unwrap_or(0).min(directed);
        let mut samples = Vec::new();
        if contacts && count > 0 && completed_steps > 0 {
            size = u64::from(count) * CONTACT_BYTES as u64;
            let staging = read(size);
            let mut commands = device.create_command_encoder(&Default::default());
            let from = u64::from(half) * u64::from(directed) * CONTACT_BYTES as u64;
            commands.copy_buffer_to_buffer(&self.contacts, from, &staging, 0, size);
            let records: Vec<ContactRecord> =
                readback(&self.context, commands, &staging, size, |bytes| {
                    bytes.chunks_exact(CONTACT_BYTES).map(bytemuck::pod_read_unaligned).collect()
                })?;
            let mut start = 0;
            for (slot, &end) in (0..).zip(&ends) {
                for record in &records[start as usize..end.min(count) as usize] {
                    let [other, generation, own, _] = record.key;
                    let id = |slot, generation| GrainId { world: self.world, slot, generation };
                    let vector = |lane| Vec3::from(xyz(lane));
                    samples.push(GrainContactSample {
                        grain: id(slot, own),
                        partner: if other >> 31 == 1 {
                            GrainPartner::Solid(other & !(1 << 31))
                        } else {
                            GrainPartner::Grain(id(other, generation))
                        },
                        point: vector(record.point),
                        normal: vector(record.normal),
                        overlap: record.point[3],
                        impulse: vector(record.impulse),
                        displacement: vector(record.displacement),
                    });
                }
                start = end.min(count);
            }
        }
        Ok(GrainSnapshot {
            grains,
            contacts: samples,
            reactions,
            contact_count,
            retained_histories,
            elastic_energy,
            maximum_overlap: f32::from_bits(overlap),
            status: if fault == 0 { WorldStatus::Ready } else { WorldStatus::Rejected },
            failure: failure(fault),
            completed_steps,
        })
    }
}

/// The most fundamental reason of a fault word.
fn failure(fault: u32) -> Option<StepFailure> {
    [
        StepFailure::Nonfinite,
        StepFailure::CollisionSearch,
        StepFailure::AngularPrediction,
        StepFailure::GrainStability,
    ]
    .into_iter()
    .zip(0..)
    .find_map(|(reason, bit)| (fault >> bit & 1 == 1).then_some(reason))
}

fn pack_state(state: &GrainState) -> StateRecord {
    StateRecord {
        position: lane(state.position.to_array(), 0.0),
        velocity: lane(state.velocity.to_array(), 0.0),
        spin: lane(state.angular_velocity.to_array(), 0.0),
        rotation: state.rotation.to_array(),
    }
}

fn unpack_state(record: &StateRecord, desc: &GrainDesc) -> GrainState {
    GrainState {
        position: xyz(record.position).into(),
        velocity: xyz(record.velocity).into(),
        angular_velocity: xyz(record.spin).into(),
        rotation: Quat::from_array(record.rotation),
        ..desc.state().expect("live grains are valid")
    }
}

fn pack_solid(solid: &GrainSolid) -> Result<SolidRecord, Error> {
    let small = |v: Vec3| v.to_array().iter().all(|x| x.abs() <= 1.0e6);
    let size = if solid.shape == Shape::Sphere { Vec3::splat(solid.size.x) } else { solid.size };
    if ![solid.position, solid.velocity, solid.angular_velocity].into_iter().all(small)
        || !size.to_array().iter().all(|x| (1.0e-6..=1.0e6).contains(x))
        || !(0.999..=1.001).contains(&solid.rotation.length_squared())
        || !(0.0..=10.0).contains(&solid.friction)
    {
        return Err(Error::InvalidInput("invalid grain solid"));
    }
    let half = size * 0.5;
    let sphere = solid.shape == Shape::Sphere;
    let radius = if sphere { half.x } else { half.length() };
    let CollisionFilter { category, mask, group } = solid.filter;
    Ok(SolidRecord {
        position_shape: lane(solid.position.to_array(), if sphere { 1.0 } else { 0.0 }),
        half_radius: lane(half.to_array(), radius),
        rotation: solid.rotation.normalize().to_array(),
        velocity_mass: lane(solid.velocity.to_array(), 0.0),
        spin_friction: lane(solid.angular_velocity.to_array(), solid.friction),
        inertia: [0.0; 4],
        filter: [category, mask, group as u32, 1],
    })
}
