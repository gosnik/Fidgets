//! GPU grains with friction and contact history (DEM).

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{GrainDesc, GrainId, GrainLimits, GrainState, Quat, Slots, StepFailure, Vec3},
    kernel::{
        dispatch, fixed_scale, read_ranges, step_within, unpack_records, Kernels, Scans,
        Subdivided,
    },
    robot::{allocate, upload},
    solid::{pack_solids, unpack_fixed, unpack_reactions, SolidRecord, SUM_WORDS, TOTAL_WORDS},
    world::{lane, xyz},
    Error, GpuContext, Solid, SolidReaction, StepError, StepReport, WorldStatus,
};

const MAX_SOLIDS: usize = 4096;
const CONTACT_BYTES: u64 = size_of::<ContactRecord>() as u64;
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
    /// Triangle of a coupled soft body. `CoupledWorld::surface_owner` tells which.
    Surface(u32),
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

#[derive(Clone, Debug, PartialEq)]
pub struct GrainSnapshot {
    pub grains: Vec<(GrainId, GrainState)>,
    /// Ordered by grain. Two touching grains each report the contact.
    pub contacts: Vec<GrainContactSample>,
    /// One per solid.
    pub reactions: Vec<SolidReaction>,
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
    kernels: Kernels,
    begin: wgpu::ComputePipeline,
    clear_cells: wgpu::ComputePipeline,
    count_cells: wgpu::ComputePipeline,
    near_solids: wgpu::ComputePipeline,
    fill_cells: wgpu::ComputePipeline,
    scan_up: wgpu::ComputePipeline,
    scan_down: wgpu::ComputePipeline,
    count_contacts: wgpu::ComputePipeline,
    kick: wgpu::ComputePipeline,
    drift: wgpu::ComputePipeline,
    check: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    accept: wgpu::ComputePipeline,
}

impl GrainPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let source = concat!(
            include_str!("fixed.wgsl"),
            include_str!("solid.wgsl"),
            include_str!("scan.wgsl"),
            include_str!("triangle.wgsl"),
            include_str!("grains.wgsl"),
        );
        let read_only = [true, false, false, false, false, false, true, false];
        let kernels = Kernels::new(device, "Fidgets grains", source, &read_only, true);
        let pipeline = |entry| kernels.pipeline(device, entry);
        Self {
            begin: pipeline("grain_begin"),
            clear_cells: pipeline("grain_clear_cells"),
            count_cells: pipeline("grain_count_cells"),
            near_solids: pipeline("grain_near_solids"),
            fill_cells: pipeline("grain_fill_cells"),
            scan_up: pipeline("scan_up"),
            scan_down: pipeline("scan_down"),
            count_contacts: pipeline("grain_count_contacts"),
            kick: pipeline("grain_kick"),
            drift: pipeline("grain_move"),
            check: pipeline("grain_check"),
            commit: pipeline("grain_commit"),
            accept: pipeline("grain_accept"),
            kernels,
        }
    }
}

/// Compliant grains in GPU storage, with boxes and spheres around them. A step
/// that breaks a stability limit is rejected as a whole and freezes the world
/// until [`resume`](Self::resume).
pub struct GrainWorld {
    context: GpuContext,
    settings: GrainSettings,
    params: Params,
    grains: Slots<GrainDesc>,
    solids: Vec<Solid>,
    world: u32,
    pub(crate) records: wgpu::Buffer,
    pub(crate) states: wgpu::Buffer,
    index: wgpu::Buffer,
    contacts: wgpu::Buffer,
    pub(crate) solid_buffer: wgpu::Buffer,
    pub(crate) reactions: wgpu::Buffer,
    loads: wgpu::Buffer,
    pub(crate) status: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    /// Over the cells, then over each half of the contact ranges.
    scans: Scans,
    /// Rejected attempts of [`step`](Self::step).
    restarts: u32,
    /// Of a step that `step` broke off.
    rest: Option<u32>,
}

impl GrainWorld {
    /// Reserve room for `settings.limits.grains` grains.
    pub fn new(
        context: &GpuContext,
        settings: GrainSettings,
        solids: &[Solid],
    ) -> Result<Self, Error> {
        let mut world = Self::surrounded(context, settings, pack_solids(solids)?, solids.len(), None)?;
        world.solids = solids.to_vec();
        Ok(world)
    }

    /// Reserve room for grains among `count` solids. A coupled world updates
    /// those in work itself, and so it does with triangles after them.
    pub(crate) fn surrounded(
        context: &GpuContext,
        settings: GrainSettings,
        solid_records: Vec<SolidRecord>,
        count: usize,
        coupled: Option<[u32; 2]>,
    ) -> Result<Self, Error> {
        settings.validate()?;
        let limits = settings.limits;
        let capacity = limits.grains;
        let [triangles, surface_nodes] = coupled.unwrap_or_default();
        let around = count as u64 + u64::from(triangles);
        if count > MAX_SOLIDS || around * u64::from(capacity) > u64::from(limits.boundary_visits) {
            return Err(Error::InvalidInput("too many solids for the grain boundary limit"));
        }
        let solids = count;
        let device = &context.device;
        let device_limits = device.limits();
        // Each contact counts for both of its grains.
        let directed = 2 * limits.contacts;
        let cells = (2 * capacity).next_power_of_two().max(64);
        let contact_bytes = 2 * u64::from(directed) * CONTACT_BYTES;
        let largest = contact_bytes.max(2 * STATE_BYTES * u64::from(capacity));
        if device_limits.max_storage_buffers_per_shader_stage < 8
            || device_limits.max_uniform_buffers_per_shader_stage < 2
            || largest > device_limits.max_buffer_size
            || largest > u64::from(device_limits.max_storage_buffer_binding_size)
        {
            return Err(Error::DeviceLimits);
        }
        let ranges = cells + 1 + capacity;
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let buffer = |label, size| allocate(device, label, size, storage);
        let count = u64::from(capacity);
        let records = buffer("Fidgets grain records", count * size_of::<GrainRecord>() as u64);
        let states = buffer("Fidgets grain states", 2 * count * STATE_BYTES);
        let near = 7 + solids as u32;
        let index = buffer("Fidgets grain index", 4 * u64::from(ranges + 2 * capacity + near));
        let contacts = buffer("Fidgets grain contacts", contact_bytes);
        let solid_buffer = upload(device, "Fidgets grain solids", &solid_records, storage);
        let reactions = buffer(
            "Fidgets grain reactions",
            4 * ((SUM_WORDS + TOTAL_WORDS) * solids as u64 + 2 + 10 * u64::from(surface_nodes)),
        );
        let loads = buffer("Fidgets grain loads", count * size_of::<LoadRecord>() as u64);
        let status = buffer("Fidgets grain status", 4 * STATUS_WORDS as u64);
        let params = Params {
            counts: [capacity, solids as u32, cells, directed],
            more: [limits.neighbors, triangles, surface_nodes, u32::from(coupled.is_some())],
            ..Params::zeroed()
        };
        let uniform =
            upload(device, "Fidgets grain settings", &[params], Usage::UNIFORM | Usage::COPY_DST);
        let kernels = &context.grains().kernels;
        let bindings = kernels.bind(
            device,
            &[
                &records,
                &states,
                &index,
                &contacts,
                &solid_buffer,
                &reactions,
                &loads,
                &status,
                &uniform,
            ],
        );
        let scans = Scans::new(
            device,
            kernels,
            &[[0, cells + 1, 0], [ranges, capacity, 1]],
        );
        let mut world = Self {
            context: context.clone(),
            settings,
            params,
            grains: Slots::default(),
            solids: Vec::new(),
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
            bindings,
            scans,
            restarts: 0,
            rest: None,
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
            // Nothing limits the motion around no grains.
            radii = [1.0e30, 1.0];
        }
        // Fixed-point sums leave room for many contacts at the overlap limit.
        let depth = limits.overlap * radii[1];
        self.params.gravity_dt = lane(settings.gravity, dt);
        self.params.limits =
            [limits.stability, limits.overlap, limits.travel, (-settings.damping * dt).exp()];
        self.params.radii = [
            radii[0],
            radii[1],
            fixed_scale(stiffest * depth * dt, 1024.0),
            fixed_scale(stiffest * depth * depth, 1024.0),
        ];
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
    pub fn set_solid(&mut self, index: usize, solid: Solid) -> Result<(), Error> {
        let record = solid.pack()?;
        *self.solids.get_mut(index).ok_or(Error::InvalidInput("no such solid"))? = solid;
        self.write_slot(&self.solid_buffer, index as u32, &record);
        Ok(())
    }

    /// Queue fixed steps.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.rest = None;
        self.queue(steps)
    }

    fn queue(&mut self, steps: u32) -> Result<(), Error> {
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        for _ in 0..steps {
            self.encode_step(&mut commands);
        }
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Cover `settings.dt` once. After a rejection, the rest of the interval
    /// continues in steps of half the size, up to `2^levels` smaller. Waits for
    /// the GPU. If even those steps are rejected, this returns
    /// [`StepError::Rejected`] and keeps the accepted ones. The next call tries
    /// the rest of the interval again, with or without `resume`, while
    /// `advance` gives it up.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, StepError> {
        step_within(self, self.settings.dt, f32::INFINITY, levels)
    }

    /// Continue from the last accepted step after a rejection.
    pub fn resume(&mut self) {
        self.clear_fault(0);
    }

    /// Change the size of later steps.
    pub fn set_dt(&mut self, dt: f32) -> Result<(), Error> {
        let settings = GrainSettings { dt, ..self.settings };
        settings.validate()?;
        self.settings = settings;
        self.rest = None;
        self.write_params(dt);
        Ok(())
    }

    pub(crate) fn capacity(&self) -> u32 {
        self.params.counts[0]
    }

    /// Farthest move of a boundary in one step.
    pub(crate) fn boundary_travel(&self) -> f32 {
        self.params.limits[2] * self.params.radii[0]
    }

    /// Scale of fixed-point impulses.
    pub(crate) fn impulse_scale(&self) -> f32 {
        self.params.radii[2]
    }

    fn encode_step(&self, commands: &mut wgpu::CommandEncoder) {
        let mut pass = commands.begin_compute_pass(&Default::default());
        self.begin(&mut pass);
        self.kick(&mut pass);
        self.drift(&mut pass);
        self.commit(&mut pass);
    }

    fn bind(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.bindings, &[]);
        self.scans.bind(pass);
    }

    fn build_cells(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.grains();
        let [capacity, _, cells, _] = self.params.counts;
        dispatch(pass, &pipelines.clear_cells, cells + 1);
        dispatch(pass, &pipelines.count_cells, capacity);
        dispatch(pass, &pipelines.near_solids, self.params.counts[1]);
        self.scans.run(pass, 0, [&pipelines.scan_up, &pipelines.scan_down]);
        dispatch(pass, &pipelines.fill_cells, capacity);
    }

    /// Copy the accepted state to work.
    pub(crate) fn begin(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.bind(pass);
        let [capacity, solids, ..] = self.params.counts;
        let items = capacity.max(solids).max(self.params.more[2]);
        dispatch(pass, &self.context.grains().begin, items);
    }

    /// Find the contacts and apply their impulses to the grains.
    pub(crate) fn kick(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.grains();
        let scan = [&pipelines.scan_up, &pipelines.scan_down];
        let capacity = self.params.counts[0];
        self.bind(pass);
        self.build_cells(pass);
        dispatch(pass, &pipelines.count_contacts, capacity);
        self.scans.run(pass, 1, scan);
        dispatch(pass, &pipelines.kick, capacity);
    }

    /// Move the grains and check where they are then.
    pub(crate) fn drift(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.grains();
        self.bind(pass);
        dispatch(pass, &pipelines.drift, self.params.counts[0]);
        self.build_cells(pass);
        dispatch(pass, &pipelines.check, self.params.counts[0]);
    }

    pub(crate) fn commit(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.grains();
        let [capacity, solids, ..] = self.params.counts;
        self.bind(pass);
        dispatch(pass, &pipelines.commit, capacity.max(solids));
        dispatch(pass, &pipelines.accept, 1);
    }

    fn read_status(&self) -> Result<[u32; STATUS_WORDS], Error> {
        let range = (&self.status, 0, 4 * STATUS_WORDS as u64);
        read_ranges(&self.context, &[range], |parts| bytemuck::pod_read_unaligned(parts[0]))
    }

    /// Four vec4 lanes per slot: position, velocity, angular velocity and
    /// rotation. Working copies follow the accepted states.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.states
    }

    /// Live grains among the leading states.
    pub(crate) fn unpack_states(&self, bytes: &[u8]) -> Vec<(GrainId, GrainState)> {
        let states: Vec<StateRecord> = unpack_records(bytes);
        self.grains
            .iter()
            .filter_map(|(slot, desc)| {
                let state = states.get(slot as usize)?;
                Some((self.id(slot), unpack_state(state, desc)))
            })
            .collect()
    }

    /// Read the accepted state. Contacts are read only if `contacts` is set.
    pub fn snapshot(&mut self, contacts: bool) -> Result<GrainSnapshot, Error> {
        let status = self.read_status()?;
        let [fault, completed_steps, half, contact_count, _, retained_histories, overlap, _] =
            status;
        let [capacity, solids, cells, directed] = self.params.counts;
        let used = self.grains.len() as u64;
        let ranges = [
            (&self.states, 0, used * STATE_BYTES),
            (&self.reactions, 0, self.reactions.size()),
            (&self.index, 4 * u64::from(cells + 1 + (1 + half) * capacity), 4 * used),
        ];
        let (grains, reactions, elastic_energy, ends) =
            read_ranges(&self.context, &ranges, |parts| {
                let grains = self.unpack_states(parts[0]);
                let words: Vec<u32> = unpack_records(parts[1]);
                let solids = solids as usize;
                let totals = SUM_WORDS as usize * solids;
                let energy = totals + TOTAL_WORDS as usize * solids;
                (
                    grains,
                    unpack_reactions(&words[totals..energy]),
                    unpack_fixed([words[energy], words[energy + 1]], self.params.radii[3]) as f32,
                    unpack_records::<u32>(parts[2]),
                )
            })?;
        let count = ends.last().copied().unwrap_or(0).min(directed);
        let mut samples = Vec::new();
        if contacts && count > 0 && completed_steps > 0 {
            let from = u64::from(half) * u64::from(directed) * CONTACT_BYTES;
            let range = (&self.contacts, from, u64::from(count) * CONTACT_BYTES);
            let records: Vec<ContactRecord> =
                read_ranges(&self.context, &[range], |parts| unpack_records(parts[0]))?;
            let mut start = 0;
            for (slot, &end) in (0..).zip(&ends) {
                for record in &records[start as usize..end.min(count) as usize] {
                    let [other, generation, own, _] = record.key;
                    let id = |slot, generation| GrainId { world: self.world, slot, generation };
                    let vector = |lane| Vec3::from(xyz(lane));
                    samples.push(GrainContactSample {
                        grain: id(slot, own),
                        partner: match other >> 30 {
                            0 => GrainPartner::Grain(id(other, generation)),
                            1 => GrainPartner::Surface(other & !(3 << 30)),
                            _ => GrainPartner::Solid(other & !(3 << 30)),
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

impl Subdivided for GrainWorld {
    fn use_step(&mut self, dt: f32) {
        self.write_params(dt);
    }

    fn queue_steps(&mut self, steps: u32) -> Result<(), Error> {
        self.queue(steps)
    }

    fn progress(&self) -> Result<[u32; 2], Error> {
        let [fault, completed, ..] = self.read_status()?;
        Ok([fault, completed])
    }

    fn clear_fault(&mut self, _: u32) {
        self.context.queue.write_buffer(&self.status, 0, &[0; 4]);
    }

    fn restarts(&mut self) -> &mut u32 {
        &mut self.restarts
    }

    fn rest(&mut self) -> &mut Option<u32> {
        &mut self.rest
    }

    fn reason(&self, fault: u32) -> StepFailure {
        failure(fault).unwrap_or(StepFailure::Nonfinite)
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
