//! GPU material points on a grid (MPM), such as slime.

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{mpm_timestep_limit, Mat3, MpmGrid, MpmMaterial, MpmPoint, StepFailure, Vec3},
    kernel::{
        dispatch, fixed_scale, read_ranges, step_within, unpack_records, Kernels, Subdivided,
    },
    robot::{allocate, upload},
    solid::{pack_solids, unpack_fixed, unpack_reactions, SUM_WORDS, TOTAL_WORDS},
    world::{lane, xyz},
    Error, GpuContext, Solid, SolidReaction, StepError, StepReport, WorldStatus,
};

const MAX_SOLIDS: usize = 256;
const POINT_BYTES: u64 = size_of::<PointRecord>() as u64;
const STATUS_WORDS: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialSettings {
    pub dt: f32,
    pub acceleration: [f32; 3],
    /// Velocity decay rate in 1/s.
    pub damping: f32,
}

impl Default for MaterialSettings {
    fn default() -> Self {
        Self { dt: 1.0 / 480.0, acceleration: [0.0, 0.0, -4.0], damping: 0.0 }
    }
}

/// Pulls one point like a critically damped spring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialTarget {
    pub position: Vec3,
    /// In rad/s.
    pub frequency: f32,
    pub max_acceleration: f32,
}

impl MaterialTarget {
    /// As soft as the target of a pointer.
    pub fn new(position: Vec3) -> Self {
        Self { position, frequency: 8.0, max_acceleration: 10.0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaterialSnapshot {
    pub points: Vec<MpmPoint>,
    /// One per solid.
    pub reactions: Vec<SolidReaction>,
    /// Pairs of a grid node and a solid in the last attempted step.
    pub contact_count: u32,
    /// Energy that contacts took in the last attempted step.
    pub dissipation: f32,
    /// Work of moving solids in the last attempted step.
    pub boundary_work: f32,
    pub status: WorldStatus,
    /// Why the last step was rejected.
    pub failure: Option<StepFailure>,
    pub completed_steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PointRecord {
    position_mass: [f32; 4],
    velocity_rest: [f32; 4],
    affine: [[f32; 4]; 3],
    strain: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TargetRecord {
    position_frequency: [f32; 4],
    limit: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    origin_spacing: [f32; 4],
    size: [u32; 4],
    acceleration_dt: [f32; 4],
    scales: [f32; 4],
    limits: [f32; 4],
    counts: [u32; 4],
}

impl PointRecord {
    pub(crate) fn pack(p: &MpmPoint) -> Self {
        let columns = |m: &Mat3, [a, b, c]: [f32; 3]| {
            [(0, a), (1, b), (2, c)].map(|(i, w)| lane(m.column(i).to_array(), w))
        };
        let m = &p.material;
        Self {
            position_mass: lane(p.position.to_array(), p.mass),
            velocity_rest: lane(p.velocity.to_array(), p.rest_volume),
            affine: columns(&p.affine, [p.volume_ratio, m.shear_modulus, m.lame_lambda]),
            strain: columns(&p.strain, [m.relaxation_rate, 0.0, 0.0]),
        }
    }

    fn unpack(&self) -> MpmPoint {
        // Rows of the transpose are columns.
        let matrix = |m: &[[f32; 4]; 3]| Mat3(m.map(|column| xyz(column).into())).transpose();
        let [ratio, shear_modulus, lame_lambda] = self.affine.map(|column| column[3]);
        MpmPoint {
            position: xyz(self.position_mass).into(),
            velocity: xyz(self.velocity_rest).into(),
            affine: matrix(&self.affine),
            strain: matrix(&self.strain),
            mass: self.position_mass[3],
            rest_volume: self.velocity_rest[3],
            volume_ratio: ratio,
            material: MpmMaterial {
                shear_modulus,
                lame_lambda,
                relaxation_rate: self.strain[0][3],
            },
        }
    }
}

pub(crate) fn unpack_points(bytes: &[u8]) -> Vec<MpmPoint> {
    unpack_records(bytes).iter().map(PointRecord::unpack).collect()
}

pub(crate) struct MaterialPipelines {
    kernels: Kernels,
    begin: wgpu::ComputePipeline,
    to_grid: wgpu::ComputePipeline,
    update_grid: wgpu::ComputePipeline,
    to_points: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
    accept: wgpu::ComputePipeline,
}

impl MaterialPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let source = concat!(
            include_str!("fixed.wgsl"),
            include_str!("solid.wgsl"),
            include_str!("material.wgsl")
        );
        let read_only = [false, true, false, false, false, false, false];
        let kernels = Kernels::new(device, "Fidgets material", source, &read_only, false);
        let pipeline = |entry| kernels.pipeline(device, entry);
        Self {
            begin: pipeline("material_begin"),
            to_grid: pipeline("material_to_grid"),
            update_grid: pipeline("material_update_grid"),
            to_points: pipeline("material_to_points"),
            commit: pipeline("material_commit"),
            accept: pipeline("material_accept"),
            kernels,
        }
    }
}

/// A body of material points in GPU storage, with boxes and spheres around it.
/// A step that breaks a stability limit is rejected as a whole and freezes the
/// world until [`resume`](Self::resume).
pub struct MaterialWorld {
    context: GpuContext,
    settings: MaterialSettings,
    grid: MpmGrid,
    params: Params,
    initial: Vec<PointRecord>,
    timestep_limit: f32,
    heaviest: f32,
    points: wgpu::Buffer,
    targets: wgpu::Buffer,
    solids: wgpu::Buffer,
    reactions: wgpu::Buffer,
    pub(crate) status: wgpu::Buffer,
    /// Velocity and mass of the grid nodes.
    pub(crate) nodes: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    restarts: u32,
    /// Of a step that `step` broke off.
    rest: Option<u32>,
}

impl MaterialWorld {
    pub fn new(
        context: &GpuContext,
        settings: MaterialSettings,
        grid: MpmGrid,
        points: &[MpmPoint],
        solids: &[Solid],
    ) -> Result<Self, Error> {
        // Also checks the points.
        let limit = mpm_timestep_limit(grid, points)?;
        if solids.len() > MAX_SOLIDS {
            return Err(Error::InvalidInput("too many solids around the material"));
        }
        let nodes = grid.node_count();
        let mut records: Vec<_> = points.iter().map(PointRecord::pack).collect();
        let initial = records.clone();
        records.extend_from_within(..);
        if records.is_empty() {
            records.push(PointRecord::zeroed());
        }
        let device = &context.device;
        let limits = device.limits();
        let largest = (32 * u64::from(nodes)).max(records.len() as u64 * POINT_BYTES);
        if limits.max_storage_buffers_per_shader_stage < 7
            || largest > limits.max_buffer_size
            || largest > u64::from(limits.max_storage_buffer_binding_size)
        {
            return Err(Error::DeviceLimits);
        }
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let buffer = |label, size| allocate(device, label, size, storage);
        let [x, y, z] = grid.size;
        let count = points.len() as u32;
        let params = Params {
            origin_spacing: lane(grid.origin.to_array(), grid.spacing),
            size: [x, y, z, count],
            counts: [solids.len() as u32, nodes, 0, 0],
            ..Params::zeroed()
        };
        let points_buffer = upload(device, "Fidgets material points", &records, storage);
        let targets = buffer(
            "Fidgets material targets",
            u64::from(count.max(1)) * size_of::<TargetRecord>() as u64,
        );
        let sums = buffer("Fidgets material sums", 32 * u64::from(nodes));
        let nodes_buffer = buffer("Fidgets material grid", 16 * u64::from(nodes));
        let solid_buffer =
            upload(device, "Fidgets material solids", &pack_solids(solids)?, storage);
        let reactions = buffer(
            "Fidgets material reactions",
            4 * ((SUM_WORDS + TOTAL_WORDS) * solids.len() as u64 + 4),
        );
        let status = buffer("Fidgets material status", 4 * STATUS_WORDS);
        let uniform = upload(
            device,
            "Fidgets material settings",
            &[params],
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let bindings = context.material().kernels.bind(
            device,
            &[
                &points_buffer,
                &targets,
                &sums,
                &nodes_buffer,
                &solid_buffer,
                &reactions,
                &status,
                &uniform,
            ],
        );
        let mut world = Self {
            context: context.clone(),
            settings,
            grid,
            params,
            initial,
            timestep_limit: limit,
            heaviest: points.iter().fold(1.0e-30, |mass, point| point.mass.max(mass)),
            points: points_buffer,
            targets,
            solids: solid_buffer,
            reactions,
            status,
            nodes: nodes_buffer,
            uniform,
            bindings,
            restarts: 0,
            rest: None,
        };
        world.set_settings(settings)?;
        Ok(world)
    }

    pub fn settings(&self) -> MaterialSettings {
        self.settings
    }

    pub fn grid(&self) -> &MpmGrid {
        &self.grid
    }

    /// Longest stable step, a quarter of the elastic wave's cell crossing.
    pub fn timestep_limit(&self) -> f32 {
        self.timestep_limit
    }

    /// Change the settings of later steps. `advance` needs a step within
    /// [`timestep_limit`](Self::timestep_limit), while [`step`](Self::step)
    /// divides longer ones.
    pub fn set_settings(&mut self, settings: MaterialSettings) -> Result<(), Error> {
        if !(settings.dt > 0.0 && settings.dt <= 1.0)
            || !settings.acceleration.iter().all(|x| x.abs() <= 1.0e6)
            || !(0.0..=1.0e6).contains(&settings.damping)
        {
            return Err(Error::InvalidInput("invalid material settings"));
        }
        self.settings = settings;
        self.write_params(settings.dt);
        Ok(())
    }

    fn write_params(&mut self, dt: f32) {
        let settings = &self.settings;
        let mass = self.heaviest;
        // No point may cross more than a fraction of a cell in one step.
        let speed = self.grid.spacing / dt;
        self.params.acceleration_dt = lane(settings.acceleration, dt);
        self.params.limits = [(-settings.damping * dt).exp(), 0.0, 0.0, 0.0];
        self.params.scales = [
            fixed_scale(mass, 16384.0),
            fixed_scale(mass * speed, 16384.0),
            fixed_scale(mass * speed, 1024.0),
            fixed_scale(mass * speed * speed, 1024.0),
        ];
        self.context.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    /// Pull a point toward a position from the next step on, or let it go.
    pub fn set_target(
        &mut self,
        point: usize,
        target: Option<MaterialTarget>,
    ) -> Result<(), Error> {
        let record = match target {
            Some(MaterialTarget { position, frequency, max_acceleration }) => {
                if !(position.is_finite() && position.abs().max_element() <= 1.0e6)
                    || !(frequency > 0.0 && frequency <= 1.0e4)
                    || !(max_acceleration > 0.0 && max_acceleration <= 1.0e6)
                {
                    return Err(Error::InvalidInput("invalid material target"));
                }
                TargetRecord {
                    position_frequency: lane(position.to_array(), frequency),
                    limit: [max_acceleration, 0.0, 0.0, 0.0],
                }
            }
            None => TargetRecord::zeroed(),
        };
        if point >= self.initial.len() {
            return Err(Error::InvalidInput("no such material point"));
        }
        let offset = (point * size_of::<TargetRecord>()) as u64;
        self.context.queue.write_buffer(&self.targets, offset, bytemuck::bytes_of(&record));
        Ok(())
    }

    /// Place a solid and prescribe its motion from there on.
    pub fn set_solid(&mut self, index: usize, solid: Solid) -> Result<(), Error> {
        if index >= self.params.counts[0] as usize {
            return Err(Error::InvalidInput("no such solid"));
        }
        let record = solid.pack()?;
        let offset = (index * size_of_val(&record)) as u64;
        self.context.queue.write_buffer(&self.solids, offset, bytemuck::bytes_of(&record));
        Ok(())
    }

    /// Queue fixed steps.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        self.rest = None;
        self.queue(steps)
    }

    fn queue(&mut self, steps: u32) -> Result<(), Error> {
        let dt = self.params.acceleration_dt[3];
        if dt > self.timestep_limit {
            return Err(Error::InvalidInput("timestep exceeds the material's stability bound"));
        }
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            for _ in 0..steps {
                self.to_grid(&mut pass);
                self.to_points(&mut pass);
                self.commit(&mut pass);
            }
        }
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Move the material to its grid, with gravity and its own solids.
    pub(crate) fn to_grid(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.material();
        let [solids, nodes, ..] = self.params.counts;
        pass.set_bind_group(0, &self.bindings, &[]);
        dispatch(pass, &pipelines.begin, nodes.max(solids));
        dispatch(pass, &pipelines.to_grid, self.initial.len() as u32);
        dispatch(pass, &pipelines.update_grid, nodes);
    }

    pub(crate) fn to_points(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.bindings, &[]);
        dispatch(pass, &self.context.material().to_points, self.initial.len() as u32);
    }

    pub(crate) fn commit(&self, pass: &mut wgpu::ComputePass<'_>) {
        let pipelines = self.context.material();
        pass.set_bind_group(0, &self.bindings, &[]);
        dispatch(pass, &pipelines.commit, (self.initial.len() as u32).max(self.params.counts[0]));
        dispatch(pass, &pipelines.accept, 1);
    }

    /// Scale of fixed-point momenta.
    pub(crate) fn impulse_scale(&self) -> f32 {
        self.params.scales[2]
    }

    /// Cover `settings.dt` once. After a rejection, the rest of the interval
    /// continues in steps of half the size, up to `2^levels` smaller. Waits for
    /// the GPU. If even those steps are rejected, this returns
    /// [`StepError::Rejected`] and keeps the accepted ones. The next call tries
    /// the rest of the interval again, with or without `resume`, while
    /// `advance` gives it up.
    pub fn step(&mut self, levels: u32) -> Result<StepReport, StepError> {
        step_within(self, self.settings.dt, self.timestep_limit, levels)
    }

    /// Continue from the last accepted step after a rejection.
    pub fn resume(&mut self) {
        self.clear_fault(0);
    }

    /// Restore the initial points. Targets and solids stay as they are.
    pub fn reset(&mut self) {
        let queue = &self.context.queue;
        queue.write_buffer(&self.points, 0, bytemuck::cast_slice(&self.initial));
        queue.write_buffer(&self.status, 0, &[0; 4 * STATUS_WORDS as usize]);
        self.restarts = 0;
        self.rest = None;
    }

    pub(crate) fn context(&self) -> &GpuContext {
        &self.context
    }

    pub(crate) fn largest_volume(&self) -> f32 {
        self.initial.iter().fold(1.0e-30, |volume, point| point.velocity_rest[3].max(volume))
    }

    pub fn point_count(&self) -> usize {
        self.initial.len()
    }

    /// Eight vec4 lanes per point. The first holds position and mass.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.points
    }

    /// The accepted points in front of their working copy.
    pub(crate) fn point_range(&self) -> (&wgpu::Buffer, u64, u64) {
        (&self.points, 0, self.initial.len() as u64 * POINT_BYTES)
    }

    pub fn snapshot(&mut self) -> Result<MaterialSnapshot, Error> {
        let ranges = [
            self.point_range(),
            (&self.reactions, 0, self.reactions.size()),
            (&self.status, 0, 4 * STATUS_WORDS),
        ];
        let solids = self.params.counts[0] as usize;
        let scale = self.params.scales[3];
        read_ranges(&self.context, &ranges, |parts| {
            let points = unpack_points(parts[0]);
            let words: Vec<u32> = unpack_records(parts[1]);
            let totals = SUM_WORDS as usize * solids;
            let energy = totals + TOTAL_WORDS as usize * solids;
            let sum = |at: usize| unpack_fixed([words[at], words[at + 1]], scale) as f32;
            let [fault, completed_steps, contact_count, _]: [u32; 4] =
                bytemuck::pod_read_unaligned(parts[2]);
            MaterialSnapshot {
                points,
                reactions: unpack_reactions(&words[totals..energy]),
                contact_count,
                dissipation: sum(energy),
                boundary_work: sum(energy + 2),
                status: if fault == 0 { WorldStatus::Ready } else { WorldStatus::Rejected },
                failure: (fault != 0).then(|| failure(fault)),
                completed_steps,
            }
        })
    }
}

impl Subdivided for MaterialWorld {
    fn use_step(&mut self, dt: f32) {
        self.write_params(dt);
    }

    fn queue_steps(&mut self, steps: u32) -> Result<(), Error> {
        self.queue(steps)
    }

    fn progress(&self) -> Result<[u32; 2], Error> {
        read_ranges(&self.context, &[(&self.status, 0, 8)], |parts| {
            bytemuck::pod_read_unaligned(parts[0])
        })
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
        failure(fault)
    }
}

/// The most fundamental reason of a fault word that is not zero.
fn failure(fault: u32) -> StepFailure {
    match fault {
        fault if fault & 1 != 0 => StepFailure::Nonfinite,
        fault if fault & 2 != 0 => StepFailure::CollisionSearch,
        _ => StepFailure::MaterialStability,
    }
}
