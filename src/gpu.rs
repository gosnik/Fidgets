use std::{
    mem::size_of,
    sync::{mpsc, Arc, OnceLock},
};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{
    coupled::CoupledPipelines,
    grains::GrainPipelines,
    material::MaterialPipelines,
    surface::SurfacePipelines,
    soft::SoftPipelines,
    world::{lane, valid_wrench, BodyRecord, PlaneRecord},
    Body, Error, Plane, Settings, MAX_PLANES,
};

const WORKGROUP_SIZE: u32 = 64;
const STATUS_BYTES: u64 = 8;
const BODY_BYTES: usize = size_of::<BodyRecord>();
macro_rules! rigid_shader {
    ($($source:expr),* $(,)?) => { concat!(
    include_str!("rotation.wgsl"),
    "\n",
    include_str!("rigid.wgsl"),
    "\n",
    include_str!("commit.wgsl"),
    $("\n", $source,)*
    ) };
}
pub(crate) use rigid_shader;

const SHADER: &str = rigid_shader!();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    body_count: u32,
    plane_count: u32,
    dt: f32,
    iterations: u32,
    // The last lane is the velocity damping rate of articulated worlds.
    gravity: [f32; 4],
}

/// The result of the device's numeric acceptance check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldStatus {
    Ready,
    /// A candidate exceeded the solver's numeric bounds. The last accepted step is retained.
    Rejected,
}

/// A completed GPU observation, in initial body order.
#[derive(Debug)]
pub struct Snapshot {
    pub bodies: Vec<Body>,
    pub completed_steps: u32,
    pub status: WorldStatus,
}

/// Compute pipelines shared by worlds on a single device.
#[derive(Clone)]
pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) step: wgpu::ComputePipeline,
    pub(crate) chain_step: Option<wgpu::ComputePipeline>,
    pub(crate) commit: wgpu::ComputePipeline,
    // Compiled on first use, since many worlds need neither.
    soft: Arc<OnceLock<SoftPipelines>>,
    cord: Arc<OnceLock<wgpu::ComputePipeline>>,
    grains: Arc<OnceLock<GrainPipelines>>,
    material: Arc<OnceLock<MaterialPipelines>>,
    surface: Arc<OnceLock<SurfacePipelines>>,
    coupled: Arc<OnceLock<CoupledPipelines>>,
    spin_readback: bool,
    pub(crate) direct_dispatches: bool,
}

impl GpuContext {
    /// Let new coupled and large-graph worlds dispatch their lists at full
    /// capacity instead of at a size that the GPU writes. Both give the same
    /// results. Browsers check each indirect dispatch at a high cost, so this is
    /// the default there. Call it before making a [`RobotGpuContext`](crate::RobotGpuContext).
    pub fn set_direct_dispatches(&mut self, direct: bool) {
        self.direct_dispatches = direct;
    }

    pub(crate) fn coupled(&self) -> &CoupledPipelines {
        self.coupled.get_or_init(|| CoupledPipelines::new(&self.device))
    }

    pub(crate) fn soft(&self) -> &SoftPipelines {
        self.soft.get_or_init(|| SoftPipelines::new(&self.device))
    }

    pub(crate) fn grains(&self) -> &GrainPipelines {
        self.grains.get_or_init(|| GrainPipelines::new(&self.device))
    }

    pub(crate) fn material(&self) -> &MaterialPipelines {
        self.material.get_or_init(|| MaterialPipelines::new(&self.device))
    }

    pub(crate) fn surface(&self) -> &SurfacePipelines {
        self.surface.get_or_init(|| SurfacePipelines::new(&self.device))
    }

    pub(crate) fn cord(&self) -> &wgpu::ComputePipeline {
        self.cord.get_or_init(|| crate::cord::pipeline(&self.device))
    }

    /// Select a headless compute adapter and return its identity with the context.
    ///
    /// Set `FIDGETS_SPIN_READBACK=1` to poll briefly before blocking on readback,
    /// `FIDGETS_DIRECT_DISPATCHES=1` for [`set_direct_dispatches`](Self::set_direct_dispatches).
    pub async fn request() -> Result<(Self, wgpu::AdapterInfo), Error> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        // The worlds bound their own dispatch sizes, and checking each of them
        // again takes longer than most of the dispatches.
        descriptor.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        let instance = wgpu::Instance::new(descriptor.with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| Error::NoAdapter)?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await?;
        let mut context = Self::from_device(&device, &queue).await?;
        let is_on = |name| std::env::var_os(name).as_deref() == Some("1".as_ref());
        context.spin_readback = is_on("FIDGETS_SPIN_READBACK");
        context.direct_dispatches |= is_on("FIDGETS_DIRECT_DISPATCHES");
        Ok((context, info))
    }

    /// Create the pipelines on an existing device and its matching queue.
    pub async fn from_device(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self, Error> {
        let limits = device.limits();
        if limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < size_of::<Params>() as u64
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
            || limits.max_compute_workgroup_size_x < WORKGROUP_SIZE
        {
            return Err(Error::DeviceLimits);
        }
        let error_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries = [
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Uniform,
            wgpu::BufferBindingType::Storage { read_only: true },
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: false },
        ]
        .map(|ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        });
        let entries: Vec<_> = entries
            .into_iter()
            .enumerate()
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty,
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fidgets world bindings"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets world pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets rigid sphere-plane solver"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let step = pipeline("step");
        let commit = pipeline("commit");
        let chain_step = crate::chain::pipeline(device);
        if let Some(error) = error_scope.pop().await {
            return Err(Error::Pipeline(error));
        }
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            step,
            commit,
            chain_step,
            soft: Default::default(),
            cord: Default::default(),
            grains: Default::default(),
            material: Default::default(),
            surface: Default::default(),
            coupled: Default::default(),
            spin_readback: false,
            direct_dispatches: cfg!(target_arch = "wasm32"),
        })
    }
}

/// A fixed-topology simulation whose authoritative body state stays on the GPU.
/// Body handles are the indices of the initial slice.
pub struct GpuWorld {
    context: GpuContext,
    settings: Settings,
    damping: f32,
    // Bodies that follow a prescribed velocity, or empty when there are none.
    kinematic: Vec<bool>,
    body_count: u32,
    submitted_steps: u32,
    pub(crate) bodies: wgpu::Buffer,
    pub(crate) status: wgpu::Buffer,
    pub(crate) params: wgpu::Buffer,
    pub(crate) planes: wgpu::Buffer,
    plane_count: u32,
    pub(crate) candidates: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl GpuWorld {
    pub fn new(
        context: &GpuContext,
        settings: Settings,
        bodies: &[Body],
        planes: &[Plane],
    ) -> Result<Self, Error> {
        settings.validate()?;
        if planes.len() > MAX_PLANES {
            return Err(Error::InvalidInput(
                "at most eight static planes are supported",
            ));
        }
        let body_count = u32::try_from(bodies.len()).map_err(|_| Error::DeviceLimits)?;
        let state_size = u64::from(body_count.max(1)) * BODY_BYTES as u64;
        let plane_size = planes.len().max(1) * size_of::<PlaneRecord>();
        let device = &context.device;
        let limits = device.limits();
        if u64::from(limits.max_storage_buffer_binding_size) < state_size
            || (limits.max_storage_buffer_binding_size as usize) < plane_size
            || limits.max_buffer_size < state_size + STATUS_BYTES
            || limits.max_buffer_size < plane_size as u64
            || body_count.max(1).div_ceil(WORKGROUP_SIZE)
                > limits.max_compute_workgroups_per_dimension
        {
            return Err(Error::DeviceLimits);
        }

        let mut body_records = pack_bodies(bodies)?;
        let mut plane_records = planes
            .iter()
            .enumerate()
            .map(|(index, &plane)| PlaneRecord::pack(plane, index))
            .collect::<Result<Vec<_>, _>>()?;
        if body_records.is_empty() {
            body_records.push(BodyRecord::zeroed());
        }
        if plane_records.is_empty() {
            plane_records.push(PlaneRecord::zeroed());
        }
        let allocate = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let initialize = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        use wgpu::BufferUsages as Usage;
        let bodies = initialize(
            "Fidgets accepted bodies",
            bytemuck::cast_slice(&body_records),
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let scratch = allocate("Fidgets candidate bodies", state_size, Usage::STORAGE);
        let status = allocate(
            "Fidgets device status",
            STATUS_BYTES,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let params = Params {
            body_count,
            plane_count: planes.len() as u32,
            dt: settings.dt,
            iterations: settings.iterations,
            gravity: lane(settings.gravity, 0.0),
        };
        let uniform = initialize(
            "Fidgets settings",
            bytemuck::bytes_of(&params),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let planes = initialize(
            "Fidgets static planes",
            bytemuck::cast_slice(&plane_records),
            Usage::STORAGE,
        );
        let staging = allocate(
            "Fidgets snapshot staging",
            state_size + STATUS_BYTES,
            Usage::COPY_DST | Usage::MAP_READ,
        );
        let entries: Vec<_> = [&bodies, &uniform, &planes, &scratch, &status]
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets world"),
            layout: &context.layout,
            entries: &entries,
        });

        Ok(Self {
            context: context.clone(),
            settings,
            damping: 0.0,
            kinematic: Vec::new(),
            body_count,
            submitted_steps: 0,
            bodies,
            status,
            params: uniform,
            planes,
            plane_count: params.plane_count,
            candidates: scratch,
            staging,
            bind_group,
        })
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }

    /// Replace the fixed interval used by subsequently submitted simulation steps.
    pub fn set_timestep(&mut self, dt: f32) -> Result<(), Error> {
        let settings = Settings {
            dt,
            ..self.settings
        };
        settings.validate()?;
        self.settings = settings;
        self.context.queue.write_buffer(
            &self.params,
            std::mem::offset_of!(Params, dt) as u64,
            bytemuck::bytes_of(&dt),
        );
        Ok(())
    }

    pub(crate) fn set_field(&mut self, gravity: [f32; 3], damping: f32) -> Result<(), Error> {
        let settings = Settings { gravity, ..self.settings };
        settings.validate()?;
        self.settings = settings;
        self.damping = damping;
        self.context.queue.write_buffer(
            &self.params,
            std::mem::offset_of!(Params, gravity) as u64,
            bytemuck::bytes_of(&lane(gravity, damping)),
        );
        Ok(())
    }

    pub(crate) fn damping(&self) -> f32 {
        self.damping
    }

    /// Settings of a substep, for a caller-owned uniform buffer.
    pub(crate) fn substep_params(&self, dt: f32) -> impl Pod {
        Params {
            body_count: self.body_count,
            plane_count: self.plane_count,
            dt,
            iterations: self.settings.iterations,
            gravity: lane(self.settings.gravity, self.damping),
        }
    }

    pub(crate) fn state_bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// The world bindings with another uniform buffer in place of the settings.
    pub(crate) fn substep_bind_group(&self, params: &wgpu::Buffer) -> wgpu::BindGroup {
        let entries: Vec<_> = [&self.bodies, params, &self.planes, &self.candidates, &self.status]
            .into_iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets world substep"),
            layout: &self.context.layout,
            entries: &entries,
        })
    }

    /// Mark bodies that follow a prescribed velocity and upload `bodies` again.
    pub(crate) fn set_kinematic(&mut self, kinematic: Vec<bool>, bodies: &[Body]) -> Result<(), Error> {
        self.kinematic = kinematic;
        self.write_bodies(bodies)
    }

    pub(crate) fn is_kinematic(&self, body: usize) -> bool {
        self.kinematic.get(body).copied().unwrap_or(false)
    }

    fn write_bodies(&self, bodies: &[Body]) -> Result<(), Error> {
        let mut records = pack_bodies(bodies)?;
        for (record, _) in records.iter_mut().zip(&self.kinematic).filter(|(_, &moves)| moves) {
            record.set_kinematic();
        }
        if !records.is_empty() {
            self.context
                .queue
                .write_buffer(&self.bodies, 0, bytemuck::cast_slice(&records));
        }
        Ok(())
    }

    pub(crate) fn count_steps(&mut self, steps: u32) -> Result<(), Error> {
        self.submitted_steps =
            self.submitted_steps
                .checked_add(steps)
                .ok_or(Error::InvalidInput(
                    "submitted step count exceeds u32; reset the world to clear it",
                ))?;
        Ok(())
    }

    /// Submit fixed intervals in one compute pass, with no state transfer or wait.
    /// After a rejected step the following intervals leave the state untouched until reset.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        if steps == 0 {
            return Ok(());
        }
        let mut commands = self.encoder();
        self.encode_advance(&mut commands, steps, |_| {}, |_| {})?;
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Record fixed intervals into a caller-owned encoder without submitting it.
    pub(crate) fn encode_advance(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        steps: u32,
        solve: impl FnMut(&mut wgpu::ComputePass<'_>),
        publish: impl FnMut(&mut wgpu::ComputePass<'_>),
    ) -> Result<(), Error> {
        self.encode_steps(commands, steps, false, |_, _, _| false, solve, publish)
    }

    pub(crate) fn encode_steps(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        steps: u32,
        commit_in_solver: bool,
        mut predict: impl FnMut(&mut wgpu::ComputePass<'_>, u32, &wgpu::BindGroup) -> bool,
        mut solve: impl FnMut(&mut wgpu::ComputePass<'_>),
        mut publish: impl FnMut(&mut wgpu::ComputePass<'_>),
    ) -> Result<(), Error> {
        if steps == 0 {
            return Ok(());
        }
        self.count_steps(steps)?;
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fidgets fixed intervals"),
                timestamp_writes: None,
            });
            let groups = self.body_count.max(1).div_ceil(WORKGROUP_SIZE);
            for phase in 0..steps {
                if !predict(&mut pass, phase, &self.bind_group) {
                    pass.set_pipeline(&self.context.step);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                solve(&mut pass);
                if !commit_in_solver {
                    pass.set_pipeline(&self.context.commit);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                publish(&mut pass);
            }
        }
        Ok(())
    }

    pub(crate) fn rewind_submissions(&mut self, steps: u32) {
        self.submitted_steps -= steps;
    }

    /// Replace the persistent force and torque for one body, in submission order.
    pub fn set_wrench(
        &mut self,
        body: usize,
        force: [f32; 3],
        torque: [f32; 3],
    ) -> Result<(), Error> {
        if body >= self.body_count as usize || !valid_wrench(force, torque) {
            return Err(Error::InvalidBody(body));
        }
        let record = [lane(force, 0.0), lane(torque, 0.0)];
        self.context.queue.write_buffer(
            &self.bodies,
            (body * BODY_BYTES + BodyRecord::WRENCH_OFFSET) as u64,
            bytemuck::bytes_of(&record),
        );
        Ok(())
    }

    /// Replace all body state and clear the rejection flag and step count.
    /// The new slice must have the same size as the initial slice.
    pub fn reset(&mut self, bodies: &[Body]) -> Result<(), Error> {
        if bodies.len() != self.body_count as usize {
            return Err(Error::InvalidInput(
                "reset requires the original body count",
            ));
        }
        self.write_bodies(bodies)?;
        self.context
            .queue
            .write_buffer(&self.status, 0, &[0; STATUS_BYTES as usize]);
        self.submitted_steps = 0;
        Ok(())
    }

    /// Accepted storage, in body order, for read-only bindings on the same device.
    /// Each body has seven vec4 lanes in the order declared in rigid.wgsl.
    /// Rendering can consume this directly after advance without a CPU snapshot.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.bodies
    }

    /// Respawn a contiguous set of bodies without rewinding other bodies or
    /// resetting the step counter. Validation completes before the queued write.
    /// Like set_wrench, this does not clear a rejected world's fault flag.
    pub fn replace_bodies(&mut self, first: usize, bodies: &[Body]) -> Result<(), Error> {
        if first.saturating_add(bodies.len()) > self.body_count as usize {
            return Err(Error::InvalidInput("body range exceeds the world"));
        }
        if bodies.is_empty() {
            return Ok(());
        }
        let records = bodies.iter().enumerate()
            .map(|(i, body)| BodyRecord::pack(*body, first + i))
            .collect::<Result<Vec<_>, _>>()?;
        self.context.queue.write_buffer(
            &self.bodies, (first * BODY_BYTES) as u64, bytemuck::cast_slice(&records),
        );
        Ok(())
    }

    /// Wait for submitted work and read back the last accepted state and status.
    pub fn snapshot(&mut self) -> Result<Snapshot, Error> {
        self.snapshot_from_encoder(self.encoder(), None, |state, _| state)
    }

    /// Append a state copy to `commands`, submit it, and synchronously unpack the readback.
    ///
    /// `extra`, when present, is copied after the world state into its supplied staging buffer.
    pub(crate) fn snapshot_from_encoder<T>(
        &self,
        mut commands: wgpu::CommandEncoder,
        extra: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64)>,
        unpack: impl FnOnce(Snapshot, &[u8]) -> T,
    ) -> Result<T, Error> {
        let body_bytes = u64::from(self.body_count) * BODY_BYTES as u64;
        let state_bytes = body_bytes + STATUS_BYTES;
        let staging = extra.map_or(&self.staging, |(_, _, staging, _)| staging);
        if body_bytes != 0 {
            commands.copy_buffer_to_buffer(&self.bodies, 0, staging, 0, body_bytes);
        }
        commands.copy_buffer_to_buffer(&self.status, 0, staging, body_bytes, STATUS_BYTES);
        let extra_bytes = extra.map_or(0, |(source, source_offset, _, size)| {
            commands.copy_buffer_to_buffer(source, source_offset, staging, state_bytes, size);
            size
        });
        self.map_state(commands, staging, extra_bytes, unpack)
    }

    /// Like `snapshot_from_encoder`, with the extra copies already recorded.
    pub(crate) fn read_state<T>(
        &self,
        mut commands: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        extra_bytes: u64,
        unpack: impl FnOnce(Snapshot, &[u8]) -> T,
    ) -> Result<T, Error> {
        let body_bytes = u64::from(self.body_count) * BODY_BYTES as u64;
        if body_bytes != 0 {
            commands.copy_buffer_to_buffer(&self.bodies, 0, staging, 0, body_bytes);
        }
        commands.copy_buffer_to_buffer(&self.status, 0, staging, body_bytes, STATUS_BYTES);
        self.map_state(commands, staging, extra_bytes, unpack)
    }

    fn map_state<T>(
        &self,
        commands: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        extra_bytes: u64,
        unpack: impl FnOnce(Snapshot, &[u8]) -> T,
    ) -> Result<T, Error> {
        let body_bytes = u64::from(self.body_count) * BODY_BYTES as u64;
        let state_bytes = body_bytes + STATUS_BYTES;
        readback(
            &self.context,
            commands,
            staging,
            state_bytes + extra_bytes,
            |mapped| {
                let (state, observations) = mapped.split_at(state_bytes as usize);
                let (state, status) = state.split_at(body_bytes as usize);
                let bodies = state
                    .as_chunks::<BODY_BYTES>()
                    .0
                    .iter()
                    .map(|bytes| bytemuck::pod_read_unaligned::<BodyRecord>(bytes).unpack())
                    .collect();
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
                unpack(state, observations)
            },
        )
    }

    pub(crate) fn snapshot_bytes(&self) -> u64 {
        u64::from(self.body_count) * BODY_BYTES as u64 + STATUS_BYTES
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Fidgets world commands"),
            })
    }
}

pub(crate) fn readback<T>(
    context: &GpuContext,
    commands: wgpu::CommandEncoder,
    staging: &wgpu::Buffer,
    size: u64,
    unpack: impl FnOnce(&[u8]) -> T,
) -> Result<T, Error> {
    let submission = context.queue.submit([commands.finish()]);
    let slice = staging.slice(..size);
    let (send, receive) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    let mut ready = None;
    if context.spin_readback {
        // Keep waits on unusually slow submissions on the blocking path.
        let deadline = std::time::Instant::now() + std::time::Duration::from_micros(1200);
        while std::time::Instant::now() < deadline {
            let _ = context.device.poll(wgpu::PollType::Poll);
            match receive.try_recv() {
                Ok(result) => {
                    ready = Some(result);
                    break;
                }
                Err(mpsc::TryRecvError::Disconnected) => return Err(Error::ReadbackDisconnected),
                Err(mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
            }
        }
    }
    match ready {
        Some(result) => result?,
        None => {
            let _ = context.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            });
            receive.recv().map_err(|_| Error::ReadbackDisconnected)??;
        }
    }
    let mapped = slice.get_mapped_range()?;
    let result = unpack(&mapped);
    drop(mapped);
    staging.unmap();
    Ok(result)
}

fn pack_bodies(bodies: &[Body]) -> Result<Vec<BodyRecord>, Error> {
    bodies
        .iter()
        .enumerate()
        .map(|(index, &body)| BodyRecord::pack(body, index))
        .collect()
}
