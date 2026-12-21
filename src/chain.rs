use crate::{
    gpu::readback,
    world::{bounded, lane},
    Error, GpuContext, Settings, WorldStatus,
};
use bytemuck::{Pod, Zeroable};
use wgpu::{util::DeviceExt, BufferUsages as Usage};

/// Capacity of the workgroup arrays in chain.wgsl.
pub const MAX_CHAIN_PARTICLES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainParticle {
    pub position: [f32; 3],
    /// Zero pins this particle to its initial position.
    pub inverse_mass: f32,
    pub velocity: [f32; 3],
}

/// Adjacent particles share one rest length and compliance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainSettings {
    pub step: Settings,
    pub rest_length: f32,
    /// Inverse stiffness (m/N). Zero gives hard distance constraints.
    pub compliance: f32,
    /// Exponential velocity decay rate in inverse seconds.
    pub damping: f32,
}

impl Default for ChainSettings {
    fn default() -> Self {
        Self {
            step: Settings {
                dt: 1.0 / 120.0,
                gravity: [0.0, -0.8, 0.0],
                iterations: 8,
            },
            rest_length: 0.05,
            compliance: 0.0001,
            damping: 1.5,
        }
    }
}

#[derive(Debug)]
pub struct ChainSnapshot {
    pub particles: Vec<ChainParticle>,
    pub status: WorldStatus,
    pub completed_steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    gravity_dt: [f32; 4],
    grab_target: [f32; 3],
    grab_index: u32,
    rest_length: f32,
    alpha: f32,
    decay: f32,
    iterations: u32,
}

fn scaled_compliance(compliance: f32, dt: f32) -> Result<f32, Error> {
    let alpha = compliance / (dt * dt);
    if compliance < 0.0 || !alpha.is_finite() {
        return Err(Error::InvalidInput("invalid chain compliance"));
    }
    Ok(alpha)
}

pub(crate) fn pipeline(device: &wgpu::Device) -> Option<wgpu::ComputePipeline> {
    // A rigid-only caller may have requested smaller limits on a shared device.
    let limits = device.limits();
    if limits.max_compute_workgroup_storage_size < (MAX_CHAIN_PARTICLES * 20) as u32
        || limits.max_uniform_buffer_binding_size < size_of::<Params>() as u64
    {
        return None;
    }
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Fidgets XPBD chain"),
        source: wgpu::ShaderSource::Wgsl(include_str!("chain.wgsl").into()),
    });
    Some(
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Fidgets XPBD step"),
            layout: None,
            module: &module,
            entry_point: Some("chain_step"),
            compilation_options: Default::default(),
            cache: None,
        }),
    )
}

/// An independent, GPU-resident chain. Particle indices follow the input slice.
pub struct XpbdChain {
    context: GpuContext,
    initial: Vec<[[f32; 4]; 2]>,
    params: Params,
    uniform: wgpu::Buffer,
    particles: wgpu::Buffer,
    status: wgpu::Buffer,
    staging: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    step: wgpu::ComputePipeline,
    submitted_steps: u32,
}

impl XpbdChain {
    /// Reproduce the archived 33-particle XY chain with two pinned ends.
    pub fn demo(context: &GpuContext) -> Result<Self, Error> {
        let settings = ChainSettings::default();
        let particles: [_; 33] = std::array::from_fn(|i| ChainParticle {
            position: [-0.8 + i as f32 * settings.rest_length, 0.35, 0.0],
            inverse_mass: if i == 0 || i == 32 { 0.0 } else { 1.0 },
            velocity: [0.0; 3],
        });
        Self::new(context, settings, &particles)
    }

    pub fn new(
        context: &GpuContext,
        settings: ChainSettings,
        particles: &[ChainParticle],
    ) -> Result<Self, Error> {
        let step = settings.step;
        step.validate()?;
        if !(2..=MAX_CHAIN_PARTICLES).contains(&particles.len()) {
            return Err(Error::InvalidInput("a chain requires 2 to 256 particles"));
        }
        if !(1e-7..=1048576.0).contains(&settings.rest_length)
            || !settings.damping.is_finite()
            || settings.damping < 0.0
        {
            return Err(Error::InvalidInput("invalid chain rest length or damping"));
        }
        let params = Params {
            gravity_dt: lane(step.gravity, step.dt),
            grab_target: [0.0; 3],
            grab_index: u32::MAX,
            rest_length: settings.rest_length,
            alpha: scaled_compliance(settings.compliance, step.dt)?,
            decay: (-settings.damping * step.dt).exp(),
            iterations: step.iterations,
        };
        let mut initial = Vec::with_capacity(particles.len());
        for p in particles {
            if !bounded(p.position, 2.0_f32.powi(30))
                || !bounded(p.velocity, 2.0_f32.powi(20))
                || (p.inverse_mass != 0.0
                    && !(2.0_f32.powi(-20)..=2.0_f32.powi(20)).contains(&p.inverse_mass))
                || (p.inverse_mass == 0.0 && p.velocity != [0.0; 3])
            {
                return Err(Error::InvalidInput("invalid chain particle"));
            }
            initial.push([lane(p.position, p.inverse_mass), lane(p.velocity, 0.0)]);
        }
        let pipeline = context.chain_step.as_ref().ok_or(Error::DeviceLimits)?;
        let device = &context.device;
        let size = std::mem::size_of_val(initial.as_slice()) as u64;
        let limits = device.limits();
        if size + 8 > limits.max_buffer_size || size > limits.max_storage_buffer_binding_size {
            return Err(Error::DeviceLimits);
        }
        let init = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let particles = init("XPBD particles", bytemuck::cast_slice(&initial), storage);
        let status = init("XPBD status", &[0; 8], storage);
        let uniform = init(
            "XPBD parameters",
            bytemuck::bytes_of(&params),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("XPBD snapshot"),
            size: size + 8,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("XPBD chain"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 3, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: [&particles, &uniform, &status][i].as_entire_binding(),
            }),
        });
        Ok(Self {
            context: context.clone(),
            initial,
            params,
            uniform,
            particles,
            status,
            staging,
            bindings,
            step: pipeline.clone(),
            submitted_steps: 0,
        })
    }

    /// Apply the archived spring interaction to one particle, or release it.
    pub fn set_grab(&mut self, grab: Option<(usize, [f32; 3])>) -> Result<(), Error> {
        if let Some((index, target)) = grab {
            if index >= self.initial.len() || !bounded(target, 2.0_f32.powi(30)) {
                return Err(Error::InvalidInput("invalid chain grab"));
            }
            self.params.grab_index = index as u32;
            self.params.grab_target = target;
        } else {
            self.params.grab_index = u32::MAX;
        }
        self.write_params();
        Ok(())
    }

    pub fn set_compliance(&mut self, compliance: f32) -> Result<(), Error> {
        self.params.alpha = scaled_compliance(compliance, self.params.gravity_dt[3])?;
        self.write_params();
        Ok(())
    }

    fn write_params(&self) {
        self.context
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    /// Restore the initial state and release any grab. Retains current compliance.
    pub fn reset(&mut self) {
        self.params.grab_index = u32::MAX;
        self.write_params();
        self.context
            .queue
            .write_buffer(&self.particles, 0, bytemuck::cast_slice(&self.initial));
        self.context.queue.write_buffer(&self.status, 0, &[0; 8]);
        self.submitted_steps = 0;
    }

    /// Queue fixed intervals. A numeric rejection freezes the chain until reset.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        if steps == 0 {
            return Ok(());
        }
        self.submitted_steps = self
            .submitted_steps
            .checked_add(steps)
            .ok_or(Error::InvalidInput("chain step count exceeds u32"))?;
        let mut commands = self
            .context
            .device
            .create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.step);
            pass.set_bind_group(0, &self.bindings, &[]);
            for _ in 0..steps {
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    /// Two vec4 lanes per particle, position with inverse mass, then velocity with padding.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.particles
    }

    pub fn snapshot(&mut self) -> Result<ChainSnapshot, Error> {
        let mut commands = self
            .context
            .device
            .create_command_encoder(&Default::default());
        let size = self.particles.size();
        commands.copy_buffer_to_buffer(&self.particles, 0, &self.staging, 0, size);
        commands.copy_buffer_to_buffer(&self.status, 0, &self.staging, size, 8);
        readback(&self.context, commands, &self.staging, size + 8, |bytes| {
            let (state, status) = bytes.split_at(size as usize);
            let [fault, completed_steps] = bytemuck::pod_read_unaligned::<[u32; 2]>(status);
            let particles = state
                .as_chunks::<32>()
                .0
                .iter()
                .map(|record| {
                    let [x, y, z, inverse_mass, vx, vy, vz, _] =
                        bytemuck::pod_read_unaligned::<[f32; 8]>(record);
                    ChainParticle {
                        position: [x, y, z],
                        inverse_mass,
                        velocity: [vx, vy, vz],
                    }
                })
                .collect();
            ChainSnapshot {
                particles,
                completed_steps,
                status: if fault == 0 {
                    WorldStatus::Ready
                } else {
                    WorldStatus::Rejected
                },
            }
        })
    }
}
