//! The archived translation-only AVBD cord on the GPU.

use wgpu::BufferUsages as Usage;

use crate::{
    cpu::AvbdCord,
    gpu::readback,
    robot::{allocate, upload},
    world::{bounded, lane, xyz},
    Error, GpuContext, WorldStatus,
};

const STATE_BYTES: u64 = 32 * AvbdCord::COUNT as u64;

#[derive(Clone, Debug, PartialEq)]
pub struct CordSnapshot {
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub status: WorldStatus,
    pub completed_steps: u32,
}

/// A cord of 33 nodes in GPU storage. It starts like `AvbdCord::default()`
/// and always steps by `AvbdCord::DT`.
pub struct CordWorld {
    context: GpuContext,
    nodes: wgpu::Buffer,
    edges: wgpu::Buffer,
    uniform: wgpu::Buffer,
    status: wgpu::Buffer,
    bindings: wgpu::BindGroup,
}

pub(crate) fn pipeline(device: &wgpu::Device) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Fidgets AVBD cord"),
        source: wgpu::ShaderSource::Wgsl(include_str!("cord.wgsl").into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cord_step"),
        layout: None,
        module: &module,
        entry_point: Some("cord_step"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn initial() -> (Vec<[[f32; 4]; 2]>, Vec<[f32; 2]>) {
    let cord = AvbdCord::default();
    let nodes = cord.nodes.iter().map(|node| [lane(node.position.to_array(), node.mass), [0.0; 4]]);
    (nodes.collect(), cord.edges.iter().map(|edge| [edge.lambda, edge.penalty]).collect())
}

impl CordWorld {
    pub fn new(context: &GpuContext) -> Self {
        let device = &context.device;
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let (nodes, edges) = initial();
        let nodes = upload(device, "Fidgets cord nodes", &nodes, storage);
        let edges = upload(device, "Fidgets cord edges", &edges, storage);
        let uniform = allocate(device, "Fidgets cord grab", 16, Usage::UNIFORM | Usage::COPY_DST);
        let status = allocate(device, "Fidgets cord status", 8, storage);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets cord"),
            layout: &context.cord().get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 4, _>(|index| wgpu::BindGroupEntry {
                binding: index as u32,
                resource: [&nodes, &edges, &uniform, &status][index].as_entire_binding(),
            }),
        });
        Self { context: context.clone(), nodes, edges, uniform, status, bindings }
    }

    /// Pull the middle node toward a point, or let it go.
    pub fn set_target(&mut self, target: Option<[f32; 3]>) -> Result<(), Error> {
        let record = target.map_or([0.0; 4], |target| lane(target, AvbdCord::GRAB_STIFFNESS));
        if !bounded(record, 2.0_f32.powi(30)) {
            return Err(Error::InvalidInput("invalid cord target"));
        }
        self.context.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&record));
        Ok(())
    }

    /// Restore the initial state and let go of the cord.
    pub fn reset(&mut self) {
        let queue = &self.context.queue;
        let (nodes, edges) = initial();
        queue.write_buffer(&self.nodes, 0, bytemuck::cast_slice(&nodes));
        queue.write_buffer(&self.edges, 0, bytemuck::cast_slice(&edges));
        queue.write_buffer(&self.uniform, 0, &[0; 16]);
        queue.write_buffer(&self.status, 0, &[0; 8]);
    }

    /// Queue fixed steps. A rejected step freezes the cord until reset.
    pub fn advance(&mut self, steps: u32) {
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.context.cord());
            pass.set_bind_group(0, &self.bindings, &[]);
            for _ in 0..steps {
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
        self.context.queue.submit([commands.finish()]);
    }

    /// Two vec4 lanes per node: position with mass, then velocity.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.nodes
    }

    pub fn snapshot(&mut self) -> Result<CordSnapshot, Error> {
        let device = &self.context.device;
        let size = STATE_BYTES + 8;
        let staging =
            allocate(device, "Fidgets cord snapshot", size, Usage::MAP_READ | Usage::COPY_DST);
        let mut commands = device.create_command_encoder(&Default::default());
        commands.copy_buffer_to_buffer(&self.nodes, 0, &staging, 0, STATE_BYTES);
        commands.copy_buffer_to_buffer(&self.status, 0, &staging, STATE_BYTES, 8);
        readback(&self.context, commands, &staging, size, |bytes| {
            let (state, status) = bytes.split_at(STATE_BYTES as usize);
            unpack(state, status)
        })
    }

    pub(crate) fn gpu(&self) -> &GpuContext {
        &self.context
    }

    pub(crate) fn state_ranges(&self) -> Vec<(&wgpu::Buffer, u64, u64)> {
        vec![(&self.nodes, 0, STATE_BYTES), (&self.status, 0, 8)]
    }
}

pub(crate) fn unpack(state: &[u8], status: &[u8]) -> CordSnapshot {
    let [fault, completed_steps] = bytemuck::pod_read_unaligned::<[u32; 2]>(status);
    let (positions, velocities) = state
        .chunks_exact(32)
        .map(|bytes| {
            let [position, velocity] = bytemuck::pod_read_unaligned::<[[f32; 4]; 2]>(bytes);
            (xyz(position), xyz(velocity))
        })
        .unzip();
    CordSnapshot {
        positions,
        velocities,
        status: if fault == 0 { WorldStatus::Ready } else { WorldStatus::Rejected },
        completed_steps,
    }
}
