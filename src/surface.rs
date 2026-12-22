//! A triangle surface around the points of a [`MaterialWorld`].

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{MaterialSurface, SurfaceVertex, Vec3},
    kernel::{dispatch, fixed_scale, read_ranges, unpack_records, Kernels, Scans},
    robot::{allocate, upload},
    world::{lane, xyz},
    Error, GpuContext, MaterialWorld,
};

const VERTEX_BYTES: u64 = 32;
const STATUS_BYTES: u64 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    origin_spacing: [f32; 4],
    size: [u32; 4],
    kernel: [f32; 4],
    level: [f32; 4],
    counts: [u32; 4],
}

pub(crate) struct SurfacePipelines {
    kernels: Kernels,
    clear: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    field: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    scan_up: wgpu::ComputePipeline,
    scan_down: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

impl SurfacePipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let source = concat!(
            include_str!("fixed.wgsl"),
            include_str!("scan.wgsl"),
            include_str!("surface.wgsl")
        );
        let kernels = Kernels::new(device, "Fidgets surface", source, &[false; 6], true);
        let pipeline = |entry| kernels.pipeline(device, entry);
        Self {
            clear: pipeline("surface_clear"),
            gather: pipeline("surface_gather"),
            field: pipeline("surface_field"),
            count: pipeline("surface_count"),
            scan_up: pipeline("scan_up"),
            scan_down: pipeline("scan_down"),
            emit: pipeline("surface_emit"),
            kernels,
        }
    }
}

/// Extracts a closed skin of a material on the GPU, for display only.
pub struct SurfaceMesher {
    context: GpuContext,
    counts: [u32; 4],
    vertices: wgpu::Buffer,
    status: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    scans: Scans,
}

impl SurfaceMesher {
    /// Reserve room for `max_triangles`. The surface grid may be finer or
    /// coarser than the one of the material.
    pub fn new(
        world: &MaterialWorld,
        surface: MaterialSurface,
        max_triangles: u32,
    ) -> Result<Self, Error> {
        surface.validate()?;
        let MaterialSurface { grid, radius, level } = surface;
        let context = world.context().clone();
        let device = &context.device;
        let limits = device.limits();
        let nodes = grid.node_count();
        let cells = grid.size.iter().map(|n| n - 1).product();
        let vertex_bytes = 3 * VERTEX_BYTES * u64::from(max_triangles);
        if max_triangles == 0 {
            return Err(Error::InvalidInput("a surface needs room for triangles"));
        }
        if limits.max_storage_buffers_per_shader_stage < 6
            || vertex_bytes > u64::from(limits.max_storage_buffer_binding_size)
            || vertex_bytes > limits.max_buffer_size
        {
            return Err(Error::DeviceLimits);
        }
        let storage = Usage::STORAGE | Usage::COPY_SRC;
        let buffer = |label, size| allocate(device, label, size, storage);
        let sums = buffer("Fidgets surface sums", 32 * u64::from(nodes));
        let field = buffer("Fidgets surface field", 16 * u64::from(nodes));
        let index = buffer("Fidgets surface cells", 4 * u64::from(cells));
        let usage = storage | Usage::VERTEX;
        let vertices = allocate(device, "Fidgets surface vertices", vertex_bytes, usage);
        let usage = storage | Usage::INDIRECT;
        let status = allocate(device, "Fidgets surface status", STATUS_BYTES, usage);
        let [x, y, z] = grid.size;
        let normalization = surface.normalization();
        // Volume ratios stay below five, and many points may overlap.
        let peak = world.largest_volume() * 5.0 * normalization;
        let points = world.point_count() as u32;
        let counts = [nodes, cells, max_triangles, points];
        let params = Params {
            origin_spacing: lane(grid.origin.to_array(), grid.spacing),
            size: [x, y, z, points],
            kernel: [
                radius,
                normalization,
                fixed_scale(peak, 4096.0),
                fixed_scale(peak * 6.0 / radius, 4096.0),
            ],
            level: [level, 0.0, 0.0, 0.0],
            counts,
        };
        let uniform = upload(device, "Fidgets surface settings", &[params], Usage::UNIFORM);
        let kernels = &context.surface().kernels;
        let bindings = kernels.bind(
            device,
            &[world.accepted_buffer(), &sums, &field, &index, &vertices, &status, &uniform],
        );
        let scans = Scans::new(device, kernels, &[[0, cells, 0]]);
        Ok(Self { context, counts, vertices, status, bindings, scans })
    }

    /// Queue an extraction from the accepted points.
    pub fn update(&mut self) {
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        self.encode(&mut commands);
        self.context.queue.submit([commands.finish()]);
    }

    /// Encode an extraction from the accepted points.
    pub fn encode(&self, commands: &mut wgpu::CommandEncoder) {
        let pipelines = self.context.surface();
        let [nodes, cells, _, points] = self.counts;
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &self.bindings, &[]);
        self.scans.bind(&mut pass);
        dispatch(&mut pass, &pipelines.clear, nodes);
        dispatch(&mut pass, &pipelines.gather, points);
        dispatch(&mut pass, &pipelines.field, nodes);
        dispatch(&mut pass, &pipelines.count, cells);
        self.scans.run(&mut pass, 0, [&pipelines.scan_up, &pipelines.scan_down]);
        dispatch(&mut pass, &pipelines.emit, cells);
    }

    /// Separate triangles. Each vertex has a position and a normal in two vec4
    /// lanes.
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    /// Begins with the arguments of an indirect draw. Nothing is drawn if the
    /// surface needs more triangles than there is room for.
    pub fn draw_buffer(&self) -> &wgpu::Buffer {
        &self.status
    }

    /// Read the last extraction.
    pub fn snapshot(&mut self) -> Result<Vec<SurfaceVertex>, Error> {
        let status = read_ranges(&self.context, &[(&self.status, 0, STATUS_BYTES)], |parts| {
            bytemuck::pod_read_unaligned::<[u32; 8]>(parts[0])
        })?;
        let [count, _, _, _, triangles, fault, ..] = status;
        if fault != 0 {
            return Err(Error::InvalidInput("the material surface overflowed"));
        }
        if triangles > self.counts[2] {
            return Err(Error::InvalidInput("the material surface needs room for more triangles"));
        }
        let range = (&self.vertices, 0, u64::from(count) * VERTEX_BYTES);
        read_ranges(&self.context, &[range], |parts| {
            unpack_records::<[[f32; 4]; 2]>(parts[0])
                .into_iter()
                .map(|[position, normal]| {
                    SurfaceVertex::textured(Vec3::from(xyz(position)), Vec3::from(xyz(normal)))
                })
                .collect()
        })
    }
}
