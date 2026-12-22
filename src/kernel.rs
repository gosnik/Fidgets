//! Parts that the grain and material worlds share.

use std::num::NonZeroU64;

use bytemuck::Pod;
use wgpu::BufferUsages as Usage;

use crate::{
    gpu::readback,
    robot::{allocate, upload},
    Error, GpuContext, StepReport,
};

const WORKGROUP_SIZE: u32 = 64;
const SCAN_RUN: u32 = 64;

/// A shader module whose kernels share one layout: storage buffers, then a
/// uniform buffer, and an optional small uniform with a dynamic offset.
pub(crate) struct Kernels {
    label: &'static str,
    pub layouts: Vec<wgpu::BindGroupLayout>,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
}

impl Kernels {
    /// `read_only` tells for each storage buffer whether shaders only read it.
    pub fn new(
        device: &wgpu::Device,
        label: &'static str,
        source: &str,
        read_only: &[bool],
        batched: bool,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entry = |binding, ty, has_dynamic_offset| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None },
            count: None,
        };
        let uniform = wgpu::BufferBindingType::Uniform;
        let state: Vec<_> = read_only
            .iter()
            .map(|&read_only| wgpu::BufferBindingType::Storage { read_only })
            .chain([uniform])
            .zip(0..)
            .map(|(ty, binding)| entry(binding, ty, false))
            .collect();
        let mut groups = vec![state];
        if batched {
            groups.push(vec![entry(0, uniform, true)]);
        }
        let layouts: Vec<_> = groups
            .iter()
            .map(|entries| {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                })
            })
            .collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &layouts.iter().map(Some).collect::<Vec<_>>(),
            immediate_size: 0,
        });
        Self { label, layouts, layout, module }
    }

    pub fn pipeline(&self, device: &wgpu::Device, entry: &str) -> wgpu::ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&self.layout),
            module: &self.module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// Bind buffers in the order of the layout.
    pub fn bind(&self, device: &wgpu::Device, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.label),
            layout: &self.layouts[0],
            entries: &buffers
                .iter()
                .zip(0..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    }
}

/// Dispatch enough workgroups of 64 for `items`.
pub(crate) fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    pipeline: &wgpu::ComputePipeline,
    items: u32,
) {
    pass.set_pipeline(pipeline);
    pass.dispatch_workgroups(items.max(1).div_ceil(WORKGROUP_SIZE), 1, 1);
}

/// One pass over runs of a prefix sum.
#[derive(Clone, Copy)]
struct ScanPass {
    up: bool,
    /// Index of its uniform slot.
    slot: u32,
    runs: u32,
}

/// Prefix sums of `scan.wgsl`, planned for fixed ranges.
pub(crate) struct Scans {
    bindings: wgpu::BindGroup,
    stride: u32,
    passes: Vec<Vec<ScanPass>>,
}

impl Scans {
    /// Each range has its first word, its length and a tag for `scan_skipped`.
    pub fn new(device: &wgpu::Device, kernels: &Kernels, ranges: &[[u32; 3]]) -> Self {
        let mut batches: Vec<[u32; 4]> = Vec::new();
        let passes = ranges.iter().map(|&range| plan_scan(&mut batches, range)).collect();
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut bytes = vec![0u8; batches.len() * stride as usize];
        for (slot, batch) in bytes.chunks_exact_mut(stride as usize).zip(&batches) {
            slot[..16].copy_from_slice(bytemuck::bytes_of(batch));
        }
        let buffer = upload(device, "Fidgets prefix sums", &bytes, Usage::UNIFORM);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets prefix sums"),
            layout: &kernels.layouts[1],
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: NonZeroU64::new(16),
                }),
            }],
        });
        Self { bindings, stride, passes }
    }

    /// Bind any batch, for kernels that share the layout and use none.
    pub fn bind(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(1, &self.bindings, &[0]);
    }

    pub fn run(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        range: usize,
        [up, down]: [&wgpu::ComputePipeline; 2],
    ) {
        for scan in &self.passes[range] {
            pass.set_bind_group(1, &self.bindings, &[scan.slot * self.stride]);
            dispatch(pass, if scan.up { up } else { down }, scan.runs);
        }
    }
}

fn plan_scan(batches: &mut Vec<[u32; 4]>, [base, count, tag]: [u32; 3]) -> Vec<ScanPass> {
    let mut passes = Vec::new();
    let mut level = [base, count, 1, tag];
    loop {
        let slot = batches.len() as u32;
        batches.push(level);
        passes.push(ScanPass { up: true, slot, runs: level[1].div_ceil(SCAN_RUN) });
        if level[1] <= SCAN_RUN {
            break;
        }
        level = [base, level[1] / SCAN_RUN, level[2] * SCAN_RUN, tag];
    }
    for index in (0..passes.len()).rev() {
        let pass = passes[index];
        if pass.runs > 1 {
            passes.push(ScanPass { up: false, runs: pass.runs - 1, ..pass });
        }
    }
    passes
}

/// Like [`step_subdivided`], for steps that cannot be stable above `limit`.
pub(crate) fn step_within(
    world: &mut impl Subdivided,
    dt: f32,
    limit: f32,
    levels: u32,
) -> Result<StepReport, Error> {
    let known = (0..=levels)
        .find(|level| dt / (1u32 << level.min(&16)) as f32 <= limit)
        .ok_or(Error::InvalidInput("timestep exceeds the material's stability bound"))?;
    let mut report = StepReport::default();
    for _ in 0..1u32 << known {
        let part = step_subdivided(world, dt / (1u32 << known) as f32, levels - known)?;
        report.attempts += part.attempts;
        report.subdivision_level = report.subdivision_level.max(known + part.subdivision_level);
        report.restarts = part.restarts;
        if world.progress()?[0] != 0 {
            break;
        }
    }
    world.use_step(dt);
    Ok(report)
}

/// Copy ranges of buffers into one readback. Sizes are multiples of four.
pub(crate) fn read_ranges<T>(
    context: &GpuContext,
    ranges: &[(&wgpu::Buffer, u64, u64)],
    unpack: impl FnOnce(&[&[u8]]) -> T,
) -> Result<T, Error> {
    let size: u64 = ranges.iter().map(|range| range.2).sum();
    let device = &context.device;
    let staging =
        allocate(device, "Fidgets readback", size.max(4), Usage::MAP_READ | Usage::COPY_DST);
    let mut commands = device.create_command_encoder(&Default::default());
    let mut to = 0;
    for &(buffer, from, size) in ranges.iter().filter(|range| range.2 > 0) {
        commands.copy_buffer_to_buffer(buffer, from, &staging, to, size);
        to += size;
    }
    readback(context, commands, &staging, size.max(4), |bytes| {
        let mut rest = bytes;
        let parts: Vec<_> = ranges
            .iter()
            .map(|range| {
                let (part, tail) = rest.split_at(range.2 as usize);
                rest = tail;
                part
            })
            .collect();
        unpack(&parts)
    })
}

pub(crate) fn unpack_records<T: Pod>(bytes: &[u8]) -> Vec<T> {
    bytes.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect()
}

/// A world that rejects steps as a whole and then waits to be resumed.
pub(crate) trait Subdivided {
    /// Use another step until the next call.
    fn use_step(&mut self, dt: f32);
    fn queue_steps(&mut self, steps: u32) -> Result<(), Error>;
    /// Fault word and number of accepted steps.
    fn progress(&self) -> Result<[u32; 2], Error>;
    /// Continue after `completed` accepted steps.
    fn clear_fault(&mut self, completed: u32);
    /// Rejected attempts so far.
    fn restarts(&mut self) -> &mut u32;
}

/// Cover `dt` once. After a rejection, the rest continues in steps of half the
/// size, up to `2^levels` smaller.
pub(crate) fn step_subdivided(
    world: &mut impl Subdivided,
    dt: f32,
    levels: u32,
) -> Result<StepReport, Error> {
    if levels > 16 {
        return Err(Error::InvalidInput("at most 16 subdivisions"));
    }
    let mut report = StepReport::default();
    let mut rest = 1;
    let [_, mut completed] = world.progress()?;
    loop {
        report.attempts += 1;
        world.use_step(dt / (1u32 << report.subdivision_level) as f32);
        world.queue_steps(rest)?;
        let [fault, now] = world.progress()?;
        rest -= now.wrapping_sub(completed);
        completed = now;
        if fault == 0 {
            break;
        }
        *world.restarts() += 1;
        if report.subdivision_level == levels {
            break;
        }
        report.subdivision_level += 1;
        rest *= 2;
        world.clear_fault(completed);
    }
    world.use_step(dt);
    report.restarts = *world.restarts();
    Ok(report)
}

/// Power of two that turns `value` into about `target`.
pub(crate) fn fixed_scale(value: f32, target: f32) -> f32 {
    (target / value).log2().floor().clamp(-60.0, 60.0).exp2()
}
