//! GPU soft bodies of any size, solved with colored XPBD.

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    cpu::{LatticeShape, SoftBodyDesc, SoftCollision},
    gpu::readback,
    kernel::dispatch,
    robot::{allocate, upload},
    world::{bounded, lane, xyz},
    Error, GpuContext, Settings, WorldStatus,
};

const MAX_COLORS: usize = 256;
const MAX_NODES: usize = 1 << 17;
const MAX_CONSTRAINTS: usize = 1 << 18;
const FAR: f32 = f32::MAX;
const TARGET: u32 = 2;
const SURFACE: u32 = 3;
const FORCE_OFFSET: usize = 48;

/// A horizontal plate that pushes nodes down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Platen {
    pub height: f32,
    /// Half its size along X and Y.
    pub half_extents: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftSettings {
    pub step: Settings,
    /// Velocity decay rate in 1/s.
    pub damping: f32,
    /// A step that moves a node faster than this is rejected.
    pub max_speed: f32,
    /// A step that moves a node farther than this is rejected.
    pub max_displacement: f32,
    /// Lowest height of any free node, with Z up.
    pub floor: Option<f32>,
    /// Horizontal velocity that a node on the floor keeps after each step.
    pub floor_grip: f32,
}

impl Default for SoftSettings {
    fn default() -> Self {
        Self {
            step: Settings { dt: 1.0 / 120.0, iterations: 12, gravity: [0.0, 0.0, -4.0] },
            damping: 0.8,
            max_speed: 1.0e6,
            max_displacement: 1.0e6,
            floor: None,
            floor_grip: 1.0,
        }
    }
}

/// A plane that holds an interpolated point of three nodes, with friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceLimit {
    /// Barycentric weights of the slot's nodes.
    pub weights: [f32; 3],
    pub stiffness: f32,
    pub normal: [f32; 3],
    /// Largest allowed coordinate along the normal.
    pub limit: f32,
    /// Friction pulls the point toward here.
    pub anchor: [f32; 3],
    /// Bound of the tangential multiplier, in kg·m.
    pub max_tangent_multiplier: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftNodeState {
    pub position: [f32; 3],
    pub inverse_mass: f32,
    pub velocity: [f32; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoftSnapshot {
    pub nodes: Vec<SoftNodeState>,
    /// Force of each target slot on its node, averaged over the last step.
    pub target_forces: Vec<[f32; 3]>,
    /// Force of each surface slot on its point.
    pub surface_forces: Vec<[f32; 3]>,
    pub status: WorldStatus,
    pub completed_steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    gravity_dt: [f32; 4],
    counts: [u32; 4],
    limits: [f32; 4],
    planes: [f32; 4],
    held: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConstraintRecord {
    nodes: [u32; 4],
    rest: f32,
    compliance: f32,
    kind: u32,
    slot: u32,
}

pub(crate) struct SoftPipelines {
    layouts: [wgpu::BindGroupLayout; 2],
    predict: wgpu::ComputePipeline,
    reset: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
    project_colors: wgpu::ComputePipeline,
    limit: wgpu::ComputePipeline,
    check: wgpu::ComputePipeline,
    commit: wgpu::ComputePipeline,
}

impl SoftPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fidgets soft bodies"),
            source: wgpu::ShaderSource::Wgsl(include_str!("soft.wgsl").into()),
        });
        let entry = |binding, ty, has_dynamic_offset| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset, min_binding_size: None },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let state: Vec<_> = [false, false, true, false, true, false]
            .into_iter()
            .zip(0..)
            .map(|(read_only, binding)| entry(binding, storage(read_only), false))
            .chain([entry(6, wgpu::BufferBindingType::Uniform, false)])
            .collect();
        let batch = [entry(0, wgpu::BufferBindingType::Uniform, true)];
        let layouts = [&state[..], &batch].map(|entries| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Fidgets soft bodies"),
                entries,
            })
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets soft bodies"),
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
            predict: pipeline("soft_predict"),
            reset: pipeline("soft_reset"),
            project: pipeline("soft_project"),
            project_colors: pipeline("soft_project_colors"),
            limit: pipeline("soft_limit"),
            check: pipeline("soft_check"),
            commit: pipeline("soft_commit"),
            layouts,
        }
    }
}

/// Split constraints into classes that share no node, in greedy order.
pub(crate) fn color_constraints<const N: usize>(
    constraints: &[[u32; N]],
    nodes: usize,
) -> Result<Vec<Vec<u32>>, Error> {
    let mut used = vec![[0u64; MAX_COLORS / 64]; nodes];
    let mut colors: Vec<Vec<u32>> = Vec::new();
    for (index, constraint) in constraints.iter().enumerate() {
        let mut taken = [0u64; MAX_COLORS / 64];
        for &node in constraint {
            for (taken, used) in taken.iter_mut().zip(used[node as usize]) {
                *taken |= used;
            }
        }
        let color = taken
            .iter()
            .enumerate()
            .find(|(_, word)| **word != u64::MAX)
            .map(|(word, bits)| 64 * word + bits.trailing_ones() as usize)
            .ok_or(Error::InvalidInput("soft body topology exceeds 256 colors"))?;
        if colors.len() <= color {
            colors.resize(color + 1, Vec::new());
        }
        colors[color].push(index as u32);
        for &node in constraint {
            used[node as usize][color / 64] |= 1 << (color % 64);
        }
    }
    Ok(colors)
}

/// Colors up to this size can share a dispatch.
const SMALL_COLOR: u32 = 256;

/// A dispatch of the solver: one color, or several small ones.
#[derive(Clone, Copy)]
struct Batch {
    /// Index of its uniform slot.
    slot: u32,
    count: u32,
    small: bool,
}

/// Soft bodies in GPU storage. One description may hold several separate
/// bodies. Constraints of one color solve in parallel.
pub struct SoftWorld {
    context: GpuContext,
    settings: SoftSettings,
    params: Params,
    initial: Vec<[[f32; 4]; 2]>,
    pub(crate) accepted: wgpu::Buffer,
    pub(crate) work: wgpu::Buffer,
    constraints: wgpu::Buffer,
    multipliers: wgpu::Buffer,
    pub(crate) targets: wgpu::Buffer,
    pub(crate) status: wgpu::Buffer,
    uniform: wgpu::Buffer,
    bindings: [wgpu::BindGroup; 2],
    batches: Vec<Batch>,
    /// If one dispatch takes all colors, the slot of a batch that repeats it for
    /// all iterations. The next one also limits the nodes.
    whole: Option<u32>,
    batch_stride: u32,
    edge_colors: Vec<Vec<u32>>,
    volume_colors: Vec<Vec<u32>>,
    /// Index of each slot's constraint.
    target_constraints: Vec<u32>,
    surface_constraints: Vec<u32>,
    surface_normals: Vec<[f32; 3]>,
    /// Constraint of the pointer.
    pointer: Option<u32>,
}

impl SoftWorld {
    /// Build one of the archived lattices, on their floor.
    pub fn lattice(context: &GpuContext, shape: LatticeShape) -> Result<Self, Error> {
        let settings = SoftSettings {
            damping: if shape == LatticeShape::Press { 2.2 } else { 0.8 },
            floor: Some(0.18),
            floor_grip: 0.85,
            ..Default::default()
        };
        Self::new(context, settings, &shape.description(), &[], &[])
    }

    /// `target_nodes` and `surface_nodes` reserve slots for `set_target` and
    /// `set_surface_limit`. Several slots may refer to the same node.
    pub fn new(
        context: &GpuContext,
        settings: SoftSettings,
        description: &SoftBodyDesc,
        target_nodes: &[u32],
        surface_nodes: &[[u32; 3]],
    ) -> Result<Self, Error> {
        Self::with_pointer(context, settings, description, target_nodes, surface_nodes, false)
    }

    /// A pointer adds a target slot whose node may change.
    pub(crate) fn with_pointer(
        context: &GpuContext,
        settings: SoftSettings,
        description: &SoftBodyDesc,
        target_nodes: &[u32],
        surface_nodes: &[[u32; 3]],
        pointer: bool,
    ) -> Result<Self, Error> {
        settings.step.validate()?;
        description.validate()?;
        let positive = |value: f32| value.is_finite() && value > 0.0;
        if !(0.0..=1.0e6).contains(&settings.damping)
            || !positive(settings.max_speed)
            || !positive(settings.max_displacement)
            || !settings.floor.is_none_or(f32::is_finite)
            || !(0.0..=1.0).contains(&settings.floor_grip)
        {
            return Err(Error::InvalidInput("invalid soft body settings"));
        }
        if description.collision != SoftCollision::Disabled {
            return Err(Error::InvalidInput("a soft GPU world has no surface contact of its own"));
        }
        let count = description.nodes.len();
        if target_nodes.iter().any(|&node| node as usize >= count)
            || surface_nodes.iter().any(|&[a, b, c]| {
                [a, b, c].iter().any(|&node| node as usize >= count) || a == b || a == c || b == c
            })
        {
            return Err(Error::InvalidInput("soft body slots need distinct existing nodes"));
        }
        let total = description.edges.len()
            + description.tetrahedra.len()
            + target_nodes.len()
            + surface_nodes.len()
            + usize::from(pointer);
        if count > MAX_NODES || total > MAX_CONSTRAINTS {
            return Err(Error::InvalidInput(
                "soft worlds support at most 131072 nodes and 262144 constraints",
            ));
        }

        let mut records = Vec::with_capacity(total.max(1));
        let mut batches: Vec<[u32; 4]> = Vec::new();
        let mut place = |colors: &[Vec<u32>], record: &dyn Fn(usize) -> ConstraintRecord| {
            let mut places = vec![0; colors.iter().map(Vec::len).sum()];
            for color in colors {
                batches.push([records.len() as u32, color.len() as u32, 0, 0]);
                for &index in color {
                    places[index as usize] = records.len() as u32;
                    records.push(record(index as usize));
                }
            }
            places
        };
        let edge_colors = color_constraints(&description.edges, count)?;
        let materials: Vec<_> = description.edge_materials().collect();
        place(&edge_colors, &|index| {
            let [a, b] = description.edges[index];
            let [rest, compliance] = materials[index];
            ConstraintRecord { nodes: [a, b, 0, 0], rest, compliance, kind: 0, slot: 0 }
        });
        let volume_colors = color_constraints(&description.tetrahedra, count)?;
        let materials: Vec<_> = description.volume_materials().collect();
        place(&volume_colors, &|index| {
            let nodes = description.tetrahedra[index];
            let [rest, compliance] = materials[index];
            ConstraintRecord { nodes, rest, compliance, kind: 1, slot: 0 }
        });
        let slot_record = |nodes, kind, slot: usize| ConstraintRecord {
            nodes,
            rest: 0.0,
            compliance: 0.0,
            kind,
            slot: slot as u32,
        };
        let single: Vec<_> = target_nodes.iter().map(|&node| [node]).collect();
        let target_constraints = place(&color_constraints(&single, count)?, &|index| {
            slot_record([target_nodes[index], 0, 0, 0], TARGET, index)
        });
        let surface_constraints = place(&color_constraints(surface_nodes, count)?, &|index| {
            let [a, b, c] = surface_nodes[index];
            slot_record([a, b, c, 0], SURFACE, target_nodes.len() + 4 * index)
        });
        let pointer_lane = target_nodes.len() + 4 * surface_nodes.len();
        let pointer = pointer
            .then(|| place(&[vec![0]], &|_| slot_record([0; 4], TARGET, pointer_lane))[0]);
        if records.is_empty() {
            records.push(ConstraintRecord::zeroed());
        }

        let initial: Vec<_> = description
            .nodes
            .iter()
            .map(|node| {
                let inverse_mass = if node.mass > 0.0 { node.mass.recip() } else { 0.0 };
                [lane(node.position.to_array(), inverse_mass), lane(node.velocity.to_array(), 0.0)]
            })
            .collect();
        let device = &context.device;
        let limits = device.limits();
        let largest = (64 * count).max(32 * records.len()) as u64;
        if limits.max_storage_buffers_per_shader_stage < 6
            || limits.max_uniform_buffers_per_shader_stage < 2
            || largest > limits.max_buffer_size
            || largest > u64::from(limits.max_storage_buffer_binding_size)
        {
            return Err(Error::DeviceLimits);
        }
        let storage = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
        let step = settings.step;
        let params = Params {
            gravity_dt: lane(step.gravity, step.dt),
            counts: [count as u32, total as u32, u32::MAX, step.iterations],
            limits: [
                (-settings.damping * step.dt).exp(),
                settings.max_speed,
                settings.max_displacement,
                settings.floor_grip,
            ],
            planes: [settings.floor.unwrap_or(-FAR), FAR, 0.0, 0.0],
            held: [0.0; 4],
        };
        let accepted = upload(device, "Fidgets soft nodes", &initial, storage);
        let work = allocate(device, "Fidgets soft workspace", 64 * count as u64, storage);
        // Runs of small colors take one dispatch. Their batches follow the constraints.
        let colors = std::mem::take(&mut batches);
        let mut steps: Vec<Batch> = Vec::new();
        for run in colors.chunk_by(|a, b| a[1].max(b[1]) <= SMALL_COLOR) {
            let (slot, small) = (batches.len() as u32, run[0][1] <= SMALL_COLOR);
            if small {
                batches.push([records.len() as u32, run.len() as u32, 0, 0]);
                records.extend(run.iter().map(|&[first, size, ..]| ConstraintRecord {
                    nodes: [first, size, 0, 0],
                    ..ConstraintRecord::zeroed()
                }));
            } else {
                batches.push(run[0]);
            }
            steps.push(Batch { slot, count: run[0][1], small });
        }
        let whole = (steps.len() == 1 && steps[0].small).then(|| {
            let [first, count, ..] = batches[0];
            batches.extend([[first, count, 1, 0], [first, count, 1, 1]]);
            1
        });
        let constraints = upload(
            device,
            "Fidgets soft constraints",
            &records,
            Usage::STORAGE | Usage::COPY_DST,
        );
        let multipliers =
            allocate(device, "Fidgets soft multipliers", 32 * records.len() as u64, storage);
        let target_lanes = (pointer_lane + usize::from(pointer.is_some())).max(1);
        let targets = allocate(device, "Fidgets soft targets", 16 * target_lanes as u64, storage);
        let status = allocate(device, "Fidgets soft status", 8, storage);
        let uniform =
            upload(device, "Fidgets soft settings", &[params], Usage::UNIFORM | Usage::COPY_DST);
        // Dynamic uniform offsets have a device-dependent alignment.
        let batch_stride = limits.min_uniform_buffer_offset_alignment.max(16);
        let mut batch_bytes = vec![0u8; batches.len().max(1) * batch_stride as usize];
        for (slot, batch) in batch_bytes.chunks_exact_mut(batch_stride as usize).zip(&batches) {
            slot[..16].copy_from_slice(bytemuck::bytes_of(batch));
        }
        let batch_buffer =
            upload(device, "Fidgets soft color batches", &batch_bytes, Usage::UNIFORM);
        let pipelines = context.soft();
        let state = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets soft world"),
            layout: &pipelines.layouts[0],
            entries: &[&accepted, &work, &constraints, &multipliers, &targets, &status, &uniform]
                .into_iter()
                .zip(0..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let batch = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets soft color batches"),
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
        Ok(Self {
            context: context.clone(),
            settings,
            params,
            initial,
            accepted,
            work,
            constraints,
            pointer,
            multipliers,
            targets,
            status,
            uniform,
            bindings: [state, batch],
            batches: steps,
            whole,
            batch_stride,
            edge_colors,
            volume_colors,
            target_constraints,
            surface_constraints,
            surface_normals: vec![[0.0; 3]; surface_nodes.len()],
        })
    }

    pub fn settings(&self) -> SoftSettings {
        self.settings
    }

    /// Edge indices by color, in the order they are solved.
    pub fn edge_colors(&self) -> &[Vec<u32>] {
        &self.edge_colors
    }

    /// Tetrahedron indices by color, in the order they are solved.
    pub fn volume_colors(&self) -> &[Vec<u32>] {
        &self.volume_colors
    }

    fn write_params(&self) {
        self.context.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.params));
    }

    fn write_targets(&self, lane: usize, values: &[[f32; 4]]) {
        let bytes = bytemuck::cast_slice(values);
        self.context.queue.write_buffer(&self.targets, 16 * lane as u64, bytes);
    }

    /// Pull a slot's node toward a point with a spring in N/m, or let it go.
    pub fn set_target(
        &mut self,
        slot: usize,
        target: Option<([f32; 3], f32)>,
    ) -> Result<(), Error> {
        let (position, stiffness) = target.unwrap_or_default();
        if slot >= self.target_constraints.len()
            || !bounded(position, 2.0_f32.powi(30))
            || (target.is_some() && !(1.0e-6..=1.0e12).contains(&stiffness))
        {
            return Err(Error::InvalidInput("invalid soft body target"));
        }
        self.write_targets(slot, &[lane(position, stiffness)]);
        Ok(())
    }

    /// Hold a slot's surface point behind a plane, or let it go.
    pub fn set_surface_limit(
        &mut self,
        slot: usize,
        limit: Option<SurfaceLimit>,
    ) -> Result<(), Error> {
        let invalid = Err(Error::InvalidInput("invalid soft body contact"));
        if slot >= self.surface_constraints.len() {
            return invalid;
        }
        let mut lanes = [[0.0; 4]; 3];
        if let Some(limit) = limit {
            let length: f32 = limit.normal.iter().map(|x| x * x).sum();
            let sum: f32 = limit.weights.iter().sum();
            if limit.weights.iter().any(|weight| !(0.0..=1.0).contains(weight))
                || (sum - 1.0).abs() > 1e-4
                || (length - 1.0).abs() > 1e-4
                || !(1.0e-6..=1.0e12).contains(&limit.stiffness)
                || !limit.limit.is_finite()
                || !bounded(limit.anchor, 2.0_f32.powi(30))
                || !(0.0..=1.0e12).contains(&limit.max_tangent_multiplier)
            {
                return invalid;
            }
            self.surface_normals[slot] = limit.normal;
            lanes = [
                lane(limit.weights, limit.stiffness),
                lane(limit.normal, limit.limit),
                lane(limit.anchor, limit.max_tangent_multiplier),
            ];
        }
        self.write_targets(self.target_constraints.len() + 4 * slot, &lanes);
        Ok(())
    }

    /// Pull any node with the pointer's spring, or let it go.
    pub(crate) fn set_pointer(&mut self, pull: Option<(u32, [f32; 3], f32)>) {
        let Some(pointer) = self.pointer else { return };
        let lane_index = self.target_constraints.len() + 4 * self.surface_constraints.len();
        let (node, target, stiffness) = pull.unwrap_or_default();
        let offset = u64::from(pointer) * size_of::<ConstraintRecord>() as u64;
        self.context.queue.write_buffer(&self.constraints, offset, bytemuck::bytes_of(&node));
        self.write_targets(lane_index, &[lane(target, stiffness)]);
    }

    /// Change the size of later steps.
    pub(crate) fn use_dt(&mut self, dt: f32) {
        self.params.gravity_dt[3] = dt;
        self.params.limits[0] = (-self.settings.damping * dt).exp();
        self.write_params();
    }

    /// Continue from the last accepted step after a rejection.
    pub(crate) fn clear_fault(&self) {
        self.context.queue.write_buffer(&self.status, 0, &[0; 4]);
    }

    /// Move a node a fixed part of the way to a point in every iteration, as
    /// the archived pointer does, or release it.
    pub fn set_grab(&mut self, grab: Option<(usize, [f32; 3])>) -> Result<(), Error> {
        self.params.counts[2] = u32::MAX;
        if let Some((node, target)) = grab {
            if node >= self.initial.len() || !bounded(target, 2.0_f32.powi(30)) {
                return Err(Error::InvalidInput("invalid soft body grab"));
            }
            self.params.counts[2] = node as u32;
            self.params.held = lane(target, 0.18);
        }
        self.write_params();
        Ok(())
    }

    /// Place, move or remove a plate that pushes nodes down.
    pub fn set_platen(&mut self, platen: Option<Platen>) -> Result<(), Error> {
        let [floor, ..] = self.params.planes;
        self.params.planes = match platen {
            Some(Platen { height, half_extents: [x, y] }) => {
                if !height.is_finite() || height < floor || !(x > 0.0 && y > 0.0) {
                    return Err(Error::InvalidInput("invalid platen"));
                }
                [floor, height, x, y]
            }
            None => [floor, FAR, 0.0, 0.0],
        };
        self.write_params();
        Ok(())
    }

    /// Replace the external force on every node. Forces persist.
    pub fn set_forces(&mut self, forces: &[[f32; 3]]) -> Result<(), Error> {
        if forces.len() != self.initial.len()
            || !forces.iter().all(|&force| bounded(force, 2.0_f32.powi(40)))
        {
            return Err(Error::InvalidInput("soft bodies take one finite force per node"));
        }
        for (node, &force) in forces.iter().enumerate() {
            let offset = (64 * node + FORCE_OFFSET) as u64;
            self.context.queue.write_buffer(&self.work, offset, bytemuck::bytes_of(&force));
        }
        Ok(())
    }

    /// Restore the initial state. Slots, forces and the platen stay as set.
    pub fn reset(&mut self) {
        let queue = &self.context.queue;
        queue.write_buffer(&self.accepted, 0, bytemuck::cast_slice(&self.initial));
        queue.write_buffer(&self.status, 0, &[0; 8]);
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        commands.clear_buffer(&self.multipliers, 0, None);
        queue.submit([commands.finish()]);
    }

    /// Queue fixed intervals. A rejected interval freezes the world until reset.
    pub fn advance(&mut self, steps: u32) -> Result<(), Error> {
        let mut commands = self.context.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            for _ in 0..steps {
                self.encode_step(&mut pass);
            }
        }
        self.context.queue.submit([commands.finish()]);
        Ok(())
    }

    fn encode_step(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.predict(pass);
        self.solve(pass, None::<fn(&mut wgpu::ComputePass<'_>)>);
        self.commit(pass);
    }

    fn run(&self, pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline, items: u32) {
        pass.set_bind_group(0, &self.bindings[0], &[]);
        pass.set_bind_group(1, &self.bindings[1], &[0]);
        dispatch(pass, pipeline, items);
    }

    pub(crate) fn predict(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.run(pass, &self.context.soft().predict, self.params.counts[0]);
    }

    /// Solve from the prediction. `contacts`, if there are any, runs after the elements of every
    /// iteration and may bind groups of its own.
    pub(crate) fn solve(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        contacts: Option<impl Fn(&mut wgpu::ComputePass<'_>)>,
    ) {
        let pipelines = self.context.soft();
        let [nodes, constraints, _, iterations] = self.params.counts;
        self.run(pass, &pipelines.reset, nodes.max(constraints));
        let [floor, plate, ..] = self.params.planes;
        let limited = floor > -FAR || plate < FAR || self.params.counts[2] != u32::MAX;
        let project = |pass: &mut wgpu::ComputePass<'_>, batch: Batch| {
            pass.set_bind_group(1, &self.bindings[1], &[batch.slot * self.batch_stride]);
            if batch.small {
                pass.set_pipeline(&pipelines.project_colors);
                pass.dispatch_workgroups(1, 1, 1);
            } else {
                dispatch(pass, &pipelines.project, batch.count);
            }
        };
        if let (None, Some(first)) = (&contacts, self.whole) {
            let slot = first + u32::from(limited);
            project(pass, Batch { slot, count: 0, small: true });
            return;
        }
        for _ in 0..iterations {
            pass.set_bind_group(0, &self.bindings[0], &[]);
            for &batch in &self.batches {
                project(pass, batch);
            }
            if let Some(contacts) = &contacts {
                contacts(pass);
            }
            if limited {
                self.run(pass, &pipelines.limit, nodes);
            }
        }
    }

    /// Check the solution and publish it, unless the world has been rejected.
    pub(crate) fn check(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.run(pass, &self.context.soft().check, self.params.counts[0]);
    }

    pub(crate) fn publish(&self, pass: &mut wgpu::ComputePass<'_>) {
        let [nodes, constraints, ..] = self.params.counts;
        self.run(pass, &self.context.soft().commit, nodes.max(constraints));
    }

    fn commit(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.check(pass);
        self.publish(pass);
    }

    /// Two vec4 lanes per node: position with inverse mass, then velocity.
    pub fn accepted_buffer(&self) -> &wgpu::Buffer {
        &self.accepted
    }

    pub(crate) fn gpu(&self) -> &GpuContext {
        &self.context
    }

    pub fn snapshot(&mut self) -> Result<SoftSnapshot, Error> {
        let device = &self.context.device;
        let slots: Vec<_> =
            self.target_constraints.iter().chain(&self.surface_constraints).copied().collect();
        let state_bytes = self.accepted.size();
        let size = state_bytes + 8 + 16 * slots.len() as u64;
        let staging =
            allocate(device, "Fidgets soft snapshot", size, Usage::MAP_READ | Usage::COPY_DST);
        let mut commands = device.create_command_encoder(&Default::default());
        commands.copy_buffer_to_buffer(&self.accepted, 0, &staging, 0, state_bytes);
        commands.copy_buffer_to_buffer(&self.status, 0, &staging, state_bytes, 8);
        for (slot, constraint) in slots.iter().enumerate() {
            let from = 32 * u64::from(*constraint) + 16;
            let to = state_bytes + 8 + 16 * slot as u64;
            commands.copy_buffer_to_buffer(&self.multipliers, from, &staging, to, 16);
        }
        let dt = self.settings.step.dt;
        let scale = 1.0 / (dt * dt);
        readback(&self.context, commands, &staging, size, |bytes| {
            let (state, rest) = bytes.split_at(state_bytes as usize);
            let (status, slots) = rest.split_at(8);
            let [fault, completed_steps] = bytemuck::pod_read_unaligned::<[u32; 2]>(status);
            let lanes: Vec<[f32; 4]> =
                slots.chunks_exact(16).map(bytemuck::pod_read_unaligned).collect();
            let (targets, surfaces) = lanes.split_at(self.target_constraints.len());
            SoftSnapshot {
                nodes: unpack_nodes(state),
                target_forces: targets.iter().map(|&row| xyz(row).map(|x| x * scale)).collect(),
                surface_forces: surfaces
                    .iter()
                    .zip(&self.surface_normals)
                    .map(|(row, normal)| {
                        std::array::from_fn(|axis| (row[axis + 1] - normal[axis] * row[0]) * scale)
                    })
                    .collect(),
                status: if fault == 0 { WorldStatus::Ready } else { WorldStatus::Rejected },
                completed_steps,
            }
        })
    }
}

pub(crate) fn unpack_nodes(bytes: &[u8]) -> Vec<SoftNodeState> {
    bytes
        .chunks_exact(32)
        .map(|bytes| {
            let [position, velocity] = bytemuck::pod_read_unaligned::<[[f32; 4]; 2]>(bytes);
            SoftNodeState {
                position: xyz(position),
                inverse_mass: position[3],
                velocity: xyz(velocity),
            }
        })
        .collect()
}
