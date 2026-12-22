//! Large-graph path of [`RobotWorld`](crate::RobotWorld): a device broad phase
//! and a solver that spends one dispatch per color.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use wgpu::BufferUsages as Usage;

use crate::{
    gpu::rigid_shader,
    robot::{allocate, upload, CONTACT_BYTES},
    robot_interval::Stage,
    Error,
};

pub(crate) const MAX_BODIES: usize = 65_536;
pub(crate) const MAX_JOINTS: usize = 32_768;
const MAX_COLLIDERS: usize = 131_072;
const MANIFOLD_CAPACITY: usize = 8;
/// Colors with a dispatch of their own.
const USUAL_COLORS: usize = 8;
/// Bodies that one workgroup solves.
const COLOR_BATCH: usize = 4;
/// An odd count leaves the final colors where the next interval starts.
const COLOR_ROUNDS: usize = 15;
const SORT_BLOCK: usize = 256;
const DIGITS: usize = 16;
const SHORT_SCAN: usize = 32_768;
const MORTON_BITS: u32 = 24;
const TREE_ARITY: usize = 4;
/// Worlds of up to this many bodies run many short stages in one workgroup.
/// They have a multiple of that of colliders and joints at most.
const SMALL: usize = 256;
const NO_COLOR: u32 = 15;
const ACCEPTED_HEADER: usize = 4;

// Word offsets of the fixed arrays in large_scratch.wgsl.
const SCHEDULE_WORD: usize = MAX_BODIES * 28;
pub(crate) const HISTORY_WORD: usize = SCHEDULE_WORD + 8;
const ADJACENCY_WORD: usize = HISTORY_WORD + MAX_JOINTS * (2 * 20 + 8 + 12);

macro_rules! large_solver_shader {
    ($($source:expr),* $(,)?) => {
        rigid_shader!(
            include_str!("robot_collision.wgsl"),
            include_str!("robot_contact.wgsl"),
            include_str!("large_scratch.wgsl"),
            $($source,)*
        )
    };
}
const GRAPH: &str = large_solver_shader!(
    include_str!("robot_soil_data.wgsl"),
    include_str!("robot_reach.wgsl"),
    include_str!("large_graph.wgsl"),
);
const PREPARE: &str = large_solver_shader!(
    include_str!("robot_soil_data.wgsl"),
    include_str!("robot_soil.wgsl"),
    include_str!("robot_manifold.wgsl"),
    include_str!("robot_convex.wgsl"),
    include_str!("robot_prepare_pairs.wgsl"),
    include_str!("robot_reach.wgsl"),
    include_str!("large_prepare.wgsl"),
    include_str!("robot_prepare.wgsl"),
);
const PREPARE_TERRAIN: &str = large_solver_shader!(
    include_str!("robot_soil_data.wgsl"),
    include_str!("robot_soil.wgsl"),
    include_str!("robot_heightfield.wgsl"),
    include_str!("robot_manifold.wgsl"),
    include_str!("robot_convex.wgsl"),
    include_str!("robot_height_manifold.wgsl"),
    include_str!("robot_prepare_terrain.wgsl"),
    include_str!("robot_reach.wgsl"),
    include_str!("large_prepare.wgsl"),
    include_str!("robot_prepare.wgsl"),
);
const SOLVE: &str = large_solver_shader!(
    "
    fn solve_joint(id: u32) -> JointRecord { return robot_joints[id]; }
    fn solve_joint_initial(id: u32) -> JointInitial { return robot_scratch.joint_initial[id]; }
    fn write_solve_joint_initial(id: u32, initial: JointInitial) {
        robot_scratch.joint_initial[id] = initial;
    }
    fn solve_candidate(id: u32) -> Body { return candidates[id]; }
    fn valid_solve_body(id: u32, body: Body) -> bool { return valid_body(body); }
    fn solve_rotation(id: u32, orientation: vec4<f32>) -> mat3x3<f32> {
        return rotation_matrix(orientation);
    }
    ",
    include_str!("robot_primal.wgsl"),
    include_str!("robot_joint.wgsl"),
    include_str!("robot_constraint.wgsl"),
    include_str!("robot_rows.wgsl"),
    include_str!("large_solve.wgsl"),
);
const ARGS: &str = include_str!("large_args.wgsl");

pub(crate) struct LargePipelines {
    stage_layout: wgpu::BindGroupLayout,
    bounds: wgpu::ComputePipeline,
    count_digits: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    scan_short: wgpu::ComputePipeline,
    scan_up: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_down: wgpu::ComputePipeline,
    refit: wgpu::ComputePipeline,
    count_pairs: wgpu::ComputePipeline,
    accept_pairs: wgpu::ComputePipeline,
    write_pairs: wgpu::ComputePipeline,
    incidence: wgpu::ComputePipeline,
    clear_ranges: wgpu::ComputePipeline,
    body_ranges: wgpu::ComputePipeline,
    color_start: wgpu::ComputePipeline,
    color_round: wgpu::ComputePipeline,
    color_finish: wgpu::ComputePipeline,
    count_rows: wgpu::ComputePipeline,
    body_rows: wgpu::ComputePipeline,
    write_rows: wgpu::ComputePipeline,
    small_broad: wgpu::ComputePipeline,
    small_graph: wgpu::ComputePipeline,
    prepare: [wgpu::ComputePipeline; 2],
    prepare_terrain: [wgpu::ComputePipeline; 2],
    solve: [SolvePipelines; 2],
    pair_args: wgpu::ComputePipeline,
    color_args: wgpu::ComputePipeline,
}

struct SolvePipelines {
    stage_joints: wgpu::ComputePipeline,
    solve_color: wgpu::ComputePipeline,
    solve_rest: wgpu::ComputePipeline,
    iterate: wgpu::ComputePipeline,
    joint_duals: wgpu::ComputePipeline,
    contact_duals: wgpu::ComputePipeline,
    finalize: wgpu::ComputePipeline,
    publish_contacts: wgpu::ComputePipeline,
    publish_state: wgpu::ComputePipeline,
}

impl LargePipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        state_layout: &wgpu::BindGroupLayout,
        layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let stage_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fidgets large-graph stage"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fidgets large-graph layout"),
            bind_group_layouts: &[Some(state_layout), Some(layout), Some(&stage_layout)],
            immediate_size: 0,
        });
        let shader = |label, source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |entry, module: &wgpu::ShaderModule, constants: &[(&str, f64)], layout| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        let graph_module = shader("Fidgets large graph", GRAPH);
        let graph = |entry| pipeline(entry, &graph_module, &[], Some(&pipeline_layout));
        let prepare_module = shader("Fidgets large contact preparation", PREPARE);
        let terrain_module = shader("Fidgets large terrain contact preparation", PREPARE_TERRAIN);
        let solve_module = shader("Fidgets large articulation", SOLVE);
        let args_module = shader("Fidgets large dispatch sizes", ARGS);
        let extended = |module: &wgpu::ShaderModule, entry| {
            [0.0, 1.0].map(|on| {
                pipeline(entry, module, &[("EXTENDED_WORLD", on)], Some(&pipeline_layout))
            })
        };
        let solve = [0.0, 1.0].map(|on| {
            let stage = |entry| {
                pipeline(entry, &solve_module, &[("EXTENDED_WORLD", on)], Some(&pipeline_layout))
            };
            SolvePipelines {
                stage_joints: stage("large_stage_joints"),
                solve_color: stage("large_solve_color"),
                solve_rest: stage("large_solve_rest"),
                iterate: stage("large_iterate"),
                joint_duals: stage("large_joint_duals"),
                contact_duals: stage("large_contact_duals"),
                finalize: stage("large_finalize"),
                publish_contacts: stage("large_publish_contacts"),
                publish_state: stage("large_publish_state"),
            }
        });
        Self {
            bounds: graph("large_bounds"),
            count_digits: graph("large_count_digits"),
            scatter: graph("large_scatter"),
            scan_short: graph("large_scan_short"),
            scan_up: graph("large_scan_up"),
            scan_blocks: graph("large_scan_blocks"),
            scan_down: graph("large_scan_down"),
            refit: graph("large_refit"),
            count_pairs: graph("large_count_pairs"),
            accept_pairs: graph("large_accept_pairs"),
            write_pairs: graph("large_write_pairs"),
            incidence: graph("large_incidence"),
            clear_ranges: graph("large_clear_ranges"),
            body_ranges: graph("large_body_ranges"),
            color_start: graph("large_color_start"),
            color_round: graph("large_color_round"),
            color_finish: graph("large_color_finish"),
            count_rows: graph("large_count_rows"),
            body_rows: graph("large_body_rows"),
            write_rows: graph("large_write_rows"),
            small_broad: graph("large_small_broad"),
            small_graph: graph("large_small_graph"),
            prepare: extended(&prepare_module, "robot_prepare"),
            prepare_terrain: extended(&terrain_module, "robot_prepare"),
            solve,
            pair_args: pipeline("large_pair_args", &args_module, &[], None),
            color_args: pipeline("large_color_args", &args_module, &[], None),
            stage_layout,
        }
    }
}

/// Mirrors `LargeStage`.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct StageRecord {
    source: u32,
    output: u32,
    count: u32,
    shift: u32,
    colliders: u32,
    pair_capacity: u32,
    joints: u32,
    global_count: u32,
    pair_offsets: u32,
    pair_partners: u32,
    pair_history: u32,
    accepted: u32,
    globals: u32,
    filters: u32,
    exclusions: u32,
    bounds: u32,
    nodes: u32,
    node_levels: u32,
    histogram: u32,
    blocks: u32,
    incidence: u32,
    body_ranges: u32,
    color_scratch: u32,
    color_order: u32,
    coupled: u32,
    rows: u32,
    active_points: u32,
    row_scratch: u32,
}

#[derive(Clone, Copy)]
enum Size {
    Groups(u32),
    Pairs,
    Color(u32),
}

struct Step {
    pipeline: wgpu::ComputePipeline,
    offset: u32,
    size: Size,
}

/// One entry per collider that the broad phase reads.
#[derive(Clone, Copy)]
pub(crate) struct Filter {
    pub membership: u32,
    pub mask: u32,
    pub group: i32,
}

pub(crate) struct LargeInputs {
    pub body_count: usize,
    pub joint_slots: usize,
    pub filters: Vec<Filter>,
    /// Half spaces and height fields.
    pub globals: Vec<u32>,
    pub terrain: bool,
    /// Joint slot and neighbor of every body.
    pub joint_arcs: Vec<Vec<[u32; 2]>>,
    /// Pairs of bodies that never collide.
    pub exclusions: Vec<[u32; 2]>,
    /// Bounds of the initial scene.
    pub extent: [[f32; 3]; 2],
    pub pair_capacity: usize,
    pub iterations: u32,
    pub extended: bool,
    /// Reserve words for terms of a coupled world.
    pub coupled: bool,
    /// Dispatch lists at full capacity.
    pub direct: bool,
}

/// Mirrors `COUPLED_WORDS`.
pub(crate) const COUPLED_WORDS: usize = 33;

pub(crate) struct LargeGraph {
    direct: bool,
    pub(crate) pair_capacity: usize,
    extent: [[f32; 3]; 2],
    colliders: usize,
    body_count: usize,
    joint_slots: usize,
    accepted_word: usize,
    root_word: usize,
    color_word: usize,
    /// Word offset in the scratch buffer.
    pub(crate) coupled_word: usize,
    args: wgpu::Buffer,
    stage_bindings: wgpu::BindGroup,
    broad: Vec<Step>,
    graph: Vec<Step>,
    /// Activity stages follow this many steps of `graph`.
    prepare_steps: usize,
    iteration: Vec<Step>,
    /// All iterations at once.
    all_iterations: Option<Vec<Step>>,
    iterations: u32,
    finish: Vec<Step>,
    publish: Vec<Step>,
    pair_args: Stage,
    color_args: Stage,
}

/// Collects the steps and their uniform records.
struct Plan<'a> {
    pipelines: &'a LargePipelines,
    shared: StageRecord,
    records: Vec<StageRecord>,
    steps: Vec<Step>,
    stride: usize,
}

fn groups(items: usize) -> Size {
    Size::Groups(items.max(1).div_ceil(64) as u32)
}

fn blocks(items: usize) -> Size {
    Size::Groups(items.div_ceil(SORT_BLOCK) as u32)
}

impl Plan<'_> {
    fn step(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        size: Size,
        [source, output, count, shift]: [usize; 4],
    ) {
        let offset = (self.records.len() * self.stride) as u32;
        self.records.push(StageRecord {
            source: source as u32,
            output: output as u32,
            count: count as u32,
            shift: shift as u32,
            ..self.shared
        });
        self.steps.push(Step { pipeline: pipeline.clone(), offset, size });
    }

    fn scan(&mut self, words: usize, count: usize) {
        let pipelines = self.pipelines;
        if count <= SHORT_SCAN {
            self.step(&pipelines.scan_short, Size::Groups(1), [words, 0, count, 0]);
            return;
        }
        self.step(&pipelines.scan_up, blocks(count), [words, 0, count, 0]);
        self.step(&pipelines.scan_blocks, Size::Groups(1), [words, 0, count, 0]);
        self.step(&pipelines.scan_down, blocks(count), [words, 0, count, 0]);
    }

    /// Sort `count` keys and values and return where they end up.
    fn sort(&mut self, mut from: usize, mut to: usize, count: usize, bits: u32) -> usize {
        for shift in (0..bits).step_by(4) {
            let words = [from, to, count, shift as usize];
            let histogram = self.shared.histogram as usize;
            self.step(&self.pipelines.count_digits, blocks(count), words);
            self.scan(histogram, DIGITS * count.div_ceil(SORT_BLOCK));
            self.step(&self.pipelines.scatter, blocks(count), words);
            std::mem::swap(&mut from, &mut to);
        }
        from
    }

    fn take(&mut self) -> Vec<Step> {
        std::mem::take(&mut self.steps)
    }
}

impl LargeGraph {
    /// Capacity for a scene that doesn't ask for one. Equal spheres touch at
    /// most twelve others, and each pair counts once.
    pub(crate) fn automatic_capacity(dynamic_colliders: usize) -> usize {
        (16 * dynamic_colliders).max(4096)
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &LargePipelines,
        status: &wgpu::Buffer,
        inputs: LargeInputs,
    ) -> Result<(Self, wgpu::Buffer), Error> {
        let bodies = inputs.body_count;
        let colliders = inputs.filters.len();
        if bodies > MAX_BODIES || inputs.joint_slots > MAX_JOINTS || colliders > MAX_COLLIDERS {
            return Err(Error::InvalidInput(
                "robot worlds support at most 65536 bodies, 32768 joint slots and 131072 colliders",
            ));
        }
        let limits = device.limits();
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let manifold_bytes = (MANIFOLD_CAPACITY * CONTACT_BYTES) as u64;
        // The radix sort scans at most 2^18 words per level.
        let pair_limit = (binding / manifold_bytes).min(1 << 21) as usize;
        let pair_capacity = inputs.pair_capacity.min(pair_limit);

        // Static tables first, then storage that only the device writes.
        let mut words: Vec<u32> = Vec::new();
        let mut arcs = Vec::new();
        for body in &inputs.joint_arcs {
            words.push((arcs.len() / 2) as u32);
            arcs.extend(body.iter().flatten().copied());
        }
        words.push((arcs.len() / 2) as u32);
        words.append(&mut arcs);
        let globals = words.len();
        words.extend(&inputs.globals);
        let filters = words.len();
        for filter in &inputs.filters {
            words.extend([filter.membership, filter.mask, filter.group as u32]);
        }
        let exclusions = words.len();
        let mut excluded = vec![Vec::new(); bodies];
        for [a, b] in inputs.exclusions {
            excluded[a.min(b) as usize].push(a.max(b));
        }
        let mut start = 0;
        for list in &excluded {
            words.push(start);
            start += list.len() as u32;
        }
        words.push(start);
        words.extend(excluded.iter().flatten());
        // Sizes of the tree levels from the leaves' parents to the root.
        let mut sizes = vec![colliders.max(1).div_ceil(TREE_ARITY)];
        while *sizes.last().unwrap() > 1 {
            sizes.push(sizes.last().unwrap().div_ceil(TREE_ARITY));
        }
        let mut levels = Vec::new();
        let mut node_count = 0;
        for &size in sizes.iter().rev() {
            levels.push([node_count, size]);
            node_count += size;
        }
        let node_levels = words.len();
        words.extend(levels.iter().flatten().map(|&word| word as u32));
        let color_word = words.len();
        words.extend(std::iter::repeat_n(NO_COLOR, bodies));

        let mut end = words.len();
        let reserve = |end: &mut usize, count: usize| {
            *end += count;
            *end - count
        };
        let color_b = reserve(&mut end, bodies);
        let color_keys = reserve(&mut end, 2 * bodies);
        let color_order = reserve(&mut end, 16 + 2 * bodies);
        let bounds = reserve(&mut end, 6 * colliders);
        let nodes = reserve(&mut end, 6 * node_count);
        let leaves = [reserve(&mut end, 2 * colliders), reserve(&mut end, 2 * colliders)];
        let pair_offsets = reserve(&mut end, colliders + 1);
        let pair_partners = reserve(&mut end, pair_capacity);
        let pair_history = reserve(&mut end, pair_capacity);
        let entries = 2 * pair_capacity;
        let incidence = [reserve(&mut end, 2 * entries), reserve(&mut end, 2 * entries)];
        let body_ranges = reserve(&mut end, 2 * bodies);
        let sorted = entries.max(colliders).max(bodies);
        let histogram_words = DIGITS * sorted.div_ceil(SORT_BLOCK);
        let histogram = reserve(&mut end, histogram_words);
        let block_sums = reserve(&mut end, histogram_words.max(colliders + 1).div_ceil(SORT_BLOCK));
        // Checkpoints copy the accepted table in whole vec4s.
        let accepted_words = (ACCEPTED_HEADER + colliders + 1 + pair_capacity).next_multiple_of(4);
        end = end.next_multiple_of(4);
        let accepted = reserve(&mut end, accepted_words);

        let coupled = if inputs.coupled {
            reserve(&mut end, COUPLED_WORDS * bodies.max(1))
        } else {
            0
        };

        let small = bodies <= SMALL && inputs.joint_slots <= 4 * SMALL && colliders <= 2 * SMALL;
        let rows = reserve(&mut end, bodies + 1 + MANIFOLD_CAPACITY * entries);
        let row_scratch = reserve(&mut end, entries + 1);
        let points = if small { 1 + MANIFOLD_CAPACITY * pair_capacity } else { 0 };
        let active_points = reserve(&mut end, points);

        let bytes = 4 * (ADJACENCY_WORD + end) as u64;
        if bytes > binding {
            return Err(Error::DeviceLimits);
        }
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fidgets large-graph scratch"),
            size: bytes,
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&scratch, 4 * ADJACENCY_WORD as u64, bytemuck::cast_slice(&words));

        let body_bits = u32::BITS - (bodies as u32).leading_zeros();
        let shared = StageRecord {
            colliders: colliders as u32,
            pair_capacity: pair_capacity as u32,
            joints: inputs.joint_slots as u32,
            global_count: inputs.globals.len() as u32,
            pair_offsets: pair_offsets as u32,
            pair_partners: pair_partners as u32,
            pair_history: pair_history as u32,
            accepted: accepted as u32,
            globals: globals as u32,
            filters: filters as u32,
            exclusions: exclusions as u32,
            bounds: bounds as u32,
            nodes: nodes as u32,
            node_levels: node_levels as u32,
            histogram: histogram as u32,
            blocks: block_sums as u32,
            body_ranges: body_ranges as u32,
            color_scratch: color_word as u32,
            color_order: color_order as u32,
            coupled: coupled as u32,
            rows: rows as u32,
            active_points: active_points as u32,
            row_scratch: row_scratch as u32,
            ..Default::default()
        };
        let mut plan = Plan {
            pipelines,
            shared,
            records: Vec::new(),
            steps: Vec::new(),
            stride: size_of::<StageRecord>()
                .next_multiple_of(limits.min_uniform_buffer_offset_alignment as usize),
        };
        let extended = usize::from(inputs.extended);

        if small {
            let words = [leaves[0], 0, colliders, 0];
            plan.step(&pipelines.small_broad, Size::Groups(1), words);
        } else {
            plan.step(&pipelines.bounds, groups(colliders.max(bodies)), [leaves[0], 0, 0, 0]);
        }
        if colliders > 0 && !small {
            let sorted = plan.sort(leaves[0], leaves[1], colliders, MORTON_BITS) + colliders;
            for (index, &[first, size]) in levels.iter().enumerate().rev() {
                let [source, count, leaf] = match levels.get(index + 1) {
                    Some(&[finer, count]) => [finer, count, 0],
                    None => [sorted, colliders, 1],
                };
                plan.step(&pipelines.refit, groups(size), [source, first, count, leaf]);
            }
            let find = [sorted, 0, 0, levels.len()];
            plan.step(&pipelines.count_pairs, groups(colliders + 1), find);
            plan.scan(pair_offsets, colliders + 1);
            plan.step(&pipelines.accept_pairs, Size::Groups(1), [0; 4]);
            plan.step(&pipelines.write_pairs, groups(colliders), find);
        }
        let broad = plan.take();

        let mut graph = Vec::new();
        if colliders > 0 {
            plan.step(&pipelines.prepare[extended], Size::Pairs, [0; 4]);
            if inputs.terrain {
                plan.step(&pipelines.prepare_terrain[extended], Size::Pairs, [0; 4]);
            }
            graph = plan.take();
        }
        let prepare_steps = graph.len();
        if !small || colliders == 0 {
            plan.step(&pipelines.clear_ranges, groups(2 * bodies), [0; 4]);
        }
        if colliders > 0 {
            let words = [incidence[0], 0, entries, usize::from(small)];
            plan.step(&pipelines.incidence, groups(entries.max(2 * bodies)), words);
            let sorted = plan.sort(incidence[0], incidence[1], entries, body_bits);
            plan.step(&pipelines.body_ranges, groups(entries), [sorted, 0, entries, 0]);
            // Later stages read the values.
            plan.shared.incidence = (sorted + entries) as u32;
        }
        let mut colors = [color_word, color_b];
        let color_histogram_blocks = bodies.div_ceil(SORT_BLOCK).max(1);
        if small {
            let words = [colors[0], colors[1], COLOR_ROUNDS, 0];
            plan.step(&pipelines.small_graph, Size::Groups(1), words);
        } else {
            plan.step(&pipelines.color_start, groups(bodies), [colors[0], colors[1], 0, 0]);
            for _ in 0..COLOR_ROUNDS {
                colors.swap(0, 1);
                plan.step(&pipelines.color_round, groups(bodies), [colors[0], colors[1], 0, 0]);
            }
            plan.step(&pipelines.color_finish, groups(bodies), [colors[1], color_keys, bodies, 0]);
            if bodies > 0 {
                let end = plan.sort(color_keys, color_order + 16, bodies, 4);
                debug_assert_eq!(end, color_order + 16);
            }
            if colliders > 0 {
                plan.step(&pipelines.count_rows, Size::Pairs, [0; 4]);
            }
            plan.step(&pipelines.body_rows, groups(bodies + 1), [0; 4]);
            plan.scan(rows, bodies + 1);
            if colliders > 0 {
                plan.step(&pipelines.write_rows, Size::Pairs, [0; 4]);
            }
        }
        let solve = &pipelines.solve[extended];
        plan.step(&solve.stage_joints, groups(inputs.joint_slots), [0; 4]);
        graph.extend(plan.take());

        let mut all_iterations = None;
        if small {
            let turns = inputs.iterations as usize;
            plan.step(&solve.iterate, Size::Groups(1), [0, 0, turns, 0]);
            all_iterations = Some(plan.take());
            plan.step(&solve.iterate, Size::Groups(1), [0, 0, 1, 0]);
        } else {
            for color in 0..USUAL_COLORS {
                plan.step(&solve.solve_color, Size::Color(color as u32), [color, 0, 0, 0]);
            }
            plan.step(&solve.solve_rest, Size::Color(USUAL_COLORS as u32), [0; 4]);
            if inputs.joint_slots > 0 {
                plan.step(&solve.joint_duals, groups(inputs.joint_slots), [0; 4]);
            }
            plan.step(&solve.contact_duals, Size::Pairs, [0; 4]);
        }
        let iteration = plan.take();
        plan.step(&solve.finalize, groups(bodies.max(inputs.joint_slots)), [0; 4]);
        let finish = plan.take();
        plan.step(&solve.publish_contacts, Size::Pairs, [0; 4]);
        let state_items = (colliders + 1).max(inputs.joint_slots);
        plan.step(&solve.publish_state, groups(state_items), [0, 0, 0, COLOR_ROUNDS]);
        let publish = plan.take();

        let mut uniform = vec![0u8; plan.records.len() * plan.stride];
        for (slot, record) in uniform.chunks_exact_mut(plan.stride).zip(&plan.records) {
            slot[..size_of::<StageRecord>()].copy_from_slice(bytemuck::bytes_of(record));
        }
        let uniform = upload(device, "Fidgets large-graph stages", &uniform, Usage::UNIFORM);
        let stage_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fidgets large-graph stages"),
            layout: &pipelines.stage_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: std::num::NonZeroU64::new(size_of::<StageRecord>() as u64),
                }),
            }],
        });
        let args = allocate(
            device,
            "Fidgets large-graph dispatch sizes",
            16 * (2 + USUAL_COLORS) as u64,
            Usage::STORAGE | Usage::INDIRECT,
        );
        let args_layout = upload(
            device,
            "Fidgets large-graph dispatch layout",
            &[
                SCHEDULE_WORD as u32,
                (ADJACENCY_WORD + histogram) as u32,
                color_histogram_blocks as u32,
                (ADJACENCY_WORD + color_order) as u32,
            ],
            Usage::UNIFORM,
        );
        let args_stage = |pipeline: &wgpu::ComputePipeline| {
            Stage::single(
                device,
                pipeline,
                &[(0, status), (1, &scratch), (2, &args), (3, &args_layout)],
            )
        };
        let result = Self {
            direct: inputs.direct,
            pair_capacity,
            extent: inputs.extent,
            colliders,
            body_count: bodies,
            joint_slots: inputs.joint_slots,
            accepted_word: ADJACENCY_WORD + accepted,
            root_word: ADJACENCY_WORD + nodes,
            color_word: ADJACENCY_WORD + color_word,
            coupled_word: ADJACENCY_WORD + coupled,
            pair_args: args_stage(&pipelines.pair_args),
            color_args: args_stage(&pipelines.color_args),
            args,
            stage_bindings,
            broad,
            graph,
            prepare_steps,
            iteration,
            all_iterations,
            iterations: inputs.iterations,
            finish,
            publish,
        };
        Ok((result, scratch))
    }
}

impl LargeGraph {
    fn run(&self, pass: &mut wgpu::ComputePass<'_>, steps: &[Step]) {
        for step in steps {
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(2, &self.stage_bindings, &[step.offset]);
            match step.size {
                Size::Groups(count) => pass.dispatch_workgroups(count, 1, 1),
                Size::Pairs if self.direct => {
                    pass.dispatch_workgroups(self.pair_capacity.div_ceil(64) as u32, 1, 1);
                }
                Size::Color(color) if self.direct => {
                    let bodies = if color == USUAL_COLORS as u32 { 1 } else { self.body_count };
                    pass.dispatch_workgroups(bodies.div_ceil(COLOR_BATCH) as u32, 1, 1);
                }
                Size::Pairs => pass.dispatch_workgroups_indirect(&self.args, 0),
                Size::Color(color) => {
                    pass.dispatch_workgroups_indirect(&self.args, 16 * u64::from(1 + color));
                }
            }
        }
    }

    /// Solve one predicted substep, up to the unpublished candidates.
    pub(crate) fn solve(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        groups: [&wgpu::BindGroup; 2],
        activity: &[&Stage],
    ) {
        self.begin(pass, groups, activity);
        self.iterate(pass, groups, None::<fn(&mut wgpu::ComputePass<'_>)>);
        self.finish(pass, groups);
    }

    /// Find the contacts of the predicted bodies and schedule them.
    pub(crate) fn begin(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        groups: [&wgpu::BindGroup; 2],
        activity: &[&Stage],
    ) {
        let bind = |pass: &mut wgpu::ComputePass<'_>| {
            pass.set_bind_group(0, groups[0], &[]);
            pass.set_bind_group(1, groups[1], &[]);
        };
        bind(pass);
        self.run(pass, &self.broad);
        self.pair_args.run(pass);
        bind(pass);
        let (prepare, graph) = self.graph.split_at(self.prepare_steps);
        self.run(pass, prepare);
        if !activity.is_empty() {
            for stage in activity {
                stage.run(pass);
            }
            bind(pass);
        }
        self.run(pass, graph);
        if self.all_iterations.is_none() {
            self.color_args.run(pass);
            // A contact preparation fault leaves nothing to solve.
            self.pair_args.run(pass);
            bind(pass);
        }
    }

    /// The iterations of [`solve`](Self::solve). `terms` runs before each one
    /// and may bind groups of its own. Without it the terms stay as they are.
    pub(crate) fn iterate(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        groups: [&wgpu::BindGroup; 2],
        terms: Option<impl Fn(&mut wgpu::ComputePass<'_>)>,
    ) {
        let bind = |pass: &mut wgpu::ComputePass<'_>| {
            pass.set_bind_group(0, groups[0], &[]);
            pass.set_bind_group(1, groups[1], &[]);
        };
        if let (None, Some(all)) = (&terms, &self.all_iterations) {
            bind(pass);
            self.run(pass, all);
            return;
        }
        for _ in 0..self.iterations {
            if let Some(terms) = &terms {
                terms(pass);
            }
            bind(pass);
            self.run(pass, &self.iteration);
        }
    }

    pub(crate) fn finish(&self, pass: &mut wgpu::ComputePass<'_>, groups: [&wgpu::BindGroup; 2]) {
        pass.set_bind_group(0, groups[0], &[]);
        pass.set_bind_group(1, groups[1], &[]);
        self.run(pass, &self.finish);
    }

    pub(crate) fn publish(&self, pass: &mut wgpu::ComputePass<'_>, groups: [&wgpu::BindGroup; 2]) {
        pass.set_bind_group(0, groups[0], &[]);
        pass.set_bind_group(1, groups[1], &[]);
        self.run(pass, &self.publish);
    }

    /// Forget contacts, constraint history and colors.
    pub(crate) fn reset(&self, queue: &wgpu::Queue, scratch: &wgpu::Buffer) {
        let write = |word: usize, bytes: &[u8]| queue.write_buffer(scratch, 4 * word as u64, bytes);
        write(SCHEDULE_WORD, &[0; 32]);
        write(HISTORY_WORD, &vec![0; 80 * self.joint_slots]);
        write(self.accepted_word, &[0; 4 * ACCEPTED_HEADER]);
        write(self.root_word, bytemuck::bytes_of(&self.extent));
        if self.body_count > 0 {
            write(self.color_word, bytemuck::cast_slice(&vec![NO_COLOR; self.body_count]));
        }
    }

    /// Replace the accepted pairs, sorted by owner. Contacts follow the same order.
    pub(crate) fn write_accepted(
        &self,
        queue: &wgpu::Queue,
        scratch: &wgpu::Buffer,
        pairs: &[[u32; 2]],
    ) {
        let mut words = vec![0; ACCEPTED_HEADER];
        words[0] = pairs.len() as u32;
        words.extend((0..=self.colliders as u32).map(|owner| {
            pairs.partition_point(|pair| pair[0] < owner) as u32
        }));
        words.extend(pairs.iter().map(|pair| pair[1]));
        queue.write_buffer(scratch, 4 * self.accepted_word as u64, bytemuck::cast_slice(&words));
    }

    /// Vec4 range of the accepted pair table, which rollback restores.
    pub(crate) fn accepted_lanes(&self) -> [u32; 2] {
        let words = ACCEPTED_HEADER + self.colliders + 1 + self.pair_capacity;
        [(self.accepted_word / 4) as u32, words.div_ceil(4) as u32]
    }

    pub(crate) fn schedule_lane(&self) -> u32 {
        (SCHEDULE_WORD / 4) as u32
    }

    /// Byte offsets of the accepted header and the schedule in the scratch buffer.
    pub(crate) fn report_offsets(&self) -> [u64; 2] {
        [4 * self.accepted_word as u64, 4 * SCHEDULE_WORD as u64]
    }

    pub(crate) fn contact_slots(&self) -> usize {
        self.pair_capacity * MANIFOLD_CAPACITY
    }
}
