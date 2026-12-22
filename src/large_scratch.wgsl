// Scratch of the large-graph path. The fixed arrays cover the largest world;
// `adjacency` starts with the joint graph and continues with the tables that
// LargeStage locates.
struct LargeStage {
    // Meaning depends on the stage: usually source, target, count and shift.
    source: u32, output: u32, count: u32, shift: u32,
    colliders: u32, pair_capacity: u32, joints: u32, global_count: u32,
    pair_offsets: u32, pair_partners: u32, pair_history: u32, accepted: u32,
    globals: u32, filters: u32, exclusions: u32, bounds: u32,
    nodes: u32, node_levels: u32, histogram: u32, blocks: u32,
    incidence: u32, body_ranges: u32, color_scratch: u32, color_order: u32,
    // Terms that a coupled world adds to every body, or zero.
    coupled: u32,
    // Contact points by body, in color order in small worlds, and once each
    // there.
    rows: u32, active_points: u32, row_scratch: u32,
}
struct LargeSchedule {
    colors: u32, rounds: u32, dirty: atomic<u32>, work_dirty: atomic<u32>,
    pairs: u32, needed_pairs: u32, most_rows: atomic<u32>, crowded: u32,
}
struct RobotScratch {
    targets: array<Body, 65536>,
    schedule: LargeSchedule,
    constraint_history: array<ConstraintHistory, 32768>,
    constraint_trial: array<ConstraintHistory, 32768>,
    joint_initial: array<JointInitial, 32768>,
    joint_duals: array<StoredMultipliers, 32768>,
    adjacency: array<u32>,
};
struct StoredMultipliers { minus_lower: vec4<f32>, plus_upper: vec4<f32>, effort: vec4<f32>, }

@group(2) @binding(0) var<uniform> stage: LargeStage;

const MANIFOLD_LANES: u32 = 8u;
// Color classes. The serial class takes bodies that found no parallel color.
const PARALLEL_COLORS: u32 = 14u;
const USUAL_COLORS: u32 = 8u;
const SERIAL_COLOR: u32 = 14u;
const NO_COLOR: u32 = 15u;
// Bodies that a workgroup solves side by side.
const COLOR_BATCH: u32 = 4u;
const COLOR_LANES: u32 = 32u * COLOR_BATCH;
const ACCEPTED_HEADER: u32 = 4u;

fn robot_arc(index: u32) -> vec2<u32> {
    let offset = params.body_count + 1u + index * 2u;
    return vec2<u32>(robot_scratch.adjacency[offset], robot_scratch.adjacency[offset + 1u]);
}
fn table(base: u32, index: u32) -> u32 { return robot_scratch.adjacency[base + index]; }
fn pair_count() -> u32 { return robot_scratch.schedule.pairs; }
fn accepted_pair_count() -> u32 { return table(stage.accepted, 0u); }
fn live() -> bool { return atomicLoad(&status.fault) == 0u; }
