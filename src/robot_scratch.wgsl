// Scratch of the small-graph path, which holds the whole graph in one workgroup.
struct RobotScratch {
    targets: array<Body, 256>,
    colors: array<u32, 256>,
    schedule: RobotColorCache,
    joint_initial: array<JointInitial, 128>,
    contact_work: array<vec4<u32>, 256>,
    contact_color_starts: array<u32, 68>,
    constraint_history: array<ConstraintHistory, 128>,
    constraint_trial: array<ConstraintHistory, 128>,
    adjacency: array<u32>,
};

const ROBOT_ADJACENCY_FIRST_ARC: u32 = 257u;

fn robot_arc(index: u32) -> vec2<u32> {
    let offset = ROBOT_ADJACENCY_FIRST_ARC + index * 2u;
    return vec2<u32>(robot_scratch.adjacency[offset], robot_scratch.adjacency[offset + 1u]);
}
