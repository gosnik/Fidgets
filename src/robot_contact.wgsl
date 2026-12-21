// Shared records for the trial contact and the last accepted observation.
struct RobotContactRecord {
    ids: vec4<u32>, // collider A, collider B, active flag, manifold point
    point_gap: vec4<f32>,
    normal_force: vec4<f32>,
    relative_friction: vec4<f32>,
    tangent_force: vec4<f32>,
    anchor_a: vec4<f32>, // body-local witness, current penalty
    anchor_b: vec4<f32>, // body-local witness, base penalty
    terrain: vec4<u32>, // material ID, terrain side, normal offset as f32 bits, soil flag
    soil: vec4<f32>, // displaced depth, creep, normal capacity, bulldozing friction
};

const CONTACT_UNCAPPED: f32 = 1.0e13;

@group(1) @binding(2) var<storage, read_write> robot_contacts: array<RobotContactRecord>;
@group(1) @binding(3) var<storage, read_write> robot_observations: array<RobotContactRecord>;
struct JointInitial {
    minus_angle: vec4<f32>, // initial minus-anchor difference and hinge angle
    plus_valid: vec4<f32>, // initial plus-anchor difference and validity flag
};
// Accepted multipliers and penalties of one joint slot. flags.x marks a filled
// record and flags.y a fractured joint.
struct ConstraintHistory {
    flags: vec4<u32>,
    lambda_linear: vec4<f32>,
    lambda_angular: vec4<f32>,
    penalty_linear: vec4<f32>,
    penalty_angular: vec4<f32>,
};
struct RobotColorCache {
    colors: u32,
    rounds: u32,
    dirty: atomic<u32>,
    work_dirty: atomic<u32>,
};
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

// Pipelines for worlds with point joints, springs, gears, warm-started
// revolute joints or sleeping bodies set this constant. Other worlds compile the branches away.
override EXTENDED_WORLD: bool = false;
const ROBOT_MANIFOLD_CAPACITY: u32 = 8u;
const ROBOT_JOINT_ARC: u32 = 0x80000000u;
const ROBOT_ADJACENCY_FIRST_ARC: u32 = 257u;
@group(1) @binding(4) var<storage, read_write> robot_scratch: RobotScratch;

// Sleeping bodies keep their contacts as they are. Their islands touch no
// awake body and no moving support.
fn sleeping_pair(a: Body, b: Body) -> bool {
    return (a.angular_velocity.w == BODY_ASLEEP || !moving_body(a)) &&
        (b.angular_velocity.w == BODY_ASLEEP || !moving_body(b));
}

fn robot_arc(index: u32) -> vec2<u32> {
    let offset = ROBOT_ADJACENCY_FIRST_ARC + index * 2u;
    return vec2<u32>(robot_scratch.adjacency[offset], robot_scratch.adjacency[offset + 1u]);
}

fn robot_body(id: u32, trial: bool) -> Body {
    if (id != ROBOT_STATIC_BODY) {
        if (trial) { return candidates[id]; }
        return bodies[id];
    }
    return Body(vec4<f32>(0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0),
        vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
}

fn point_speed(body: Body, arm: vec3<f32>) -> vec3<f32> {
    if (!moving_body(body)) { return vec3<f32>(0.0); }
    return body.linear_velocity_inv_mass.xyz + cross(body.angular_velocity.xyz, arm);
}

fn clamp_contact_tangent(tangent: vec3<f32>, limit: f32) -> vec3<f32> {
    let magnitude = length(tangent);
    if (magnitude > limit) { return tangent * (limit / magnitude); }
    return tangent;
}

struct ContactGeometry {
    arm_a: vec3<f32>, arm_b: vec3<f32>, difference: vec3<f32>,
}

fn contact_geometry(contact: RobotContactRecord, a: Body, b: Body) -> ContactGeometry {
    return rotated_contact_geometry(contact, a, b,
        rotation_matrix(a.orientation), rotation_matrix(b.orientation));
}

fn rotated_contact_geometry(contact: RobotContactRecord, a: Body, b: Body,
    qa: mat3x3<f32>, qb: mat3x3<f32>) -> ContactGeometry {
    let ra = qa * contact.anchor_a.xyz;
    let rb = qb * contact.anchor_b.xyz;
    let difference = (b.position_radius.xyz - a.position_radius.xyz) + (rb - ra);
    return ContactGeometry(ra, rb, difference);
}

