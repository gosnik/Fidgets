// What the stages of a GPU world share.

struct Motion {
    velocity: vec4<f32>,
    spin: vec4<f32>,
    // Since the start of the step.
    shift: vec4<f32>,
    turn: vec4<f32>,
}

struct SimBody {
    // The axes of its inertia at the start of the step.
    axes: vec4<f32>,
    inverse_mass: vec3<f32>,
    dynamic: u32,
    // About those axes.
    inverse_moments: vec3<f32>,
    damping: f32,
    moments: vec3<f32>,
    spin_damping: f32,
    acceleration: vec3<f32>,
    // Whether it resists all turns the same.
    round: u32,
    torque: vec3<f32>,
    unused: u32,
}

struct Point {
    arm_a: vec3<f32>,
    gap: f32,
    arm_b: vec3<f32>,
    // Speed along the normal before the step.
    approach: f32,
    drag: vec2<f32>,
    push: f32,
    // The push of all substeps together.
    total: f32,
}

struct Row {
    a: u32,
    b: u32,
    count: u32,
    // Bit 0 and 1: whether the contact turns along with each body.
    turns: u32,
    normal: vec3<f32>,
    friction: f32,
    // The axis about which a round shape rolls without moving the contact.
    around_a: vec3<f32>,
    restitution: f32,
    around_b: vec3<f32>,
    // Whether both bodies can move.
    both: u32,
    points: array<Point, 4>,
}

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let once = 2.0 * cross(q.xyz, v);
    return v + q.w * once + cross(q.xyz, once);
}

fn times(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn back(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }

fn turn_by(axis: vec3<f32>) -> vec4<f32> {
    let angle = length(axis);
    if (angle < 1.0e-3) { return normalize(vec4<f32>(0.5 * axis, 1.0)); }
    return vec4<f32>(axis * (sin(0.5 * angle) / angle), cos(0.5 * angle));
}

fn invert(value: f32) -> f32 { return select(0.0, 1.0 / value, value > 0.0); }

// Two directions across the normal, the same as in glam.
fn slides(normal: vec3<f32>) -> mat2x3<f32> {
    let side = select(-1.0, 1.0, normal.z >= 0.0);
    let a = -1.0 / (side + normal.z);
    let b = normal.x * normal.y * a;
    let first = vec3<f32>(b, side + normal.y * normal.y * a, -normal.y);
    return mat2x3<f32>(first, cross(normal, first));
}
