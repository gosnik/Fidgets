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
    if (angle < 1.0) {
        // The sine of a GPU can be off by a fixed amount, which is a lot for
        // the small turns of a substep.
        let h = 0.25 * angle * angle;
        return vec4<f32>(axis * (0.5 - h * (1.0 / 12.0 - h * (1.0 / 240.0 - h / 10080.0))),
            1.0 - h * (0.5 - h * (1.0 / 24.0 - h * (1.0 / 720.0 - h / 40320.0))));
    }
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


// What a joint does along an axis.
const MOTOR: u32 = 1u;
const HAS_GOAL: u32 = 2u;
// The motor holds its speed as far as its strength allows.
const RIGID: u32 = 4u;
const LOW: u32 = 8u;
const HIGH: u32 = 16u;
const LOCK: u32 = 32u;

struct Law {
    low: f32,
    high: f32,
    goal: f32,
    speed: f32,
    stiffness: f32,
    damping: f32,
    strength: f32,
    does: u32,
}

const HOLD_POINT: u32 = 1u;
const HOLD_TURN: u32 = 2u;
const HOLD_AXIS: u32 = 4u;

struct Joint {
    a: u32,
    b: u32,
    kind: u32,
    // How many of the laws are in use.
    count: u32,
    // Anchors and axes, seen from the axes of each body's inertia.
    arm_a: vec3<f32>,
    holds: u32,
    arm_b: vec3<f32>,
    // Of a gear.
    ratio: f32,
    axes_a: vec4<f32>,
    axes_b: vec4<f32>,
    break_force: f32,
    break_torque: f32,
    // Bit 0: a weld has linear springs.
    springs: u32,
    unused: u32,
    laws: array<Law, 6>,

    // From here on it belongs to the GPU.
    // Between the centers of mass at the start of the step.
    centers: vec3<f32>,
    angle: f32,
    point: vec3<f32>,
    force: f32,
    turn: vec3<f32>,
    torque: f32,
    // Impulses of the drive, the lower limit and the upper limit.
    rows: array<vec4<f32>, 6>,
    // 1 if there is no joint in this place, 2 if it broke.
    broken: u32,
    position: f32,
    padding: vec2<u32>,
    // The impulses of all substeps so far.
    sum_force: vec4<f32>,
    sum_torque: vec4<f32>,
}

const PI: f32 = 3.14159265;

// The turn about X, within half a circle.
fn twist(turn: vec4<f32>) -> f32 {
    let angle = 2.0 * atan2(turn.x, turn.w);
    return angle - 2.0 * PI * (f32(angle > PI) - f32(angle < -PI));
}

// The same angle, as close to another one as full turns allow.
fn unwrap(angle: f32, near: f32) -> f32 { return angle + 2.0 * PI * round((near - angle) / (2.0 * PI)); }
