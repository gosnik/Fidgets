// The solver of solver.rs and contact.rs for a GPU: soft contacts, substeps,
// and a pass without bias in which friction acts. Contacts of a color share
// no movable body, and every color is a dispatch.

struct Settings {
    // Rate, mass and impulse of contacts between two movable bodies, and of
    // the others.
    soft: vec4<f32>,
    fixed_soft: vec4<f32>,
    joint_soft: vec4<f32>,
    substep: f32,
    push_speed: f32,
    bounce_speed: f32,
    bodies: u32,
}

struct Color { first: u32, count: u32, }

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> bodies: array<SimBody>;
@group(0) @binding(2) var<storage, read_write> motions: array<Motion>;
@group(0) @binding(3) var<storage, read_write> rows: array<Row>;
// Where the rows of each color are. A last entry starts at the number of
// colors in use.
@group(0) @binding(4) var<storage, read> colors: array<Color>;
// The rows by color.
@group(0) @binding(5) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> joints: array<Joint>;
@group(0) @binding(7) var<storage, read> joint_order: array<u32>;
@group(1) @binding(0) var<uniform> pass_color: vec4<u32>;

// A body while constraints act on it.
struct Moving {
    velocity: vec3<f32>,
    spin: vec3<f32>,
    inverse_mass: vec3<f32>,
    // About the world's axes, now.
    inverse_inertia: mat3x3<f32>,
}

fn load(id: u32, turn: vec4<f32>) -> Moving {
    let q = times(turn, bodies[id].axes);
    let turned = mat3x3<f32>(rotate(q, vec3<f32>(1.0, 0.0, 0.0)), rotate(q, vec3<f32>(0.0, 1.0, 0.0)),
        rotate(q, vec3<f32>(0.0, 0.0, 1.0)));
    let i = bodies[id].inverse_moments;
    let scaled = mat3x3<f32>(turned[0] * i.x, turned[1] * i.y, turned[2] * i.z);
    return Moving(motions[id].velocity.xyz, motions[id].spin.xyz, bodies[id].inverse_mass,
        scaled * transpose(turned));
}

// What a unit impulse along a direction does at a point: how it turns both
// bodies, and the change of speed there.
struct Lever { turn_a: vec3<f32>, turn_b: vec3<f32>, }

fn lever(a: Moving, b: Moving, arm_a: vec3<f32>, arm_b: vec3<f32>, along: vec3<f32>) -> Lever {
    return Lever(a.inverse_inertia * cross(arm_a, along), b.inverse_inertia * cross(arm_b, along));
}

fn change_at(a: Moving, b: Moving, arm_a: vec3<f32>, arm_b: vec3<f32>, along: vec3<f32>, lever: Lever) -> vec3<f32> {
    return (a.inverse_mass + b.inverse_mass) * along + cross(lever.turn_a, arm_a) + cross(lever.turn_b, arm_b);
}

fn hit(a: ptr<function, Moving>, b: ptr<function, Moving>, along: vec3<f32>, lever: Lever, impulse: f32) {
    (*a).velocity -= (*a).inverse_mass * along * impulse;
    (*a).spin -= lever.turn_a * impulse;
    (*b).velocity += (*b).inverse_mass * along * impulse;
    (*b).spin += lever.turn_b * impulse;
}

fn speed_at(a: Moving, b: Moving, arm_a: vec3<f32>, arm_b: vec3<f32>) -> vec3<f32> {
    return b.velocity + cross(b.spin, arm_b) - a.velocity - cross(a.spin, arm_a);
}

// How a body turned within the step, without the rolling of a round shape.
fn swing(turn: vec4<f32>, around: vec3<f32>, turns: bool) -> vec4<f32> {
    if (!turns) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if (all(around == vec3<f32>(0.0))) { return turn; }
    let along = dot(turn.xyz, around);
    let size = sqrt(along * along + turn.w * turn.w);
    if (size <= 1.0e-6) { return turn; }
    return times(turn, vec4<f32>(-around * (along / size), turn.w / size));
}

fn save(id: u32, body: Moving) {
    if (bodies[id].dynamic != 0u) {
        motions[id].velocity = vec4<f32>(body.velocity, 0.0);
        motions[id].spin = vec4<f32>(body.spin, 0.0);
    }
}

// Rows are read and written in parts, as a whole one is long.

fn warm_row(index: u32) {
    let id_a = rows[index].a;
    let id_b = rows[index].b;
    var a = load(id_a, motions[id_a].turn);
    var b = load(id_b, motions[id_b].turn);
    let normal = rows[index].normal;
    let slide = slides(normal);
    let count = rows[index].count;
    for (var at = 0u; at < count; at += 1u) {
        let along = normal * rows[index].points[at].push + slide * rows[index].points[at].drag;
        hit(&a, &b, along, lever(a, b, rows[index].points[at].arm_a, rows[index].points[at].arm_b, along), 1.0);
    }
    save(id_a, a);
    save(id_b, b);
}

fn solve_row(index: u32, bias: bool) {
    let id_a = rows[index].a;
    let id_b = rows[index].b;
    let full_a = motions[id_a].turn;
    let full_b = motions[id_b].turn;
    var a = load(id_a, full_a);
    var b = load(id_b, full_b);
    let normal = rows[index].normal;
    let count = rows[index].count;
    let turns = rows[index].turns;
    let shift = motions[id_b].shift.xyz - motions[id_a].shift.xyz;
    let turn_a = swing(full_a, rows[index].around_a, (turns & 1u) != 0u);
    let turn_b = swing(full_b, rows[index].around_b, (turns & 2u) != 0u);
    let soft = select(vec3<f32>(0.0, 1.0, 0.0),
        select(settings.fixed_soft.xyz, settings.soft.xyz, rows[index].both != 0u), bias);
    var pushes = vec4<f32>(0.0);
    for (var at = 0u; at < count; at += 1u) {
        let arm_a = rows[index].points[at].arm_a;
        let arm_b = rows[index].points[at].arm_b;
        let old = rows[index].points[at].push;
        let moved = shift + (rotate(turn_b, arm_b) - arm_b) - (rotate(turn_a, arm_a) - arm_a);
        let gap = rows[index].points[at].gap + dot(moved, normal);
        let apart = gap > 0.0;
        let wanted = select(max(soft.x * gap, -settings.push_speed), gap / settings.substep, apart);
        let give = select(soft.yz, vec2<f32>(1.0, 0.0), apart);
        let turn = lever(a, b, arm_a, arm_b, normal);
        let mass = invert(dot(change_at(a, b, arm_a, arm_b, normal, turn), normal));
        let speed = dot(speed_at(a, b, arm_a, arm_b), normal);
        let push = max(old - mass * give.x * (speed + wanted) - give.y * old, 0.0);
        hit(&a, &b, normal, turn, push - old);
        rows[index].points[at].push = push;
        pushes[at] = push;
    }
    // The speed that pushes bodies apart must not feed the friction.
    if (!bias) {
        let slide = slides(normal);
        let friction = rows[index].friction;
        for (var at = 0u; at < count; at += 1u) {
            let arm_a = rows[index].points[at].arm_a;
            let arm_b = rows[index].points[at].arm_b;
            let old = rows[index].points[at].drag;
            let speed = speed_at(a, b, arm_a, arm_b) * slide;
            let first = lever(a, b, arm_a, arm_b, slide[0]);
            let second = lever(a, b, arm_a, arm_b, slide[1]);
            let across = change_at(a, b, arm_a, arm_b, slide[0], first) * slide;
            let along = change_at(a, b, arm_a, arm_b, slide[1], second) * slide;
            let volume = invert(across.x * along.y - across.y * across.y);
            let stop = old - volume * vec2<f32>(along.y * speed.x - across.y * speed.y,
                across.x * speed.y - across.y * speed.x);
            let limit = friction * pushes[at];
            var drag = stop;
            if (length(stop) > limit) {
                // Friction that can't stop the sliding points against it.
                let half = 0.5 * (across.x - along.y);
                let least = invert(0.5 * (across.x + along.y) + sqrt(half * half + across.y * across.y));
                let brake = old - least * speed;
                let size = length(brake);
                drag = brake * select(1.0, limit / size, size > limit);
            }
            hit(&a, &b, slide[0], first, drag.x - old.x);
            hit(&a, &b, slide[1], second, drag.y - old.y);
            rows[index].points[at].drag = drag;
            rows[index].points[at].total += pushes[at];
        }
    }
    save(id_a, a);
    save(id_b, b);
}

fn bounce_row(index: u32) {
    let restitution = rows[index].restitution;
    if (restitution == 0.0) { return; }
    let id_a = rows[index].a;
    let id_b = rows[index].b;
    var a = load(id_a, motions[id_a].turn);
    var b = load(id_b, motions[id_b].turn);
    let normal = rows[index].normal;
    let count = rows[index].count;
    for (var at = 0u; at < count; at += 1u) {
        let point = rows[index].points[at];
        if (point.approach >= -settings.bounce_speed || point.total <= 0.0) { continue; }
        let turn = lever(a, b, point.arm_a, point.arm_b, normal);
        let mass = invert(dot(change_at(a, b, point.arm_a, point.arm_b, normal, turn), normal));
        let speed = dot(speed_at(a, b, point.arm_a, point.arm_b), normal);
        let push = max(point.push - mass * (speed + restitution * point.approach), 0.0);
        hit(&a, &b, normal, turn, push - point.push);
        rows[index].points[at].push = push;
        rows[index].points[at].total += push - point.push;
    }
    save(id_a, a);
    save(id_b, b);
}

const WARM_START: u32 = 0u;
const PUSH_APART: u32 = 1u;
const RELAX: u32 = 2u;
const BOUNCE: u32 = 3u;

fn work_on(index: u32, task: u32) {
    switch (task) {
        case WARM_START: { warm_row(index); }
        case PUSH_APART: { solve_row(index, true); }
        case RELAX: { solve_row(index, false); }
        default: { bounce_row(index); }
    }
}

fn one_color(id: u32, task: u32) {
    let color = colors[pass_color.x];
    if (id < color.count) { work_on(order[color.first + id], task); }
}

@compute @workgroup_size(64)
fn warm_start(@builtin(global_invocation_id) id: vec3<u32>) { one_color(id.x, WARM_START); }
@compute @workgroup_size(64)
fn push_apart(@builtin(global_invocation_id) id: vec3<u32>) { one_color(id.x, PUSH_APART); }
@compute @workgroup_size(64)
fn relax(@builtin(global_invocation_id) id: vec3<u32>) { one_color(id.x, RELAX); }
@compute @workgroup_size(64)
fn bounce(@builtin(global_invocation_id) id: vec3<u32>) { one_color(id.x, BOUNCE); }

// All colors from a given one on, in one workgroup. The last ones hold few
// rows, for which a dispatch each would take longer.
const LANES: u32 = 256u;
fn rest_of_colors(lane: u32, task: u32) {
    for (var at = pass_color.x; at < colors[arrayLength(&colors) - 1u].first; at += 1u) {
        let color = colors[at];
        for (var start = 0u; start < color.count; start += LANES) {
            let id = start + lane;
            if (id < color.count) { work_on(order[color.first + id], task); }
            storageBarrier();
        }
    }
}

@compute @workgroup_size(LANES)
fn warm_start_rest(@builtin(local_invocation_index) lane: u32) { rest_of_colors(lane, WARM_START); }
@compute @workgroup_size(LANES)
fn push_apart_rest(@builtin(local_invocation_index) lane: u32) { rest_of_colors(lane, PUSH_APART); }
@compute @workgroup_size(LANES)
fn relax_rest(@builtin(local_invocation_index) lane: u32) { rest_of_colors(lane, RELAX); }
@compute @workgroup_size(LANES)
fn bounce_rest(@builtin(local_invocation_index) lane: u32) { rest_of_colors(lane, BOUNCE); }

@compute @workgroup_size(64)
fn accelerate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= settings.bodies) { return; }
    let body = bodies[id.x];
    if (body.dynamic == 0u) { return; }
    let step = settings.substep;
    let now = load(id.x, motions[id.x].turn);
    motions[id.x].velocity = vec4<f32>((now.velocity + step * body.acceleration) / (1.0 + step * body.damping), 0.0);
    motions[id.x].spin = vec4<f32>((now.spin + step * (now.inverse_inertia * body.torque)) / (1.0 + step * body.spin_damping), 0.0);
}

// The spin that a body with this angular momentum has, seen from its axes.
fn own_spin(axes: vec4<f32>, inverse_moments: vec3<f32>, momentum: vec3<f32>) -> vec3<f32> {
    return inverse_moments * rotate(back(axes), momentum);
}

const LARGEST_TURN: f32 = 0.05;

@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= settings.bodies) { return; }
    let body = bodies[id.x];
    var motion = motions[id.x];
    let step = settings.substep;
    motion.shift += vec4<f32>(step * motion.velocity.xyz, 0.0);
    var spin = motion.spin.xyz;
    if (body.dynamic == 0u || body.round != 0u || dot(spin, spin) * step * step <= 1.0e-8) {
        motion.turn = normalize(times(turn_by(step * spin), motion.turn));
        motions[id.x] = motion;
        return;
    }
    // Without torque the angular momentum stays, not the spin, and so does
    // the energy, which tiny errors of a thin rod's direction would change.
    let start = normalize(times(motion.turn, body.axes));
    let first = rotate(back(start), spin);
    let momentum = rotate(start, body.moments * first);
    let energy = dot(first * first, body.moments);
    var axes = start;
    let parts = clamp(ceil(length(spin) * step / LARGEST_TURN), 1.0, 16.0);
    let part = step / parts;
    for (var at = 0.0; at < parts; at += 1.0) {
        let halfway = normalize(times(turn_by(0.5 * part * spin), axes));
        let middle = rotate(halfway, own_spin(halfway, body.inverse_moments, momentum));
        axes = normalize(times(turn_by(part * middle), axes));
        var own = own_spin(axes, body.inverse_moments, momentum);
        var extra = dot(own * own, body.moments) - energy;
        for (var round = 0u; round < 6u && abs(extra) > 1.0e-6 * energy; round += 1u) {
            let slope = cross(rotate(axes, own), momentum);
            let steep = dot(slope, slope);
            if (steep <= 1.0e-30) { break; }
            var change = slope * (-0.5 * extra / steep);
            change *= min(1.0, 0.1 / max(length(change), 1.0e-20));
            let better = normalize(times(turn_by(change), axes));
            let found = own_spin(better, body.inverse_moments, momentum);
            let left = dot(found * found, body.moments) - energy;
            if (abs(left) >= abs(extra)) { break; }
            axes = better;
            own = found;
            extra = left;
        }
        spin = rotate(axes, own);
    }
    motion.turn = normalize(times(axes, back(body.axes)));
    motion.spin = vec4<f32>(spin, 0.0);
    motions[id.x] = motion;
}
