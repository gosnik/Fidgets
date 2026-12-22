// The solver of solver.rs and contact.rs for a GPU: soft contacts, substeps,
// and a pass without bias in which friction acts. Contacts of a color share
// no movable body, and every color is a dispatch.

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

struct Settings {
    // Rate, mass and impulse of contacts between two movable bodies, and of
    // the others.
    soft: vec4<f32>,
    fixed_soft: vec4<f32>,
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
// Where the rows of each color are.
@group(0) @binding(4) var<storage, read> colors: array<Color>;
@group(1) @binding(0) var<uniform> pass_color: vec4<u32>;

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

// A body while constraints act on it.
struct Moving {
    velocity: vec3<f32>,
    spin: vec3<f32>,
    inverse_mass: vec3<f32>,
    inverse_moments: vec3<f32>,
    // Of its inertia, now.
    axes: vec4<f32>,
}

fn load(id: u32) -> Moving {
    let body = bodies[id];
    let motion = motions[id];
    return Moving(motion.velocity.xyz, motion.spin.xyz, body.inverse_mass, body.inverse_moments,
        times(motion.turn, body.axes));
}

fn answer(body: Moving, torque: vec3<f32>) -> vec3<f32> {
    return rotate(body.axes, body.inverse_moments * rotate(back(body.axes), torque));
}

fn hit(a: ptr<function, Moving>, b: ptr<function, Moving>, point: Point, impulse: vec3<f32>) {
    (*a).velocity -= (*a).inverse_mass * impulse;
    (*a).spin -= answer(*a, cross(point.arm_a, impulse));
    (*b).velocity += (*b).inverse_mass * impulse;
    (*b).spin += answer(*b, cross(point.arm_b, impulse));
}

fn speed_at(a: Moving, b: Moving, point: Point) -> vec3<f32> {
    return b.velocity + cross(b.spin, point.arm_b) - a.velocity - cross(a.spin, point.arm_a);
}

// The change of speed along `against` by a unit impulse along `along`.
fn response(a: Moving, b: Moving, point: Point, along: vec3<f32>) -> vec3<f32> {
    return (a.inverse_mass + b.inverse_mass) * along +
        cross(answer(a, cross(point.arm_a, along)), point.arm_a) +
        cross(answer(b, cross(point.arm_b, along)), point.arm_b);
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

// How a body turned within the step, without the rolling of a round shape.
fn swing(turn: vec4<f32>, around: vec3<f32>, turns: bool) -> vec4<f32> {
    if (!turns) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if (all(around == vec3<f32>(0.0))) { return turn; }
    let along = dot(turn.xyz, around);
    let size = sqrt(along * along + turn.w * turn.w);
    if (size <= 1.0e-6) { return turn; }
    return times(turn, vec4<f32>(-around * (along / size), turn.w / size));
}

fn save(row: Row, a: Moving, b: Moving) {
    if (bodies[row.a].dynamic != 0u) {
        motions[row.a].velocity = vec4<f32>(a.velocity, 0.0);
        motions[row.a].spin = vec4<f32>(a.spin, 0.0);
    }
    if (bodies[row.b].dynamic != 0u) {
        motions[row.b].velocity = vec4<f32>(b.velocity, 0.0);
        motions[row.b].spin = vec4<f32>(b.spin, 0.0);
    }
}

@compute @workgroup_size(64)
fn warm_start(@builtin(global_invocation_id) id: vec3<u32>) {
    let color = colors[pass_color.x];
    if (id.x >= color.count) { return; }
    let row = rows[color.first + id.x];
    var a = load(row.a);
    var b = load(row.b);
    let slide = slides(row.normal);
    for (var at = 0u; at < row.count; at += 1u) {
        let point = row.points[at];
        hit(&a, &b, point, row.normal * point.push + slide * point.drag);
    }
    save(row, a, b);
}

fn solve(id: u32, bias: bool) {
    let color = colors[pass_color.x];
    if (id >= color.count) { return; }
    let index = color.first + id;
    var row = rows[index];
    var a = load(row.a);
    var b = load(row.b);
    let shift = motions[row.b].shift.xyz - motions[row.a].shift.xyz;
    let turn_a = swing(motions[row.a].turn, row.around_a, (row.turns & 1u) != 0u);
    let turn_b = swing(motions[row.b].turn, row.around_b, (row.turns & 2u) != 0u);
    let soft = select(vec3<f32>(0.0, 1.0, 0.0),
        select(settings.fixed_soft.xyz, settings.soft.xyz, row.both != 0u), bias);
    for (var at = 0u; at < row.count; at += 1u) {
        let point = row.points[at];
        let moved = shift + (rotate(turn_b, point.arm_b) - point.arm_b) - (rotate(turn_a, point.arm_a) - point.arm_a);
        let gap = point.gap + dot(moved, row.normal);
        let apart = gap > 0.0;
        let wanted = select(max(soft.x * gap, -settings.push_speed), gap / settings.substep, apart);
        let give = select(soft.yz, vec2<f32>(1.0, 0.0), apart);
        let mass = invert(dot(response(a, b, point, row.normal), row.normal));
        let speed = dot(speed_at(a, b, point), row.normal);
        let push = max(point.push - mass * give.x * (speed + wanted) - give.y * point.push, 0.0);
        hit(&a, &b, point, row.normal * (push - point.push));
        row.points[at].push = push;
    }
    // The speed that pushes bodies apart must not feed the friction.
    if (!bias) {
        let slide = slides(row.normal);
        for (var at = 0u; at < row.count; at += 1u) {
            let point = row.points[at];
            let speed = speed_at(a, b, point) * slide;
            let across = response(a, b, point, slide[0]) * slide;
            let along = response(a, b, point, slide[1]) * slide;
            let volume = invert(across.x * along.y - across.y * across.y);
            let stop = point.drag - volume * vec2<f32>(along.y * speed.x - across.y * speed.y,
                across.x * speed.y - across.y * speed.x);
            let limit = row.friction * point.push;
            var drag = stop;
            if (length(stop) > limit) {
                // Friction that can't stop the sliding points against it.
                let half = 0.5 * (across.x - along.y);
                let least = invert(0.5 * (across.x + along.y) + sqrt(half * half + across.y * across.y));
                let brake = point.drag - least * speed;
                let size = length(brake);
                drag = brake * select(1.0, limit / size, size > limit);
            }
            hit(&a, &b, point, slide * (drag - point.drag));
            row.points[at].drag = drag;
            row.points[at].total += point.push;
        }
    }
    rows[index] = row;
    save(row, a, b);
}

@compute @workgroup_size(64)
fn push_apart(@builtin(global_invocation_id) id: vec3<u32>) { solve(id.x, true); }

@compute @workgroup_size(64)
fn relax(@builtin(global_invocation_id) id: vec3<u32>) { solve(id.x, false); }

@compute @workgroup_size(64)
fn bounce(@builtin(global_invocation_id) id: vec3<u32>) {
    let color = colors[pass_color.x];
    if (id.x >= color.count) { return; }
    let index = color.first + id.x;
    var row = rows[index];
    if (row.restitution == 0.0) { return; }
    var a = load(row.a);
    var b = load(row.b);
    for (var at = 0u; at < row.count; at += 1u) {
        let point = row.points[at];
        if (point.approach >= -settings.bounce_speed || point.total <= 0.0) { continue; }
        let mass = invert(dot(response(a, b, point, row.normal), row.normal));
        let speed = dot(speed_at(a, b, point), row.normal);
        let push = max(point.push - mass * (speed + row.restitution * point.approach), 0.0);
        hit(&a, &b, point, row.normal * (push - point.push));
        row.points[at].push = push;
        row.points[at].total += push - point.push;
    }
    rows[index] = row;
    save(row, a, b);
}

@compute @workgroup_size(64)
fn accelerate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= settings.bodies) { return; }
    let body = bodies[id.x];
    if (body.dynamic == 0u) { return; }
    let step = settings.substep;
    let now = load(id.x);
    motions[id.x].velocity = vec4<f32>((now.velocity + step * body.acceleration) / (1.0 + step * body.damping), 0.0);
    motions[id.x].spin = vec4<f32>((now.spin + step * answer(now, body.torque)) / (1.0 + step * body.spin_damping), 0.0);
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
