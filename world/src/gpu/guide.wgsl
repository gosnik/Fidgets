// What the CPU asks of single bodies, and what it hears about those that it
// moves itself.
//
// Such a body has a ghost here, which starts each step as the body does, plus
// what the CPU doesn't know yet, and goes through it with all that is around,
// also with what the CPU sees. What came out differently goes back. So the
// CPU doesn't have to know why a body didn't give way to a load, and a load
// that rests changes nothing.

struct Order {
    body: u32,
    does: u32,
    // The last step whose news the CPU has taken in, or the body to take the
    // state from.
    known: u32,
    // Where the news of the ghost go.
    ghost: u32,
    // Where a ghost starts, or where a push hits.
    center: vec4<f32>,
    rotation: vec4<f32>,
    // Of the center of mass, or a push in N s.
    velocity: vec4<f32>,
    // Or a push in N m s.
    spin: vec4<f32>,
    // An acceleration for the whole step, or a force.
    force: vec4<f32>,
    torque: vec4<f32>,
    // How the step of the CPU ended.
    end_velocity: vec4<f32>,
    end_spin: vec4<f32>,
    shift: vec4<f32>,
    turn: vec4<f32>,
    // 0 for the axes along which the body is locked, and for its turns.
    loose: vec4<f32>,
}

// How a ghost ended up differently from its body.
struct Echo { velocity: vec4<f32>, spin: vec4<f32>, shift: vec4<f32>, turn: vec4<f32>, }

const TAKE: u32 = 1u;
const PUSH: u32 = 2u;
const CARRY: u32 = 4u;
const HAUNT: u32 = 8u;
const WAKE: u32 = 16u;
const PULL: u32 = 32u;
// The CPU guessed at a push, and has to hear if there was none.
const GUESSED: u32 = 64u;
// Steps whose echoes are kept.
const ECHOES: u32 = 16u;

@group(0) @binding(27) var<storage, read> orders: array<Order>;
@group(0) @binding(28) var<storage, read_write> echoes: array<Echo>;

// What the CPU doesn't know yet.
fn on_its_way(at: u32) -> Echo {
    var sum = Echo(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let ghosts = arrayLength(&echoes) / ECHOES;
    let first = max(orders[at].known + 1u, max(world.step, ECHOES - 1u) - (ECHOES - 1u) + 1u);
    for (var step = first; step <= world.step; step += 1u) {
        let echo = echoes[(step % ECHOES) * ghosts + orders[at].ghost];
        sum.velocity += echo.velocity;
        sum.spin += echo.spin;
        sum.shift += echo.shift;
        sum.turn += echo.turn;
    }
    return sum;
}

@compute @workgroup_size(64)
fn guide(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&orders)) { return; }
    let order = orders[id.x];
    let i = order.body;
    if ((order.does & TAKE) != 0u) { states[i] = states[order.known]; }
    if ((order.does & CARRY) != 0u) {
        states[i].center = order.center.xyz;
        states[i].rotation = order.rotation;
        states[i].velocity = vec4<f32>(order.velocity.xyz, 0.0);
        states[i].spin = vec4<f32>(order.spin.xyz, states[i].spin.w);
    }
    if ((order.does & HAUNT) != 0u) {
        let late = on_its_way(id.x);
        states[i].center = order.center.xyz + late.shift.xyz;
        states[i].rotation = normalize(times(turn_by(late.turn.xyz), order.rotation));
        states[i].velocity = vec4<f32>(order.velocity.xyz + late.velocity.xyz, states[i].velocity.w);
        states[i].spin = vec4<f32>(order.spin.xyz + late.spin.xyz, states[i].spin.w);
    }
    if ((order.does & PUSH) != 0u) {
        let shape = shapes[i];
        let axes = matrix(times(states[i].rotation, shape.own));
        let moment = order.spin.xyz + cross(order.center.xyz - states[i].center, order.velocity.xyz);
        states[i].velocity += vec4<f32>(shape.inverse_mass * order.velocity.xyz, 0.0);
        states[i].spin += vec4<f32>(axes * (shape.inverse_moments * (moment * axes)), 0.0);
    }
    if ((order.does & WAKE) != 0u) { states[i].idle = 0.0; }
}

// Forces that act all through the step.
@compute @workgroup_size(64)
fn burden(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&orders)) { return; }
    let i = orders[id.x].body;
    if ((orders[id.x].does & PULL) != 0u) {
        bodies[i].acceleration += bodies[i].inverse_mass * orders[id.x].force.xyz;
        bodies[i].torque += orders[id.x].torque.xyz;
    }
    if ((orders[id.x].does & HAUNT) == 0u) { return; }
    bodies[i].acceleration = orders[id.x].force.xyz;
    bodies[i].torque = orders[id.x].torque.xyz;
    bodies[i].inverse_mass *= orders[id.x].loose.xyz;
    bodies[i].inverse_moments *= orders[id.x].loose.w;
    atomicStore(&met[2u * i + (world.step + 1u) % 2u], 0u);
}

// The two solvers never agree to the last digit. So a ghost only tells of a
// step if something was there that the CPU doesn't see, or that pushes on it
// through other ghosts. This is how many bodies such a push reaches.
const HANDED_ON: u32 = 32u;

fn is_ghost(i: u32) -> bool { return (shapes[i].flags & GHOST) != 0u; }

fn meet_each_other(a: u32, b: u32) {
    let now = (world.step + 1u) % 2u;
    if (is_ghost(a)) { atomicMax(&met[2u * a + now], nearness(b)); }
    if (is_ghost(b)) { atomicMax(&met[2u * b + now], nearness(a)); }
}

fn nearness(other: u32) -> u32 {
    if ((shapes[other].flags & DYNAMIC) == 0u) { return 0u; }
    if (!is_ghost(other)) { return HANDED_ON; }
    // A lasting load is known from the last step. A hit goes through many bodies
    // in one.
    return max(max(atomicLoad(&met[2u * other]), atomicLoad(&met[2u * other + 1u])), 1u) - 1u;
}

@compute @workgroup_size(64)
fn meet(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    if (pair.row == NONE) { return; }
    var push = 0.0;
    for (var at = 0u; at < rows[pair.row].count; at += 1u) { push += rows[pair.row].points[at].total; }
    if (push > 0.0) { meet_each_other(body_in(pair.a), body_in(pair.b)); }
}

@compute @workgroup_size(64)
fn meet_joined(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < world.joints && joints[id.x].broken == 0u) { meet_each_other(joints[id.x].a, joints[id.x].b); }
}

@compute @workgroup_size(64)
fn echo_ghosts(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&orders) || (orders[id.x].does & HAUNT) == 0u) { return; }
    let order = orders[id.x];
    let i = order.body;
    let ghosts = arrayLength(&echoes) / ECHOES;
    let at = ((world.step + 1u) % ECHOES) * ghosts + order.ghost;
    var echo = Echo(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let motion = motions[i];
    let sound = is_number(motion.velocity) && is_number(motion.spin) && is_number(motion.shift) && is_number(motion.turn);
    let now = 2u * i + (world.step + 1u) % 2u;
    let late = on_its_way(id.x);
    let differs = any(late.velocity.xyz != vec3<f32>(0.0)) || any(late.spin.xyz != vec3<f32>(0.0));
    let guessed = (order.does & GUESSED) != 0u;
    if (sound && (guessed || differs || atomicLoad(&met[now]) > 0u)) {
        let stopped = halt_of(i).stops;
        echo.velocity = vec4<f32>(motion.velocity.xyz - late.velocity.xyz - order.end_velocity.xyz, 0.0);
        echo.spin = vec4<f32>(motion.spin.xyz - late.spin.xyz - order.end_spin.xyz, 0.0);
        echo.shift = vec4<f32>(motion.shift.xyz - order.shift.xyz, 0.0);
        echo.turn = vec4<f32>(select(turned(i), least_turn(i), stopped) - order.turn.xyz, 0.0);
    }
    echoes[at] = echo;
}
