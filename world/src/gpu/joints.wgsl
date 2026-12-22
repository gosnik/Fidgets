// The joints of joint.rs. Those of a color share no movable body. The colors
// come from the CPU, as joints rarely change.

const WELD: u32 = 0u;
const BALL_JOINT: u32 = 1u;
const HINGE: u32 = 2u;
const SLIDER: u32 = 3u;
const DISTANCE: u32 = 4u;
const MOUNT: u32 = 5u;
const GEAR: u32 = 6u;

struct Axis {
    push: vec3<f32>,
    arm_a: vec3<f32>,
    arm_b: vec3<f32>,
    position: f32,
}

// Where a joint is within a step.
struct Spot {
    arm_a: vec3<f32>,
    arm_b: vec3<f32>,
    axes_a: vec4<f32>,
    axes_b: vec4<f32>,
    gap: vec3<f32>,
}

fn columns(q: vec4<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(rotate(q, vec3<f32>(1.0, 0.0, 0.0)), rotate(q, vec3<f32>(0.0, 1.0, 0.0)),
        rotate(q, vec3<f32>(0.0, 0.0, 1.0)));
}

// The turn from one frame to another, as an axis with the angle as length.
fn as_axis(turn: vec4<f32>) -> vec3<f32> {
    let q = turn * select(-1.0, 1.0, turn.w >= 0.0);
    let half = length(q.xyz);
    if (half < 1.0e-6) { return 2.0 * q.xyz; }
    return q.xyz * (2.0 * atan2(half, q.w) / half);
}

fn arc(x: vec3<f32>, y: vec3<f32>) -> vec4<f32> {
    let w = 1.0 + dot(x, y);
    if (w < 1.0e-6) { return vec4<f32>(slides(x)[0], 0.0); }
    return normalize(vec4<f32>(cross(x, y), w));
}

fn spot(index: u32) -> Spot {
    let a = joints[index].a;
    let b = joints[index].b;
    let turn_a = times(motions[a].turn, bodies[a].axes);
    let turn_b = times(motions[b].turn, bodies[b].axes);
    let arm_a = rotate(turn_a, joints[index].arm_a);
    let arm_b = rotate(turn_b, joints[index].arm_b);
    return Spot(arm_a, arm_b, times(turn_a, joints[index].axes_a), times(turn_b, joints[index].axes_b),
        motions[b].shift.xyz - motions[a].shift.xyz + joints[index].centers + arm_b - arm_a);
}

fn turning(axis: vec3<f32>, position: f32) -> Axis {
    return Axis(vec3<f32>(0.0), axis, axis, position);
}

// Pushes both bodies where the second anchor is.
fn pushing(s: Spot, axis: vec3<f32>) -> Axis {
    return Axis(axis, cross(s.gap + s.arm_a, axis), cross(s.arm_b, axis), dot(s.gap, axis));
}

// How far a body turned about an axis within the step.
fn turned_about(id: u32, axis: vec3<f32>) -> f32 {
    let turn = motions[id].turn;
    return unwrap(2.0 * atan2(dot(turn.xyz, axis), turn.w), 0.0);
}

fn axis_of(index: u32, s: Spot, at: u32) -> Axis {
    let base = columns(s.axes_a);
    let kind = joints[index].kind;
    switch (kind) {
        case WELD: {
            if (at < 3u && (joints[index].springs & 1u) != 0u) { return pushing(s, base[at]); }
            let axis = base[at % 3u];
            return turning(axis, dot(as_axis(times(s.axes_b, back(s.axes_a))), axis));
        }
        case BALL_JOINT: {
            if (at >= 2u) {
                let axis = base[at - 2u];
                return turning(axis, dot(as_axis(times(s.axes_b, back(s.axes_a))), axis));
            }
            let x = base[0];
            let y = rotate(s.axes_b, vec3<f32>(1.0, 0.0, 0.0));
            if (at == 0u) {
                // Undo the swing, then what is left is the twist.
                let twisted = times(back(s.axes_a), times(back(arc(x, y)), s.axes_b));
                let middle = x + y;
                let size = length(middle);
                return turning(select(y, middle / size, size > 1.0e-6), twist(twisted));
            }
            let across = cross(x, y);
            let size = length(across);
            return turning(select(base[1], across / size, size > 1.0e-6), atan2(size, dot(x, y)));
        }
        case HINGE: {
            return turning(base[0], unwrap(twist(times(back(s.axes_a), s.axes_b)), joints[index].angle));
        }
        case DISTANCE: {
            let size = length(s.gap);
            let axis = select(base[0], s.gap / size, size > 1.0e-6);
            return Axis(axis, cross(s.arm_a, axis), cross(s.arm_b, axis), size);
        }
        case GEAR: {
            let x = base[0];
            let y = rotate(s.axes_b, vec3<f32>(1.0, 0.0, 0.0));
            let ratio = joints[index].ratio;
            return Axis(vec3<f32>(0.0), -x, ratio * y, joints[index].angle +
                turned_about(joints[index].a, x) + ratio * turned_about(joints[index].b, y));
        }
        default: { return pushing(s, base[at]); }
    }
}

// Push the second body and pull the first.
fn strike(a: ptr<function, Moving>, b: ptr<function, Moving>, push: vec3<f32>, turn_a: vec3<f32>, turn_b: vec3<f32>) {
    (*a).velocity -= (*a).inverse_mass * push;
    (*a).spin -= (*a).inverse_inertia * turn_a;
    (*b).velocity += (*b).inverse_mass * push;
    (*b).spin += (*b).inverse_inertia * turn_b;
}

fn strike_along(a: ptr<function, Moving>, b: ptr<function, Moving>, axis: Axis, impulse: f32) {
    strike(a, b, axis.push * impulse, axis.arm_a * impulse, axis.arm_b * impulse);
}

fn response(a: Moving, b: Moving, axis: Axis) -> f32 {
    return dot((a.inverse_mass + b.inverse_mass) * axis.push, axis.push) +
        dot(a.inverse_inertia * axis.arm_a, axis.arm_a) + dot(b.inverse_inertia * axis.arm_b, axis.arm_b);
}

fn speed_along(a: Moving, b: Moving, axis: Axis) -> f32 {
    return dot(axis.push, b.velocity - a.velocity) + dot(axis.arm_b, b.spin) - dot(axis.arm_a, a.spin);
}

// Solve with a symmetric matrix that may leave directions free.
fn solve3(m: mat3x3<f32>, right: vec3<f32>) -> vec3<f32> {
    let volume = dot(m[0], cross(m[1], m[2]));
    if (abs(volume) <= 1.0e-6 * abs(m[0].x * m[1].y * m[2].z) || volume == 0.0) {
        return vec3<f32>(invert(m[0].x), invert(m[1].y), invert(m[2].z)) * right;
    }
    return vec3<f32>(dot(right, cross(m[1], m[2])), dot(right, cross(m[2], m[0])), dot(right, cross(m[0], m[1]))) / volume;
}

fn cross_matrix(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(0.0, v.z, -v.y), vec3<f32>(-v.z, 0.0, v.x), vec3<f32>(v.y, -v.x, 0.0));
}

fn acts(index: u32) -> bool {
    return joints[index].broken == 0u &&
        (bodies[joints[index].a].dynamic | bodies[joints[index].b].dynamic) != 0u;
}

fn warm_joint(index: u32) {
    if (!acts(index)) { return; }
    let id_a = joints[index].a;
    let id_b = joints[index].b;
    var a = load(id_a, motions[id_a].turn);
    var b = load(id_b, motions[id_b].turn);
    let s = spot(index);
    for (var at = 0u; at < joints[index].count; at += 1u) {
        let row = joints[index].rows[at];
        strike_along(&a, &b, axis_of(index, s, at), row.x + row.y - row.z);
    }
    let point = joints[index].point;
    let turn = rotate(s.axes_a, joints[index].turn);
    strike(&a, &b, point, cross(s.arm_a, point) + turn, cross(s.arm_b, point) + turn);
    save(id_a, a);
    save(id_b, b);
}

// What a substep ends with. A blow may be over in the next one.
fn add_up(index: u32, s: Spot) {
    var force = joints[index].point;
    var torque = rotate(s.axes_a, joints[index].turn);
    for (var at = 0u; at < joints[index].count; at += 1u) {
        let axis = axis_of(index, s, at);
        let row = joints[index].rows[at];
        let impulse = row.x + row.y - row.z;
        force += axis.push * impulse;
        if (all(axis.push == vec3<f32>(0.0))) { torque += axis.arm_b * impulse; }
    }
    joints[index].sum_force += vec4<f32>(force, 0.0);
    joints[index].sum_torque += vec4<f32>(torque, 0.0);
}

fn solve_joint(index: u32, bias: bool) {
    if (!acts(index)) { return; }
    let id_a = joints[index].a;
    let id_b = joints[index].b;
    var a = load(id_a, motions[id_a].turn);
    var b = load(id_b, motions[id_b].turn);
    let s = spot(index);
    let step = settings.substep;
    // Rate, mass and impulse.
    let soft = select(vec3<f32>(0.0, 1.0, 0.0), settings.joint_soft.xyz, bias);
    let count = joints[index].count;

    // Motors and springs give way to limits, and those to what holds.
    for (var at = 0u; at < count; at += 1u) {
        let law = joints[index].laws[at];
        if ((law.does & LOCK) != 0u) { continue; }
        let axis = axis_of(index, s, at);
        let answer = response(a, b, axis);
        if (answer <= 0.0) { continue; }
        if ((law.does & MOTOR) != 0u) {
            let speed = speed_along(a, b, axis) - law.speed;
            let old = joints[index].rows[at].x;
            var impulse = 0.0;
            if ((law.does & RIGID) != 0u) {
                impulse = old - speed / answer;
            } else {
                // A spring that is integrated implicitly.
                let give = invert(step * (law.damping + step * law.stiffness));
                let stretch = select(0.0, axis.position - law.goal, (law.does & HAS_GOAL) != 0u);
                if (give != 0.0) {
                    impulse = old - (speed + stretch * step * law.stiffness * give + give * old) / (answer + give);
                }
            }
            impulse = clamp(impulse, -law.strength * step, law.strength * step);
            joints[index].rows[at].x = impulse;
            strike_along(&a, &b, axis, impulse - old);
        }
        for (var side = 1u; side < 3u; side += 1u) {
            if ((law.does & select(LOW, HIGH, side == 2u)) == 0u) { continue; }
            let way = select(1.0, -1.0, side == 2u);
            let room = way * (axis.position - select(law.low, law.high, side == 2u));
            let speed = way * speed_along(a, b, axis);
            let old = joints[index].rows[at][side];
            var impulse = old - soft.y * (speed + soft.x * room) / answer - soft.z * old;
            if (room > 0.0) { impulse = old - (speed + room / step) / answer; }
            impulse = max(impulse, 0.0);
            joints[index].rows[at][side] = impulse;
            strike_along(&a, &b, axis, way * (impulse - old));
        }
    }
    for (var at = 0u; at < count; at += 1u) {
        if ((joints[index].laws[at].does & LOCK) == 0u) { continue; }
        let axis = axis_of(index, s, at);
        let old = joints[index].rows[at].x;
        let speed = speed_along(a, b, axis) + soft.x * axis.position;
        let impulse = old - soft.y * speed * invert(response(a, b, axis)) - soft.z * old;
        joints[index].rows[at].x = impulse;
        strike_along(&a, &b, axis, impulse - old);
    }
    let holds = joints[index].holds;
    if ((holds & (HOLD_TURN | HOLD_AXIS)) != 0u) {
        let frame = columns(s.axes_a);
        let speed = (b.spin - a.spin) * frame;
        let inertia = transpose(frame) * (a.inverse_inertia + b.inverse_inertia) * frame;
        let old = joints[index].turn;
        var turn = vec3<f32>(0.0);
        if ((holds & HOLD_TURN) != 0u) {
            let apart = as_axis(times(back(s.axes_a), s.axes_b));
            turn = old - soft.y * solve3(inertia, speed + soft.x * apart) - soft.z * old;
        } else {
            let x = rotate(back(s.axes_a), rotate(s.axes_b, vec3<f32>(1.0, 0.0, 0.0)));
            let wanted = speed.yz + soft.x * vec2<f32>(-x.z, x.y);
            let first = inertia[1].yz;
            let second = inertia[2].yz;
            let volume = first.x * second.y - first.y * second.x;
            var change = vec2<f32>(invert(first.x), invert(second.y)) * wanted;
            if (volume > 0.0) {
                change = vec2<f32>(second.y * wanted.x - second.x * wanted.y,
                    first.x * wanted.y - first.y * wanted.x) / volume;
            }
            turn = old - soft.y * vec3<f32>(0.0, change) - soft.z * old;
        }
        joints[index].turn = turn;
        let change = frame * (turn - old);
        strike(&a, &b, vec3<f32>(0.0), change, change);
    }
    if ((holds & HOLD_POINT) != 0u) {
        let speed = speed_at(a, b, s.arm_a, s.arm_b);
        let cross_a = cross_matrix(s.arm_a);
        let cross_b = cross_matrix(s.arm_b);
        let mass = a.inverse_mass + b.inverse_mass;
        let straight = mat3x3<f32>(vec3<f32>(mass.x, 0.0, 0.0), vec3<f32>(0.0, mass.y, 0.0), vec3<f32>(0.0, 0.0, mass.z));
        let matrix = straight + cross_a * a.inverse_inertia * transpose(cross_a) + cross_b * b.inverse_inertia * transpose(cross_b);
        let old = joints[index].point;
        let point = old - soft.y * solve3(matrix, speed + soft.x * s.gap) - soft.z * old;
        joints[index].point = point;
        strike(&a, &b, point - old, cross(s.arm_a, point - old), cross(s.arm_b, point - old));
    }
    if (!bias) { add_up(index, s); }
    save(id_a, a);
    save(id_b, b);
}

// Measure the mean load of the step, and break what carries too much.
fn finish_joint(index: u32) {
    if (!acts(index)) { return; }
    let s = spot(index);
    let kind = joints[index].kind;
    joints[index].position = length(s.gap);
    if (joints[index].count > 0u) {
        let axis = axis_of(index, s, 0u);
        if (kind == HINGE || kind == SLIDER) { joints[index].position = axis.position; }
        if (kind == GEAR) { joints[index].angle = axis.position; }
    }
    let sums = vec2<f32>(length(joints[index].sum_force.xyz), length(joints[index].sum_torque.xyz));
    let load = sums / settings.joint_soft.w;
    joints[index].sum_force = vec4<f32>(0.0);
    joints[index].sum_torque = vec4<f32>(0.0);
    joints[index].force = load.x;
    joints[index].torque = load.y;
    if (load.x > joints[index].break_force || load.y > joints[index].break_torque) { joints[index].broken = 2u; }
}

fn work_on_joint(index: u32, task: u32) {
    switch (task) {
        case WARM_START: { warm_joint(index); }
        case PUSH_APART: { solve_joint(index, true); }
        case RELAX: { solve_joint(index, false); }
        default: { finish_joint(index); }
    }
}

// `joint_order` has the number of colors, where the joints of each are and
// how many, and then the joints by color.
fn one_joint_color(id: u32, task: u32) {
    let first = joint_order[1u + 2u * pass_color.x];
    if (id < joint_order[2u + 2u * pass_color.x]) { work_on_joint(joint_order[first + id], task); }
}

fn rest_of_joints(lane: u32, task: u32) {
    for (var color = pass_color.x; color < joint_order[0]; color += 1u) {
        let first = joint_order[1u + 2u * color];
        let count = joint_order[2u + 2u * color];
        for (var id = lane; id < count; id += LANES) { work_on_joint(joint_order[first + id], task); }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn warm_joints(@builtin(global_invocation_id) id: vec3<u32>) { one_joint_color(id.x, WARM_START); }
@compute @workgroup_size(64)
fn push_joints(@builtin(global_invocation_id) id: vec3<u32>) { one_joint_color(id.x, PUSH_APART); }
@compute @workgroup_size(64)
fn relax_joints(@builtin(global_invocation_id) id: vec3<u32>) { one_joint_color(id.x, RELAX); }
@compute @workgroup_size(64)
fn finish_joints(@builtin(global_invocation_id) id: vec3<u32>) { one_joint_color(id.x, BOUNCE); }
@compute @workgroup_size(LANES)
fn warm_joints_rest(@builtin(local_invocation_index) lane: u32) { rest_of_joints(lane, WARM_START); }
@compute @workgroup_size(LANES)
fn push_joints_rest(@builtin(local_invocation_index) lane: u32) { rest_of_joints(lane, PUSH_APART); }
@compute @workgroup_size(LANES)
fn relax_joints_rest(@builtin(local_invocation_index) lane: u32) { rest_of_joints(lane, RELAX); }
@compute @workgroup_size(LANES)
fn finish_joints_rest(@builtin(local_invocation_index) lane: u32) { rest_of_joints(lane, BOUNCE); }
