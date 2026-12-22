// The stages of a step around the solver: which bodies are near each other,
// where they touch, which contacts can be solved side by side, and how far
// fast bodies get.

struct World {
    gravity: vec3<f32>,
    dt: f32,
    // Edge length of the cells that hold the small bodies.
    cell: f32,
    // The number of cells is a power of two. This is one less.
    cell_mask: u32,
    bodies: u32,
    // How many bodies are tested against all others.
    large: u32,
    pair_capacity: u32,
    row_capacity: u32,
    // Share of the last step's impulses to start with.
    carry: f32,
    sleep_speed: f32,
    sleep_spin: f32,
    step: u32,
    // Seconds until a slow body sleeps.
    sleep_delay: f32,
    touch_capacity: u32,
    // The tree of triangles in `large`: where it starts, and its nodes.
    tree: u32,
    tree_nodes: u32,
    joints: u32,
    // Where the lists of joined bodies start in `joined`, or 0 without any.
    joined: u32,
    // Whether some bodies have several colliders.
    parts: u32,
}

const DYNAMIC: u32 = 1u;
const LARGE: u32 = 2u;
const CONTINUOUS: u32 = 4u;
const PRESENT: u32 = 8u;
// Resists all turns the same.
const ROUND: u32 = 16u;
// Its shape is in the center of its mass.
const CENTERED: u32 = 32u;
const CAN_SLEEP: u32 = 64u;
// Notices bodies, and doesn't stop them.
const SENSOR: u32 = 128u;
// Tells about its contacts.
const EVENTS: u32 = 256u;
const KINEMATIC: u32 = 512u;
// One more collider of the body that `body` names.
const PART: u32 = 1024u;
// Belongs to a body with several colliders.
const LOOSE: u32 = 2048u;
// Stands for a body that the CPU moves by forces. It only touches what the GPU
// moves.
// The CPU moves it, see guide.wgsl.
const GHOST: u32 = 4096u;

struct Shape {
    size: vec3<f32>,
    radius: f32,
    // The shape, seen from the center of mass.
    offset: vec3<f32>,
    kind: u32,
    turn: vec4<f32>,
    // The axes of its inertia.
    own: vec4<f32>,
    inverse_mass: f32,
    flags: u32,
    friction: f32,
    restitution: f32,
    inverse_moments: vec3<f32>,
    damping: f32,
    moments: vec3<f32>,
    spin_damping: f32,
    gravity_scale: f32,
    // Radius around the center of mass that holds the shape.
    outer: f32,
    // How thin it is.
    inner: f32,
    // The body it belongs to.
    body: u32,
    groups: u32,
    mask: u32,
    // Where a hull starts in its texture.
    hull: u32,
    // Radius around `middle` that holds the shape.
    far: f32,
}

struct State {
    center: vec3<f32>,
    // Seconds since it last moved.
    idle: f32,
    rotation: vec4<f32>,
    // The last part is 1 while the body sleeps.
    velocity: vec4<f32>,
    // The last part is how many contacts it had in the last step.
    spin: vec4<f32>,
}

// `row` is NONE for bodies that are near each other without a contact. The
// lower half of `a` and `b` is the body, and the upper half its shape.
struct Pair { a: u32, b: u32, color: u32, row: u32, }
struct Color { first: u32, count: u32, }

// Two bodies that touched, for the CPU.
struct Touch {
    a: u32,
    b: u32,
    impulse: f32,
    sensed: u32,
    point: vec3<f32>,
    // The shapes that touch.
    shape_a: u32,
    // From the first to the second.
    normal: vec3<f32>,
    shape_b: u32,
}
struct Touches { count: atomic<u32>, list: array<Touch>, }

struct Status {
    pairs: atomic<u32>,
    // As many as were found, even if there is no room for some.
    contacts: atomic<u32>,
    // Neighbors, pairs and contacts that found no place.
    lost_neighbors: atomic<u32>,
    lost_pairs: atomic<u32>,
    lost_contacts: atomic<u32>,
    colors: atomic<u32>,
    // Colors with more rows than a workgroup takes at once.
    wide_colors: atomic<u32>,
    broken: atomic<u32>,
    // Bodies that moved lately.
    restless: atomic<u32>,
    stopped: atomic<u32>,
    // Contacts that get their color late.
    late: atomic<u32>,
    asleep: atomic<u32>,
    // The rest is about matter, see `GpuStatus`.
    touches: atomic<u32>,
    lost_touches: atomic<u32>,
    lost_links: atomic<u32>,
    lost_blocks: atomic<u32>,
    broken_points: atomic<u32>,
    asleep_pieces: atomic<u32>,
    searches: atomic<u32>,
    cycles: atomic<u32>,
    strained: atomic<u32>,
    // Fast bodies, and those that others may miss in flight.
    fast: atomic<u32>,
    lost_fast: atomic<u32>,
    unused: u32,
}

@group(0) @binding(0) var<uniform> world: World;
@group(0) @binding(1) var<storage, read> shapes: array<Shape>;
@group(0) @binding(2) var<storage, read_write> states: array<State>;
// First how many bodies are in each cell, then where the cells end in
// `members`.
@group(0) @binding(3) var<storage, read_write> cells: array<atomic<u32>>;
// The center of each small body, and its index.
@group(0) @binding(4) var<storage, read_write> members: array<vec4<f32>>;
// Neighbors of each body, at a fixed distance.
@group(0) @binding(5) var<storage, read_write> neighbors: array<u32>;
// First how many neighbors each body has, then where its pairs start.
@group(0) @binding(6) var<storage, read_write> starts: array<u32>;
@group(0) @binding(7) var<storage, read_write> pairs: array<Pair>;
@group(0) @binding(8) var<storage, read_write> rows: array<Row>;
@group(0) @binding(9) var<storage, read> old_starts: array<u32>;
@group(0) @binding(10) var<storage, read> old_pairs: array<Pair>;
@group(0) @binding(11) var<storage, read> old_rows: array<Row>;
// For each body the colors in use, then the best bid.
@group(0) @binding(12) var<storage, read_write> marks: array<atomic<u32>>;
// How many rows each color has, then where the next one goes.
@group(0) @binding(13) var<storage, read_write> tally: array<atomic<u32>, COLORS>;
@group(0) @binding(14) var<storage, read_write> order: array<u32>;
@group(0) @binding(15) var<storage, read_write> colors: array<Color, COLORS + 1u>;
// Workgroups for the pairs, for late rounds, and for each color.
@group(0) @binding(16) var<storage, read_write> sizes: array<array<u32, 3>>;
@group(0) @binding(17) var<storage, read_write> bodies: array<SimBody>;
@group(0) @binding(18) var<storage, read_write> motions: array<Motion>;
@group(0) @binding(19) var<storage, read_write> status: Status;
@group(0) @binding(20) var<storage, read> large: array<u32>;
// The share of the step that each assembly makes, and the body that moves on
// with it from there, see `Halt`.
@group(0) @binding(21) var<storage, read_write> shares: array<atomic<u32>>;
// How many contacts each body has, and then how near it is to one that moves.
@group(0) @binding(22) var<storage, read_write> company: array<atomic<u32>>;
@group(0) @binding(23) var<storage, read_write> touches: Touches;
@group(0) @binding(24) var<storage, read_write> joints: array<Joint>;
// A body that stands for all that joints connect, for each body, then where its
// list starts, and then the bodies that it is joined to and doesn't touch.
@group(0) @binding(25) var<storage, read> joined: array<u32>;
// For each body two numbers, for even and odd steps: how near it was to what
// the GPU moves, see guide.wgsl.
@group(0) @binding(29) var<storage, read_write> met: array<atomic<u32>>;
@group(1) @binding(0) var<uniform> pass_number: vec4<u32>;

const NEIGHBORS: u32 = 96u;
const NO_COLOR: u32 = 255u;
// Colors that bodies remember to be in use.
const MARKED: u32 = 32u;
// The color of a body in a sensor. Such a pair has no row.
const SENSED: u32 = 254u;
// Joined, so that they don't touch.
const JOINED: u32 = 253u;
const NONE: u32 = 0xffffffffu;
const REACH: f32 = 0.02;
const SLOP: f32 = 0.005;

fn body_in(name: u32) -> u32 { return name & 0xffffu; }
fn shape_in(name: u32) -> u32 { return name >> 16u; }

fn has(id: u32, flag: u32) -> bool { return (shapes[id].flags & flag) != 0u; }
fn sleeps(state: State) -> bool { return state.velocity.w != 0.0 && state.idle >= world.sleep_delay; }

// Whether a body is where it was in the last step.
fn rests(id: u32, state: State) -> bool {
    if (has(id, DYNAMIC)) { return sleeps(state); }
    return state.idle >= world.sleep_delay && !moves(state);
}

fn is_body(id: u32) -> bool { return (shapes[id].flags & (PRESENT | PART)) == PRESENT; }

fn moves(state: State) -> bool {
    return length(state.velocity.xyz) > world.sleep_speed || length(state.spin.xyz) > world.sleep_spin;
}

fn solid_at(id: u32, center: vec3<f32>, rotation: vec4<f32>) -> Solid {
    let shape = shapes[id];
    if (shape.kind == TRIANGLE) {
        return Solid(TRIANGLE, center, mat3x3<f32>(shape.offset, shape.own.xyz, shape.moments), shape.size, 0.0, shape.turn.xyz);
    }
    return Solid(shape.kind, center + rotate(rotation, shape.offset),
        matrix(times(rotation, shape.turn)), shape.size, shape.radius, vec3<f32>(f32(shape.hull)));
}

fn solid(id: u32) -> Solid {
    let body = shapes[id].body;
    return solid_at(id, states[body].center, states[body].rotation);
}

// Where a shape is looked for: at its body, unless that has several.
fn middle(id: u32) -> vec3<f32> {
    let state = states[shapes[id].body];
    if (!has(id, LOOSE)) { return state.center; }
    return state.center + rotate(state.rotation, shapes[id].offset);
}

struct Bounds { center: vec3<f32>, half: vec3<f32>, }

fn bounds(id: u32) -> Bounds {
    let s = solid(id);
    if (s.kind == HALF_SPACE) { return Bounds(s.center, vec3<f32>(1.0e30)); }
    let m = s.axes;
    if (s.kind == TRIANGLE) {
        let low = min(m[0], min(m[1], m[2]));
        let high = max(m[0], max(m[1], m[2]));
        return Bounds(s.center + 0.5 * (low + high), 0.5 * (high - low));
    }
    var half = vec3<f32>(s.radius);
    if (s.kind == CUBOID || s.kind == HULL) {
        half += abs(m[0]) * s.size.x + abs(m[1]) * s.size.y + abs(m[2]) * s.size.z;
    } else if (s.kind == CAPSULE) {
        half += abs(m[1]) * s.size.y;
    }
    return Bounds(s.center, half);
}

fn cell_of(place: vec3<f32>) -> vec3<i32> { return vec3<i32>(floor(place / world.cell)); }

fn bucket(cell: vec3<i32>) -> u32 {
    let p = bitcast<vec3<u32>>(cell);
    var h = (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (p.z * 0xcb1ab31fu);
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 13u;
    return h & world.cell_mask;
}

// Get the bodies ready and count them by cell.
@compute @workgroup_size(64)
fn place(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies) { return; }
    atomicStore(&shares[i], NONE);
    let shape = shapes[i];
    if ((shape.flags & (PRESENT | LARGE)) == PRESENT) {
        atomicAdd(&cells[bucket(cell_of(middle(i)))], 1u);
    }
    if ((shape.flags & PART) != 0u) {
        bodies[i].dynamic = 0u;
        return;
    }
    let state = states[i];
    let dynamic = shape.flags & DYNAMIC;
    var body: SimBody;
    body.axes = times(state.rotation, shape.own);
    body.inverse_mass = vec3<f32>(shape.inverse_mass);
    body.dynamic = dynamic;
    body.inverse_moments = shape.inverse_moments;
    body.damping = shape.damping;
    body.moments = shape.moments;
    body.spin_damping = shape.spin_damping;
    body.acceleration = shape.gravity_scale * world.gravity;
    body.round = shape.flags & ROUND;
    bodies[i] = body;
    motions[i] = Motion(vec4<f32>(state.velocity.xyz, 0.0), vec4<f32>(state.spin.xyz, 0.0),
        vec4<f32>(0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(64)
fn fill_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || (shapes[i].flags & (PRESENT | LARGE)) != PRESENT) { return; }
    let center = middle(i);
    members[atomicAdd(&cells[bucket(cell_of(center))], 1u)] = vec4<f32>(center, bitcast<f32>(i));
}

fn cell_start(bucket: u32) -> u32 {
    if (bucket == 0u) { return 0u; }
    return atomicLoad(&cells[bucket - 1u]);
}

fn may_touch(i: u32, j: u32) -> bool {
    let a = shapes[i];
    let b = shapes[j];
    // Of the bodies that no force moves, only sensors take notice.
    if (((a.flags & DYNAMIC) == 0u && (b.flags & SENSOR) == 0u) || a.body == b.body) { return false; }
    return (b.flags & PRESENT) != 0u && (a.groups & b.mask) != 0u && (b.groups & a.mask) != 0u;
}

fn are_joined(i: u32, j: u32) -> bool {
    if (world.joined == 0u) { return false; }
    let starts = (world.joined - 1u) / 2u;
    for (var at = joined[starts + i]; at < joined[starts + i + 1u]; at += 1u) {
        if (joined[world.joined + at] == j) { return true; }
    }
    return false;
}

// The same number for all bodies that joints connect.
fn assembly(body: u32) -> u32 {
    if (world.joined == 0u) { return body; }
    return joined[body];
}

// The body of a shape, or the one that a triangle belongs to.
fn owner(id: u32) -> u32 { return select(shapes[id].body, shapes[id].hull, shapes[id].kind == TRIANGLE); }

// Whether this body, and not the other one, lists the pair.
fn lists(i: u32, j: u32) -> bool {
    if (!has(j, DYNAMIC)) { return true; }
    if (has(i, LARGE) != has(j, LARGE)) { return has(j, LARGE); }
    return i < j;
}

// In order, whatever order the cells have.
fn insert(i: u32, count: ptr<function, u32>, j: u32) {
    if (*count >= NEIGHBORS) {
        atomicAdd(&status.lost_neighbors, 1u);
        return;
    }
    let base = i * NEIGHBORS;
    var at = *count;
    while (at > 0u && neighbors[base + at - 1u] > j) {
        neighbors[base + at] = neighbors[base + at - 1u];
        at -= 1u;
    }
    neighbors[base + at] = j;
    *count += 1u;
}

fn size_if_dynamic(id: u32) -> f32 {
    let shape = shapes[id];
    return select(1.0e3, shape.inner, (shape.flags & DYNAMIC) != 0u && shape.inner > 0.0);
}

// How much closer two bodies can come within the step, and how far apart
// their contacts may start.
fn reach_of(i: u32, j: u32) -> vec2<f32> {
    let a = states[shapes[i].body];
    let b = states[shapes[j].body];
    let size = min(size_if_dynamic(i), size_if_dynamic(j));
    let closing = world.dt * (distance(a.velocity.xyz, b.velocity.xyz) +
        length(a.spin.xyz) * shapes[i].outer + length(b.spin.xyz) * shapes[j].outer);
    return vec2<f32>(closing, min(REACH, 0.5 * size) + min(closing, 0.25 * size));
}

// The most that `reach_of` gives for something that doesn't move.
fn reach_alone(i: u32) -> f32 {
    let size = size_if_dynamic(i);
    let state = states[shapes[i].body];
    let closing = world.dt * (length(state.velocity.xyz) + length(state.spin.xyz) * shapes[i].outer);
    return min(REACH, 0.5 * size) + min(closing, 0.25 * size);
}

fn boxes_meet(a: Bounds, b: Bounds, reach: f32) -> bool {
    return all(abs(b.center - a.center) <= a.half + b.half + reach);
}

// Each node has the corners of its box, the triangle or NONE, and where to
// go on if the box is not hit. Returns the next node.
struct Found { next: u32, triangle: u32, }

fn visit(node: u32, box: Bounds) -> Found {
    let at = world.tree + 8u * node;
    let low = vec3<f32>(bitcast<f32>(large[at]), bitcast<f32>(large[at + 1u]), bitcast<f32>(large[at + 2u]));
    let high = vec3<f32>(bitcast<f32>(large[at + 4u]), bitcast<f32>(large[at + 5u]), bitcast<f32>(large[at + 6u]));
    if (any(box.center + box.half < low) || any(box.center - box.half > high)) {
        return Found(large[at + 7u], NONE);
    }
    return Found(node + 1u, large[at + 3u]);
}

@compute @workgroup_size(64)
fn find_neighbors(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i > world.bodies) { return; }
    if (i == world.bodies) {
        starts[i] = 0u;
        return;
    }
    var count = 0u;
    if (has(i, PRESENT) && has(i, DYNAMIC | KINEMATIC) && !has(i, SENSOR)) {
        let own = bounds(i);
        for (var at = 0u; at < world.large; at += 1u) {
            let j = large[at];
            if (j == i || !lists(i, j) || !may_touch(i, j)) { continue; }
            if (shapes[j].kind == HALF_SPACE) {
                let s = solid(j);
                let up = s.axes * s.size;
                if (dot(own.center - s.center, up) - dot(own.half, abs(up)) > reach_of(i, j).y) { continue; }
            } else {
                if (!boxes_meet(own, bounds(j), reach_of(i, j).y)) { continue; }
            }
            insert(i, &count, j);
        }
        let wide = Bounds(own.center, own.half + reach_alone(i));
        for (var node = 0u; node < world.tree_nodes;) {
            let found = visit(node, wide);
            node = found.next;
            let j = found.triangle;
            if (j == NONE || !may_touch(i, j) || !boxes_meet(own, bounds(j), reach_of(i, j).y)) { continue; }
            insert(i, &count, j);
        }
        if (!has(i, LARGE)) {
            let center = middle(i);
            let home = cell_of(center);
            // No other small body reaches farther than half a cell.
            let near = shapes[i].far + 0.5 * world.cell;
            for (var at = 0; at < 27; at += 1) {
                let cell = home + vec3<i32>(at % 3, at / 3 % 3, at / 9) - 1;
                let bin = bucket(cell);
                for (var k = cell_start(bin); k < atomicLoad(&cells[bin]); k += 1u) {
                    let member = members[k];
                    let off = member.xyz - center;
                    if (dot(off, off) > near * near) { continue; }
                    let j = bitcast<u32>(member.w);
                    // Other cells can share the bucket.
                    if (j == i || !lists(i, j) || any(cell_of(member.xyz) != cell)) { continue; }
                    if (!may_touch(i, j) || !boxes_meet(own, bounds(j), reach_of(i, j).y)) { continue; }
                    insert(i, &count, j);
                }
            }
        }
    }
    starts[i] = count;
}

@compute @workgroup_size(64)
fn list_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i > world.bodies) { return; }
    let start = starts[i];
    if (i == world.bodies) {
        let count = min(start, world.pair_capacity);
        atomicStore(&status.pairs, count);
        atomicStore(&status.lost_pairs, start - count);
        sizes[0] = array<u32, 3>((count + 63u) / 64u, 1u, 1u);
        return;
    }
    let end = min(starts[i + 1u], world.pair_capacity);
    for (var at = start; at < end; at += 1u) {
        let j = neighbors[i * NEIGHBORS + at - start];
        var a = i;
        var b = j;
        if (world.parts != 0u) {
            a = shapes[i].body;
            b = shapes[j].body;
        }
        let color = select(NO_COLOR, JOINED, are_joined(a, owner(j)));
        pairs[at] = Pair(a | (i << 16u), b | (j << 16u), color, NONE);
    }
}

// The axis about which a body rolls without moving its contacts, and whether
// they turn along with it at all.
fn rolls(id: u32, s: Solid) -> vec4<f32> {
    if (!is_round(s) || !has(id, CENTERED)) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if (s.kind == BALL) { return vec4<f32>(0.0); }
    return vec4<f32>(s.axes[1], 1.0);
}

@compute @workgroup_size(64)
fn find_contacts(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x;
    if (p >= pair_count()) { return; }
    let pair = pairs[p];
    if (pair.color == JOINED) { return; }
    let body_a = body_in(pair.a);
    let body_b = body_in(pair.b);
    let shape_a = shape_in(pair.a);
    let shape_b = shape_in(pair.b);
    let one = states[body_a];
    let two = states[body_b];
    var old_pair = Pair(0u, 0u, NO_COLOR, NONE);
    for (var at = old_starts[shape_a]; at < min(old_starts[shape_a + 1u], world.pair_capacity); at += 1u) {
        if (old_pairs[at].b == pair.b) { old_pair = old_pairs[at]; }
    }
    var color = old_pair.color;
    // Those in late colors look for an earlier one now and then.
    if ((color > 7u && ((p ^ world.step) & 7u) == 0u) || color >= MARKED) { color = NO_COLOR; }
    if (old_pair.row != NONE && rests(body_a, one) && rests(body_b, two)) {
        // Nothing changes, but the impulses are needed when they wake up.
        let row = atomicAdd(&status.contacts, 1u);
        if (row >= world.row_capacity) {
            atomicAdd(&status.lost_contacts, 1u);
            return;
        }
        rows[row] = old_rows[old_pair.row];
        for (var at = 0u; at < 4u; at += 1u) {
            rows[row].points[at].approach = 0.0;
            rows[row].points[at].total = 0.0;
        }
        pairs[p].row = row;
        pairs[p].color = color;
        return;
    }
    let first = solid(shape_a);
    let second = solid(shape_b);
    if (has(shape_b, SENSOR)) {
        if (apart_any(first, second).gap <= 0.0) { pairs[p].color = SENSED; }
        return;
    }
    let size = min(size_if_dynamic(shape_a), size_if_dynamic(shape_b));
    let reach = reach_of(shape_a, shape_b);
    var m = touch_any(first, second, reach.y, reach.x);
    if (m.count == 0u) { return; }
    let kept = keep(&m, 2.0 * min(SLOP, 0.1 * size));
    let place_in_rows = atomicAdd(&status.contacts, 1u);
    if (place_in_rows >= world.row_capacity) {
        atomicAdd(&status.lost_contacts, 1u);
        return;
    }

    var row: Row;
    row.a = body_a;
    row.b = body_b;
    row.count = kept.count;
    row.normal = m.normal;
    row.friction = sqrt(shapes[shape_a].friction * shapes[shape_b].friction);
    row.restitution = max(shapes[shape_a].restitution, shapes[shape_b].restitution);
    let roll_a = rolls(shape_a, first);
    let roll_b = rolls(shape_b, second);
    row.around_a = roll_a.xyz;
    row.around_b = roll_b.xyz;
    row.turns = u32(roll_a.w != 0.0) | (u32(roll_b.w != 0.0) << 1u);
    row.both = shapes[shape_a].flags & shapes[shape_b].flags & DYNAMIC;
    for (var at = 0u; at < kept.count; at += 1u) {
        let place = m.places[kept.points[at]];
        let arm_a = place - one.center;
        let arm_b = place - two.center;
        let speed = two.velocity.xyz + cross(two.spin.xyz, arm_b) - one.velocity.xyz - cross(one.spin.xyz, arm_a);
        row.points[at] = Point(arm_a, m.gaps[kept.points[at]], arm_b, dot(speed, m.normal), vec2<f32>(0.0), 0.0, 0.0);
    }

    // Take over what the same pair had in the last step.
    if (old_pair.row != NONE) {
        let old = old_rows[old_pair.row];
        // The points turned along with a body, but not with one that rolls.
        var turn = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if (!is_round(first)) { turn = turn_by(world.dt * one.spin.xyz); }
        let frame = slides(row.normal);
        let old_frame = slides(old.normal);
        let near = 0.2 * size;
        var taken = 0u;
        for (var k = 0u; k < row.count; k += 1u) {
            var best = near * near;
            var found = 4u;
            for (var other = 0u; other < old.count; other += 1u) {
                let off = rotate(turn, old.points[other].arm_a) - row.points[k].arm_a;
                if ((taken & (1u << other)) == 0u && dot(off, off) < best) {
                    best = dot(off, off);
                    found = other;
                }
            }
            if (found == 4u) { continue; }
            taken |= 1u << found;
            row.points[k].push = world.carry * old.points[found].push;
            row.points[k].drag = world.carry * ((old_frame * old.points[found].drag) * frame);
        }
    }
    rows[place_in_rows] = row;
    pairs[p].row = place_in_rows;
    pairs[p].color = color;
}

// No two contacts of a color may share a body that moves.

fn pair_count() -> u32 { return atomicLoad(&status.pairs); }

@compute @workgroup_size(64)
fn keep_colors(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    if (pair.row == NONE) { return; }
    let a = body_in(pair.a);
    let b = body_in(pair.b);
    atomicAdd(&company[2u * a], 1u);
    atomicAdd(&company[2u * b], 1u);
    let color = pair.color;
    if (color == NO_COLOR) { return; }
    let bit = 1u << color;
    if (has(a, DYNAMIC)) { atomicOr(&marks[2u * a], bit); }
    if (has(b, DYNAMIC)) { atomicOr(&marks[2u * b], bit); }
}

// Get the joints ready. They count like contacts for the sleep of bodies, so
// that one doesn't fall asleep in the air if its joint breaks while it is still.
@compute @workgroup_size(64)
fn ready_joints(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= world.joints || joints[id.x].broken != 0u) { return; }
    let a = joints[id.x].a;
    let b = joints[id.x].b;
    atomicAdd(&company[2u * a], 1u);
    atomicAdd(&company[2u * b], 1u);
    joints[id.x].centers = states[b].center - states[a].center;
    joints[id.x].point *= world.carry;
    joints[id.x].turn *= world.carry;
    for (var at = 0u; at < joints[id.x].count; at += 1u) { joints[id.x].rows[at] *= world.carry; }
    if (joints[id.x].kind == 2u) {
        let first = times(bodies[a].axes, joints[id.x].axes_a);
        let second = times(bodies[b].axes, joints[id.x].axes_b);
        joints[id.x].angle = unwrap(twist(times(back(first), second)), joints[id.x].angle);
    }
}

// A body sleeps while all that it touches, directly or through others, is slow

// for some time. How far to look is about how far the solver carries a hit
// within a step.
const SPREAD: u32 = 16u;

@compute @workgroup_size(64)
fn find_movers(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || !is_body(i)) { return; }
    let state = states[i];
    // Also one whose support is gone, or that is newly touched.
    let count = f32(atomicLoad(&company[2u * i]));
    let awake = has(i, DYNAMIC) &&
        (state.idle < world.sleep_delay || !has(i, CAN_SLEEP) || count != state.spin.w);
    if (awake || moves(state) || (!has(i, DYNAMIC) && any(state.velocity.xyz != vec3<f32>(0.0)))) {
        atomicStore(&company[2u * i + 1u], SPREAD + 1u);
    }
}

@compute @workgroup_size(64)
fn spread_wake(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
        let pair = pairs[id.x];
    if (pair.row != NONE) { wake_each_other(body_in(pair.a), body_in(pair.b)); }
}

@compute @workgroup_size(64)
fn wake_joined(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < world.joints && joints[id.x].broken == 0u) { wake_each_other(joints[id.x].a, joints[id.x].b); }
}

fn wake_each_other(i: u32, j: u32) {
    // Only what woke in the last round goes on, so that the order in which
    // pairs run doesn't matter.
    let now = SPREAD + 1u - pass_number.x;
    let a = atomicLoad(&company[2u * i + 1u]);
    let b = atomicLoad(&company[2u * j + 1u]);
    if (a == now && has(j, DYNAMIC)) { atomicMax(&company[2u * j + 1u], now - 1u); }
    if (b == now && has(i, DYNAMIC)) { atomicMax(&company[2u * i + 1u], now - 1u); }
}

@compute @workgroup_size(64)
fn put_to_sleep(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || !has(i, DYNAMIC) || has(i, PART)) { return; }
    let sleeping = atomicLoad(&company[2u * i + 1u]) == 0u;
    states[i].velocity.w = f32(sleeping);
    if (!sleeping) { return; }
    atomicAdd(&status.asleep, 1u);
    // As good as fixed.
    bodies[i].dynamic = 0u;
    bodies[i].inverse_mass = vec3<f32>(0.0);
    bodies[i].inverse_moments = vec3<f32>(0.0);
    motions[i].velocity = vec4<f32>(0.0);
    motions[i].spin = vec4<f32>(0.0);
}

fn is_solved(pair: Pair) -> bool {
    return pair.row != NONE && (bodies[body_in(pair.a)].dynamic != 0u || bodies[body_in(pair.b)].dynamic != 0u);
}

// Every number once for each pair of a round, and larger in later rounds.
fn bid(pair: u32, round: u32) -> u32 {
    var h = (pair + 1u) ^ ((round * 0x9e3779u) & 0xffffffu);
    h = (h * 0x2545f5u) & 0xffffffu;
    h ^= h >> 12u;
    h = (h * 0x1b873bu) & 0xffffffu;
    return ((round + 1u) << 24u) | h;
}

// Whether the pair still needs a color.
fn bid_for(at: u32, round: u32) -> bool {
    let pair = pairs[at];
    if (pair.row == NONE || pair.color != NO_COLOR) { return false; }
    let own = bid(at, round);
    let a = body_in(pair.a);
    let b = body_in(pair.b);
    if (has(a, DYNAMIC)) { atomicMax(&marks[2u * a + 1u], own); }
    if (has(b, DYNAMIC)) { atomicMax(&marks[2u * b + 1u], own); }
    return true;
}

fn take(at: u32, round: u32) {
    let pair = pairs[at];
    if (pair.row == NONE || pair.color != NO_COLOR) { return; }
    let own = bid(at, round);
    var used = 0u;
    var wins = true;
    let a = body_in(pair.a);
    let b = body_in(pair.b);
    if (has(a, DYNAMIC)) {
        wins = wins && atomicLoad(&marks[2u * a + 1u]) == own;
        used |= atomicLoad(&marks[2u * a]);
    }
    if (has(b, DYNAMIC)) {
        wins = wins && atomicLoad(&marks[2u * b + 1u]) == own;
        used |= atomicLoad(&marks[2u * b]);
    }
    if (!wins) { return; }
    if (used == NONE) {
        // Those that win in the same round share no body, and so they can be
        // a color of their own.
        if (round >= FIRST_FREE) { pairs[at].color = MARKED + round - FIRST_FREE; }
        return;
    }
    let color = firstTrailingBit(~used);
    pairs[at].color = color;
    if (has(a, DYNAMIC)) { atomicOr(&marks[2u * a], 1u << color); }
    if (has(b, DYNAMIC)) { atomicOr(&marks[2u * b], 1u << color); }
}

@compute @workgroup_size(64)
fn bid_for_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < pair_count()) { bid_for(id.x, pass_number.x); }
}

@compute @workgroup_size(64)
fn take_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < pair_count()) { take(id.x, pass_number.x); }
}

// The few that are left go into a list, in any order.
@compute @workgroup_size(64)
fn list_late(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    if (pair.row != NONE && pair.color == NO_COLOR) { order[atomicAdd(&status.late, 1u)] = id.x; }
}

// The rounds from here on have a color each.
const FIRST_FREE: u32 = 8u;
const LANES: u32 = 256u;
var<workgroup> late_count: u32;
var<workgroup> someone_bids: atomic<u32>;
var<workgroup> goes_on: u32;

@compute @workgroup_size(LANES)
fn color_late(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) { late_count = atomicLoad(&status.late); }
    let count = workgroupUniformLoad(&late_count);
    if (count == 0u) { return; }
    for (var round = pass_number.x; round < FIRST_FREE + COLORS - MARKED; round += 1u) {
        for (var start = 0u; start < count; start += LANES) {
            if (start + lane < count && bid_for(order[start + lane], round)) { atomicStore(&someone_bids, 1u); }
        }
        workgroupBarrier();
        storageBarrier();
        if (lane == 0u) { goes_on = atomicExchange(&someone_bids, 0u); }
        if (workgroupUniformLoad(&goes_on) == 0u) { break; }
        for (var start = 0u; start < count; start += LANES) {
            if (start + lane < count) { take(order[start + lane], round); }
        }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn count_colors(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    if (!is_solved(pair)) { return; }
    if (pair.color == NO_COLOR) {
        atomicAdd(&status.lost_contacts, 1u);
        return;
    }
    atomicAdd(&tally[pair.color], 1u);
}

@compute @workgroup_size(1)
fn place_colors() {
    var first = 0u;
    var used = 0u;
    // Only late ones get a color that is not marked. Those of the last step
    // have to be emptied.
    let last = select(max(MARKED, colors[COLORS].first), COLORS, atomicLoad(&status.late) > 0u);
    for (var color = 0u; color < last; color += 1u) {
        let count = atomicLoad(&tally[color]);
        atomicStore(&tally[color], first);
        colors[color] = Color(first, count);
        sizes[1u + color] = array<u32, 3>((count + 63u) / 64u, 1u, 1u);
        first += count;
        if (count > 0u) { used = color + 1u; }
        if (count > 256u) { atomicStore(&status.wide_colors, color + 1u); }
    }
    colors[COLORS] = Color(used, 0u);
    atomicStore(&status.colors, used);
}

@compute @workgroup_size(64)
fn sort_colors(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    if (!is_solved(pair) || pair.color == NO_COLOR) { return; }
    order[atomicAdd(&tally[pair.color], 1u)] = pair.row;
}

// Fast bodies.

// How far a body moved, as a rotation about an axis by its length.
fn turned(id: u32) -> vec3<f32> {
    let spun = world.dt * motions[id].spin.xyz;
    // More than half a turn looks like less than that.
    if (dot(spun, spun) > 9.0) { return spun; }
    return least_turn(id);
}

fn least_turn(id: u32) -> vec3<f32> {
    let motion = motions[id];
    let turn = motion.turn * select(-1.0, 1.0, motion.turn.w >= 0.0);
    let half = length(turn.xyz);
    if (half < 1.0e-6) { return 2.0 * turn.xyz; }
    return turn.xyz * (2.0 * atan2(half, turn.w) / half);
}

// When an assembly stops, and what carries it on, or 0xffff. As one number the
// first one is the smallest.
struct Halt { share: f32, carrier: u32, stops: bool, }

fn halt_of(body: u32) -> Halt {
    let word = atomicLoad(&shares[assembly(body)]);
    return Halt(f32(word >> 16u) / 65535.0, word & 0xffffu, word != NONE);
}

struct Path { shift: vec3<f32>, turn: vec3<f32>, }

fn on_way(id: u32, path: Path, share: f32) -> Solid {
    let state = states[shapes[id].body];
    return solid_at(id, state.center + share * path.shift, normalize(times(turn_by(share * path.turn), state.rotation)));
}

// The share of the step after which `i` first touches `j`, if it then gets
// deep into it, or 1. Bodies that only graze each other are left to the
// solver, like in sweep.rs.
fn first_hit(i: u32, own: Path, j: u32, before: f32) -> f32 {
    let body = shapes[j].body;
    let other = Path(motions[body].shift.xyz, turned(body));
    let inner = shapes[i].inner;
    let shift = own.shift - other.shift;
    let between = distance(states[shapes[i].body].center, states[body].center);
    let outer = shapes[i].outer;
    // Of the other body only what this one can reach matters.
    let other_outer = min(shapes[j].outer, between + outer + length(shift));
    let turning = length(own.turn) * outer + length(other.turn) * other_outer;
    let fastest = length(shift) + turning;
    let moved = length(shift) + length(own.turn) * max(outer - inner, 0.0) + length(other.turn) * other_outer;
    if (moved <= 0.25 * inner) { return 1.0; }
    if (shapes[j].kind != HALF_SPACE) {
        // They pass each other if their centers never get this near.
        let start = states[shapes[i].body].center - states[body].center;
        let nearest = clamp(-dot(start, shift) / max(dot(shift, shift), 1.0e-20), 0.0, 1.0);
        if (length(start + nearest * shift) > outer + shapes[j].outer + SLOP) { return 1.0; }
    }
    var deep = 0.5 * inner;
    let size = min(inner, size_if_dynamic(j));
    let gap = 0.5 * min(SLOP, 0.1 * size);
    let reach = min(REACH, 0.5 * size);
    var share = 0.0;
    // Since when they touch without a break. The solver knows of contacts
    // that it started with, and has to fail before one counts.
    var since = -1.0;
    var known_since = false;
    for (var round = 0u; round < 256u; round += 1u) {
        if (share >= before) { return 1.0; }
        let found = apart_any(on_way(i, own, share), on_way(j, other, share));
        if (round == 0u && found.gap <= -deep) {
            // Bodies that start in each other are free to leave, but may only
            // get a little deeper.
            deep = 0.5 * deep - found.gap;
        }
        if (found.gap <= -deep) {
            if (since < 0.0) { return 1.0; }
            return select(since, share, known_since);
        }
        let known = round == 0u && found.gap <= max(reach, gap);
        // One that whirls just in front of the other for long counts as
        // touching, so that larger steps are safe.
        let near = select(1.1 * gap, max(deep, 1.1 * gap), round >= 24u);
        if (known || found.gap <= near) {
            if (since < 0.0) {
                since = share;
                known_since = known;
            }
            share += max((found.gap + deep) / fastest, 1.0e-4);
        } else {
            since = -1.0;
            let speed = dot(shift, found.normal) + length(cross(own.turn, found.normal)) * outer +
                length(cross(other.turn, found.normal)) * other_outer;
            if (speed <= 0.0) { return 1.0; }
            share += (found.gap - gap) / speed;
        }
    }
    // Rather stop too early than pass through.
    if (since >= 0.0 && !known_since) { return since; }
    return min(share, before);
}

// Fast bodies may meet far from where either started, so they are listed.
@compute @workgroup_size(64)
fn list_fast(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || (shapes[i].flags & (PRESENT | LARGE | SENSOR)) != PRESENT) { return; }
    let body = shapes[i].body;
    let turn = length(turned(body)) * max(shapes[i].outer - shapes[i].inner, 0.0);
    if (length(motions[body].shift.xyz) + turn <= 0.25 * world.cell) { return; }
    let at = atomicAdd(&cells[world.cell_mask + 1u], 1u);
    if (at < MOST_FAST) {
        members[world.bodies + at] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(i));
        atomicAdd(&status.fast, 1u);
    } else {
        atomicAdd(&status.lost_fast, 1u);
    }
}

const MOST_FAST: u32 = 2048u;

@compute @workgroup_size(64)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies) { return; }
    let needed = PRESENT | DYNAMIC | CONTINUOUS;
    if ((shapes[i].flags & needed) != needed) { return; }
    let body = shapes[i].body;
    let own = assembly(body);
    let path = Path(motions[body].shift.xyz, turned(body));
    var share = 1.0;
    var hit = NONE;
    for (var at = 0u; at < world.large; at += 1u) {
        let j = large[at];
        if (j != i && may_stop(i, own, j)) {
            let when = first_hit(i, path, j, share);
            if (when < share) { share = when; hit = j; }
        }
    }
    let inner = shapes[i].inner;
    let far = length(path.shift);
    let is_fast = far + length(path.turn) * max(shapes[i].outer - inner, 0.0) > 0.25 * inner;
    if (is_fast) {
        let box = Bounds(states[body].center + 0.5 * path.shift, 0.5 * abs(path.shift) + shapes[i].outer + SLOP);
        for (var node = 0u; node < world.tree_nodes;) {
            let found = visit(node, box);
            node = found.next;
            let j = found.triangle;
            if (j != NONE && may_stop(i, own, j)) {
                let when = first_hit(i, path, j, share);
                if (when < share) { share = when; hit = j; }
            }
        }
    }
    let others = min(atomicLoad(&cells[world.cell_mask + 1u]), MOST_FAST);
    for (var at = 0u; at < others; at += 1u) {
        let j = bitcast<u32>(members[world.bodies + at].w);
        // What stops itself doesn't have to be stopped here.
        if (j != i && (is_fast || !has(j, DYNAMIC)) && may_stop(i, own, j)) {
            let when = first_hit(i, path, j, share);
            if (when < share) { share = when; hit = j; }
        }
    }
    if (!has(i, LARGE) && is_fast) {
        // All cells near the way. One is passed at most every half cell.
        let swings = select(0.0, length(path.turn) * length(shapes[i].offset), has(i, LOOSE));
        let stops = u32(min(ceil(2.0 * (far + swings) / world.cell), 256.0));
        var last = vec3<i32>(0x7fffffff);
        for (var stop = 0u; stop <= stops; stop += 1u) {
            let along = f32(stop) / f32(max(stops, 1u));
            if (along > share) { break; }
            var place = states[body].center + along * path.shift;
            if (has(i, LOOSE)) {
                place += rotate(turn_by(along * path.turn), rotate(states[body].rotation, shapes[i].offset));
            }
            let home = cell_of(place);
            if (all(home == last)) { continue; }
            for (var at = 0; at < 27; at += 1) {
                let cell = home + vec3<i32>(at % 3, at / 3 % 3, at / 9) - 1;
                // Those around the last stop are done.
                if (stop > 0u && all(abs(cell - last) <= vec3<i32>(1))) { continue; }
                let bin = bucket(cell);
                for (var k = cell_start(bin); k < atomicLoad(&cells[bin]); k += 1u) {
                    let j = bitcast<u32>(members[k].w);
                    if (j == i || any(cell_of(members[k].xyz) != cell) || !may_stop(i, own, j)) { continue; }
                    let when = first_hit(i, path, j, share);
                    if (when < share) { share = when; hit = j; }
                }
            }
            last = home;
        }
    }
    if (hit != NONE) {
        let carrier = select(0xffffu, shapes[hit].body, has(hit, KINEMATIC));
        // Joined bodies stop together, or their joints would open.
        atomicMin(&shares[own], (u32(share * 65535.0) << 16u) | carrier);
    }
}

// The solver keeps the parts of an assembly apart well enough. If they stopped
// each other, a chain could hardly swing.
fn may_stop(i: u32, own: u32, j: u32) -> bool {
    return !has(j, SENSOR) && may_touch(i, j) && assembly(owner(j)) != own && !are_joined(shapes[i].body, owner(j));
}

// The spin that goes with another rotation, like in body.rs. A thin rod that
// whirls about its length must not whirl across it then: that takes a thousand
// times the energy.
fn spin_after(i: u32, turn: vec4<f32>) -> vec3<f32> {
    let spin = motions[i].spin.xyz;
    let now = rotate(back(times(motions[i].turn, bodies[i].axes)), spin);
    let then = rotate(back(times(turn, bodies[i].axes)), spin);
    let energy = dot(now * now, bodies[i].moments);
    if (abs(dot(then * then, bodies[i].moments) - energy) <= 0.01 * energy) { return spin; }
    return rotate(normalize(times(turn, bodies[i].axes)), now);
}

// Put those that hit something back to where they did. They keep their speed
// for the next step.
@compute @workgroup_size(64)
fn halt(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || !is_body(i) || !has(i, DYNAMIC)) { return; }
    let stop = halt_of(i);
    if (!stop.stops) { return; }
    var shift = stop.share * motions[i].shift.xyz;
    var turn = turn_by(stop.share * turned(i));
    if (stop.carrier != 0xffffu) {
        // What hit it moves on, and takes it along.
        let c = stop.carrier;
        let rest = 1.0 - stop.share;
        let way = motions[c].shift.xyz;
        let further = turn_by(rest * turned(c));
        let off = states[i].center + shift - states[c].center - stop.share * way;
        shift += rest * way + rotate(further, off) - off;
        turn = normalize(times(further, turn));
    }
    motions[i].spin = vec4<f32>(spin_after(i, turn), 0.0);
    motions[i].shift = vec4<f32>(shift, 0.0);
    motions[i].turn = turn;
    atomicAdd(&status.stopped, 1u);
}

fn is_number(v: vec4<f32>) -> bool { return all(abs(v) <= vec4<f32>(3.0e38)); }

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || !is_body(i)) { return; }
    let motion = motions[i];
    if (!is_number(motion.velocity) || !is_number(motion.spin) || !is_number(motion.shift) || !is_number(motion.turn)) {
        atomicAdd(&status.broken, 1u);
        return;
    }
    var state = states[i];
    state.center += motion.shift.xyz;
    state.rotation = normalize(times(motion.turn, state.rotation));
    state.velocity = vec4<f32>(motion.velocity.xyz, state.velocity.w);
    state.spin = vec4<f32>(motion.spin.xyz, f32(atomicLoad(&company[2u * i])));
    if (moves(state)) {
        state.idle = 0.0;
    } else {
        state.idle += world.dt;
    }
    if (has(i, DYNAMIC) && state.idle < world.sleep_delay) { atomicAdd(&status.restless, 1u); }
    states[i] = state;
}

// Tell the CPU what touches. It finds out what changed.
@compute @workgroup_size(64)
fn list_touches(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pair_count()) { return; }
    let pair = pairs[id.x];
    var touching = Touch(body_in(pair.a), body_in(pair.b), 0.0, 1u, vec3<f32>(0.0), shape_in(pair.a), vec3<f32>(0.0), shape_in(pair.b));
    if (pair.row == NONE) {
        if (pair.color != SENSED) { return; }
    } else {
        if (!has(shape_in(pair.a), EVENTS) && !has(shape_in(pair.b), EVENTS)) { return; }
        // What the CPU moves on its own, it sees touch.
        let moved = shapes[body_in(pair.a)].flags | shapes[body_in(pair.b)].flags;
        let moves_a = (shapes[body_in(pair.a)].flags & (DYNAMIC | GHOST)) == DYNAMIC;
        let moves_b = (shapes[body_in(pair.b)].flags & (DYNAMIC | GHOST)) == DYNAMIC;
        if ((moved & GHOST) != 0u && !moves_a && !moves_b) { return; }
        let row = rows[pair.row];
        var least = 1.0e30;
        var middle = vec3<f32>(0.0);
        var pushed = vec3<f32>(0.0);
        // Both sides of the gap that was between the bodies.
        var middle_b = vec3<f32>(0.0);
        var pushed_b = vec3<f32>(0.0);
        for (var at = 0u; at < row.count; at += 1u) {
            let point = row.points[at];
            least = min(least, point.gap);
            touching.impulse += point.total;
            pushed += point.total * point.arm_a;
            middle += point.arm_a / f32(row.count);
            pushed_b += point.total * point.arm_b;
            middle_b += point.arm_b / f32(row.count);
        }
        if (least > SLOP && touching.impulse <= 0.0) { return; }
        if (touching.impulse > 0.0) {
            middle = pushed / touching.impulse;
            middle_b = pushed_b / touching.impulse;
        }
        touching.point = 0.5 * (after(touching.a, middle) + after(touching.b, middle_b));
        touching.normal = row.normal;
        touching.sensed = 0u;
    }
    let at = atomicAdd(&touches.count, 1u);
    if (at < world.touch_capacity) { touches.list[at] = touching; }
}

// Where a point of a body is once the step is over.
fn after(body: u32, arm: vec3<f32>) -> vec3<f32> {
    return states[body].center + motions[body].shift.xyz + rotate(motions[body].turn, arm);
}

// Goes on until the CPU took the joint away, so that no report is lost.
@compute @workgroup_size(64)
fn report_joints(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= world.joints || joints[id.x].broken != 2u) { return; }
    let at = atomicAdd(&touches.count, 1u);
    let load = vec3<f32>(joints[id.x].force, joints[id.x].torque, 0.0);
    if (at < world.touch_capacity) { touches.list[at] = Touch(id.x, 0u, 0.0, 2u, load, 0u, vec3<f32>(0.0), 0u); }
}
