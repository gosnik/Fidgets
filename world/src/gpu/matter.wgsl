// Sand, slime and soft bodies: the same solver as in matter/ for a GPU. Comes
// after world.wgsl and what that needs.
//
// Points touch each other and bodies within the substeps of the solver. Each
// of the `n` contacts of a thing works with an `n`th of its mass, so that all
// are solved at once. What they do to a body adds up in whole numbers, which
// gives the same sum in any order.

struct Matter {
    gravity: vec3<f32>,
    step: f32,
    // Rate, mass and impulse of contacts, and of pins.
    soft: vec4<f32>,
    pin_soft: vec4<f32>,
    push_speed: f32,
    // How far points may move until their neighbors are sought again.
    slack: f32,
    cell: f32,
    cell_mask: u32,
    points: u32,
    pieces: u32,
    pins: u32,
    flows: u32,
    // One less than the number of blocks, which is a power of two.
    block_mask: u32,
    cycles: u32,
    // Share of the last step's impulses to start with, and of the stress.
    carry: f32,
    stress_carry: f32,
    // The mass of all points.
    mass: f32,
    // Bit 0: seek neighbors at once, and bit 1: wake everything.
    fresh: u32,
    contacts: u32,
    elements: u32,
    // A point that the others are measured from.
    reference: u32,
    padding: vec3<u32>,
}

const SELFISH: u32 = 2u;
const SLIME: u32 = 4u;

struct Piece {
    radius: f32,
    friction: f32,
    groups: u32,
    mask: u32,
    flags: u32,
    count: u32,
    // Of slime.
    cell: f32,
    shear: f32,
    lame: f32,
    flow: f32,
    damping: f32,
    point_mass: f32,
    volume: f32,
    // Its slowest wave, squared, at rest.
    density: f32,
    spare: vec2<u32>,

    // From here on it belongs to the GPU.
    idle: f32,
    asleep: u32,
    // How near it is to something that moves, like `company`.
    level: u32,
    // Whether slime follows its strain in more than one go.
    cycles: u32,
    woken: atomic<u32>,
    needed: atomic<u32>,
    motion: atomic<u32>,
    most: atomic<u32>,
    tight: atomic<u32>,
    padding: vec3<u32>,
}

struct Head {
    // The contacts with bodies.
    start: u32,
    count: u32,
    // All contacts that count in this substep.
    crowd: u32,
    // The piece, and above it the body that holds the point, counted from 1.
    info: u32,
}

struct Contact {
    push: vec3<f32>,
    shape: u32,
    normal: vec3<f32>,
    gap: f32,
    body: u32,
    friction: f32,
    on: u32,
    padding: u32,
}

// What matter does to a body, in units that suit its mass.
struct Felt {
    push: array<atomic<i32>, 3>,
    crowd: atomic<u32>,
    moment: array<atomic<i32>, 3>,
    push_unit: f32,
    // The center of mass when contacts were looked at.
    place: vec3<f32>,
    moment_unit: f32,
    // Of the whole step.
    load: vec4<f32>,
    turning: vec4<f32>,
}

struct Nearby {
    contacts: atomic<u32>,
    runners: atomic<u32>,
    // How far bodies get that found no place among the runners.
    farthest: atomic<u32>,
    padding: u32,
    fast: array<u32, FAST>,
    list: array<u32>,
}

struct Pace {
    farthest: atomic<u32>,
    searches: u32,
}

struct Pin {
    point: u32,
    // NONE for a place in the world, and `point` is NONE without a pin.
    body: u32,
    works: u32,
    padding: u32,
    // From the center of mass, seen from the body, or in the world.
    anchor: vec3<f32>,
    // From here on it belongs to the GPU.
    push: vec3<f32>,
    // Both at the start of the step.
    arm: vec3<f32>,
    center: vec3<f32>,
}

@group(0) @binding(30) var<uniform> matter: Matter;
@group(0) @binding(31) var<storage, read_write> pieces: array<Piece>;
// Where points are, and their inverse mass.
@group(0) @binding(32) var<storage, read_write> spots: array<vec4<f32>>;
// Their velocity and piece.
@group(0) @binding(33) var<storage, read_write> speeds: array<vec4<f32>>;
// Where they were when contacts were looked at, and their radius, less than
// zero if they sleep. At the start of a step it is how far they get.
@group(0) @binding(34) var<storage, read_write> kept: array<vec4<f32>>;
// Their next velocity, and inverse mass.
@group(0) @binding(35) var<storage, read_write> next: array<vec4<f32>>;
// The other point, counted from 1, with the top bit set if the contact counts,
// and the push. The first zero ends the list, so a cleared buffer has none.
@group(0) @binding(36) var<storage, read_write> links: array<vec4<u32>>;
@group(0) @binding(37) var<storage, read_write> point_cells: array<atomic<u32>>;
@group(0) @binding(38) var<storage, read_write> point_members: array<vec4<u32>>;
@group(0) @binding(39) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(40) var<storage, read> old_contacts: array<Contact>;
@group(0) @binding(41) var<storage, read_write> heads: array<Head>;
@group(0) @binding(42) var<storage, read_write> nearby: Nearby;
@group(0) @binding(43) var<storage, read_write> felt: array<Felt>;
@group(0) @binding(44) var<storage, read_write> pace: Pace;
@group(0) @binding(45) var<storage, read_write> search_sizes: array<array<u32, 3>, 5>;
@group(0) @binding(46) var<storage, read_write> pins: array<Pin>;
// What elements gave the points in this substep, and the inverse mass that
// they see.
@group(0) @binding(47) var<storage, read_write> pulls: array<vec4<f32>>;
// Where points were when neighbors were sought.
@group(0) @binding(48) var<storage, read_write> sought: array<vec4<f32>>;

const LINKS: u32 = 24u;
const LINKED: u32 = 0x80000000u;
const FAST: u32 = 60u;
const NEAR_SHAPES: u32 = 16u;
// Shares of the radius.
const POINT_SLACK: f32 = 0.5;
const POINT_SLOP: f32 = 0.01;

fn piece_of(point: u32) -> u32 { return u32(speeds[point].w); }

// At the start of a step: where to look for bodies.
@compute @workgroup_size(64)
fn start_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points) { return; }
    kept[i] = vec4<f32>(0.0);
    if (speeds[i].w < 0.0) { return; }
    let speed = length(speeds[i].xyz) + world.dt * length(matter.gravity);
    kept[i] = vec4<f32>(spots[i].xyz, (1.0 + POINT_SLACK) * pieces[piece_of(i)].radius + world.dt * speed);
}

fn body_reach(shape: u32) -> f32 {
    let state = states[shapes[shape].body];
    return world.dt * (length(state.velocity.xyz) + length(state.spin.xyz) * shapes[shape].outer);
}

// Few bodies get farther than a part of a cell. Points try each of them.
@compute @workgroup_size(64)
fn find_runners(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || (shapes[i].flags & (PRESENT | LARGE | SENSOR)) != PRESENT) { return; }
    if (shapes[i].kind == TRIANGLE) { return; }
    let reach = body_reach(i);
    if (reach <= 0.25 * world.cell) { return; }
    let at = atomicAdd(&nearby.runners, 1u);
    if (at < FAST) { nearby.fast[at] = i; } else { atomicMax(&nearby.farthest, bitcast<u32>(reach)); }
}

// The way out of a shape and how far it is.
fn surface(s: Solid, place: vec3<f32>) -> vec4<f32> {
    let off = place - s.center;
    if (s.kind == BALL) {
        let far = length(off);
        return vec4<f32>(select(vec3<f32>(0.0, 1.0, 0.0), off / far, far > 1.0e-9), far - s.radius);
    }
    if (s.kind == HALF_SPACE) {
        let up = s.axes * s.size;
        return vec4<f32>(up, dot(off, up));
    }
    if (s.kind == CAPSULE) {
        let along = s.axes[1];
        let delta = off - clamp(dot(off, along), -s.size.y, s.size.y) * along;
        let far = length(delta);
        return vec4<f32>(select(s.axes[0], delta / far, far > 1.0e-9), far - s.radius);
    }
    if (s.kind == CUBOID) {
        let p = off * s.axes;
        let delta = p - clamp(p, -s.size, s.size);
        let far = length(delta);
        if (far > 1.0e-9) { return vec4<f32>(s.axes * (delta / far), far); }
        let depth = s.size - abs(p);
        var axis = 2u;
        if (depth.x <= depth.y && depth.x <= depth.z) { axis = 0u; } else if (depth.y <= depth.z) { axis = 1u; }
        return vec4<f32>(s.axes[axis] * select(-1.0, 1.0, p[axis] >= 0.0), -depth[axis]);
    }
    let point = Solid(BALL, place, mat3x3<f32>(), vec3<f32>(0.0), 0.0, vec3<f32>(0.0));
    if (s.kind == HULL) {
        let near = near_hull(point, s, flat_of(s));
        return vec4<f32>(near.out, near.gap);
    }
    let side = facet(s, place);
    let near = near_triangle(point, s, side);
    // The next triangle speaks for some directions.
    if (near.gap > 0.0 && !may_push(s, side, near.out)) { return vec4<f32>(near.out, 1.0e30); }
    return vec4<f32>(near.out, near.gap);
}

struct Closest { count: u32, shapes: array<u32, NEAR_SHAPES>, fars: array<f32, NEAR_SHAPES>, }
var<private> closest: Closest;

fn consider_shape(i: u32, j: u32) {
    if ((shapes[j].flags & (PRESENT | SENSOR)) != PRESENT) { return; }
    let own = kept[i];
    let reach = own.w + body_reach(j);
    if (shapes[j].kind != HALF_SPACE && shapes[j].kind != TRIANGLE &&
        distance(middle(j), own.xyz) > shapes[j].far + reach) { return; }
    let far = surface(solid(j), own.xyz).w;
    if (far > reach) { return; }
    var at = closest.count;
    if (at == NEAR_SHAPES) {
        // The farthest gives way.
        at = 0u;
        for (var k = 1u; k < NEAR_SHAPES; k += 1u) { if (closest.fars[k] > closest.fars[at]) { at = k; } }
        if (min(max(far, closest.fars[at]), 1.0e20) < own.w) { atomicAdd(&status.lost_touches, 1u); }
        if (far >= closest.fars[at]) { return; }
    } else {
        closest.count += 1u;
    }
    closest.shapes[at] = j;
    closest.fars[at] = far;
}

// The shapes that each point may touch within the step.
@compute @workgroup_size(64)
fn seek_shapes(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let own = kept[i];
    for (var at = 0u; at < world.large; at += 1u) { consider_shape(i, large[at]); }
    for (var at = 0u; at < min(atomicLoad(&nearby.runners), FAST); at += 1u) { consider_shape(i, nearby.fast[at]); }
    let wide = Bounds(own.xyz, vec3<f32>(own.w));
    for (var node = 0u; node < world.tree_nodes;) {
        let found = visit(node, wide);
        node = found.next;
        if (found.triangle != NONE) { consider_shape(i, found.triangle); }
    }
    // The radius of a small shape is less than half a cell.
    let farthest = max(0.25 * world.cell, bitcast<f32>(atomicLoad(&nearby.farthest)));
    let range = 0.5 * world.cell + own.w + farthest;
    if (range > 3.0 * world.cell) { atomicAdd(&status.lost_touches, 1u); }
    let low = cell_of(own.xyz - min(range, 3.0 * world.cell));
    let high = cell_of(own.xyz + min(range, 3.0 * world.cell));
    for (var z = low.z; z <= high.z; z += 1) {
        for (var y = low.y; y <= high.y; y += 1) {
            for (var x = low.x; x <= high.x; x += 1) {
                let bin = bucket(vec3<i32>(x, y, z));
                for (var k = cell_start(bin); k < atomicLoad(&cells[bin]); k += 1u) {
                    let member = members[k];
                    let j = bitcast<u32>(member.w);
                    if (any(cell_of(member.xyz) != vec3<i32>(x, y, z))) { continue; }
                    let reach = body_reach(j);
                    // Runners had their turn.
                    if (reach > farthest || (reach > 0.25 * world.cell && is_runner(j))) { continue; }
                    consider_shape(i, j);
                }
            }
        }
    }
    let first = i * NEAR_SHAPES;
    for (var at = 0u; at < NEAR_SHAPES; at += 1u) {
        nearby.list[first + at] = select(NONE, closest.shapes[at], at < closest.count);
    }
}

fn is_runner(j: u32) -> bool {
    for (var at = 0u; at < min(atomicLoad(&nearby.runners), FAST); at += 1u) {
        if (nearby.fast[at] == j) { return true; }
    }
    return false;
}

// Make contacts of them, with the push from the last step.
@compute @workgroup_size(64)
fn keep_touches(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let head = heads[i];
    let piece = head.info & 0x3ffu;
    let holder = head.info >> 10u;
    var found: array<u32, NEAR_SHAPES>;
    var count = 0u;
    for (var k = 0u; k < NEAR_SHAPES; k += 1u) {
        let j = nearby.list[i * NEAR_SHAPES + k];
        if (j == NONE) { break; }
        // A pin and a contact would work against each other.
        if (shapes[j].body + 1u == holder) { continue; }
        if ((shapes[j].groups & pieces[piece].mask) == 0u || (pieces[piece].groups & shapes[j].mask) == 0u) { continue; }
        // In the same order however they were found.
        var at = count;
        while (at > 0u && found[at - 1u] > j) {
            found[at] = found[at - 1u];
            at -= 1u;
        }
        found[at] = j;
        count += 1u;
    }
    var start = 0u;
    if (count > 0u) { start = atomicAdd(&nearby.contacts, count); }
    let room = matter.contacts - min(start, matter.contacts);
    count = min(count, room);
    for (var k = 0u; k < count; k += 1u) {
        let j = found[k];
        var contact: Contact;
        contact.shape = j;
        contact.body = shapes[j].body;
        contact.friction = sqrt(pieces[piece].friction * shapes[j].friction);
        for (var old = head.start; old < head.start + head.count; old += 1u) {
            if (old_contacts[old].shape == j) { contact.push = matter.carry * old_contacts[old].push; }
        }
        contacts[start + k] = contact;
    }
    heads[i].start = start;
    heads[i].count = count;
}

// Sleep. A piece and the bodies that it touches keep each other awake like
// bodies do, see `find_movers`.

@compute @workgroup_size(64)
fn stir_bodies(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let head = heads[i];
    let level = pieces[head.info & 0x3ffu].level;
    if (level <= 1u) { return; }
    for (var at = head.start; at < head.start + head.count; at += 1u) {
        let body = contacts[at].body;
        if (has(body, DYNAMIC) && any(contacts[at].push != vec3<f32>(0.0))) {
            atomicMax(&company[2u * body + 1u], level - 1u);
        }
    }
}

@compute @workgroup_size(64)
fn stir_pinned(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.pins || pins[i].point == NONE || pins[i].body == NONE) { return; }
    let level = pieces[heads[pins[i].point].info & 0x3ffu].level;
    if (level > 1u && has(pins[i].body, DYNAMIC)) { atomicMax(&company[2u * pins[i].body + 1u], level - 1u); }
}

const MOVED: u32 = 64u;

fn wake_piece(piece: u32, body: u32, pushed: bool) {
    let state = states[body];
    let level = atomicLoad(&company[2u * body + 1u]);
    let moving = any(state.velocity.xyz != vec3<f32>(0.0)) || any(state.spin.xyz != vec3<f32>(0.0));
    if (has(body, DYNAMIC)) {
        if (level == 0u) { return; }
        atomicStore(&pieces[piece].needed, 1u);
        if (pushed || moves(state)) { atomicMax(&pieces[piece].woken, level - 1u); }
        if (pieces[piece].asleep != 0u && moves(state)) { atomicMax(&pieces[piece].woken, MOVED); }
    } else if (moving) {
        atomicMax(&pieces[piece].woken, MOVED);
    }
}

@compute @workgroup_size(64)
fn wake_touched(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let head = heads[i];
    for (var at = head.start; at < head.start + head.count; at += 1u) {
        wake_piece(head.info & 0x3ffu, contacts[at].body, any(contacts[at].push != vec3<f32>(0.0)));
    }
}

@compute @workgroup_size(64)
fn wake_pinned(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.pins || pins[i].point == NONE || pins[i].body == NONE) { return; }
    wake_piece(heads[pins[i].point].info & 0x3ffu, pins[i].body, true);
}

@compute @workgroup_size(64)
fn settle_pieces(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i == 0u) {
        let count = atomicLoad(&nearby.contacts);
        atomicStore(&status.touches, count);
        atomicAdd(&status.lost_touches, count - min(count, matter.contacts));
    }
    if (i >= matter.pieces || (pieces[i].flags & PRESENT) == 0u) { return; }
    let woken = atomicExchange(&pieces[i].woken, 0u);
    let needed = atomicExchange(&pieces[i].needed, 0u);
    if (woken >= MOVED || (matter.fresh & 2u) != 0u) { pieces[i].idle = 0.0; }
    let restless = pieces[i].idle < world.sleep_delay;
    pieces[i].level = select(min(woken, SPREAD), SPREAD + 1u, restless);
    let asleep = pieces[i].level == 0u && needed == 0u;
    pieces[i].asleep = u32(asleep);
    if (asleep) { atomicAdd(&status.asleep_pieces, 1u); }
}

@compute @workgroup_size(64)
fn rest_pieces(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.pieces || (pieces[i].flags & PRESENT) == 0u) { return; }
    let motion = atomicExchange(&pieces[i].motion, 0u);
    let most = atomicExchange(&pieces[i].most, 0u);
    // A few loose points may tremble where all others rest.
    if (motion <= 64u * pieces[i].count && most <= 25u * 64u) {
        pieces[i].idle += world.dt;
    } else {
        pieces[i].idle = 0.0;
    }
}

// Which points neighbors are sought for, and when.

@compute @workgroup_size(64)
fn begin_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || speeds[i].w < 0.0) { return; }
    let piece = piece_of(i);
    let asleep = pieces[piece].asleep != 0u;
    if (asleep) { speeds[i] = vec4<f32>(0.0, 0.0, 0.0, speeds[i].w); }
    let place = spots[i].xyz;
    kept[i] = vec4<f32>(place, pieces[piece].radius * select(1.0, -1.0, asleep));
    atomicMax(&pace.farthest, bitcast<u32>(distance(moved(i), moved(matter.reference))));
}

// How far a point will have got since neighbors were sought. What all do
// together doesn't count.
fn moved(i: u32) -> vec3<f32> { return spots[i].xyz + matter.step * speeds[i].xyz - sought[i].xyz; }

@compute @workgroup_size(1)
fn decide_search(@builtin(global_invocation_id) id: vec3<u32>) {
    let farthest = bitcast<f32>(atomicExchange(&pace.farthest, 0u));
    let again = !(farthest <= matter.slack) || ((matter.fresh & 1u) != 0u && pass_number.x == 0u);
    let some = u32(again);
    let cells = matter.cell_mask + 1u;
    search_sizes[0] = array<u32, 3>(some * ((matter.points + 63u) / 64u), 1u, 1u);
    search_sizes[1] = array<u32, 3>(some * ((cells + 63u) / 64u), 1u, 1u);
    search_sizes[2] = array<u32, 3>(some * ((cells + 255u) / 256u), 1u, 1u);
    search_sizes[3] = array<u32, 3>(some * ((cells + 65535u) / 65536u), 1u, 1u);
    search_sizes[4] = array<u32, 3>(some, 1u, 1u);
    atomicAdd(&status.searches, some);
}

@compute @workgroup_size(64)
fn clear_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if (pass_number.x == 0u) { return; }
    if (id.x <= matter.cell_mask) { atomicStore(&point_cells[id.x], 0u); }
}

fn point_cell(place: vec3<f32>) -> vec3<i32> { return vec3<i32>(floor(place / matter.cell)); }

fn point_bucket(cell: vec3<i32>) -> u32 {
    let p = bitcast<vec3<u32>>(cell);
    var h = (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (p.z * 0xcb1ab31fu);
    h ^= h >> 15u;
    return h & matter.cell_mask;
}

@compute @workgroup_size(64)
fn count_points(@builtin(global_invocation_id) id: vec3<u32>) {
    if (pass_number.x == 0u) { return; }
    let i = id.x;
    if (i >= matter.points || speeds[i].w < 0.0) { return; }
    sought[i] = spots[i];
    atomicAdd(&point_cells[point_bucket(point_cell(spots[i].xyz))], 1u);
}

// In place of the search where no points touch each other.
@compute @workgroup_size(64)
fn note_points(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < matter.points) { sought[id.x] = spots[id.x]; }
}

@compute @workgroup_size(64)
fn sort_points(@builtin(global_invocation_id) id: vec3<u32>) {
    if (pass_number.x == 0u) { return; }
    let i = id.x;
    if (i >= matter.points || speeds[i].w < 0.0) { return; }
    let place = spots[i].xyz;
    let at = atomicAdd(&point_cells[point_bucket(point_cell(place))], 1u);
    point_members[at] = vec4<u32>(bitcast<vec3<u32>>(place), i);
}

@compute @workgroup_size(64)
fn find_links(@builtin(global_invocation_id) id: vec3<u32>) {
    if (pass_number.x == 0u) { return; }
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let first = i * LINKS;
    var old: array<vec4<u32>, LINKS>;
    var olds = 0u;
    while (olds < LINKS) {
        old[olds] = links[first + olds];
        if (old[olds].x == 0u) { break; }
        olds += 1u;
    }
    let piece = piece_of(i);
    let place = kept[i].xyz;
    let radius = pieces[piece].radius;
    let selfish = (pieces[piece].flags & SELFISH) != 0u;
    let home = point_cell(place);
    var count = 0u;
    for (var at = 0; at < 27; at += 1) {
        let cell = home + vec3<i32>(at % 3, at / 3 % 3, at / 9) - 1;
        let bin = point_bucket(cell);
        var start = 0u;
        if (bin > 0u) { start = atomicLoad(&point_cells[bin - 1u]); }
        for (var k = start; k < atomicLoad(&point_cells[bin]); k += 1u) {
            let member = point_members[k];
            let there = bitcast<vec3<f32>>(member.xyz);
            let j = member.w;
            let off = place - there;
            let far = dot(off, off);
            if (j == i || far > matter.cell * matter.cell || any(point_cell(there) != cell)) { continue; }
            let other = piece_of(j);
            // Neither moves this far before the next search.
            let reach = radius + pieces[other].radius + 2.0 * matter.slack;
            if (far > reach * reach || (other == piece && !selfish)) { continue; }
            if ((pieces[piece].groups & pieces[other].mask) == 0u || (pieces[other].groups & pieces[piece].mask) == 0u) { continue; }
            if (count == LINKS) {
                atomicAdd(&status.lost_links, 1u);
                continue;
            }
            var push = vec3<u32>(0u);
            for (var o = 0u; o < olds; o += 1u) {
                if ((old[o].x & ~LINKED) == j + 1u) { push = old[o].yzw; }
            }
            // In the same order however they were found.
            var to = count;
            while (to > 0u && links[first + to - 1u].x > j + 1u) {
                links[first + to] = links[first + to - 1u];
                to -= 1u;
            }
            links[first + to] = vec4<u32>(j + 1u, push);
            count += 1u;
        }
    }
    if (count < LINKS) { links[first + count].x = 0u; }
}

// The substeps.

// The units in which a body adds up what matter does to it, and where it is.
@compute @workgroup_size(64)
fn ready_bodies(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || (shapes[i].flags & (PRESENT | PART)) != PRESENT) { return; }
    atomicStore(&felt[i].crowd, 0u);
    felt[i].place = states[i].center + motions[i].shift.xyz;
    if (pass_number.x == 0u) {
        // Dynamic bodies get up to 256 m/s at once. What matter does to the
        // others is only told.
        let moments = shapes[i].moments;
        let mass = invert(shapes[i].inverse_mass);
        let turn = max(moments.x, max(moments.y, moments.z));
        let dynamic = (shapes[i].flags & DYNAMIC) != 0u;
        felt[i].push_unit = select(matter.mass / 134217728.0, mass / 8388608.0, dynamic);
        felt[i].moment_unit = select(matter.mass * clamp(shapes[i].outer, 1.0, 100.0) / 134217728.0, turn / 8388608.0, dynamic);
        // What sleeps still lies where it did.
        if (!rests(i, states[i])) {
            felt[i].load = vec4<f32>(0.0);
            felt[i].turning = vec4<f32>(0.0);
        }
    }
}

fn give(body: u32, push: vec3<f32>, arm: vec3<f32>) {
    let whole = vec3<i32>(round(push / felt[body].push_unit));
    let moment = vec3<i32>(round(cross(arm, push) / felt[body].moment_unit));
    for (var k = 0u; k < 3u; k += 1u) {
        atomicAdd(&felt[body].push[k], whole[k]);
        atomicAdd(&felt[body].moment[k], moment[k]);
    }
}

fn inverse_inertia(body: u32) -> mat3x3<f32> {
    let turned = matrix(times(motions[body].turn, bodies[body].axes));
    let i = bodies[body].inverse_moments;
    return mat3x3<f32>(turned[0] * i.x, turned[1] * i.y, turned[2] * i.z) * transpose(turned);
}

@compute @workgroup_size(64)
fn push_bodies(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= world.bodies || (shapes[i].flags & (PRESENT | PART)) != PRESENT) { return; }
    var whole: vec3<i32>;
    var moments: vec3<i32>;
    for (var k = 0u; k < 3u; k += 1u) {
        whole[k] = atomicExchange(&felt[i].push[k], 0);
        moments[k] = atomicExchange(&felt[i].moment[k], 0);
    }
    if (all(whole == vec3<i32>(0)) && all(moments == vec3<i32>(0))) { return; }
    if (is_ghost(i)) { atomicMax(&met[2u * i + (world.step + 1u) % 2u], HANDED_ON); }
    let push = felt[i].push_unit * vec3<f32>(whole);
    let moment = felt[i].moment_unit * vec3<f32>(moments);
    felt[i].load += vec4<f32>(push, 0.0);
    felt[i].turning += vec4<f32>(moment, 0.0);
    if (bodies[i].dynamic == 0u) { return; }
    motions[i].velocity += vec4<f32>(bodies[i].inverse_mass * push, 0.0);
    motions[i].spin += vec4<f32>(inverse_inertia(i) * moment, 0.0);
}

// Where contacts are now, and which of them count in this substep. Gravity
// comes with the warm start.
@compute @workgroup_size(64)
fn look_at_bodies(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let head = heads[i];
    let place = kept[i].xyz;
    let radius = kept[i].w;
    let velocity = speeds[i].xyz + matter.step * matter.gravity;
    var crowd = 0u;
    for (var at = head.start; at < head.start + head.count; at += 1u) {
        let shape = contacts[at].shape;
        let body = contacts[at].body;
        let motion = motions[body];
        let center = states[body].center + motion.shift.xyz;
        let found = surface(solid_at(shape, center, times(motion.turn, states[body].rotation)), place);
        let gap = found.w - radius;
        let arm = place - center - found.w * found.xyz;
        let other = motion.velocity.xyz + cross(motion.spin.xyz, arm);
        let ahead = gap + matter.step * dot(velocity - other, found.xyz);
        let on = min(gap, ahead) < 0.1 * radius;
        contacts[at].normal = found.xyz;
        contacts[at].gap = gap;
        contacts[at].on = u32(on);
        if (on) {
            crowd += 1u;
            atomicAdd(&felt[body].crowd, 1u);
        } else {
            contacts[at].push = vec3<f32>(0.0);
        }
    }
    heads[i].crowd = crowd;
}

// From another point to this one, and how far they are apart.
fn away_from(i: u32, to: u32) -> vec4<f32> {
    let delta = kept[i].xyz - kept[to].xyz;
    let sum = abs(kept[i].w) + abs(kept[to].w);
    let apart = length(delta);
    if (apart > 1.0e-6 * sum) { return vec4<f32>(delta / apart, apart - sum); }
    return vec4<f32>(0.0, select(-1.0, 1.0, i < to), 0.0, apart - sum);
}

@compute @workgroup_size(64)
fn look_at_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let velocity = speeds[i].xyz;
    let piece = piece_of(i);
    let level = pieces[piece].level;
    var crowd = 0u;
    for (var at = i * LINKS; at < (i + 1u) * LINKS; at += 1u) {
        let link = links[at];
        if (link.x == 0u) { break; }
        let to = (link.x & ~LINKED) - 1u;
        let away = away_from(i, to);
        let sum = kept[i].w + abs(kept[to].w);
        let still = kept[to].w < 0.0;
        let speed = velocity - select(speeds[to].xyz, -matter.step * matter.gravity, still);
        let ahead = away.w + matter.step * dot(speed, away.xyz);
        let on = away.w < 0.5 * sum && (min(away.w, ahead) < 0.05 * sum || any(link.yzw != vec3<u32>(0u)));
        if (on) {
            crowd += 1u;
            links[at].x = link.x | LINKED;
            let other = piece_of(to);
            if (other != piece) {
                if (level > 1u) { atomicMax(&pieces[other].woken, level - 1u); }
                if (still && dot(velocity, velocity) > world.sleep_speed * world.sleep_speed) {
                    atomicMax(&pieces[other].woken, MOVED);
                }
            }
        } else {
            links[at] = vec4<u32>(to + 1u, 0u, 0u, 0u);
        }
    }
    heads[i].crowd += crowd;
}

// Fall, and start with what the last substep found.
@compute @workgroup_size(64)
fn warm_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    var sum = vec3<f32>(0.0);
    for (var at = i * LINKS; at < (i + 1u) * LINKS; at += 1u) {
        let link = links[at];
        if (link.x == 0u) { break; }
        sum += bitcast<vec3<f32>>(link.yzw);
    }
    let head = heads[i];
    for (var at = head.start; at < head.start + head.count; at += 1u) {
        if (contacts[at].on == 0u) { continue; }
        let push = contacts[at].push;
        sum += push;
        let body = contacts[at].body;
        give(body, -push, touching_arm(i, at));
    }
    speeds[i] += vec4<f32>(matter.step * matter.gravity + next[i].w * sum, 0.0);
}

fn touching_arm(i: u32, at: u32) -> vec3<f32> {
    return kept[i].xyz - felt[contacts[at].body].place - (contacts[at].gap + kept[i].w) * contacts[at].normal;
}

// The speed at which a gap should open.
fn wanted(gap: f32, radius: f32, rate: f32) -> f32 {
    if (gap > 0.0) { return gap / matter.step; }
    return max(rate * min(gap + POINT_SLOP * radius, 0.0), -matter.push_speed);
}

fn softness(soft: vec4<f32>) -> vec4<f32> { return select(vec4<f32>(0.0, 1.0, 0.0, 0.0), soft, pass_number.x != 0u); }

fn at_most(v: vec3<f32>, most: f32) -> vec3<f32> {
    let long = length(v);
    return select(v, v * (most / long), long > most);
}

// Better impulses for all contacts at once. Friction waits for the pass
// without bias, which has number 0.
@compute @workgroup_size(64)
fn solve_links(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let soft = softness(matter.soft);
    let velocity = speeds[i].xyz;
    let share = f32(heads[i].crowd) * spots[i].w;
    let friction = pieces[piece_of(i)].friction;
    var change = vec3<f32>(0.0);
    for (var at = i * LINKS; at < (i + 1u) * LINKS; at += 1u) {
        let link = links[at];
        if (link.x == 0u) { break; }
        if ((link.x & LINKED) == 0u) { continue; }
        let to = (link.x & ~LINKED) - 1u;
        let away = away_from(i, to);
        var speed = velocity;
        var response = share;
        if (kept[to].w > 0.0) {
            speed -= speeds[to].xyz;
            response += f32(heads[to].crowd) * spots[to].w;
        }
        let before = bitcast<vec3<f32>>(link.yzw);
        let closing = dot(speed, away.xyz);
        let old = dot(before, away.xyz);
        let give_way = select(soft.yz, vec2<f32>(1.0, 0.0), away.w > 0.0);
        let goal = wanted(away.w, min(kept[i].w, abs(kept[to].w)), soft.x);
        let push = max(old - give_way.x * (closing + goal) / response - give_way.y * old, 0.0);
        var drag = before - old * away.xyz;
        if (pass_number.x == 0u) { drag -= (speed - closing * away.xyz) / response; }
        drag = at_most(drag, sqrt(friction * pieces[piece_of(to)].friction) * push);
        let now = push * away.xyz + drag;
        change += now - before;
        links[at] = vec4<u32>(link.x, bitcast<vec3<u32>>(now));
    }
    let after = velocity + spots[i].w * change;
    next[i].x = after.x;
    next[i].y = after.y;
    next[i].z = after.z;
}

@compute @workgroup_size(64)
fn copy_speeds(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < matter.points) { next[i] = vec4<f32>(speeds[i].xyz, next[i].w); }
}

fn skew(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(0.0, v.z, -v.y), vec3<f32>(-v.z, 0.0, v.x), vec3<f32>(v.y, -v.x, 0.0));
}

fn inverted(m: mat3x3<f32>) -> mat3x3<f32> {
    let x = cross(m[1], m[2]);
    let y = cross(m[2], m[0]);
    let z = cross(m[0], m[1]);
    return transpose(mat3x3<f32>(x, y, z)) * (1.0 / dot(m[2], z));
}

// The inverse of how a point and a body give way to an impulse between them,
// when both share their masses among their contacts.
fn invert_response(share: f32, body: u32, arm: vec3<f32>) -> mat3x3<f32> {
    let crowd = f32(atomicLoad(&felt[body].crowd));
    let turning = skew(arm);
    var m = (turning * inverse_inertia(body) * turning) * -crowd;
    let own = share + crowd * bodies[body].inverse_mass;
    m[0].x += own.x;
    m[1].y += own.y;
    m[2].z += own.z;
    return inverted(m);
}

@compute @workgroup_size(64)
fn solve_touches(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0 || heads[i].count == 0u) { return; }
    let soft = softness(matter.soft);
    let head = heads[i];
    let velocity = speeds[i].xyz;
    let share = f32(head.crowd) * next[i].w;
    var change = vec3<f32>(0.0);
    for (var at = head.start; at < head.start + head.count; at += 1u) {
        let contact = contacts[at];
        if (contact.on == 0u) { continue; }
        let body = contact.body;
        let arm = touching_arm(i, at);
        let speed = velocity - motions[body].velocity.xyz - cross(motions[body].spin.xyz, arm);
        let n = contact.normal;
        let old = dot(contact.push, n);
        let give_way = select(soft.yz, vec2<f32>(1.0, 0.0), contact.gap > 0.0);
        // As if it stuck. Softness acts along the normal only.
        let goal = speed + wanted(contact.gap, kept[i].w, soft.x) * n;
        let stick = contact.push - invert_response(share, body, arm) * goal;
        let push = max(old + give_way.x * (dot(stick, n) - old) - give_way.y * old, 0.0);
        let held = select(stick, contact.push, pass_number.x != 0u);
        let drag = at_most(held - dot(held, n) * n, contact.friction * push);
        let now = push * n + drag;
        contacts[at].push = now;
        change += now - contact.push;
        give(body, contact.push - now, arm);
    }
    let after = next[i].xyz + next[i].w * change;
    next[i].x = after.x;
    next[i].y = after.y;
    next[i].z = after.z;
}

@compute @workgroup_size(64)
fn take_speeds(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    speeds[i] = vec4<f32>(next[i].xyz, speeds[i].w);
}

@compute @workgroup_size(64)
fn advance_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    let place = spots[i].xyz + matter.step * speeds[i].xyz;
    spots[i] = vec4<f32>(place, spots[i].w);
    // Elements compare with it.
    next[i] = vec4<f32>(place, next[i].w);
}

// Points held by bodies, or in the world.

fn pin_works(i: u32) -> bool { return i < matter.pins && pins[i].works != 0u; }

@compute @workgroup_size(64)
fn ready_pins(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.pins || pins[i].point == NONE) { return; }
    pins[i].push *= matter.carry;
    let body = pins[i].body;
    if (body == NONE) {
        pins[i].arm = vec3<f32>(0.0);
        pins[i].center = pins[i].anchor;
    } else {
        pins[i].arm = rotate(states[body].rotation, pins[i].anchor);
        pins[i].center = states[body].center;
    }
}

// Where the body of a pin is.
fn pin_center(i: u32) -> vec3<f32> {
    if (pins[i].body == NONE) { return pins[i].center; }
    return pins[i].center + motions[pins[i].body].shift.xyz;
}

@compute @workgroup_size(64)
fn count_pins(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= matter.pins) { return; }
    let works = pins[id.x].point != NONE && kept[pins[id.x].point].w > 0.0;
    pins[id.x].works = u32(works);
    if (!works) { return; }
    heads[pins[id.x].point].crowd += 1u;
    if (pins[id.x].body != NONE) { atomicAdd(&felt[pins[id.x].body].crowd, 1u); }
}

// Also how heavy held points are for elements: as heavy as they and the body
// together. A stiff element would tear at a light point that the pin pulls
// back again, more and more.
@compute @workgroup_size(64)
fn warm_pins(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!pin_works(id.x)) { return; }
    let point = pins[id.x].point;
    let body = pins[id.x].body;
    let push = pins[id.x].push;
    let own = spots[point].w;
    speeds[point] += vec4<f32>(own * push, 0.0);
    var least = 0.0;
    if (body != NONE) {
        give(body, -push, spots[point].xyz - pin_center(id.x));
        let moments = bodies[body].inverse_moments;
        let arm = pins[id.x].arm;
        // No direction gives way more than this.
        let most = bodies[body].inverse_mass.x + (moments.x + moments.y + moments.z) * dot(arm, arm);
        least = f32(atomicLoad(&felt[body].crowd)) * most;
    }
    pulls[point] = vec4<f32>(0.0, 0.0, 0.0, own * least / (own + least));
}

@compute @workgroup_size(64)
fn solve_pins(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!pin_works(id.x)) { return; }
    let point = pins[id.x].point;
    let body = pins[id.x].body;
    let soft = softness(matter.pin_soft);
    let place = spots[point].xyz;
    let share = f32(heads[point].crowd) * spots[point].w;
    let old = pins[id.x].push;
    let center = pin_center(id.x);
    var speed = speeds[point].xyz;
    var goal: vec3<f32>;
    if (body == NONE) {
        goal = (speed + soft.x * (place - center)) / share;
    } else {
        // The point acts from where it is, which keeps angular momentum.
        let arm = place - center;
        let apart = arm - rotate(motions[body].turn, pins[id.x].arm);
        speed -= motions[body].velocity.xyz + cross(motions[body].spin.xyz, arm);
        goal = invert_response(share, body, arm) * (speed + soft.x * apart);
    }
    let now = old - soft.y * goal - soft.z * old;
    pins[id.x].push = now;
    next[point] += vec4<f32>(spots[point].w * (now - old), 0.0);
    if (body != NONE) { give(body, old - now, place - center); }
}

// Give bodies their share of what elements gave the points that they hold.
// After `advance_points` the points are a substep ahead of the bodies.
@compute @workgroup_size(64)
fn pass_on(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!pin_works(id.x)) { return; }
    let point = pins[id.x].point;
    let body = pins[id.x].body;
    let pull = pulls[point];
    pulls[point] = vec4<f32>(0.0, 0.0, 0.0, pull.w);
    if (body == NONE) { return; }
    let share = 1.0 - pull.w / spots[point].w;
    let center = pin_center(id.x) + f32(pass_number.x) * matter.step * motions[body].velocity.xyz;
    // Where the point is, and not where it should be, or a turn comes from
    // nothing.
    give(body, share * pull.xyz, spots[point].xyz - center);
}

// Steps of another length.
@compute @workgroup_size(64)
fn carry_links(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points) { return; }
    for (var at = i * LINKS; at < (i + 1u) * LINKS; at += 1u) {
        if (links[at].x == 0u) { break; }
        links[at] = vec4<u32>(links[at].x, bitcast<vec3<u32>>(matter.carry * bitcast<vec3<f32>>(links[at].yzw)));
    }
}

// After the step: which pieces are slow. What is no number goes back to where
// it was before.
@compute @workgroup_size(64)
fn finish_points(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || speeds[i].w < 0.0) { return; }
    if (!is_number(speeds[i]) || !is_number(spots[i])) {
        atomicAdd(&status.broken_points, 1u);
        spots[i] = vec4<f32>(sought[i].xyz, spots[i].w);
        speeds[i] = vec4<f32>(0.0, 0.0, 0.0, speeds[i].w);
        links[i * LINKS].x = 0u;
        heads[i].count = 0u;
        return;
    }
    let speed = dot(speeds[i].xyz, speeds[i].xyz) / (world.sleep_speed * world.sleep_speed);
    let amount = u32(64.0 * min(speed, 30.0));
    let piece = piece_of(i);
    if (kept[i].w > 0.0) {
        atomicAdd(&pieces[piece].motion, amount);
        atomicMax(&pieces[piece].most, amount);
    }
}
