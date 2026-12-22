// Frictional grains with contact history (DEM), after dem_neighbors.glsl,
// dem_history.glsl, dem_contacts.glsl and dem_grains.glsl. Follows the CPU
// reference in cpu/grains.rs.
//
// Each grain owns a range with all its contacts, sorted by partner. Both grains
// of a pair evaluate the contact in the same orientation, with the lower slot
// first, so their impulses are exactly opposite.
struct Grain {
    radius: f32, mass: f32, inertia: f32,
    // Zero for an empty slot.
    generation: u32,
    // Normal and tangent stiffness, then damping.
    coefficients: vec4f,
    friction: f32, category: u32, mask: u32, group: i32,
}
struct State { position: vec4f, velocity: vec4f, spin: vec4f, rotation: vec4f, }
struct Contact {
    // Partner slot and kind, partner generation, own generation, box region.
    key: vec4u,
    normal: vec4f,
    displacement: vec4f,
    point: vec4f,
    // Impulse on the owner.
    impulse: vec4f,
}
struct Load { target_stiffness: vec4f, anchor_damping: vec4f, force: vec4f, torque: vec4f, }
struct Params {
    gravity_dt: vec4f,
    counts: vec4u, // grains, solids, hash cells, contacts
    limits: vec4f, // stability, overlap, travel, velocity decay
    radii: vec4f,  // smallest, largest, impulse and energy scale
    more: vec4u,   // neighbors, triangles, their nodes, coupled
}

@group(0) @binding(0) var<storage, read> grains: array<Grain>;
// Accepted states, then the states in work.
@group(0) @binding(1) var<storage, read_write> states: array<State>;
// Cell starts, cell entries, two halves of contact range ends, then the cells
// that the grains span, the number of solids near them and their indices.
@group(0) @binding(2) var<storage, read_write> index: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
// Accepted solids, solids in work, then the triangles of a coupled soft body.
@group(0) @binding(4) var<storage, read_write> solids: array<Solid>;
// Sixteen words per solid, then accepted totals of eight, then energy, then ten
// words per soft body node: impulse, stiffness and damping.
// Moments are about the center of the solid.
@group(0) @binding(5) var<storage, read_write> reactions: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> loads: array<Load>;
@group(0) @binding(7) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> params: Params;
@group(1) @binding(0) var<uniform> batch: Batch;

const FAULT = 0u;
const COMPLETED = 1u;
const HALF = 2u;
const CONTACTS = 3u;
const VISITS = 4u;
const RETAINED = 5u;
const OVERLAP = 6u;

const NONFINITE = 1u;
const SEARCH = 2u;
const ANGULAR = 4u;
const STABILITY = 8u;

const SOLID = 0x80000000u;
const SURFACE = 0x40000000u;
const MAX_SURFACE_CONTACTS = 32u;

fn fail(reason: u32) { atomicOr(&status[FAULT], reason); }
fn live() -> bool { return atomicLoad(&status[FAULT]) == 0u; }
// New contact ranges go to the half that the accepted ones don't use.
fn scan_base() -> u32 {
    return batch.base + batch.half * (1u - atomicLoad(&status[HALF])) * params.counts.x;
}

fn finite(v: vec3f) -> bool { return all(abs(v) <= vec3f(3.4e38)); }
fn work(slot: u32) -> u32 { return params.counts.x + slot; }
fn solid_work(slot: u32) -> u32 { return params.counts.y + slot; }
fn node_sums(node: u32) -> u32 { return 24u * params.counts.y + 2u + 10u * node; }

fn allowed(a: vec3u, b: vec3u) -> bool {
    if (a.z != 0u && a.z == b.z) { return bitcast<i32>(a.z) > 0; }
    return (a.x & b.y) != 0u && (b.x & a.y) != 0u;
}
fn grain_filter(g: Grain) -> vec3u { return vec3u(g.category, g.mask, bitcast<u32>(g.group)); }

fn cell_of(p: vec3f) -> vec3i { return vec3i(floor(p / (2.0 * params.radii.y))); }
fn hash(cell: vec3i) -> u32 {
    let h = bitcast<vec3u>(cell) * vec3u(73856093u, 19349663u, 83492791u);
    let mixed = h.x ^ h.y ^ h.z;
    return (mixed ^ (mixed >> 15u)) & (params.counts.z - 1u);
}
fn entries_base() -> u32 { return params.counts.z + 1u; }
fn ranges_base(half: u32) -> u32 { return entries_base() + (1u + half) * params.counts.x; }

fn near_base() -> u32 { return ranges_base(2u); }
fn near_count() -> u32 { return atomicLoad(&index[near_base() + 6u]); }
fn near_solid(place: u32) -> u32 { return atomicLoad(&index[near_base() + 7u + place]); }
const CELL_SHIFT = 0x40000000u;

fn range_of(half: u32, slot: u32) -> vec2u {
    let base = ranges_base(half) + slot;
    var start = 0u;
    if (slot > 0u) { start = atomicLoad(&index[base - 1u]); }
    return vec2u(start, atomicLoad(&index[base]));
}

// Copy the accepted states to work and move prescribed solids.
@compute @workgroup_size(64)
fn grain_begin(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x == 0u) {
        for (var i = CONTACTS; i <= OVERLAP; i++) { atomicStore(&status[i], 0u); }
        for (var i = 0u; i < 2u; i++) { atomicStore(&reactions[24u * params.counts.y + i], 0u); }
    }
    if (id.x < params.counts.x) { states[work(id.x)] = states[id.x]; }
    if (id.x < params.counts.y) {
        solids[solid_work(id.x)] = solid_moved(solids[id.x], params.gravity_dt.w);
        for (var i = 0u; i < 16u; i++) { atomicStore(&reactions[16u * id.x + i], 0u); }
    }
    if (id.x < params.more.z) {
        for (var i = 0u; i < 10u; i++) { atomicStore(&reactions[node_sums(id.x) + i], 0u); }
    }
}

@compute @workgroup_size(64)
fn grain_clear_cells(@builtin(global_invocation_id) id: vec3u) {
    if (id.x <= params.counts.z) { atomicStore(&index[id.x], 0u); }
    if (id.x == 0u) {
        for (var i = 0u; i < 3u; i++) {
            atomicStore(&index[near_base() + i], 0xffffffffu);
            atomicStore(&index[near_base() + 3u + i], 0u);
        }
        atomicStore(&index[near_base() + 6u], 0u);
    }
}
@compute @workgroup_size(64)
fn grain_count_cells(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || grains[id.x].generation == 0u) { return; }
    let cell = cell_of(states[work(id.x)].position.xyz);
    atomicAdd(&index[hash(cell)], 1u);
    let shifted = bitcast<vec3u>(cell) + CELL_SHIFT;
    for (var i = 0u; i < 3u; i++) {
        atomicMin(&index[near_base() + i], shifted[i]);
        atomicMax(&index[near_base() + 3u + i], shifted[i]);
    }
}
// List the solids that a grain could touch, so that the grains look at no others.
@compute @workgroup_size(64)
fn grain_near_solids(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let solid = solids[solid_work(id.x)];
    if (solid.filter_bits.w == 0u) { return; }
    var cells: array<vec3f, 2>;
    for (var i = 0u; i < 6u; i++) {
        cells[i / 3u][i % 3u] = f32(bitcast<i32>(atomicLoad(&index[near_base() + i]) - CELL_SHIFT));
    }
    let size = 2.0 * params.radii.y;
    let apart = solid.position_shape.xyz - clamp(solid.position_shape.xyz, cells[0] * size, (cells[1] + 1.0) * size);
    // The margin covers those of the contact tests and the rounding here.
    let reach = solid.half_radius.w + params.radii.y + 0.02;
    if (dot(apart, apart) > reach * reach && !fast_solid(solid)) { return; }
    let place = atomicAdd(&index[near_base() + 6u], 1u);
    atomicStore(&index[near_base() + 7u + place], id.x);
}
// Leaves the start of every cell in its own word.
@compute @workgroup_size(64)
fn grain_fill_cells(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || grains[id.x].generation == 0u) { return; }
    let cell = hash(cell_of(states[work(id.x)].position.xyz));
    let place = atomicSub(&index[cell], 1u) - 1u;
    atomicStore(&index[entries_base() + place], id.x);
}

struct Touch { normal: vec3f, overlap: f32, point: vec3f, region: u32, }

// Overlap of two grains. The normal points to the first.
fn touch_grains(a: u32, b: u32) -> Touch {
    let pa = states[work(a)].position.xyz;
    let delta = pa - states[work(b)].position.xyz;
    let distance = length(delta);
    let overlap = grains[a].radius + grains[b].radius - distance;
    var normal = vec3f(1.0, 0.0, 0.0);
    if (distance > 1.0e-8) { normal = delta / distance; }
    return Touch(normal, overlap, pa - normal * (grains[a].radius - 0.5 * overlap), 0u);
}

fn touch_solid(slot: u32, other: u32) -> Touch {
    let center = states[work(slot)].position.xyz;
    let radius = grains[slot].radius;
    let solid = solids[solid_work(other)];
    let origin = solid.position_shape.xyz;
    let delta = center - origin;
    var touch = Touch(vec3f(1.0, 0.0, 0.0), -1.0, vec3f(0.0), 0u);
    let reach = radius + solid.half_radius.w + 0.01;
    if (dot(delta, delta) > reach * reach) { return touch; }
    let local = unrotate(solid.rotation, delta);
    let half = solid.half_radius.xyz;
    if (solid.position_shape.w == SPHERE) {
        let distance = length(local);
        if (distance > 1.0e-8) { touch.normal = local / distance; }
        touch.overlap = radius + half.x - distance;
        touch.point = touch.normal * (half.x - 0.5 * touch.overlap);
    } else if (solid.position_shape.w == HALF_SPACE) {
        touch.normal = vec3f(0.0, 1.0, 0.0);
        touch.overlap = radius - local.y;
        touch.point = vec3f(local.x, -0.5 * touch.overlap, local.z);
    } else if (solid.position_shape.w == CAPSULE) {
        let along = vec3f(0.0, clamp(local.y, -half.y, half.y), 0.0);
        let distance = length(local - along);
        if (distance > 1.0e-8) { touch.normal = (local - along) / distance; }
        touch.overlap = radius + half.x - distance;
        touch.point = along + touch.normal * (half.x - 0.5 * touch.overlap);
    } else {
        touch.point = clamp(local, -half, half);
        let outward = local - touch.point;
        let distance = length(outward);
        if (distance > 1.0e-8) {
            touch.normal = outward / distance;
            touch.overlap = radius - distance;
            touch.point -= touch.normal * (0.5 * touch.overlap);
            for (var k = 0u; k < 3u; k++) {
                if (abs(local[k]) > half[k]) {
                    touch.region |= 1u << (2u * k + u32(local[k] > 0.0));
                }
            }
        } else {
            var axis = 0u;
            for (var k = 1u; k < 3u; k++) {
                if (half[k] - abs(local[k]) < half[axis] - abs(local[axis])) { axis = k; }
            }
            let side = select(-1.0, 1.0, local[axis] >= 0.0);
            touch.normal = vec3f(0.0);
            touch.normal[axis] = side;
            touch.overlap = radius + half[axis] - abs(local[axis]);
            touch.point[axis] = side * half[axis];
            touch.region = 1u << (2u * axis + u32(side > 0.0));
        }
    }
    touch.normal = rotate(solid.rotation, touch.normal);
    touch.point = origin + rotate(solid.rotation, touch.point);
    return touch;
}

// The triangle in the place of a solid. Its lanes hold the corners with their
// inverse masses, then the velocities with the nodes, then the filter and friction.
struct Triangle { corners: array<vec3f, 3>, velocities: array<vec3f, 3>, inverse_masses: vec3f, nodes: vec3u, }

fn triangle_record(index: u32) -> Solid { return solids[2u * params.counts.y + index]; }
fn triangle_of(s: Solid) -> Triangle {
    return Triangle(
        array(s.position_shape.xyz, s.half_radius.xyz, s.rotation.xyz),
        array(s.velocity_mass.xyz, s.spin_friction.xyz, s.inertia.xyz),
        vec3f(s.position_shape.w, s.half_radius.w, s.rotation.w),
        bitcast<vec3u>(vec3f(s.velocity_mass.w, s.spin_friction.w, s.inertia.w)));
}

struct SurfaceTouch { touch: Touch, weights: vec3f, }

fn touch_surface(slot: u32, triangle: Triangle) -> SurfaceTouch {
    let center = states[work(slot)].position.xyz;
    let hit = closest_on_triangle(center, triangle.corners);
    let delta = center - hit.point;
    let distance = length(delta);
    var normal = delta / max(distance, 1.0e-30);
    if (distance <= 1.0e-8) {
        normal = face_normal(triangle.corners);
        let size = length(normal);
        if (size < 1.0e-8) { fail(SEARCH); }
        normal /= max(size, 1.0e-30);
    }
    return SurfaceTouch(Touch(normal, grains[slot].radius - distance, hit.point, 0u), hit.weights);
}

// Least-squares spin of the corners, or zero for a sliver.
fn triangle_spin(t: Triangle) -> vec3f {
    var m = mat3x3f();
    var moment = vec3f(0.0);
    for (var a = 0u; a < 3u; a++) {
        let b = (a + 1u) % 3u;
        let e = t.corners[b] - t.corners[a];
        moment += cross(e, t.velocities[b] - t.velocities[a]);
        let size = dot(e, e);
        m += mat3x3f(vec3f(size, 0.0, 0.0) - e * e.x, vec3f(0.0, size, 0.0) - e * e.y,
            vec3f(0.0, 0.0, size) - e * e.z);
    }
    let trace = 0.5 * (m[0][0] + m[1][1] + m[2][2]);
    let area = face_normal(t.corners);
    if (trace <= 0.0 || 3.0 * dot(area, area) < 1.0e-12 * trace * trace) { return vec3f(0.0); }
    m = m * (1.0 / trace);
    let x = cross(m[1], m[2]);
    let y = cross(m[2], m[0]);
    let z = cross(m[0], m[1]);
    return vec3f(dot(x, moment), dot(y, moment), dot(z, moment)) / (dot(m[0], x) * trace);
}

const COUNT = 0u;
const STORE = 1u;
const CHECK = 2u;

// Find the contacts of a grain. To store them, write their keys from `first`.
fn visit(slot: u32, mode: u32, first: u32) -> u32 {
    let store = mode == STORE;
    let grain = grains[slot];
    let center = states[work(slot)].position.xyz;
    let bits = grain_filter(grain);
    let cell = cell_of(center);
    var count = 0u;
    var neighbors = 0u;
    var deepest = 0.0;
    for (var i = 0; i < 27; i++) {
        let near = cell + vec3i(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1);
        let bucket = hash(near);
        let end = atomicLoad(&index[bucket + 1u]);
        for (var at = atomicLoad(&index[bucket]); at < end; at++) {
            let other = atomicLoad(&index[entries_base() + at]);
            if (other == slot || any(cell_of(states[work(other)].position.xyz) != near)) { continue; }
            neighbors++;
            if (!allowed(bits, grain_filter(grains[other]))) { continue; }
            let touch = touch_grains(min(slot, other), max(slot, other));
            if (touch.overlap <= 0.0) { continue; }
            deepest = max(deepest, touch.overlap / min(grain.radius, grains[other].radius));
            if (store) {
                contacts[first + count].key =
                    vec4u(other, grains[other].generation, grain.generation, 0u);
            }
            count++;
        }
    }
    let near = near_count();
    for (var place = 0u; place < near; place++) {
        let other = near_solid(place);
        let solid = solids[solid_work(other)];
        if (solid.filter_bits.w == 0u || !allowed(bits, solid.filter_bits.xyz)) { continue; }
        let touch = touch_solid(slot, other);
        if (touch.overlap <= 0.0) { continue; }
        deepest = max(deepest, touch.overlap / grain.radius);
        if (store) {
            contacts[first + count].key =
                vec4u(other | SOLID, solid.filter_bits.w, grain.generation, touch.region);
        }
        count++;
    }
    var points: array<vec3f, MAX_SURFACE_CONTACTS>;
    var normals: array<vec3f, MAX_SURFACE_CONTACTS>;
    var kept = 0u;
    for (var index = 0u; index < params.more.y; index++) {
        let record = triangle_record(index);
        if (!allowed(bits, record.filter_bits.xyz)) { continue; }
        let triangle = triangle_of(record);
        let low = min(triangle.corners[0], min(triangle.corners[1], triangle.corners[2]));
        let high = max(triangle.corners[0], max(triangle.corners[1], triangle.corners[2]));
        if (any(center + grain.radius < low) || any(center - grain.radius > high)) { continue; }
        let hit = touch_surface(slot, triangle);
        if (hit.touch.overlap <= 0.0) { continue; }
        deepest = max(deepest, hit.touch.overlap / grain.radius);
        // Faces that share the closest point make one contact.
        var known = false;
        for (var i = 0u; i < kept && !known; i++) {
            let apart = points[i] - hit.touch.point;
            known = dot(apart, apart) < 1.0e-12 && dot(normals[i], hit.touch.normal) > 0.99999;
        }
        if (known) { continue; }
        if (kept == MAX_SURFACE_CONTACTS) {
            fail(SEARCH);
            break;
        }
        points[kept] = hit.touch.point;
        normals[kept] = hit.touch.normal;
        kept++;
        if (store) {
            // Eighteen bits per node, then the side. The contact keeps its
            // history when it passes to another triangle along an edge.
            let feature = feature_of(triangle.nodes, hit.weights);
            var side = 0u;
            if (feature.count == 3u) {
                side = side_of(triangle.nodes, triangle.corners, hit.touch.normal);
            }
            let nodes = feature.nodes;
            contacts[first + count].key = vec4u(index | SURFACE, nodes.x | (nodes.y << 18u),
                grain.generation, (nodes.y >> 14u) | (nodes.z << 4u) | (side << 31u));
        }
        count++;
    }
    if (!store) {
        if (neighbors > params.more.x) { fail(SEARCH); }
        if (deepest > params.limits.y) { fail(STABILITY); }
    }
    if (mode == COUNT) {
        atomicMax(&status[OVERLAP], bitcast<u32>(deepest));
        atomicAdd(&status[VISITS], neighbors);
    }
    return count;
}

fn solid_motion(solid: Solid) -> f32 {
    let speed = length(solid.velocity_mass.xyz) + length(solid.spin_friction.xyz) * solid.half_radius.w;
    return params.gravity_dt.w * speed;
}
fn fast_solid(solid: Solid) -> bool { return !(solid_motion(solid) <= params.limits.z * params.radii.x); }

// Whether a solid that moves too far for one step could reach the grain.
fn check_solid_travel(slot: u32) {
    let state = states[work(slot)];
    let dt = params.gravity_dt.w;
    let fall = length(params.gravity_dt.xyz) * dt;
    let bits = grain_filter(grains[slot]);
    let near = near_count();
    for (var place = 0u; place < near; place++) {
        let other = near_solid(place);
        let solid = solids[solid_work(other)];
        let radius = solid.half_radius.w;
        if (!fast_solid(solid)) { continue; }
        let motion = solid_motion(solid);
        let reach = radius + grains[slot].radius + motion
            + dt * (length(state.velocity.xyz) + fall) + fall * dt;
        let delta = solid.position_shape.xyz - state.position.xyz;
        if (allowed(bits, solid.filter_bits.xyz) && dot(delta, delta) <= reach * reach) {
            fail(STABILITY);
        }
    }
}

@compute @workgroup_size(64)
fn grain_count_contacts(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x) { return; }
    var count = 0u;
    let grain = grains[id.x];
    if (grain.generation != 0u && live()) {
        let dt = params.gravity_dt.w;
        let speed = length(states[work(id.x)].velocity.xyz) + length(params.gravity_dt.xyz) * dt;
        if (!(dt * speed <= params.limits.z * grain.radius)) { fail(STABILITY); }
        check_solid_travel(id.x);
        count = visit(id.x, COUNT, 0u);
    }
    atomicStore(&index[ranges_base(1u - atomicLoad(&status[HALF])) + id.x], count);
}

fn half_base(half: u32) -> u32 { return half * params.counts.w; }

fn before(a: vec4u, b: vec4u) -> bool { return a.x < b.x; }
fn same_contact(a: vec4u, b: vec4u) -> bool {
    return all(a.yzw == b.yzw) && (a.x == b.x || (a.x & b.x & SURFACE) != 0u);
}

// Carry a shear spring into the new contact plane.
fn transport(old: Contact, normal: vec3f, twist: f32) -> vec3f {
    if (old.normal.w == 0.0) { return vec3f(0.0); }
    let cosine = clamp(dot(old.normal.xyz, normal), -1.0, 1.0);
    if (cosine < -0.999) {
        fail(ANGULAR);
        return vec3f(0.0);
    }
    let axis = cross(old.normal.xyz, normal);
    let value = old.displacement.xyz;
    var moved = value + cross(axis, value) + cross(axis, cross(axis, value)) / (1.0 + cosine);
    moved -= normal * dot(moved, normal);
    return moved * cos(twist) + cross(normal, moved) * sin(twist);
}

fn clip(v: vec3f, limit: f32) -> vec3f {
    let size = length(v);
    if (limit <= 0.0) { return vec3f(0.0); }
    if (size > limit) { return v * (limit / size); }
    return v;
}

// Add to a fixed-point sum.
fn add_fixed(at: u32, value: f32) {
    let split = fixed_split(value);
    if (split.z == 0u) {
        fail(NONFINITE);
        return;
    }
    let carry = u32(atomicAdd(&reactions[at], split.x) > 0xffffffffu - split.x);
    atomicAdd(&reactions[at + 1u], split.y + carry);
}
// Three sums in a row. Waiting for each carry before the next would take longer.
fn add_fixed3(at: u32, value: vec3f) {
    var low: vec3u;
    var high: vec3u;
    var before: vec3u;
    for (var axis = 0u; axis < 3u; axis++) {
        let split = fixed_split(value[axis]);
        if (split.z == 0u) { fail(NONFINITE); }
        low[axis] = split.x;
        high[axis] = split.y;
        before[axis] = atomicAdd(&reactions[at + 2u * axis], split.x);
    }
    let carry = vec3u(before > vec3u(0xffffffffu) - low);
    for (var axis = 0u; axis < 3u; axis++) { atomicAdd(&reactions[at + 2u * axis + 1u], high[axis] + carry[axis]); }
}
fn read_fixed(at: u32) -> f32 {
    return fixed_value(vec2u(atomicLoad(&reactions[at]), atomicLoad(&reactions[at + 1u])));
}

@compute @workgroup_size(64)
fn grain_kick(@builtin(global_invocation_id) id: vec3u) {
    let slot = id.x;
    if (slot >= params.counts.x || !live()) { return; }
    let grain = grains[slot];
    if (grain.generation == 0u) { return; }
    let old_half = atomicLoad(&status[HALF]);
    let range = range_of(1u - old_half, slot);
    if (range.y > params.counts.w) {
        fail(SEARCH);
        return;
    }
    let first = half_base(1u - old_half) + range.x;
    let count = visit(slot, STORE, first);
    // The sort makes the sums independent of the order in the cells.
    for (var i = 1u; i < count; i++) {
        let key = contacts[first + i].key;
        var at = i;
        for (; at > 0u && before(key, contacts[first + at - 1u].key); at--) {
            contacts[first + at].key = contacts[first + at - 1u].key;
        }
        contacts[first + at].key = key;
    }
    let old_range = range_of(old_half, slot);
    let dt = params.gravity_dt.w;
    let state = states[slot];
    var impulse = vec3f(0.0);
    var moment = vec3f(0.0);
    // Bounds of the largest frequency and damping rate.
    var stiffness = 0.0;
    var damping = 0.0;
    var retained = 0u;
    for (var i = 0u; i < count; i++) {
        let key = contacts[first + i].key;
        let other = key.x & ~(SOLID | SURFACE);
        let with_solid = (key.x & SOLID) != 0u;
        let with_surface = (key.x & SURFACE) != 0u;
        var triangle: Triangle;
        var weights = vec3f(0.0);
        var touch: Touch;
        var coefficients = grain.coefficients;
        var friction = grain.friction;
        // The first body of the pair, which the normal points to.
        var a = state;
        var a_grain = grain;
        var velocity = vec3f(0.0);
        var spin = vec3f(0.0);
        var response = 0.0;
        var dynamic = false;
        var sign = 1.0;
        if (with_solid) {
            touch = touch_solid(slot, other);
            let solid = solids[solid_work(other)];
            let arm = touch.point - solid.position_shape.xyz;
            friction = sqrt(friction * solid.spin_friction.w);
            spin = solid.spin_friction.xyz;
            velocity = solid.velocity_mass.xyz + cross(spin, arm);
            dynamic = solid.velocity_mass.w > 0.0;
            if (dynamic) {
                response = solid.velocity_mass.w + dot(arm, arm) * solid.inertia.w;
            }
        } else if (with_surface) {
            let record = triangle_record(other);
            triangle = triangle_of(record);
            let hit = touch_surface(slot, triangle);
            touch = hit.touch;
            weights = hit.weights;
            friction = sqrt(friction * bitcast<f32>(record.filter_bits.w));
            spin = triangle_spin(triangle);
            for (var k = 0u; k < 3u; k++) {
                velocity += triangle.velocities[k] * weights[k];
                response += weights[k] * weights[k] * triangle.inverse_masses[k];
            }
        } else {
            touch = touch_grains(min(slot, other), max(slot, other));
            var b_slot = other;
            if (other < slot) {
                sign = -1.0;
                a = states[other];
                a_grain = grains[other];
                b_slot = slot;
            }
            let b = states[b_slot];
            let b_grain = grains[b_slot];
            let arm = touch.point - b.position.xyz;
            coefficients = sqrt(a_grain.coefficients * b_grain.coefficients);
            friction = sqrt(a_grain.friction * b_grain.friction);
            spin = b.spin.xyz;
            velocity = b.velocity.xyz + cross(spin, arm);
            response = 1.0 / b_grain.mass + dot(arm, arm) / b_grain.inertia;
        }
        let arm = touch.point - a.position.xyz;
        response += 1.0 / a_grain.mass + dot(arm, arm) / a_grain.inertia;
        var old = Contact();
        for (var at = old_range.x; at < old_range.y; at++) {
            let candidate = contacts[half_base(old_half) + at];
            if (same_contact(candidate.key, key)) {
                old = candidate;
                retained++;
                break;
            }
        }
        let normal = touch.normal;
        let relative = a.velocity.xyz + cross(a.spin.xyz, arm) - velocity;
        let twist = 0.5 * dot(a.spin.xyz + spin, normal) * dt;
        if (!(abs(twist) <= 0.5)) { fail(ANGULAR); }
        let closing = dot(relative, normal);
        let slip = relative - normal * closing;
        let push = max(coefficients.x * touch.overlap - coefficients.z * closing, 0.0);
        var displacement = transport(old, normal, twist) + slip * dt;
        let trial = displacement * -coefficients.y - slip * coefficients.w;
        let drag = clip(trial, friction * push);
        if (any(drag != trial)) { displacement = -(drag + slip * coefficients.w) / coefficients.y; }
        if (push == 0.0) { displacement = vec3f(0.0); }
        let pair_impulse = (normal * push + drag) * dt;
        let own = pair_impulse * sign;
        impulse += own;
        moment += cross(touch.point - state.position.xyz, own);
        let k = response * max(coefficients.x, coefficients.y);
        let d = response * max(coefficients.z, coefficients.w);
        // Dimensionless, so that a stable sum stays far below one.
        let stiffening = k * dt * dt;
        stiffness += k;
        damping += d;
        contacts[first + i] = Contact(key, vec4f(normal, 1.0), vec4f(displacement, 0.0),
            vec4f(touch.point, touch.overlap), vec4f(own, 0.0));
        if (with_solid) {
            let arm = touch.point - solids[solid_work(other)].position_shape.xyz;
            let reaction = -own * params.radii.z;
            let torque = cross(arm, reaction);
            add_fixed3(16u * other, reaction);
            add_fixed3(16u * other + 6u, torque);
            if (dynamic) {
                add_fixed(16u * other + 12u, min(stiffening, 1.0e4));
                add_fixed(16u * other + 14u, min(d * dt, 1.0e4));
            }
        }
        if (with_surface) {
            for (var k = 0u; k < 3u; k++) {
                if (triangle.inverse_masses[k] == 0.0 || weights[k] <= 0.0) { continue; }
                let at = node_sums(triangle.nodes[k]);
                let part = -own * (weights[k] * params.radii.z);
                add_fixed3(at, part);
                add_fixed(at + 6u, min(stiffening, 1.0e4));
                add_fixed(at + 8u, min(d * dt, 1.0e4));
            }
        }
        if (with_solid || with_surface || slot < other) {
            let energy = 0.5 * (coefficients.x * touch.overlap * touch.overlap
                + coefficients.y * dot(displacement, displacement));
            add_fixed(24u * params.counts.y, energy * params.radii.w);
            atomicAdd(&status[CONTACTS], 1u);
        }
    }
    atomicAdd(&status[RETAINED], retained);
    let load = loads[slot];
    if (load.target_stiffness.w > 0.0 || load.anchor_damping.w > 0.0) {
        let arm = rotate(state.rotation, load.anchor_damping.xyz);
        let delta = load.target_stiffness.xyz - (state.position.xyz + arm);
        let velocity = state.velocity.xyz + cross(state.spin.xyz, arm);
        let pull = (delta * load.target_stiffness.w - velocity * load.anchor_damping.w) * dt;
        impulse += pull;
        moment += cross(arm, pull);
        let response = 1.0 / grain.mass + dot(arm, arm) / grain.inertia;
        stiffness += response * load.target_stiffness.w;
        damping += response * load.anchor_damping.w;
    }
    impulse += load.force.xyz * dt;
    moment += load.torque.xyz * dt;
    if (!(dt * sqrt(2.0 * stiffness) <= params.limits.x && 2.0 * dt * damping <= params.limits.x)) {
        fail(STABILITY);
    }
    states[work(slot)].velocity += vec4f(impulse / grain.mass, 0.0);
    states[work(slot)].spin += vec4f(moment / grain.inertia, 0.0);
}

@compute @workgroup_size(64)
fn grain_move(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || !live()) { return; }
    let grain = grains[id.x];
    if (grain.generation == 0u) { return; }
    var state = states[work(id.x)];
    let dt = params.gravity_dt.w;
    state.velocity += vec4f(params.gravity_dt.xyz * dt, 0.0);
    let shift = state.velocity.xyz * dt;
    if (!(length(shift) <= params.limits.z * grain.radius)) { fail(STABILITY); }
    let turn = state.spin.xyz * dt;
    if (!(length(turn) <= 0.5)) { fail(ANGULAR); }
    state.position += vec4f(shift, 0.0);
    state.rotation = turned(state.rotation, turn);
    state.velocity *= params.limits.w;
    state.spin *= params.limits.w;
    if (!finite(state.velocity.xyz) || !finite(state.spin.xyz)
        || !all(abs(state.position.xyz) <= vec3f(1024.0))) {
        fail(NONFINITE);
    }
    states[work(id.x)] = state;
}

// Moved grains must not overlap too far, or a retry could not begin from here.
@compute @workgroup_size(64)
fn grain_check(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || !live() || grains[id.x].generation == 0u) { return; }
    // A coupling stage has replaced the velocities by what the step moved.
    if (params.more.w != 0u) { check_solid_travel(id.x); }
    _ = visit(id.x, CHECK, 0u);
}

@compute @workgroup_size(64)
fn grain_commit(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x < params.counts.x) { states[id.x] = states[work(id.x)]; }
    if (id.x < params.counts.y) {
        solids[id.x] = solids[solid_work(id.x)];
        for (var i = 0u; i < 6u; i++) {
            let at = 16u * params.counts.y + 8u * id.x + i;
            let sum = bitcast<f32>(atomicLoad(&reactions[at]))
                + read_fixed(16u * id.x + 2u * i) / params.radii.z;
            atomicStore(&reactions[at], bitcast<u32>(sum));
        }
    }
}
@compute @workgroup_size(1)
fn grain_accept() {
    if (!live()) { return; }
    atomicAdd(&status[COMPLETED], 1u);
    atomicXor(&status[HALF], 1u);
}
