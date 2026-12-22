// Viscoelastic material points on a grid (APIC/MPM), after mpm_transfer.glsl
// and mpm_boundaries.glsl. Follows the CPU reference in cpu/mpm.rs.
//
// Points add to the grid in fixed point, so the sums do not depend on the
// order and conserve momentum exactly.
struct Point {
    position_mass: vec4f,
    // Velocity and rest volume.
    velocity_rest: vec4f,
    // Columns. The last lanes hold the volume ratio, shear modulus and lambda.
    affine: array<vec4f, 3>,
    // Columns. The first last lane holds the relaxation rate.
    strain: array<vec4f, 3>,
}
struct Target { position_frequency: vec4f, limit: vec4f, }
struct Params {
    origin_spacing: vec4f,
    size: vec4u,         // nodes per axis, points
    acceleration_dt: vec4f,
    scales: vec4f,       // mass, momentum, impulse and energy
    limits: vec4f,       // velocity decay
    counts: vec4u,       // solids, nodes
}

// Accepted points, then the points in work.
@group(0) @binding(0) var<storage, read_write> points: array<Point>;
@group(0) @binding(1) var<storage, read> targets: array<Target>;
// Eight words per node: momentum and mass.
@group(0) @binding(2) var<storage, read_write> sums: array<atomic<u32>>;
// Velocity and mass.
@group(0) @binding(3) var<storage, read_write> nodes: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> solids: array<Solid>;
// Sixteen words per solid, then accepted totals of eight, then dissipation and
// boundary work.
@group(0) @binding(5) var<storage, read_write> reactions: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> params: Params;

const FAULT = 0u;
const COMPLETED = 1u;
const CONTACTS = 2u;

const NONFINITE = 1u;
const SEARCH = 2u;
const STABILITY = 8u;

const NODE_CONTACTS = 16u;
const RELAXATIONS = 4u;

fn fail(reason: u32) { atomicOr(&status[FAULT], reason); }
fn live() -> bool { return atomicLoad(&status[FAULT]) == 0u; }
fn finite(v: vec3f) -> bool { return all(abs(v) <= vec3f(3.4e38)); }
fn work(slot: u32) -> u32 { return params.size.w + slot; }
fn solid_work(slot: u32) -> u32 { return params.counts.x + slot; }

fn node_position(node: u32) -> vec3f {
    let size = params.size.xyz;
    let index = vec3u(node % size.x, (node / size.x) % size.y, node / (size.x * size.y));
    return params.origin_spacing.xyz + vec3f(index) * params.origin_spacing.w;
}

struct Stencil { base: vec3u, inside: bool, weights: array<vec3f, 3>, }

fn stencil_of(position: vec3f) -> Stencil {
    let q = (position - params.origin_spacing.xyz) / params.origin_spacing.w;
    let low = floor(q - 0.5);
    let f = q - low;
    var stencil: Stencil;
    stencil.inside = all(low >= vec3f(0.0)) && all(low + 2.0 < vec3f(params.size.xyz));
    stencil.base = vec3u(max(low, vec3f(0.0)));
    stencil.weights[0] = 0.5 * (1.5 - f) * (1.5 - f);
    stencil.weights[1] = 0.75 - (f - 1.0) * (f - 1.0);
    stencil.weights[2] = 0.5 * (f - 0.5) * (f - 0.5);
    return stencil;
}
fn stencil_node(stencil: Stencil, k: vec3u) -> u32 {
    let at = stencil.base + k;
    return (at.z * params.size.y + at.y) * params.size.x + at.x;
}

fn columns(m: array<vec4f, 3>) -> mat3x3f { return mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz); }

const ONE = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);

// The built-in logarithm is too coarse near one.
fn log_ratio(j: f32) -> f32 {
    if (j < 0.6 || j > 1.7) { return log(j); }
    let x = (j - 1.0) / (j + 1.0);
    let s = x * x;
    return 2.0 * x * (1.0 + s * (1.0 / 3.0 + s * (0.2 + s * (1.0 / 7.0 + s * (1.0 / 9.0 + s / 11.0)))));
}
// 1 - exp(-x)
fn faded(x: f32) -> f32 {
    if (x > 0.05) { return 1.0 - exp(-x); }
    return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)));
}

fn add_sum(at: u32, value: f32) {
    let split = fixed_split(value);
    if (split.z == 0u) {
        fail(NONFINITE);
        return;
    }
    let carry = u32(atomicAdd(&sums[at], split.x) > 0xffffffffu - split.x);
    atomicAdd(&sums[at + 1u], split.y + carry);
}
fn read_sum(at: u32) -> f32 {
    return fixed_value(vec2u(atomicLoad(&sums[at]), atomicLoad(&sums[at + 1u])));
}
fn add_reaction(at: u32, value: f32) {
    let split = fixed_split(value);
    if (split.z == 0u) {
        fail(NONFINITE);
        return;
    }
    let carry = u32(atomicAdd(&reactions[at], split.x) > 0xffffffffu - split.x);
    atomicAdd(&reactions[at + 1u], split.y + carry);
}
fn read_reaction(at: u32) -> f32 {
    return fixed_value(vec2u(atomicLoad(&reactions[at]), atomicLoad(&reactions[at + 1u])));
}

// Move prescribed solids and clear the sums.
@compute @workgroup_size(64)
fn material_begin(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x == 0u) {
        atomicStore(&status[CONTACTS], 0u);
        for (var i = 0u; i < 4u; i++) { atomicStore(&reactions[24u * params.counts.x + i], 0u); }
    }
    if (id.x < params.counts.y) {
        for (var i = 0u; i < 8u; i++) { atomicStore(&sums[8u * id.x + i], 0u); }
    }
    if (id.x < params.counts.x) {
        solids[solid_work(id.x)] = solid_moved(solids[id.x], params.acceleration_dt.w);
        for (var i = 0u; i < 16u; i++) { atomicStore(&reactions[16u * id.x + i], 0u); }
    }
}

@compute @workgroup_size(64)
fn material_to_grid(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.size.w || !live()) { return; }
    let p = points[id.x];
    let mass = p.position_mass.w;
    let dt = params.acceleration_dt.w;
    let spacing = params.origin_spacing.w;
    let ratio = p.affine[0].w;
    let stress = (columns(p.strain) - ONE) * p.affine[1].w
        + ONE * (p.affine[2].w * log_ratio(ratio));
    let affine = columns(p.affine) * mass
        - stress * (dt * 4.0 / (spacing * spacing) * p.velocity_rest.w);
    // A critically damped pull with a bounded acceleration.
    let goal = targets[id.x];
    let frequency = goal.position_frequency.w;
    var pull = (goal.position_frequency.xyz - p.position_mass.xyz) * (frequency * frequency)
        - p.velocity_rest.xyz * (2.0 * frequency);
    let size = length(pull);
    if (size > goal.limit.x) { pull *= goal.limit.x / size; }
    let momentum = (p.velocity_rest.xyz + pull * dt) * mass;
    let stencil = stencil_of(p.position_mass.xyz);
    if (!stencil.inside) {
        fail(STABILITY);
        return;
    }
    for (var i = 0u; i < 27u; i++) {
        let k = vec3u(i % 3u, (i / 3u) % 3u, i / 9u);
        let node = stencil_node(stencil, k);
        let weight = stencil.weights[k.x].x * stencil.weights[k.y].y * stencil.weights[k.z].z;
        let value = (momentum + affine * (node_position(node) - p.position_mass.xyz)) * weight;
        for (var axis = 0u; axis < 3u; axis++) {
            add_sum(8u * node + 2u * axis, value[axis] * params.scales.y);
        }
        add_sum(8u * node + 6u, mass * weight * params.scales.x);
    }
}

struct Surface { normal: vec3f, distance: f32, }

fn surface_of(solid: Solid, point: vec3f) -> Surface {
    let local = unrotate(solid.rotation, point - solid.position_shape.xyz);
    let half = solid.half_radius.xyz;
    var surface: Surface;
    if (solid.position_shape.w == SPHERE) {
        let radius = length(local);
        surface.normal = vec3f(0.0, 0.0, 1.0);
        if (radius > 1.0e-8) { surface.normal = local / radius; }
        surface.distance = radius - half.x;
    } else {
        let delta = local - clamp(local, -half, half);
        surface.distance = length(delta);
        if (surface.distance > 0.0) {
            surface.normal = delta / surface.distance;
        } else {
            var axis = 0u;
            for (var k = 1u; k < 3u; k++) {
                if (half[k] - abs(local[k]) < half[axis] - abs(local[axis])) { axis = k; }
            }
            surface.normal[axis] = select(-1.0, 1.0, local[axis] >= 0.0);
            surface.distance = abs(local[axis]) - half[axis];
        }
    }
    surface.normal = rotate(solid.rotation, surface.normal);
    return surface;
}

// Inelastic frictional contact of a node with a prescribed solid. Returns the
// change of the node's velocity.
fn contact_change(velocity: vec3f, boundary: vec3f, normal: vec3f, friction: f32) -> vec3f {
    let relative = velocity - boundary;
    let closing = dot(relative, normal);
    if (closing >= 0.0) { return vec3f(0.0); }
    let along = relative - normal * closing;
    let slip = length(along);
    var change = normal * -closing;
    if (slip > 0.0) { change -= along * (min(friction * -closing, slip) / slip); }
    return change;
}

@compute @workgroup_size(64)
fn material_update_grid(@builtin(global_invocation_id) id: vec3u) {
    let node = id.x;
    if (node >= params.counts.y || !live()) { return; }
    let mass = read_sum(8u * node + 6u) / params.scales.x;
    // Weights below the fixed-point resolution carry no momentum either.
    if (mass <= 0.0) {
        nodes[node] = vec4f(0.0);
        return;
    }
    let momentum = vec3f(read_sum(8u * node), read_sum(8u * node + 2u), read_sum(8u * node + 4u));
    var velocity = momentum / (params.scales.y * mass)
        + params.acceleration_dt.xyz * params.acceleration_dt.w;
    let point = node_position(node);
    let spacing = params.origin_spacing.w;
    var touching: array<u32, NODE_CONTACTS>;
    var normals: array<vec3f, NODE_CONTACTS>;
    var impulses: array<vec3f, NODE_CONTACTS>;
    var count = 0u;
    for (var i = 0u; i < params.counts.x; i++) {
        let solid = solids[solid_work(i)];
        let bits = solid.filter_bits;
        if (bits.w == 0u || bits.x == 0u || (bits.y & 1u) == 0u) { continue; }
        let offset = point - solid.position_shape.xyz;
        let reach = solid.half_radius.w + 0.5 * spacing;
        if (dot(offset, offset) > reach * reach) { continue; }
        let surface = surface_of(solid, point);
        if (surface.distance > 0.5 * spacing) { continue; }
        if (surface.distance < -2.0 * spacing) { fail(STABILITY); }
        if (count == NODE_CONTACTS) {
            fail(SEARCH);
            break;
        }
        touching[count] = i;
        normals[count] = surface.normal;
        impulses[count] = vec3f(0.0);
        count++;
    }
    for (var step = 0u; step < RELAXATIONS && count > 0u; step++) {
        for (var i = 0u; i < count; i++) {
            let solid = solids[solid_work(touching[i])];
            let boundary = solid.velocity_mass.xyz
                + cross(solid.spin_friction.xyz, point - solid.position_shape.xyz);
            let change = contact_change(velocity, boundary, normals[i], solid.spin_friction.w);
            let middle = velocity + 0.5 * change;
            velocity += change;
            impulses[i] += change * mass;
            // Energy that the node loses, and work that the boundary does.
            let work = dot(change, boundary) * mass;
            let lost = work - dot(change, middle) * mass;
            let energy = 24u * params.counts.x;
            add_reaction(energy, lost * params.scales.w);
            add_reaction(energy + 2u, work * params.scales.w);
        }
    }
    for (var i = 0u; i < count; i++) {
        let push = -impulses[i] * params.scales.z;
        let arm = point - solids[solid_work(touching[i])].position_shape.xyz;
        let moment = cross(arm, push);
        for (var axis = 0u; axis < 3u; axis++) {
            add_reaction(16u * touching[i] + 2u * axis, push[axis]);
            add_reaction(16u * touching[i] + 6u + 2u * axis, moment[axis]);
        }
    }
    if (count > 0u) { atomicAdd(&status[CONTACTS], count); }
    if (!finite(velocity)) { fail(NONFINITE); }
    nodes[node] = vec4f(velocity, mass);
}

fn material_valid(p: Point) -> bool {
    let ratio = p.affine[0].w;
    let s = columns(p.strain);
    return finite(p.velocity_rest.xyz) && ratio >= 0.2 && ratio <= 5.0
        && s[0][0] > 0.0 && s[0][0] * s[1][1] - s[0][1] * s[1][0] > 0.0
        && determinant(s) > 0.0 && determinant(s) <= 3.4e38
        && stencil_of(p.position_mass.xyz).inside;
}

@compute @workgroup_size(64)
fn material_to_points(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.size.w || !live()) { return; }
    var p = points[id.x];
    let dt = params.acceleration_dt.w;
    let spacing = params.origin_spacing.w;
    let stencil = stencil_of(p.position_mass.xyz);
    var velocity = vec3f(0.0);
    var affine = mat3x3f();
    for (var i = 0u; i < 27u; i++) {
        let k = vec3u(i % 3u, (i / 3u) % 3u, i / 9u);
        let node = stencil_node(stencil, k);
        let weight = stencil.weights[k.x].x * stencil.weights[k.y].y * stencil.weights[k.z].z;
        let part = nodes[node].xyz * weight;
        let delta = node_position(node) - p.position_mass.xyz;
        velocity += part;
        affine += mat3x3f(part * delta.x, part * delta.y, part * delta.z);
    }
    affine *= 4.0 / (spacing * spacing);
    let growth = ONE + affine * dt;
    let swell = determinant(growth);
    let ratio = p.affine[0].w * swell;
    if (!(swell > 0.0) || !(ratio > 0.0)) {
        fail(STABILITY);
        return;
    }
    let relaxation = faded(dt * p.strain[0].w);
    var strain = growth * columns(p.strain) * transpose(growth);
    strain = strain * (1.0 - relaxation) + ONE * (relaxation * pow(ratio, 2.0 / 3.0));
    // Rounding must not build up a skew part.
    strain = (strain + transpose(strain)) * 0.5;
    let shift = velocity * dt;
    if (!(length(shift) <= 0.25 * spacing)) { fail(STABILITY); }
    let decay = params.limits.x;
    p.position_mass += vec4f(shift, 0.0);
    p.velocity_rest = vec4f(velocity * decay, p.velocity_rest.w);
    p.affine[0] = vec4f(affine[0] * decay, ratio);
    p.affine[1] = vec4f(affine[1] * decay, p.affine[1].w);
    p.affine[2] = vec4f(affine[2] * decay, p.affine[2].w);
    p.strain[0] = vec4f(strain[0], p.strain[0].w);
    p.strain[1] = vec4f(strain[1], 0.0);
    p.strain[2] = vec4f(strain[2], 0.0);
    if (!material_valid(p)) { fail(STABILITY); }
    points[work(id.x)] = p;
}

@compute @workgroup_size(64)
fn material_commit(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x < params.size.w) { points[id.x] = points[work(id.x)]; }
    if (id.x < params.counts.x) {
        solids[id.x] = solids[solid_work(id.x)];
        for (var i = 0u; i < 6u; i++) {
            let at = 16u * params.counts.x + 8u * id.x + i;
            let sum = bitcast<f32>(atomicLoad(&reactions[at]))
                + read_reaction(16u * id.x + 2u * i) / params.scales.z;
            atomicStore(&reactions[at], bitcast<u32>(sum));
        }
    }
}
@compute @workgroup_size(1)
fn material_accept() {
    if (live()) { atomicAdd(&status[COMPLETED], 1u); }
}
