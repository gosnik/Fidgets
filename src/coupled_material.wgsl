// Frictional contact of the material grid with bodies and grains, after
// mpm_boundaries.glsl. All contacts respond at once. Each sees its endpoints
// split into one part per contact, so that together they conserve momentum and
// never add energy, however crowded a body is.

const FIXED = 0u;
const BODY = 1u;
const GRAIN = 2u;

fn body_sums(body: u32) -> u32 { return 8u * params.sizes.w + 16u * body; }
fn grain_material_sums(grain: u32) -> u32 { return 8u * params.sizes.w + 16u * (params.counts.x + grain); }

fn grid_position(node: u32) -> vec3f {
    let size = params.grid_size.xyz;
    let index = vec3u(node % size.x, (node / size.x) % size.y, node / (size.x * size.y));
    return params.grid.xyz + vec3f(index) * params.grid.w;
}

fn near_grid(distance: f32) -> bool {
    if (distance < -2.0 * params.grid.w) { fail(STABILITY); }
    return distance <= 0.5 * params.grid.w;
}

fn add_material_contact(contact: MaterialContact, partner_sums: u32) {
    let at = atomicAdd(&report[MATERIAL_CONTACTS], 1u);
    if (at >= params.grid_size.w) {
        fail(SEARCH);
        return;
    }
    material_contacts[at] = contact;
    atomicAdd(&material_sums[8u * contact.ids.x + 6u], 1u);
    if (contact.ids.z != FIXED) { atomicAdd(&material_sums[partner_sums + 12u], 1u); }
}

@compute @workgroup_size(64)
fn material_clear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < arrayLength(&material_sums)) { atomicStore(&material_sums[id.x], 0u); }
}

// Behind the sums: how many solids come near the grid, and their indices.
fn near_solids() -> u32 { return grain_material_sums(params.sizes.z); }

@compute @workgroup_size(64)
fn material_near_solids(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let solid = solids[params.counts.y + id.x];
    if (!allowed(solid.filter_bits.xyz, vec3u(1u, NONE, 0u))) { return; }
    let center = solid.position_shape.xyz;
    let far = params.grid.xyz + vec3f(params.grid_size.xyz - 1u) * params.grid.w;
    let offset = center - clamp(center, params.grid.xyz, far);
    let reach = solid.half_radius.w + params.grid.w;
    if (dot(offset, offset) > reach * reach) { return; }
    atomicStore(&material_sums[near_solids() + 1u + atomicAdd(&material_sums[near_solids()], 1u)], id.x);
}

@compute @workgroup_size(64)
fn material_find_solids(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.sizes.w || !live()) { return; }
    let mass = grid_nodes[id.x].w;
    if (mass <= 0.0) { return; }
    let point = grid_position(id.x);
    let near = atomicLoad(&material_sums[near_solids()]);
    for (var place = 0u; place < near; place++) {
        let i = atomicLoad(&material_sums[near_solids() + 1u + place]);
        let solid = solids[params.counts.y + i];
        let offset = point - solid.position_shape.xyz;
        let reach = solid.half_radius.w + 0.5 * params.grid.w;
        if (dot(offset, offset) > reach * reach) { continue; }
        let surface = surface_of(solid, point);
        if (!near_grid(surface.distance)) { continue; }
        var contact: MaterialContact;
        contact.point_friction = vec4f(point, solid.spin_friction.w);
        contact.normal_mass = vec4f(surface.normal, mass);
        let index = scene[5u * i + 4u].w;
        contact.ids = vec4u(id.x, index, FIXED, 0u);
        if (index != NONE) {
            let body = moved(bodies[index]);
            contact.center = vec4f(body.position.xyz, body.velocity.w);
            if (body.velocity.w > 0.0) { contact.ids.z = BODY; }
        }
        add_material_contact(contact, body_sums(index));
    }
}

@compute @workgroup_size(64)
fn material_find_grains(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.sizes.z || !live()) { return; }
    let grain = grain_records[id.x];
    let bits = vec3u(grain.category, grain.mask, bitcast<u32>(grain.group));
    if (grain.generation == 0u || !allowed(bits, vec3u(1u, NONE, 0u))) { return; }
    let center = grain_states[params.sizes.z + id.x].position.xyz;
    let spacing = params.grid.w;
    let local = (center - params.grid.xyz) / spacing;
    let reach = grain.radius / spacing + 0.5;
    let size = vec3i(params.grid_size.xyz);
    let low = max(vec3i(ceil(local - reach)), vec3i(0));
    let high = min(vec3i(floor(local + reach)), size - 1);
    for (var z = low.z; z <= high.z; z++) {
        for (var y = low.y; y <= high.y; y++) {
            for (var x = low.x; x <= high.x; x++) {
                let node = u32((z * size.y + y) * size.x + x);
                let mass = grid_nodes[node].w;
                if (mass <= 0.0) { continue; }
                let point = grid_position(node);
                let delta = point - center;
                let radius = length(delta);
                if (!near_grid(radius - grain.radius)) { continue; }
                var normal = vec3f(0.0, 0.0, 1.0);
                if (radius > 1.0e-8) { normal = delta / radius; }
                add_material_contact(MaterialContact(vec4f(point, grain.friction), vec4f(normal, mass),
                    vec4f(center, 1.0 / grain.mass), vec4f(0.0, 0.0, 0.0, 1.0 / grain.inertia),
                    vec4u(node, id.x, GRAIN, 0u)), grain_material_sums(id.x));
            }
        }
    }
}

@compute @workgroup_size(1)
fn material_dispatch() {
    let count = min(atomicLoad(&report[MATERIAL_CONTACTS]), params.grid_size.w);
    dispatches[2] = vec4u((count + 63u) / 64u, 1u, 1u, count);
}

fn add_material(at: u32, value: vec3f) {
    // Waiting for each carry before the next sum would take much longer.
    var low: vec3u;
    var high: vec3u;
    var before: vec3u;
    for (var axis = 0u; axis < 3u; axis++) {
        let split = fixed_split(value[axis] * params.scales.x);
        if (split.z == 0u) { atomicOr(&report[FAULT], NONFINITE); }
        low[axis] = split.x;
        high[axis] = split.y;
        before[axis] = atomicAdd(&material_sums[at + 2u * axis], split.x);
    }
    let carry = vec3u(before > vec3u(0xffffffffu) - low);
    for (var axis = 0u; axis < 3u; axis++) { atomicAdd(&material_sums[at + 2u * axis + 1u], high[axis] + carry[axis]); }
}
fn take_material(at: u32) -> vec3f {
    var value: vec3f;
    for (var axis = 0u; axis < 3u; axis++) {
        let word = at + 2u * axis;
        value[axis] = fixed_value(vec2u(atomicLoad(&material_sums[word]), atomicLoad(&material_sums[word + 1u])));
        atomicStore(&material_sums[word], 0u);
        atomicStore(&material_sums[word + 1u], 0u);
    }
    return value / params.scales.x;
}

// Change of the relative velocity by an impulse per mass of the node.
fn material_response(impulse: vec3f, inverse_mass: f32, body: Body, arm: vec3f, mass: f32) -> vec3f {
    var change = impulse * inverse_mass;
    if (mass > 0.0) { change += cross(inverse_inertia(body, cross(arm, impulse * mass)), arm); }
    return change;
}

@compute @workgroup_size(64)
fn material_exchange(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= atomicLoad(&report[MATERIAL_CONTACTS]) || id.x >= params.grid_size.w) { return; }
    let contact = material_contacts[id.x];
    let node = contact.ids.x;
    let kind = contact.ids.z;
    let mass = contact.normal_mass.w;
    let normal = contact.normal_mass.xyz;
    let friction = contact.point_friction.w;
    let arm = contact.point_friction.xyz - contact.center.xyz;
    let fall = params.gravity_dt.xyz * params.gravity_dt.w;
    // The partner, with the part of its inertia that belongs to this contact.
    var body: Body;
    body.rotation = vec4f(0.0, 0.0, 0.0, 1.0);
    var sums = 0u;
    var parts = 0.0;
    if (kind == GRAIN) {
        let grain = grain_states[params.sizes.z + contact.ids.y];
        sums = grain_material_sums(contact.ids.y);
        parts = f32(atomicLoad(&material_sums[sums + 12u]));
        body.velocity = vec4f(grain.velocity.xyz + fall, 0.0);
        body.spin = grain.spin;
        body.inertia = vec4f(vec3f(1.0 / (contact.impulse.w * parts)), 0.0);
    } else if (contact.ids.y != NONE) {
        body = bodies[contact.ids.y];
        if (kind == BODY) {
            sums = body_sums(contact.ids.y);
            parts = f32(atomicLoad(&material_sums[sums + 12u]));
            body.velocity += vec4f(fall + body.force.xyz * (body.velocity.w * params.gravity_dt.w), 0.0);
            body.inertia /= parts;
        } else if (body.spin.w != KINEMATIC) {
            body.velocity = vec4f(0.0);
            body.spin = vec4f(0.0);
        }
    }
    let moving = select(0.0, mass, kind != FIXED);
    let inverse = f32(atomicLoad(&material_sums[8u * node + 6u])) + moving * contact.center.w * parts;
    let relative = grid_nodes[node].xyz - body.velocity.xyz - cross(body.spin.xyz, arm);
    let closing = dot(relative, normal);
    if (closing >= 0.0) { return; }
    let normal_mass = dot(normal, material_response(normal, inverse, body, arm, moving));
    let push = -closing / normal_mass;
    var impulse = normal * push;
    let sliding = relative + material_response(impulse, inverse, body, arm, moving);
    let along = sliding - normal * dot(sliding, normal);
    let slip = length(along);
    if (slip > 0.0 && friction > 0.0) {
        let direction = along / slip;
        let resistance = dot(direction, material_response(direction, inverse, body, arm, moving));
        impulse -= direction * min(friction * push, slip / resistance);
        // Friction may close the contact again through the partner's rotation.
        let left = relative + material_response(impulse, inverse, body, arm, moving);
        impulse += normal * max(-dot(left, normal) / normal_mass, 0.0);
    }
    impulse *= mass;
    if (!finite(impulse)) {
        fail(NONFINITE);
        return;
    }
    material_contacts[id.x].impulse += vec4f(impulse, 0.0);
    add_material(8u * node, impulse);
    if (kind != FIXED) {
        add_material(sums, -impulse);
        add_material(sums + 6u, -cross(arm, impulse));
    }
}

fn apply_to_node(node: u32) {
    if (atomicLoad(&material_sums[8u * node + 6u]) == 0u) { return; }
    grid_nodes[node] += vec4f(take_material(8u * node) / grid_nodes[node].w, 0.0);
}
fn apply_to_body(index: u32) {
    let at = body_sums(index);
    if (atomicLoad(&material_sums[at + 12u]) == 0u) { return; }
    let body = bodies[index];
    bodies[index].velocity += vec4f(take_material(at) * body.velocity.w, 0.0);
    bodies[index].spin += vec4f(inverse_inertia(body, take_material(at + 6u)), 0.0);
}
fn apply_to_grain(slot: u32) {
    let at = grain_material_sums(slot);
    if (atomicLoad(&material_sums[at + 12u]) == 0u) { return; }
    let state = params.sizes.z + slot;
    grain_states[state].velocity += vec4f(take_material(at) / grain_records[slot].mass, 0.0);
    grain_states[state].spin += vec4f(take_material(at + 6u) / grain_records[slot].inertia, 0.0);
}

// Nodes, bodies and grains take what the contacts gave them.
@compute @workgroup_size(64)
fn material_apply(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.sizes.w) { apply_to_node(id.x); }
    if (id.x < params.counts.x) { apply_to_body(id.x); }
    if (id.x < params.sizes.z) { apply_to_grain(id.x); }
}
