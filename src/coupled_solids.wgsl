// Exchange with the grains, and the common decision about a step.

@compute @workgroup_size(64)
fn couple_begin(@builtin(global_invocation_id) id: vec3u) {
    // The counts of a refused step stay.
    if (id.x == 0u && live()) { for (var i = TRIAL_RESIDUAL; i <= MATERIAL_CONTACTS; i++) { atomicStore(&report[i], 0u); } }
    if (id.x < params.counts.x) { backup[id.x] = bodies[id.x]; }
}

fn solid_at(shape: Shape, body: Body) -> Solid {
    let offset = rotate(body.rotation, shape.center);
    var solid: Solid;
    solid.position_shape = vec4f(body.position.xyz + offset, shape.kind);
    solid.half_radius = shape.half_radius;
    solid.rotation = times(body.rotation, shape.rotation);
    solid.spin_friction = vec4f(body.spin.xyz, shape.friction);
    solid.velocity_mass = vec4f(body.velocity.xyz + cross(body.spin.xyz, offset), body.velocity.w);
    if (body.velocity.w > 0.0) {
        let inverse = 1.0 / body.inertia.xyz;
        let largest = max(inverse.x, max(inverse.y, inverse.z));
        solid.inertia = vec4f(inverse, largest);
        if (any(offset != vec3f(0.0))) {
            // Bounds the response about the center of the body.
            solid.velocity_mass.w += 2.0 * dot(offset, offset) * largest;
            solid.inertia.w = 2.0 * largest;
        }
    } else if (body.spin.w != KINEMATIC) {
        solid.velocity_mass = vec4f(0.0);
        solid.spin_friction = vec4f(0.0, 0.0, 0.0, shape.friction);
    }
    solid.filter_bits = vec4u(shape.bits, 1u);
    return solid;
}

fn world_body() -> Body {
    var body: Body;
    body.rotation = vec4f(0.0, 0.0, 0.0, 1.0);
    return body;
}

@compute @workgroup_size(64)
fn couple_solids(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let shape = shape_of(id.x);
    var body = world_body();
    if (shape.body != NONE) { body = moved(bodies[shape.body]); }
    solids[params.counts.y + id.x] = solid_at(shape, body);
}

// Where the step leaves the solids. The velocity tells how far they went.
@compute @workgroup_size(64)
fn couple_moved_solids(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let shape = shape_of(id.x);
    if (shape.body == NONE) { return; }
    let body = candidates[shape.body];
    var solid = solid_at(shape, body);
    solid.spin_friction = vec4f(0.0, 0.0, 0.0, shape.friction);
    solid.velocity_mass = vec4f(0.0, 0.0, 0.0, solid.velocity_mass.w);
    if (body.velocity.w > 0.0) {
        let shift = body.position.xyz - bodies[shape.body].position.xyz;
        solid.velocity_mass = vec4f(shift / params.gravity_dt.w, solid.velocity_mass.w);
    }
    solids[params.counts.y + id.x] = solid;
}

fn write_triangle(index: u32, corners: array<vec4f, 3>, velocities: array<vec3f, 3>) {
    let nodes = scene[params.lanes.x + index];
    let at = 2u * params.counts.y + index;
    let filter_bits = surface_filter(index);
    solids[at] = Solid(corners[0], corners[1], corners[2],
        vec4f(velocities[0], bitcast<f32>(nodes.x)), vec4f(velocities[1], bitcast<f32>(nodes.y)),
        vec4f(velocities[2], bitcast<f32>(nodes.z)),
        vec4u(filter_bits.xyz, bitcast<u32>(surface_friction(filter_bits))));
}

@compute @workgroup_size(64)
fn couple_triangles(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.z) { return; }
    let nodes = scene[params.lanes.x + id.x].xyz;
    var corners: array<vec4f, 3>;
    var velocities: array<vec3f, 3>;
    for (var k = 0u; k < 3u; k++) {
        let node = soft_accepted[nodes[k]];
        corners[k] = node.position_mass;
        velocities[k] = node.velocity.xyz;
        if (!(length(node.velocity.xyz) * params.gravity_dt.w <= params.limits.y)) { fail(STABILITY); }
    }
    write_triangle(id.x, corners, velocities);
}

@compute @workgroup_size(64)
fn couple_moved_triangles(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.z) { return; }
    let nodes = scene[params.lanes.x + id.x].xyz;
    var corners: array<vec4f, 3>;
    for (var k = 0u; k < 3u; k++) {
        corners[k] = soft_work[nodes[k]].position;
        let shift = corners[k].xyz - soft_accepted[nodes[k]].position_mass.xyz;
        if (!(length(shift) <= params.limits.y)) { fail(STABILITY); }
    }
    write_triangle(id.x, corners, array<vec3f, 3>());
}

fn grain_sum(at: u32) -> f32 {
    return fixed_value(vec2u(atomicLoad(&grain_sums[at]), atomicLoad(&grain_sums[at + 1u])));
}
fn grain_vector(at: u32) -> vec3f {
    return vec3f(grain_sum(at), grain_sum(at + 2u), grain_sum(at + 4u)) / params.limits.z;
}
fn check_stability(stiffness: f32, damping: f32) {
    if (!(sqrt(2.0 * stiffness) <= params.limits.x && 2.0 * damping <= params.limits.x)) {
        fail(STABILITY);
    }
}

// What the grains do to a body.
@compute @workgroup_size(64)
fn couple_kick_bodies(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || !live()) { return; }
    var body = bodies[id.x];
    if (body.velocity.w == 0.0) { return; }
    var impulse = vec3f(0.0);
    var moment = vec3f(0.0);
    var stiffness = 0.0;
    var damping = 0.0;
    for (var i = scene[params.lanes.z + id.x].x; i < scene[params.lanes.z + id.x + 1u].x; i++) {
        let part = grain_vector(16u * i);
        impulse += part;
        moment += grain_vector(16u * i + 6u)
            + cross(rotate(body.rotation, bitcast<vec3f>(scene[5u * i].xyz)), part);
        stiffness += grain_sum(16u * i + 12u);
        damping += grain_sum(16u * i + 14u);
    }
    check_stability(stiffness, damping);
    body.velocity += vec4f(impulse * body.velocity.w, 0.0);
    body.spin += vec4f(inverse_inertia(body, moment), 0.0);
    bodies[id.x] = body;
}

// The same for the predicted nodes of the soft body.
@compute @workgroup_size(64)
fn couple_kick_nodes(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.w || !live()) { return; }
    let mass = soft_work[id.x].position.w;
    if (mass == 0.0) { return; }
    let at = 24u * params.counts.y + 2u + 10u * id.x;
    check_stability(grain_sum(at + 6u), grain_sum(at + 8u));
    let change = grain_vector(at) * mass;
    let shift = vec4f(change * params.gravity_dt.w, 0.0);
    soft_work[id.x].position += shift;
    soft_work[id.x].predicted += shift;
    soft_work[id.x].inertial += vec4f(change, 0.0);
}

// One fault rejects the step in every world.
@compute @workgroup_size(1)
fn couple_gate() {
    if (atomicLoad(&report[FROZEN]) != 0u) { return; }
    var fault = atomicLoad(&report[FAULT]) | atomicLoad(&grain_status[FAULT]) | atomicLoad(&material_status[FAULT]);
    if (atomicLoad(&rigid_status[FAULT]) != 0u || atomicLoad(&soft_status[FAULT]) != 0u) { fault |= NONFINITE; }
    let residual = atomicLoad(&report[TRIAL_RESIDUAL]);
    if (params.limits.w > 0.0 && bitcast<f32>(residual) > params.limits.w) { fault |= INTERFACE; }
    if (fault != 0u) {
        atomicStore(&report[FROZEN], 1u);
        atomicStore(&report[FAULT], fault);
        atomicStore(&rigid_status[FAULT], 1u);
        atomicStore(&soft_status[FAULT], 1u);
        atomicStore(&grain_status[FAULT], fault);
        atomicStore(&material_status[FAULT], fault);
        return;
    }
    atomicAdd(&report[COMPLETED], 1u);
    atomicStore(&report[RESIDUAL], residual);
    atomicStore(&report[UPDATE], atomicLoad(&report[TRIAL_UPDATE]));
}

@compute @workgroup_size(64)
fn couple_restore(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.counts.x && !live()) { bodies[id.x] = backup[id.x]; }
}

// Three lanes per impulse of the host: vector, where and body, moment. A flag
// behind the moment spares frozen worlds.
@compute @workgroup_size(1)
fn couple_impulses() {
    for (var i = 0u; i < arrayLength(&impulses); i += 3u) {
        if (impulses[i + 2u].w != 0.0 && !live()) { continue; }
        let place = impulses[i + 1u];
        let index = bitcast<u32>(place.w);
        var body = bodies[index];
        var arm = place.xyz;
        // A flag marks a point of the body.
        if (impulses[i].w != 0.0) { arm = rotate(body.rotation, arm); } else { arm -= body.position.xyz; }
        body.velocity += vec4f(impulses[i].xyz * body.velocity.w, 0.0);
        body.spin += vec4f(inverse_inertia(body, cross(arm, impulses[i].xyz) + impulses[i + 2u].xyz), 0.0);
        bodies[index] = body;
    }
}
