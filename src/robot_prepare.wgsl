// Capture the inertial targets and initialize all witnesses in each manifold.
const CONTACT_MARGIN: f32 = 0.002;
const CONTACT_WARM_START: f32 = 0.75;

fn contact_inverse_mass(body: Body, arm: vec3<f32>, axis: vec3<f32>) -> f32 {
    let inverse_mass = body.linear_velocity_inv_mass.w;
    if (inverse_mass == 0.0) { return 0.0; }
    let angular_axis = cross(arm, axis);
    let angular_response = apply_inverse_inertia(body.orientation, body.principal_inertia.xyz, angular_axis);
    return inverse_mass + dot(angular_axis, angular_response);
}

fn robot_bounding_radius(shape: RobotGeometry) -> f32 {
    if (shape.kind == 0u || shape.kind == 4u) { return shape.radius + select(0.0, shape.half_length, shape.kind == 0u); }
    return length(shape.extents);
}

fn motion_reach(body: Body, shape: RobotGeometry) -> f32 {
    if (!moving_body(body)) { return 0.0; }
    let arm = length(shape.center - body.position_radius.xyz) + robot_bounding_radius(shape);
    return params.dt * (length(body.linear_velocity_inv_mass.xyz) + arm * length(body.angular_velocity.xyz));
}

fn empty_contact(pair: vec2<u32>, point: u32) -> RobotContactRecord {
    return RobotContactRecord(vec4<u32>(pair, 0u, point), vec4<f32>(0.0), vec4<f32>(0.0),
        vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
        vec4<u32>(0u), vec4<f32>(0.0, 0.0, CONTACT_UNCAPPED, 0.0));
}

fn matching_contact(contact: RobotContactRecord, first: u32, used: u32) -> u32 {
    let normal = contact.normal_force.xyz;
    var nearest = ROBOT_MANIFOLD_CAPACITY;
    var distance_squared = 2.0 * 0.03 * 0.03;
    for (var i = 0u; i < ROBOT_MANIFOLD_CAPACITY; i += 1u) {
        if ((used & (1u << i)) != 0u) { continue; }
        let history = robot_observations[first + i];
        if (history.ids.z == 0u || any(contact.terrain.xy != history.terrain.xy) ||
            dot(normal, history.normal_force.xyz) < 0.95) { continue; }
        let delta_a = contact.anchor_a.xyz - history.anchor_a.xyz;
        let delta_b = contact.anchor_b.xyz - history.anchor_b.xyz;
        let metric = dot(delta_a, delta_a) + dot(delta_b, delta_b);
        if (metric < distance_squared) { nearest = i; distance_squared = metric; }
    }
    return nearest;
}

fn warm_contact(contact: ptr<function, RobotContactRecord>, history: RobotContactRecord) {
    let normal = (*contact).normal_force.xyz;
    (*contact).normal_force.w = min(CONTACT_WARM_START * history.normal_force.w, (*contact).soil.z);
    let initial_penalty = (*contact).anchor_b.w;
    (*contact).anchor_a.w = clamp(CONTACT_WARM_START * history.anchor_a.w, initial_penalty, 8.0 * initial_penalty);
    let old_tangent = CONTACT_WARM_START * history.tangent_force.xyz;
    (*contact).tangent_force = vec4<f32>(clamp_contact_tangent(old_tangent - dot(old_tangent, normal) * normal,
        (*contact).relative_friction.w * (*contact).normal_force.w), (*contact).tangent_force.w);
}

fn prepare_ground_contact(contact: ptr<function, RobotContactRecord>, material: RobotSoilMaterial,
    non_ground: ColliderRecord, side: u32, speed: f32, history: RobotContactRecord, matched: bool) {
    if (material.id == 0u) { return; }
    let gap = (*contact).point_gap.w;
    // RNE ground uses the arithmetic material mix, then caps it before
    // adding the drag from displaced soil.
    let base_friction = min(0.5 * (material.friction + non_ground.half_friction.w), material.friction_limit);
    (*contact).relative_friction.w = base_friction;
    var offset = 0.0;
    if (material.flow.y > 0.0) {
        let rounded_radius = select(0.0, non_ground.center_radius.w, non_ground.ids.y == 0u);
        let radius = max(material.flow.z, rounded_radius);
        let soil = soil_step(gap, speed, radius, material.pressure, material.flow,
            history.soil, history.normal_force.w, matched);
        (*contact).soil = vec4<f32>(soil.depth, soil.creep, soil.capacity, soil.bulldozing);
        (*contact).relative_friction.w += soil.bulldozing;
        offset = soil.offset;
    } else if (material.restitution > 0.0 && history.normal_force.w == 0.0 &&
        speed < -0.5 && gap + speed * params.dt <= 0.0) {
        offset = material.restitution * speed * params.dt;
    }
    (*contact).terrain = vec4<u32>(material.id, side, bitcast<u32>(offset), u32(material.flow.y > 0.0));
}

// Connected bodies do not collide. A pair with a breakable joint stays among
// the candidates and starts to collide once the joint has fractured.
fn joined_bodies(a: u32, b: u32) -> bool {
    if (a == ROBOT_STATIC_BODY || b == ROBOT_STATIC_BODY) { return false; }
    let end = robot_scratch.adjacency[a + 1u];
    for (var i = robot_scratch.adjacency[a]; i < end; i += 1u) {
        let arc = robot_arc(i);
        if ((arc.x & ROBOT_JOINT_ARC) == 0u) { break; }
        if (arc.y == b && robot_scratch.constraint_history[arc.x & ~ROBOT_JOINT_ARC].flags.y == 0u) { return true; }
    }
    return false;
}

@compute @workgroup_size(64)
fn robot_prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    if (id.x < params.body_count) { robot_scratch.targets[id.x] = candidates[id.x]; }
    let first = id.x * ROBOT_MANIFOLD_CAPACITY;
    if (first >= arrayLength(&robot_contacts)) { return; }
    let was_active = robot_contacts[first].ids.z != 0u;
    let pair = robot_contacts[first].ids.xy;
    var active_count = 0u;
    var last_was_active = true;
    if (pair.x != ROBOT_STATIC_BODY) {
        let ca = robot_colliders[pair.x + 1u];
        let cb = robot_colliders[pair.y + 1u];
        if (!accepts_pair(ca, cb)) { return; }
        if (EXTENDED_WORLD && joined_bodies(ca.ids.x, cb.ids.x)) { return; }
        let a = robot_body(ca.ids.x, false);
        let b = robot_body(cb.ids.x, false);
        if (EXTENDED_WORLD && was_active && sleeping_pair(a, b)) { return; }
        if (a.linear_velocity_inv_mass.w + b.linear_velocity_inv_mass.w > 0.0) {
            var manifold = pair_geometry(ca, cb, a, b);
            let free_a = robot_body(ca.ids.x, true);
            let free_b = robot_body(cb.ids.x, true);
            let friction = sqrt(ca.half_friction.w * cb.half_friction.w);
            var used = 0u;
            for (var i = 0u; i < manifold.count; i += 1u) {
                let geometry = manifold.samples[i];
                let normal = geometry.normal;
                let ra = geometry.point - normal * (0.5 * geometry.gap) - a.position_radius.xyz;
                let rb = geometry.point + normal * (0.5 * geometry.gap) - b.position_radius.xyz;
                let speed = dot(point_speed(free_b, rb) - point_speed(free_a, ra), normal);
                if (!finite_scalar(geometry.gap) || !finite3(geometry.point) || !finite_scalar(speed) ||
                    !finite3(normal) || abs(dot(normal, normal) - 1.0) > 0.002) {
                    atomicStore(&status.fault, 1u);
                    return;
                }
                if (geometry.gap + min(0.0, speed * params.dt) > CONTACT_MARGIN) { continue; }
                let inv_mass = contact_inverse_mass(a, ra, normal) + contact_inverse_mass(b, rb, normal);
                if (!finite_scalar(inv_mass) || inv_mass <= 0.0) {
                    atomicStore(&status.fault, 1u);
                    return;
                }
                let penalty = 0.5 / (inv_mass * params.dt * params.dt);
                var contact = empty_contact(pair, active_count);
                contact.ids.z = 1u;
                contact.point_gap = vec4<f32>(geometry.point, geometry.gap);
                contact.normal_force = vec4<f32>(normal, 0.0);
                contact.relative_friction.w = friction;
                // The tangent-force scalar is otherwise unused; retain the generated
                // separation while point_gap is later updated with solved geometry.
                contact.tangent_force.w = geometry.gap;
                contact.anchor_a = vec4<f32>(transpose(rotation_matrix(a.orientation)) * ra, penalty);
                contact.anchor_b = vec4<f32>(transpose(rotation_matrix(b.orientation)) * rb, penalty);
                let material_a = robot_soil_material(ca, geometry.point + 0.5 * geometry.gap * normal);
                let material_b = robot_soil_material(cb, geometry.point - 0.5 * geometry.gap * normal);
                let terrain_a = material_a.id != 0u && material_b.id == 0u;
                let terrain_b = material_b.id != 0u && material_a.id == 0u;
                if (terrain_a) { contact.terrain = vec4<u32>(material_a.id, 0u, 0u, 0u); }
                if (terrain_b) { contact.terrain = vec4<u32>(material_b.id, 1u, 0u, 0u); }
                var nearest = ROBOT_MANIFOLD_CAPACITY;
                var history = empty_contact(pair, 0u);
                if (geometry.gap <= CONTACT_MARGIN) {
                    nearest = matching_contact(contact, first, used);
                    if (nearest != ROBOT_MANIFOLD_CAPACITY) {
                        history = robot_observations[first + nearest];
                        used |= 1u << nearest;
                    }
                }
                if (terrain_a) { prepare_ground_contact(&contact, material_a, cb, 0u, speed, history, nearest < ROBOT_MANIFOLD_CAPACITY); }
                if (terrain_b) { prepare_ground_contact(&contact, material_b, ca, 1u, speed, history, nearest < ROBOT_MANIFOLD_CAPACITY); }
                if (!finite4(contact.soil) || !finite_scalar(contact.relative_friction.w)) {
                    atomicStore(&status.fault, 1u);
                    return;
                }
                if (nearest < ROBOT_MANIFOLD_CAPACITY &&
                    geometry.gap + bitcast<f32>(contact.terrain.z) <= CONTACT_MARGIN) {
                    warm_contact(&contact, history);
                }
                last_was_active = robot_contacts[first + active_count].ids.z != 0u;
                robot_contacts[first + active_count] = contact;
                active_count += 1u;
            }
            // A contact with a fixed body adds no edge between colored
            // vertices. Its manifold can change without invalidating colors.
            if (a.linear_velocity_inv_mass.w > 0.0 && b.linear_velocity_inv_mass.w > 0.0 &&
                was_active != (active_count != 0u)) {
                atomicStore(&robot_scratch.schedule.dirty, 1u);
            }
        }
    }
    // Active samples occupy a contiguous prefix. The old flag of the
    // last emitted slot detects growth; the first unused old slot detects
    // shrinkage. Matching cardinality keeps the cached slot order valid.
    if (!last_was_active || (active_count < ROBOT_MANIFOLD_CAPACITY &&
        robot_contacts[first + active_count].ids.z != 0u)) {
        atomicStore(&robot_scratch.schedule.work_dirty, 1u);
    }
    // The next prepare overwrites the complete record if a slot is reused.
    // The unused tail is already inactive after the first inactive slot.
    for (var i = active_count; i < ROBOT_MANIFOLD_CAPACITY; i += 1u) {
        if (robot_contacts[first + i].ids.z == 0u) { break; }
        robot_contacts[first + i].ids.z = 0u;
    }
}
