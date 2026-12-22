// Contact rows, joint staging and velocity recovery shared by every solver path.
@group(1) @binding(1) var<storage, read> robot_joints: array<JointRecord>;

fn contact_normal_gap(contact: RobotContactRecord, raw_gap: f32) -> f32 {
    return raw_gap + bitcast<f32>(contact.terrain.z);
}

fn contact_force(contact: RobotContactRecord, separation: vec3<f32>) -> vec4<f32> {
    let normal = contact.normal_force.xyz;
    let gap = dot(normal, separation);
    var magnitude = max(0.0, contact.normal_force.w - contact.anchor_a.w * contact_normal_gap(contact, gap));
    if (contact.soil.z < CONTACT_UNCAPPED) { magnitude = min(magnitude, contact.soil.z); }
    let tangent = separation - normal * gap;
    let friction_force = clamp_contact_tangent(contact.tangent_force.xyz + contact.anchor_a.w * tangent,
        magnitude * contact.relative_friction.w);
    return vec4<f32>(friction_force, magnitude);
}

struct ContactRow {
    linear_force: vec4<f32>,
    angular_penalty: vec4<f32>,
}
struct ContactRows {
    normal: ContactRow,
    tangent: ContactRow,
    bitangent: ContactRow,
    count: u32,
}

fn contact_row(sign: f32, arm: vec3<f32>, axis: vec3<f32>, force: f32, penalty: f32) -> ContactRow {
    return ContactRow(vec4<f32>(sign * axis, force), vec4<f32>(sign * cross(arm, axis), penalty));
}

fn add_contact_row(block: ptr<function, RobotBlock>, row: ContactRow) {
    robot_add_row(block, row.linear_force.xyz, row.angular_penalty.xyz, row.linear_force.w, row.angular_penalty.w);
}

fn add_contact_rows(block: ptr<function, RobotBlock>, rows: ContactRows) {
    if (rows.count > 0u) { add_contact_row(block, rows.normal); }
    if (rows.count == 3u) {
        add_contact_row(block, rows.tangent);
        add_contact_row(block, rows.bitangent);
    }
}

fn solve_contact_body(id: u32) -> Body {
    if (id == ROBOT_STATIC_BODY) { return robot_body(id, false); }
    return solve_candidate(id);
}

fn evaluate_contact(contact: RobotContactRecord, is_b: bool) -> ContactRows {
    return evaluate_contact_between(contact, robot_colliders[contact.ids.x + 1u].ids.x,
        robot_colliders[contact.ids.y + 1u].ids.x, is_b);
}

fn evaluate_contact_between(contact: RobotContactRecord, a_id: u32, b_id: u32, is_b: bool) -> ContactRows {
    var rows: ContactRows;
    let a = solve_contact_body(a_id);
    let b = solve_contact_body(b_id);
    let geometry = rotated_contact_geometry(contact, a, b,
        solve_rotation(a_id, a.orientation), solve_rotation(b_id, b.orientation));
    let force = contact_force(contact, geometry.difference);
    if (force.w <= 0.0) { return rows; }
    let normal = contact.normal_force.xyz;
    let sign = select(-1.0, 1.0, is_b);
    let arm = select(geometry.arm_a, geometry.arm_b, is_b);
    // At the bearing limit the force is constant with respect to the body
    // proposal. The normal row must allow the load to sink into the soil.
    let normal_penalty = select(contact.anchor_a.w, 0.0,
        contact.soil.z < CONTACT_UNCAPPED && force.w >= contact.soil.z);
    rows.normal = contact_row(sign, arm, normal, -force.w, normal_penalty);
    rows.count = 1u;
    if (contact.relative_friction.w > 0.0) {
        let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(normal.x) > 0.75);
        let tangent = normalize(cross(normal, helper));
        let bitangent = cross(normal, tangent);
        rows.tangent = contact_row(sign, arm, tangent, dot(force.xyz, tangent), contact.anchor_a.w);
        rows.bitangent = contact_row(sign, arm, bitangent, dot(force.xyz, bitangent), contact.anchor_a.w);
        rows.count = 3u;
    }
    return rows;
}

fn update_contact(index: u32) {
    var contact = robot_contacts[index];
    if (contact.ids.z == 0u) { return; }
    let a_id = robot_colliders[contact.ids.x + 1u].ids.x;
    let b_id = robot_colliders[contact.ids.y + 1u].ids.x;
    let a = solve_contact_body(a_id);
    let b = solve_contact_body(b_id);
    if (EXTENDED_WORLD && sleeping_pair(a, b)) { return; }
    let geometry = rotated_contact_geometry(contact, a, b,
        solve_rotation(a_id, a.orientation), solve_rotation(b_id, b.orientation));
    let force = contact_force(contact, geometry.difference);
    if (!finite4(force) || force.w > CONTACT_UNCAPPED) {
        atomicStore(&status.fault, 1u);
        return;
    }
    contact.normal_force.w = force.w;
    contact.tangent_force = vec4<f32>(force.xyz, contact.tangent_force.w);
    if (contact.soil.z >= CONTACT_UNCAPPED || force.w < contact.soil.z) {
        let gap = contact_normal_gap(contact, dot(geometry.difference, contact.normal_force.xyz));
        let residual = max(0.0, -gap);
        contact.anchor_a.w = min(contact.anchor_a.w + contact.anchor_b.w * min(0.25, 50.0 * residual),
            8.0 * contact.anchor_b.w);
    }
    robot_contacts[index] = contact;
}

fn sleeping_joint(joint: JointRecord) -> bool {
    return (joint.ids.x != ROBOT_STATIC_BODY || joint.ids.y != ROBOT_STATIC_BODY) &&
        sleeping_pair(robot_body(joint.ids.x, true), robot_body(joint.ids.y, true));
}

fn stage_joint(index: u32, joint: JointRecord) {
    var initial: JointInitial;
    write_solve_joint_initial(index, initial);
    write_joint_effort(index, 0.0);
    if (joint.ids.x == ROBOT_STATIC_BODY) { return; }
    if (!robot_joint_valid(joint)) { robot_joint_fault(); return; }
    let a = bodies[joint.ids.x]; let b = bodies[joint.ids.y];
    if (!valid_body(a) || !valid_body(b)) { robot_joint_fault(); return; }
    let qa = rotation_matrix(a.orientation); let qb = rotation_matrix(b.orientation);
    let axis = qa * joint.axis_a.xyz;
    let angle = robot_joint_angle(joint, qa, qb, axis);
    let minus_a = qa * (joint.anchor_a.xyz - JOINT_HALF_SPAN * joint.axis_a.xyz);
    let minus_b = qb * (joint.anchor_b.xyz - JOINT_HALF_SPAN * joint.axis_b.xyz);
    let plus_a = qa * (joint.anchor_a.xyz + JOINT_HALF_SPAN * joint.axis_a.xyz);
    let plus_b = qb * (joint.anchor_b.xyz + JOINT_HALF_SPAN * joint.axis_b.xyz);
    initial.minus_angle = vec4<f32>((a.position_radius.xyz + minus_a) - (b.position_radius.xyz + minus_b), angle);
    initial.plus_valid = vec4<f32>((a.position_radius.xyz + plus_a) - (b.position_radius.xyz + plus_b), 1.0);
    write_solve_joint_initial(index, initial);
    write_joint_effort(index, robot_joint_feedback_effort(joint, a, b, axis, angle));
}

fn finalize_robot_body(id: u32, candidate: Body, inertial: Body) {
    var trial = candidate;
    if (trial.linear_velocity_inv_mass.w == 0.0 || trial.angular_velocity.w == BODY_ASLEEP) { return; }
    let displacement = trial.position_radius.xyz - inertial.position_radius.xyz;
    let turn = robot_primal_error(trial.orientation, inertial.orientation);
    if (!bounded3(turn, 0.5) || length(turn) > 0.5) {
        atomicStore(&status.fault, 1u);
        return;
    }
    let velocity = inertial.linear_velocity_inv_mass.xyz + displacement / params.dt;
    trial.linear_velocity_inv_mass = vec4<f32>(velocity, inertial.linear_velocity_inv_mass.w);
    if (any(turn != vec3<f32>(0.0))) {
        let moments = trial.principal_inertia.xyz;
        let momentum = apply_inertia(inertial.orientation, moments, inertial.angular_velocity.xyz + turn / params.dt);
        trial.angular_velocity = vec4<f32>(apply_inverse_inertia(trial.orientation, moments, momentum), 0.0);
    }
    if (params.gravity.w > 0.0) {
        let decay = exp(-params.gravity.w * params.dt);
        trial.linear_velocity_inv_mass *= vec4<f32>(vec3<f32>(decay), 1.0);
        trial.angular_velocity *= decay;
    }
    if (!valid_body(trial)) {
        atomicStore(&status.fault, 1u);
        return;
    }
    candidates[id] = trial;
}

// Report the witness point, gap and slip at the accepted poses.
fn observe_contact(contact: ptr<function, RobotContactRecord>) {
    let a = robot_body(robot_colliders[(*contact).ids.x + 1u].ids.x, false);
    let b = robot_body(robot_colliders[(*contact).ids.y + 1u].ids.x, false);
    let geometry = contact_geometry(*contact, a, b);
    let point_a = a.position_radius.xyz + geometry.arm_a;
    let point_b = b.position_radius.xyz + geometry.arm_b;
    var point = (point_a + point_b) * 0.5;
    if ((*contact).terrain.x != 0u) {
        point = select(point_b, point_a, (*contact).terrain.y == 1u);
    }
    let velocity = point_speed(b, geometry.arm_b) - point_speed(a, geometry.arm_a);
    (*contact).point_gap = vec4<f32>(point, dot(geometry.difference, (*contact).normal_force.xyz));
    (*contact).relative_friction = vec4<f32>(velocity, (*contact).relative_friction.w);
}
