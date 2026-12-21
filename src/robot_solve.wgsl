// Ordered AVBD body blocks and dual updates, followed by accepted state publication.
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
    var rows: ContactRows;
    let a_id = robot_colliders[contact.ids.x + 1u].ids.x;
    let b_id = robot_colliders[contact.ids.y + 1u].ids.x;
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

// One workgroup owns this small graph. A storage barrier after each color
// publishes poses before a neighboring body can assemble its block.
var<workgroup> joint_duals: array<JointMultipliers, SOLVE_JOINT_CAPACITY>;
var<workgroup> joint_feedback_efforts: array<f32, SOLVE_JOINT_CAPACITY>;
struct SolveState { colors: u32, fault: u32, work_dirty: u32, }
var<workgroup> solve_state: SolveState;

// The scratch tail holds one packed (point, endpoint) per incident active
// point. Build it once per interval, in color, body, arc and manifold order.
var<workgroup> body_start: array<u32, 256>;
var<workgroup> color_start: array<u32, 65>;
var<workgroup> color_cursor: array<u32, 64>;
var<workgroup> staged_rows: array<ContactRows, CONTACT_BATCH>;

// Contact integration is independent for every manifold point, but the
// ordinary solver revisits the entire (mostly inactive) contact allocation
// after every AVBD iteration.  Compact the active point indices once.  The
// bounded list keeps the workgroup below the portable 16 KiB
// storage limit; overflowing it deliberately takes the original full scan.
const SPARSE_CONTACT_CAPACITY: u32 = 224u;
var<workgroup> active_contact_indices: array<u32, SPARSE_CONTACT_CAPACITY>;
var<workgroup> active_contact_count: atomic<u32>;

fn build_active_contact_indices(lane: u32) {
    if (lane == 0u) {
        atomicStore(&active_contact_count, 0u);
    }
    workgroupBarrier();
    // Preparation packs each manifold's active points into a contiguous
    // prefix. Skip empty manifolds and reserve one span per active pair.
    let pair_count = arrayLength(&robot_contacts) / ROBOT_MANIFOLD_CAPACITY;
    for (var pair = lane; pair < pair_count; pair += 256u) {
        let first = pair * ROBOT_MANIFOLD_CAPACITY;
        var points = 0u;
        for (; points < ROBOT_MANIFOLD_CAPACITY; points += 1u) {
            if (robot_contacts[first + points].ids.z == 0u) { break; }
        }
        if (points == 0u) { continue; }
        let slot = atomicAdd(&active_contact_count, points);
        for (var point = 0u; point < points && slot + point < SPARSE_CONTACT_CAPACITY; point += 1u) {
            active_contact_indices[slot + point] = first + point;
        }
    }
    workgroupBarrier();
}

fn update_active_contacts(lane: u32) {
    // Preserve the pre-compaction traversal exactly when the list cannot
    // represent every active point.  In particular, never update only a
    // prefix after an overflow.
    let count = atomicLoad(&active_contact_count);
    if (count > SPARSE_CONTACT_CAPACITY) {
        for (var index = lane; index < arrayLength(&robot_contacts); index += 256u) {
            update_contact(index);
        }
        return;
    }
    for (var slot = lane; slot < count; slot += 256u) {
        update_contact(active_contact_indices[slot]);
    }
}

fn sleeping_joint(joint: JointRecord) -> bool {
    return (joint.ids.x != ROBOT_STATIC_BODY || joint.ids.y != ROBOT_STATIC_BODY) &&
        sleeping_pair(robot_body(joint.ids.x, true), robot_body(joint.ids.y, true));
}

struct BodyWork { start: u32, count: u32, joint_end: u32, }

fn stage_joint(index: u32, joint: JointRecord) {
    var initial: JointInitial;
    write_solve_joint_initial(index, initial);
    joint_feedback_efforts[index] = 0.0;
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
    joint_feedback_efforts[index] = robot_joint_feedback_effort(joint, a, b, axis, angle);
}

fn build_contact_work(lane: u32, color_id: u32, colors: u32, work_base: u32) -> BodyWork {
    var work: BodyWork;
    var end = 0u;
    if (color_id < colors) {
        work.joint_end = robot_scratch.adjacency[lane];
        end = robot_scratch.adjacency[lane + 1u];
        for (var arc = work.joint_end; arc < end; arc += 1u) {
            let id = robot_arc(arc).x;
            if ((id & ROBOT_JOINT_ARC) != 0u) {
                work.joint_end = arc + 1u;
                continue;
            }
            for (var p = 0u; p < ROBOT_MANIFOLD_CAPACITY; p += 1u) {
                if (robot_contacts[id * ROBOT_MANIFOLD_CAPACITY + p].ids.z == 0u) { break; }
                work.count += 1u;
            }
        }
    }
    body_start[lane] = work.count;
    workgroupBarrier();
    if (lane == 0u) {
        for (var body = 0u; body < params.body_count; body += 1u) {
            let c = robot_scratch.colors[body];
            if (c < colors) { color_start[c + 1u] += body_start[body]; }
        }
        for (var c = 0u; c < colors; c += 1u) {
            color_start[c + 1u] += color_start[c];
            color_cursor[c] = color_start[c];
        }
        for (var body = 0u; body < params.body_count; body += 1u) {
            let c = robot_scratch.colors[body];
            if (c < colors) {
                let count = body_start[body];
                body_start[body] = color_cursor[c];
                color_cursor[c] += count;
            }
        }
    }
    workgroupBarrier();
    work.start = body_start[lane];
    var dst = work_base + work.start;
    for (var arc = work.joint_end; arc < end; arc += 1u) {
        let first = robot_arc(arc).x * ROBOT_MANIFOLD_CAPACITY;
        let b = robot_colliders[robot_contacts[first].ids.y + 1u].ids.x;
        for (var p = 0u; p < ROBOT_MANIFOLD_CAPACITY; p += 1u) {
            if (robot_contacts[first + p].ids.z == 0u) { break; }
            robot_scratch.adjacency[dst] = ((first + p) << 1u) | u32(lane == b);
            dst += 1u;
        }
    }
    storageBarrier();
    return work;
}

@compute @workgroup_size(256u)
fn robot_solve(@builtin(local_invocation_index) lane: u32) {
    solve_schedule(lane);
    if (lane == 0u) {
        solve_state = SolveState(robot_scratch.schedule.colors, atomicLoad(&status.fault),
            atomicLoad(&robot_scratch.schedule.work_dirty));
    }
    let state = workgroupUniformLoad(&solve_state);
    if (state.fault != 0u) { return; }
    let color_count = state.colors;
    if (color_count == 0u) {
        if (CACHE_SOLVE_POSES) { commit_accepted_candidate(lane); }
        return;
    }
    if (CACHE_SOLVE_POSES && lane < params.body_count) {
        load_solve_pose(lane);
    }
    if (lane < arrayLength(&robot_joints)) {
        var initial: JointMultipliers;
        load_solve_joint(lane);
        let joint = solve_joint(lane);
        if (EXTENDED_WORLD && sleeping_joint(joint)) {
            // Keep the history of a resting joint for when it wakes.
            var rest: JointInitial;
            write_solve_joint_initial(lane, rest);
            joint_feedback_efforts[lane] = 0.0;
            robot_scratch.constraint_trial[lane] = robot_scratch.constraint_history[lane];
        } else if (EXTENDED_WORLD && joint.ids.z != CONSTRAINT_REVOLUTE) {
            stage_constraint(lane, joint);
        } else {
            if (EXTENDED_WORLD) { initial = warm_revolute(lane); }
            stage_joint(lane, joint);
        }
        joint_duals[lane] = initial;
    }
    storageBarrier();
    workgroupBarrier();
    var color_id = ROBOT_STATIC_BODY;
    if (lane < params.body_count) { color_id = robot_scratch.colors[lane]; }
    let work_base = ROBOT_ADJACENCY_FIRST_ARC + 2u * robot_scratch.adjacency[256u];
    var work: BodyWork;
    if (state.work_dirty != 0u) {
        work = build_contact_work(lane, color_id, color_count, work_base);
        if (color_id < color_count) {
            robot_scratch.contact_work[lane] = vec4<u32>(work.start, work.count, work.joint_end, 0u);
        }
        if (lane <= color_count) {
            robot_scratch.contact_color_starts[lane] = color_start[lane];
        }
        if (lane == 0u) { atomicStore(&robot_scratch.schedule.work_dirty, 0u); }
    } else {
        if (color_id < color_count) {
            let saved = robot_scratch.contact_work[lane];
            work = BodyWork(saved.x, saved.y, saved.z);
        }
        if (lane <= color_count) {
            color_start[lane] = robot_scratch.contact_color_starts[lane];
        }
        // build_active_contact_indices synchronizes these shared ranges.
    }
    build_active_contact_indices(lane);
    for (var iteration = 0u; iteration < params.iterations; iteration += 1u) {
        for (var color = 0u; color < color_count; color += 1u) {
            let owner = color_id == color &&
                !(EXTENDED_WORLD && solve_candidate(lane).angular_velocity.w == BODY_ASLEEP);
            var trial: Body;
            var block: RobotBlock;
            if (owner) {
                trial = solve_candidate(lane);
                block = robot_block(trial, solve_inertial_target(lane), params.dt);
                for (var arc = robot_scratch.adjacency[lane]; arc < work.joint_end; arc += 1u) {
                    let joint_id = robot_arc(arc).x & ~ROBOT_JOINT_ARC;
                    if (EXTENDED_WORLD && solve_joint(joint_id).ids.z != CONSTRAINT_REVOLUTE) {
                        assemble_constraint(joint_id, solve_joint(joint_id), lane, &block);
                        continue;
                    }
                    robot_joint_assemble(solve_joint(joint_id), solve_joint_initial(joint_id),
                        joint_duals[joint_id], joint_feedback_efforts[joint_id], lane, &block);
                }
            }
            if (CACHE_SOLVE_POSES) {
                // Active edges only join vertices of different colors. Each
                // owner can traverse its points while other owners move their
                // own disjoint bodies. Preserve arc and manifold order.
                if (owner) {
                    for (var point = work.start; point < work.start + work.count; point += 1u) {
                        let item = robot_scratch.adjacency[work_base + point];
                        let rows = evaluate_contact(robot_contacts[item >> 1u], (item & 1u) != 0u);
                        add_contact_rows(&block, rows);
                    }
                }
            } else {
                let first = workgroupUniformLoad(&color_start[color]);
                let end = workgroupUniformLoad(&color_start[color + 1u]);
                for (var batch = first; batch < end; batch += CONTACT_BATCH) {
                    if (lane < min(CONTACT_BATCH, end - batch)) {
                        let item = robot_scratch.adjacency[work_base + batch + lane];
                        staged_rows[lane] = evaluate_contact(robot_contacts[item >> 1u], (item & 1u) != 0u);
                    }
                    workgroupBarrier();
                    if (owner) {
                        for (var point = max(batch, work.start); point < min(batch + CONTACT_BATCH, work.start + work.count); point += 1u) {
                            let rows = staged_rows[point - batch];
                            add_contact_rows(&block, rows);
                        }
                    }
                    workgroupBarrier();
                }
            }
            if (owner) {
                let proposal = robot_primal(trial, block);
                if (proposal.valid) {
                    write_solve_candidate(lane, proposal.body);
                } else {
                    atomicStore(&status.fault, 1u);
                }
            }
            if (CACHE_SOLVE_POSES) {
                workgroupBarrier();
            } else {
                storageBarrier();
            }
        }
        if (lane < arrayLength(&robot_joints)) {
            let joint = solve_joint(lane);
            if (EXTENDED_WORLD && joint.ids.z != CONSTRAINT_REVOLUTE) {
                update_constraint(lane, joint);
            } else if (joint.ids.x != ROBOT_STATIC_BODY) {
                joint_duals[lane] = robot_joint_dual(joint, solve_joint_initial(lane), joint_duals[lane]);
            }
        }
        update_active_contacts(lane);
        storageBarrier();
        workgroupBarrier();
        if (lane == 0u) { solve_state.fault = atomicLoad(&status.fault); }
        if (workgroupUniformLoad(&solve_state.fault) != 0u) { return; }
    }
    if (EXTENDED_WORLD && lane < arrayLength(&robot_joints)) {
        if (solve_joint(lane).ids.z == CONSTRAINT_REVOLUTE && !sleeping_joint(solve_joint(lane))) { stage_revolute_history(lane, joint_duals[lane]); }
    }
    if (CACHE_SOLVE_POSES) {
        if (lane < params.body_count) {
            finalize_robot_body(lane, solve_candidate(lane), solve_inertial_target(lane));
        }
        // All local candidates and any finalization fault must be visible
        // before any lane replaces an accepted body.
        storageBarrier();
        if (atomicLoad(&status.fault) == 0u) {
            commit_accepted_candidate(lane);
        }
    }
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

@compute @workgroup_size(64)
fn robot_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.body_count || atomicLoad(&status.fault) != 0u) { return; }
    finalize_robot_body(id.x, candidates[id.x], robot_scratch.targets[id.x]);
}

fn publish_robot_contacts(index: u32, aggregate: bool) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    if (EXTENDED_WORLD && index < arrayLength(&robot_joints)) {
        robot_scratch.constraint_history[index] = robot_scratch.constraint_trial[index];
    }
    let history_end = arrayLength(&robot_contacts);
    var aggregate_start = 0u;
    if (aggregate) {
        let start = robot_colliders[0].ids.y;
        if (arrayLength(&robot_observations) > start + history_end) {
            aggregate_start = start;
        }
    }
    if (index == 0u) {
        let schedule = vec2<u32>(robot_scratch.schedule.colors, robot_scratch.schedule.rounds);
        robot_observations[history_end].ids = vec4<u32>(schedule, 0u, 0u);
        if (aggregate_start != 0u) {
            let header = aggregate_start + history_end;
            robot_observations[header].ids = vec4<u32>(
                robot_observations[header].ids.x + 1u, schedule, 0u);
        }
    }
    if (index >= history_end) { return; }
    if (robot_contacts[index].ids.z == 0u) {
        // Readers ignore the payload of inactive slots. Leave the aggregate
        // untouched because an earlier microstep can have hit this slot.
        if (robot_observations[index].ids.z != 0u) {
            robot_observations[index].ids.z = 0u;
        }
        return;
    }
    var contact = robot_contacts[index];
    let a = robot_body(robot_colliders[contact.ids.x + 1u].ids.x, false);
    let b = robot_body(robot_colliders[contact.ids.y + 1u].ids.x, false);
    let geometry = contact_geometry(contact, a, b);
    let point_a = a.position_radius.xyz + geometry.arm_a;
    let point_b = b.position_radius.xyz + geometry.arm_b;
    var point = (point_a + point_b) * 0.5;
    if (contact.terrain.x != 0u) {
        point = select(point_b, point_a, contact.terrain.y == 1u);
    }
    let velocity = point_speed(b, geometry.arm_b) - point_speed(a, geometry.arm_a);
    contact.point_gap = vec4<f32>(point, dot(geometry.difference, contact.normal_force.xyz));
    contact.relative_friction = vec4<f32>(velocity, contact.relative_friction.w);
    robot_observations[index] = contact;
    if (aggregate_start != 0u && !(contact.normal_force.w <= 0.0 && contact.point_gap.w > 0.0)) {
        // Each invocation owns the same manifold slot in both views. The
        // force and impulse sums retain their original phase ordering.
        let slot = aggregate_start + index;
        let previous = robot_observations[slot];
        var next = contact;
        if (previous.ids.z != 0u) {
            next.normal_force.w += previous.normal_force.w;
            next.tangent_force.w = min(previous.tangent_force.w, contact.tangent_force.w);
            next.anchor_a.w = previous.anchor_a.w + contact.normal_force.w * params.dt;
        } else {
            next.anchor_a.w = contact.normal_force.w * params.dt;
        }
        robot_observations[slot] = next;
    }
}

@compute @workgroup_size(64)
fn robot_publish(@builtin(global_invocation_id) id: vec3<u32>) {
    publish_robot_contacts(id.x, false);
}

@compute @workgroup_size(64)
fn robot_publish_aggregate(@builtin(global_invocation_id) id: vec3<u32>) {
    publish_robot_contacts(id.x, true);
}
