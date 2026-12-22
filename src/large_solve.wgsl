// The same primal and dual rows as robot_solve.wgsl, one dispatch per color.
// Color dispatches read `source` as the class, listed in color_order.
fn load_multipliers(index: u32) -> JointMultipliers {
    let stored = robot_scratch.joint_duals[index];
    return JointMultipliers(stored.minus_lower.xyz, stored.plus_upper.xyz, stored.minus_lower.w, stored.plus_upper.w);
}
fn store_multipliers(index: u32, dual: JointMultipliers) {
    robot_scratch.joint_duals[index].minus_lower = vec4<f32>(dual.anchor_minus, dual.lower);
    robot_scratch.joint_duals[index].plus_upper = vec4<f32>(dual.anchor_plus, dual.upper);
}
fn write_joint_effort(index: u32, effort: f32) { robot_scratch.joint_duals[index].effort.x = effort; }

@compute @workgroup_size(64)
fn large_stage_joints(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live() || id.x >= stage.joints) { return; }
    let joint = robot_joints[id.x];
    var initial: JointMultipliers;
    if (EXTENDED_WORLD && sleeping_joint(joint)) {
        var rest: JointInitial;
        robot_scratch.joint_initial[id.x] = rest;
        write_joint_effort(id.x, 0.0);
        robot_scratch.constraint_trial[id.x] = robot_scratch.constraint_history[id.x];
    } else if (EXTENDED_WORLD && joint.ids.z != CONSTRAINT_REVOLUTE) {
        stage_constraint(id.x, joint);
    } else {
        if (EXTENDED_WORLD) { initial = warm_revolute(id.x); }
        stage_joint(id.x, joint);
    }
    store_multipliers(id.x, initial);
}

fn coupled_lane(at: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(robot_scratch.adjacency[at], robot_scratch.adjacency[at + 1u],
        robot_scratch.adjacency[at + 2u]));
}
// Eleven lanes per body: the columns of the three blocks, then the gradients.
const COUPLED_WORDS: u32 = 33u;
fn add_coupled(id: u32, block: ptr<function, RobotBlock>) {
    let at = stage.coupled + COUPLED_WORDS * id;
    (*block).linear += mat3x3<f32>(coupled_lane(at), coupled_lane(at + 3u), coupled_lane(at + 6u));
    (*block).angular += mat3x3<f32>(coupled_lane(at + 9u), coupled_lane(at + 12u), coupled_lane(at + 15u));
    (*block).coupling += mat3x3<f32>(coupled_lane(at + 18u), coupled_lane(at + 21u), coupled_lane(at + 24u));
    (*block).linear_gradient += coupled_lane(at + 27u);
    (*block).angular_gradient += coupled_lane(at + 30u);
}

fn solve_body(id: u32) {
    var block = start_block(id);
    for (var i = table(stage.body_ranges, 2u * id); i < table(stage.body_ranges, 2u * id + 1u); i += 1u) {
        let entry = table(stage.incidence, i);
        let first = (entry / 2u) * ROBOT_MANIFOLD_CAPACITY;
        for (var point = first; point < first + ROBOT_MANIFOLD_CAPACITY; point += 1u) {
            if (robot_contacts[point].ids.z == 0u) { break; }
            add_contact_rows(&block, evaluate_contact(robot_contacts[point], entry % 2u == 1u));
        }
    }
    finish_block(id, &block);
}

fn color_member(index: u32) -> u32 {
    let starts = stage.color_order;
    let at = table(starts, stage.source) + index;
    if (at >= table(starts, stage.source + 1u)) { return ROBOT_STATIC_BODY; }
    return table(starts + 16u + params.body_count, at);
}

@compute @workgroup_size(64)
fn large_solve_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live()) { return; }
    let body = color_member(id.x);
    if (body != ROBOT_STATIC_BODY) { solve_body(body); }
}

@compute @workgroup_size(1)
fn large_solve_serial() {
    if (!live()) { return; }
    for (var i = 0u; ; i += 1u) {
        let body = color_member(i);
        if (body == ROBOT_STATIC_BODY) { break; }
        solve_body(body);
    }
}

fn update_joint(index: u32) {
    let joint = robot_joints[index];
    if (EXTENDED_WORLD && joint.ids.z != CONSTRAINT_REVOLUTE) {
        update_constraint(index, joint);
    } else if (joint.ids.x != ROBOT_STATIC_BODY) {
        store_multipliers(index, robot_joint_dual(joint, robot_scratch.joint_initial[index], load_multipliers(index)));
    }
}
fn update_manifold(pair: u32) {
    let first = pair * ROBOT_MANIFOLD_CAPACITY;
    for (var point = first; point < first + ROBOT_MANIFOLD_CAPACITY; point += 1u) {
        if (robot_contacts[point].ids.z == 0u) { break; }
        update_contact(point);
    }
}

@compute @workgroup_size(64)
fn large_joint_duals(@builtin(global_invocation_id) id: vec3<u32>) {
    if (live() && id.x < stage.joints) { update_joint(id.x); }
}

@compute @workgroup_size(64)
fn large_contact_duals(@builtin(global_invocation_id) id: vec3<u32>) {
    if (live() && id.x < pair_count()) { update_manifold(id.x); }
}

// All of an iteration for small worlds, `count` times. One workgroup takes a
// color after the other, which is much shorter than waiting for that many
// dispatches. The lanes share the contacts of a color, listed by large_rows,
// and each body adds its own in the order of solve_body.
const LANES: u32 = 128u;
struct Iteration { starts: array<u32, 10>, points: u32, live: bool, }
var<workgroup> iteration: Iteration;
var<workgroup> row_starts: array<u32, 257>;
var<workgroup> staged_rows: array<ContactRows, LANES>;

fn row_body(id: u32) -> u32 { return select(id, ROBOT_STATIC_BODY, id == 0xffffu); }
fn start_block(id: u32) -> RobotBlock {
    var block = robot_block(candidates[id], robot_scratch.targets[id], params.dt);
    for (var arc = robot_scratch.adjacency[id]; arc < robot_scratch.adjacency[id + 1u]; arc += 1u) {
        let joint_id = robot_arc(arc).x & ~ROBOT_JOINT_ARC;
        if (EXTENDED_WORLD && robot_joints[joint_id].ids.z != CONSTRAINT_REVOLUTE) {
            assemble_constraint(joint_id, robot_joints[joint_id], id, &block);
            continue;
        }
        robot_joint_assemble(robot_joints[joint_id], robot_scratch.joint_initial[joint_id],
            load_multipliers(joint_id), robot_scratch.joint_duals[joint_id].effort.x, id, &block);
    }
    return block;
}
fn finish_block(id: u32, block: ptr<function, RobotBlock>) {
    if (stage.coupled != 0u) { add_coupled(id, block); }
    let proposal = robot_primal(candidates[id], *block);
    if (proposal.valid) { candidates[id] = proposal.body; } else { atomicMax(&status.fault, 1u); }
}

@compute @workgroup_size(LANES)
fn large_iterate(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        iteration.live = live();
        iteration.points = table(stage.active_points, 0u);
        for (var color = 0u; color <= SERIAL_COLOR + 1u; color += 1u) {
            iteration.starts[color] = table(stage.color_order, color);
        }
    }
    for (var at = lane; at <= params.body_count; at += LANES) { row_starts[at] = table(stage.rows, at); }
    let run = workgroupUniformLoad(&iteration);
    if (!run.live) { return; }
    let members = stage.color_order + 16u + params.body_count;
    let rows = stage.rows + params.body_count + 1u;
    for (var turn = 0u; turn < stage.count; turn += 1u) {
        for (var color = 0u; color <= SERIAL_COLOR; color += 1u) {
            let end = run.starts[color + 1u];
            // The bodies of the last class may touch.
            let width = select(LANES, 1u, color == SERIAL_COLOR);
            for (var first = run.starts[color]; first < end; first += width) {
                let last = min(first + width, end);
                let owner = first + lane < last;
                var id = 0u;
                var block: RobotBlock;
                if (owner) {
                    id = table(members, first + lane);
                    block = start_block(id);
                }
                let rows_end = workgroupUniformLoad(&row_starts[last]);
                for (var batch = workgroupUniformLoad(&row_starts[first]); batch < rows_end; batch += LANES) {
                    if (batch + lane < rows_end) {
                        let item = table(rows, 2u * (batch + lane));
                        let ends = table(rows, 2u * (batch + lane) + 1u);
                        staged_rows[lane] = evaluate_contact_between(robot_contacts[item >> 1u],
                            row_body(ends & 0xffffu), row_body(ends >> 16u), (item & 1u) != 0u);
                    }
                    workgroupBarrier();
                    if (owner) {
                        let to = min(batch + LANES, row_starts[first + lane + 1u]);
                        for (var row = max(batch, row_starts[first + lane]); row < to; row += 1u) {
                            add_contact_rows(&block, staged_rows[row - batch]);
                        }
                    }
                    workgroupBarrier();
                }
                if (owner) { finish_block(id, &block); }
                storageBarrier();
            }
        }
        for (var joint = lane; joint < stage.joints; joint += LANES) { update_joint(joint); }
        for (var point = lane; point < run.points; point += LANES) {
            update_contact(table(stage.active_points, 1u + point));
        }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn large_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live()) { return; }
    if (id.x < params.body_count) { finalize_robot_body(id.x, candidates[id.x], robot_scratch.targets[id.x]); }
    if (EXTENDED_WORLD && id.x < stage.joints) {
        let joint = robot_joints[id.x];
        if (joint.ids.z == CONSTRAINT_REVOLUTE && !sleeping_joint(joint)) { stage_revolute_history(id.x, load_multipliers(id.x)); }
    }
}

// Publication runs after the accepted poses are committed.
@compute @workgroup_size(64)
fn large_publish_contacts(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live() || id.x >= pair_count()) { return; }
    let first = id.x * ROBOT_MANIFOLD_CAPACITY;
    robot_scratch.adjacency[stage.accepted + ACCEPTED_HEADER + stage.colliders + 1u + id.x] = table(stage.pair_partners, id.x);
    for (var point = first; point < first + ROBOT_MANIFOLD_CAPACITY; point += 1u) {
        var contact = robot_contacts[point];
        if (contact.ids.z == 0u) {
            robot_observations[point].ids = contact.ids;
            continue;
        }
        observe_contact(&contact);
        robot_observations[point] = contact;
    }
}

@compute @workgroup_size(64)
fn large_publish_state(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!live()) { return; }
    if (id.x == 0u) {
        robot_scratch.adjacency[stage.accepted] = pair_count();
        robot_scratch.adjacency[stage.accepted + 1u] = robot_scratch.schedule.colors;
        robot_scratch.adjacency[stage.accepted + 2u] = stage.shift;
    }
    if (id.x <= stage.colliders) {
        robot_scratch.adjacency[stage.accepted + ACCEPTED_HEADER + id.x] = table(stage.pair_offsets, id.x);
    }
    if (EXTENDED_WORLD && id.x < stage.joints) {
        robot_scratch.constraint_history[id.x] = robot_scratch.constraint_trial[id.x];
    }
}
