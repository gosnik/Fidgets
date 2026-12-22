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

fn add_joints(id: u32, block: ptr<function, RobotBlock>) {
    for (var arc = robot_scratch.adjacency[id]; arc < robot_scratch.adjacency[id + 1u]; arc += 1u) {
        let joint_id = robot_arc(arc).x & ~ROBOT_JOINT_ARC;
        if (EXTENDED_WORLD && robot_joints[joint_id].ids.z != CONSTRAINT_REVOLUTE) {
            assemble_constraint(joint_id, robot_joints[joint_id], id, block);
            continue;
        }
        robot_joint_assemble(robot_joints[joint_id], robot_scratch.joint_initial[joint_id],
            load_multipliers(joint_id), robot_scratch.joint_duals[joint_id].effort.x, id, block);
    }
}
fn move_body(id: u32, trial: Body, block: ptr<function, RobotBlock>) {
    if (stage.coupled != 0u) { add_coupled(id, block); }
    let proposal = robot_primal(trial, *block);
    if (proposal.valid) { candidates[id] = proposal.body; } else { atomicMax(&status.fault, 1u); }
}

fn solve_body(id: u32) {
    let trial = candidates[id];
    var block = robot_block(trial, robot_scratch.targets[id], params.dt);
    add_joints(id, &block);
    for (var i = table(stage.body_ranges, 2u * id); i < table(stage.body_ranges, 2u * id + 1u); i += 1u) {
        let entry = table(stage.incidence, i);
        let first = (entry / 2u) * ROBOT_MANIFOLD_CAPACITY;
        for (var point = first; point < first + ROBOT_MANIFOLD_CAPACITY; point += 1u) {
            if (robot_contacts[point].ids.z == 0u) { break; }
            add_contact_rows(&block, evaluate_contact(robot_contacts[point], entry % 2u == 1u));
        }
    }
    move_body(id, trial, &block);
}

// The bodies of a color can have many contacts, and every contact waits for
// several reads in a row. So the lanes share the contacts of a few bodies. Then
// a lane for each number of a body's system adds up the contacts, in the order
// of solve_body.
const SYSTEM_LANES: u32 = 32u;
var<workgroup> color_rows: u32;
var<workgroup> batch_ends: array<u32, COLOR_BATCH>;
var<workgroup> batch_rows: array<u32, COLOR_BATCH>;
var<workgroup> batch_faults: array<atomic<u32>, COLOR_BATCH>;
var<workgroup> color_staged: array<ContactRows, COLOR_LANES>;
var<workgroup> system: array<f32, COLOR_LANES>;

// Which number of a system a lane adds up: the lower triangles of the linear and
// the angular block, the coupling block, and the gradients.
struct SystemTerm { used: bool, gradient: bool, angular_row: bool, angular_column: bool, row: u32, column: u32, }
fn system_term(at: u32) -> SystemTerm {
    var rows = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    var columns = array<u32, 6>(0u, 0u, 0u, 1u, 1u, 2u);
    if (at < 12u) { return SystemTerm(true, false, at >= 6u, at >= 6u, rows[at % 6u], columns[at % 6u]); }
    if (at < 21u) { return SystemTerm(true, false, true, false, (at - 12u) % 3u, (at - 12u) / 3u); }
    return SystemTerm(27u > at, true, at > 23u, false, at % 3u, 0u);
}
fn add_term(sum: f32, term: SystemTerm, row: ContactRow) -> f32 {
    let along = select(row.linear_force, row.angular_penalty, term.angular_row)[term.row];
    if (term.gradient) { return sum + along * row.linear_force.w; }
    let across = select(row.linear_force, row.angular_penalty, term.angular_column)[term.column];
    return sum + row.angular_penalty.w * along * across;
}
fn valid_row(row: ContactRow) -> bool {
    return finite4(row.linear_force) && finite4(row.angular_penalty) && row.angular_penalty.w >= 0.0;
}
fn valid_rows(rows: ContactRows) -> bool {
    return rows.count == 0u || (valid_row(rows.normal) &&
        (rows.count == 1u || (valid_row(rows.tangent) && valid_row(rows.bitangent))));
}

fn share_system(first: u32, block: RobotBlock) {
    for (var at = 0u; at < 6u; at += 1u) {
        let term = system_term(at);
        system[first + at] = block.linear[term.column][term.row];
        system[first + 6u + at] = block.angular[term.column][term.row];
    }
    for (var at = 0u; at < 9u; at += 1u) { system[first + 12u + at] = block.coupling[at / 3u][at % 3u]; }
    for (var at = 0u; at < 3u; at += 1u) {
        system[first + 21u + at] = block.linear_gradient[at];
        system[first + 24u + at] = block.angular_gradient[at];
    }
}
fn system_column(at: u32) -> vec3<f32> { return vec3<f32>(system[at], system[at + 1u], system[at + 2u]); }
fn gather_system(first: u32, block: ptr<function, RobotBlock>) {
    (*block).linear = mat3x3<f32>(system_column(first),
        vec3<f32>(0.0, system[first + 3u], system[first + 4u]), vec3<f32>(0.0, 0.0, system[first + 5u]));
    (*block).angular = mat3x3<f32>(system_column(first + 6u),
        vec3<f32>(0.0, system[first + 9u], system[first + 10u]), vec3<f32>(0.0, 0.0, system[first + 11u]));
    (*block).coupling = mat3x3<f32>(system_column(first + 12u), system_column(first + 15u), system_column(first + 18u));
    (*block).linear_gradient = system_column(first + 21u);
    (*block).angular_gradient = system_column(first + 24u);
}

// Solve up to COLOR_BATCH bodies that don't touch, from a place in color order.
fn solve_members(lane: u32, first_member: u32, count: u32) {
    let batch = lane / SYSTEM_LANES;
    let term = system_term(lane % SYSTEM_LANES);
    var id = ROBOT_STATIC_BODY;
    var trial: Body;
    var block: RobotBlock;
    if (lane % SYSTEM_LANES == 0u) {
        if (batch < count) { id = table(stage.color_order + 16u + params.body_count, first_member + batch); }
        var rows = 0u;
        if (id != ROBOT_STATIC_BODY) {
            batch_rows[batch] = table(stage.rows, id);
            rows = table(stage.rows, id + 1u) - batch_rows[batch];
            trial = candidates[id];
            block = robot_block(trial, robot_scratch.targets[id], params.dt);
            add_joints(id, &block);
            share_system(lane, block);
        }
        batch_ends[batch] = rows;
        atomicStore(&batch_faults[batch], 0u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0u;
        for (var i = 0u; i < COLOR_BATCH; i += 1u) {
            total += batch_ends[i];
            batch_ends[i] = total;
        }
        color_rows = total;
    }
    let total = workgroupUniformLoad(&color_rows);
    var own_start = 0u;
    if (batch > 0u) { own_start = batch_ends[batch - 1u]; }
    let own_end = batch_ends[batch];
    let list = stage.rows + params.body_count + 1u;
    var sum = system[lane];
    for (var first = 0u; first < total; first += COLOR_LANES) {
        let row = first + lane;
        if (row < total) {
            var member = 0u;
            while (batch_ends[member] <= row) { member += 1u; }
            var before = 0u;
            if (member > 0u) { before = batch_ends[member - 1u]; }
            let item = table(list, batch_rows[member] + row - before);
            let rows = evaluate_contact(robot_contacts[item >> 1u], (item & 1u) != 0u);
            if (!valid_rows(rows)) { atomicStore(&batch_faults[member], 1u); }
            color_staged[lane] = rows;
        }
        workgroupBarrier();
        if (term.used) {
            for (var at = max(first, own_start); at < min(first + COLOR_LANES, own_end); at += 1u) {
                let count = color_staged[at - first].count;
                if (count > 0u) { sum = add_term(sum, term, color_staged[at - first].normal); }
                if (count == 3u) {
                    sum = add_term(sum, term, color_staged[at - first].tangent);
                    sum = add_term(sum, term, color_staged[at - first].bitangent);
                }
            }
        }
        workgroupBarrier();
    }
    system[lane] = sum;
    workgroupBarrier();
    if (id != ROBOT_STATIC_BODY) {
        gather_system(lane, &block);
        block.valid = block.valid && atomicLoad(&batch_faults[batch]) == 0u;
        move_body(id, trial, &block);
    }
}

// Every lane solves a body, where few have many contacts.
fn solve_alone(at: u32, end: u32) {
    if (at < end) { solve_body(table(stage.color_order + 16u + params.body_count, at)); }
}

// NVIDIA's Vulkan driver 595 crashes on a bool in this structure.
struct Members { start: u32, end: u32, crowded: u32, }
var<workgroup> members: Members;
fn color_members(lane: u32, color: u32) -> Members {
    if (lane == 0u) {
        members = Members(0u, 0u, robot_scratch.schedule.crowded);
        if (live()) {
            members.start = table(stage.color_order, color);
            members.end = table(stage.color_order, color + 1u);
        }
    }
    return workgroupUniformLoad(&members);
}

@compute @workgroup_size(COLOR_LANES)
fn large_solve_color(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let run = color_members(lane, stage.source);
    if (run.crowded == 0u) {
        solve_alone(run.start + COLOR_LANES * group.x + lane, run.end);
        return;
    }
    let first = min(run.start + COLOR_BATCH * group.x, run.end);
    solve_members(lane, first, min(run.end - first, COLOR_BATCH));
}

// The colors beyond the usual ones mostly hold a few bodies each, so one
// workgroup takes them in turn. The bodies of the last class may touch.
const FEW_MEMBERS: u32 = 4u * COLOR_BATCH;
@compute @workgroup_size(COLOR_LANES)
fn large_solve_rest(@builtin(local_invocation_index) lane: u32) {
    for (var color = USUAL_COLORS; color <= SERIAL_COLOR; color += 1u) {
        let run = color_members(lane, color);
        let alone = color != SERIAL_COLOR && run.end - run.start > FEW_MEMBERS;
        if (alone) {
            for (var at = run.start + lane; at < run.end; at += COLOR_LANES) { solve_alone(at, run.end); }
        } else {
            let width = select(COLOR_BATCH, 1u, color == SERIAL_COLOR);
            for (var first = run.start; first < run.end; first += width) {
                solve_members(lane, first, min(run.end - first, width));
                storageBarrier();
            }
        }
        storageBarrier();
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
struct Iteration { starts: array<u32, 16>, points: u32, live: bool, }
var<workgroup> iteration: Iteration;
var<workgroup> row_starts: array<u32, 257>;
var<workgroup> staged_rows: array<ContactRows, LANES>;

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
                var trial: Body;
                var block: RobotBlock;
                if (owner) {
                    id = table(members, first + lane);
                    trial = candidates[id];
                    block = robot_block(trial, robot_scratch.targets[id], params.dt);
                    add_joints(id, &block);
                }
                let rows_end = workgroupUniformLoad(&row_starts[last]);
                for (var batch = workgroupUniformLoad(&row_starts[first]); batch < rows_end; batch += LANES) {
                    if (batch + lane < rows_end) {
                        let item = table(rows, batch + lane);
                        staged_rows[lane] = evaluate_contact(robot_contacts[item >> 1u], (item & 1u) != 0u);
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
                if (owner) { move_body(id, trial, &block); }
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
