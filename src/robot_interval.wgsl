// Optional interval stages: scheduled commands, rollback with halved retries,
// and island sleeping. The retry flow follows retry_schedule.glsl and the
// activity rules follow rigid_activity.glsl.
//
// status.fault gates every simulation stage. While a coarser attempt already
// holds the accepted result, the gate stays at INTERVAL_DONE so that the finer
// attempts encoded after it do nothing.
const INTERVAL_DONE: u32 = 2u;
const ACTIVITY_LANES: u32 = 8u;
const ACTIVITY_LABEL: u32 = 0u;
const ACTIVITY_QUIET: u32 = 1u;
const ACTIVITY_PARENT: u32 = 2u;
const ACTIVITY_WAKE: u32 = 3u;
const ACTIVITY_MOVING: u32 = 4u;
const ACTIVITY_ELAPSED: u32 = 5u;
const WAKE_ISLAND: u32 = 1u;
const WAKE_RESTART: u32 = 2u;
const MAX_FREE_TURN: f32 = 0.5;
const CONTACT_LANES: u32 = 9u;
const HISTORY_LANES: u32 = 5u;
const COLLIDER_LANES: u32 = 8u;

struct IntervalState {
    dead: u32, base_steps: u32, restore: u32, level: u32,
    attempts: u32, restarts: u32, accepted_level: u32, wake: u32,
    contact_records: u32, history_records: u32, history_lane: u32, dirty_lane: u32,
    body_count: u32, joint_count: u32, first_constraint: u32, pair_lane: u32,
    sleep: vec4<f32>, // linear and angular thresholds, delay, unused
    awake: atomic<u32>, asleep: atomic<u32>, islands: atomic<u32>, aggregate_record: u32,
    table_lane: u32, table_records: u32, padding: vec2<u32>,
    activity: array<atomic<u32>>,
}
struct Command {
    ids: vec4<u32>, // step, body, kind
    linear: vec4<f32>,
    point: vec4<f32>,
    angular: vec4<f32>,
}
const COMMAND_KINEMATIC: u32 = 0u;
const COMMAND_LOCAL_POINT: u32 = 1u;

@group(1) @binding(0) var<storage, read_write> interval: IntervalState;
@group(1) @binding(1) var<storage, read> commands: array<Command>;
@group(1) @binding(2) var<storage, read_write> checkpoint: array<vec4<u32>>;
@group(1) @binding(3) var<storage, read_write> accepted_contacts: array<vec4<u32>>;
@group(1) @binding(4) var<storage, read_write> graph: array<vec4<u32>>;
@group(1) @binding(5) var<storage, read> joint_lanes: array<vec4<u32>>;
@group(1) @binding(6) var<storage, read> trial_contacts: array<vec4<u32>>;
@group(1) @binding(7) var<storage, read> collider_lanes: array<vec4<u32>>;

fn dynamic_body(id: u32) -> bool {
    return id < interval.body_count && bodies[id].linear_velocity_inv_mass.w > 0.0;
}

// --- Commands --------------------------------------------------------------
@compute @workgroup_size(1)
fn interval_commands() {
    if (atomicLoad(&status.fault) != 0u) { return; }
    let step = atomicLoad(&status.completed_steps);
    for (var i = 0u; i < arrayLength(&commands); i += 1u) {
        let command = commands[i];
        if (command.ids.x != step) { continue; }
        let id = command.ids.y;
        var body = bodies[id];
        if (command.ids.z == COMMAND_KINEMATIC) {
            body.linear_velocity_inv_mass = vec4<f32>(command.linear.xyz, 0.0);
            body.angular_velocity = vec4<f32>(command.angular.xyz, BODY_KINEMATIC);
        } else {
            var arm = command.point.xyz - body.position_radius.xyz;
            if (command.ids.z == COMMAND_LOCAL_POINT) {
                arm = rotation_matrix(body.orientation) * command.point.xyz;
            }
            let inverse_mass = body.linear_velocity_inv_mass.w;
            body.linear_velocity_inv_mass += vec4<f32>(command.linear.xyz * inverse_mass, 0.0);
            let spin = apply_inverse_inertia(body.orientation, body.principal_inertia.xyz,
                cross(arm, command.linear.xyz) + command.angular.xyz);
            // Any impulse wakes its body, and the activity pass wakes its island.
            body.angular_velocity = vec4<f32>(body.angular_velocity.xyz + spin, 0.0);
        }
        bodies[id] = body;
    }
}

// --- Checkpoint and retries ------------------------------------------------
const BODY_LANES: u32 = 7u;

fn copy_records(id: u32, restore: bool) {
    let n = interval.body_count;
    if (id < n) {
        let at = id * BODY_LANES;
        if (restore) {
            bodies[id] = Body(
                bitcast<vec4<f32>>(checkpoint[at]), bitcast<vec4<f32>>(checkpoint[at + 1u]),
                bitcast<vec4<f32>>(checkpoint[at + 2u]), bitcast<vec4<f32>>(checkpoint[at + 3u]),
                bitcast<vec4<f32>>(checkpoint[at + 4u]), bitcast<vec4<f32>>(checkpoint[at + 5u]),
                bitcast<vec4<f32>>(checkpoint[at + 6u]));
        } else {
            let body = bodies[id];
            checkpoint[at] = bitcast<vec4<u32>>(body.position_radius);
            checkpoint[at + 1u] = bitcast<vec4<u32>>(body.orientation);
            checkpoint[at + 2u] = bitcast<vec4<u32>>(body.linear_velocity_inv_mass);
            checkpoint[at + 3u] = bitcast<vec4<u32>>(body.angular_velocity);
            checkpoint[at + 4u] = bitcast<vec4<u32>>(body.force);
            checkpoint[at + 5u] = bitcast<vec4<u32>>(body.torque);
            checkpoint[at + 6u] = bitcast<vec4<u32>>(body.principal_inertia);
        }
    }
    let contact_base = max(n, 1u) * BODY_LANES;
    // Lists of pairs that change every step only fill part of their slots.
    var contact_records = interval.contact_records;
    if (interval.table_records != 0u) {
        let table_base = contact_base + interval.contact_records * CONTACT_LANES + interval.history_records * HISTORY_LANES;
        let header = select(graph[interval.table_lane].x, checkpoint[table_base].x, restore);
        contact_records = min(contact_records, header * 8u);
        if (id < interval.table_records) {
            if (restore) { graph[interval.table_lane + id] = checkpoint[table_base + id]; }
            else { checkpoint[table_base + id] = graph[interval.table_lane + id]; }
        }
    }
    if (id < contact_records) {
        let live = id * CONTACT_LANES;
        let saved = contact_base + live;
        // Lane zero carries the active flag. An inactive record has no payload.
        var used = select(accepted_contacts[live].z, checkpoint[saved].z, restore) != 0u;
        // The report headers use other lanes of the same record.
        used = used || any(select(accepted_contacts[live], checkpoint[saved], restore) != vec4<u32>(0u));
        for (var lane = 0u; lane < select(1u, CONTACT_LANES, used); lane += 1u) {
            if (restore) { accepted_contacts[live + lane] = checkpoint[saved + lane]; }
            else { checkpoint[saved + lane] = accepted_contacts[live + lane]; }
        }
    }
    let history_base = contact_base + interval.contact_records * CONTACT_LANES;
    if (id < interval.history_records) {
        for (var lane = id * HISTORY_LANES; lane < (id + 1u) * HISTORY_LANES; lane += 1u) {
            if (restore) { graph[interval.history_lane + lane] = checkpoint[history_base + lane]; }
            else { checkpoint[history_base + lane] = graph[interval.history_lane + lane]; }
        }
    }
}

@compute @workgroup_size(64)
fn interval_begin(@builtin(global_invocation_id) id: vec3<u32>) {
    let stopped = atomicLoad(&status.fault) != 0u;
    if (id.x == 0u) {
        interval.dead = u32(stopped);
        if (!stopped) {
            interval.base_steps = atomicLoad(&status.completed_steps);
            interval.level = 0u;
            interval.attempts = 1u;
        }
    }
    if (!stopped) { copy_records(id.x, false); }
}

// Coarse attempts give way at once when a body would turn too far per step.
@compute @workgroup_size(64)
fn interval_preflight(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u || !dynamic_body(id.x)) { return; }
    if (length(bodies[id.x].angular_velocity.xyz) * params.dt > MAX_FREE_TURN) {
        atomicMax(&status.fault, 1u);
    }
}

// Decide after an attempt whether the next finer one has to run.
@compute @workgroup_size(1)
fn interval_retry() {
    interval.restore = 0u;
    if (interval.dead != 0u) { return; }
    if (atomicLoad(&status.fault) == 1u) {
        interval.restore = 1u;
        interval.level += 1u;
        interval.attempts += 1u;
        interval.restarts += 1u;
        atomicStore(&status.fault, 0u);
    } else {
        atomicStore(&status.fault, INTERVAL_DONE);
    }
}

@compute @workgroup_size(64)
fn interval_restore(@builtin(global_invocation_id) id: vec3<u32>) {
    if (interval.restore == 0u) { return; }
    copy_records(id.x, true);
    if (id.x == 0u) {
        atomicStore(&status.completed_steps, interval.base_steps);
        // The restored contacts need not match the cached colors and worklist.
        graph[interval.dirty_lane] = vec4<u32>(graph[interval.dirty_lane].xy, 1u, 1u);
    }
}

// All substeps of one interval count as a single completed step.
@compute @workgroup_size(1)
fn interval_substep() {
    if (atomicLoad(&status.fault) == 0u) {
        atomicStore(&status.completed_steps, interval.base_steps);
        // Averaged contact reports divide by whole intervals.
        if (interval.aggregate_record != 0u) {
            let header = interval.aggregate_record * CONTACT_LANES;
            accepted_contacts[header].x -= min(1u, accepted_contacts[header].x);
        }
    }
}

@compute @workgroup_size(1)
fn interval_end() {
    interval.restore = 0u;
    if (interval.dead != 0u) { return; }
    if (atomicLoad(&status.fault) == 1u) { interval.restore = 1u; return; }
    interval.accepted_level = interval.level;
    atomicStore(&status.fault, 0u);
}

// --- Sleeping ---------------------------------------------------------------
fn activity_index(body: u32, field: u32) -> u32 { return body * ACTIVITY_LANES + field; }

fn island_root(body: u32) -> u32 {
    var at = body;
    loop {
        let parent = atomicLoad(&interval.activity[activity_index(at, ACTIVITY_PARENT)]);
        if (parent == at) { break; }
        at = parent;
    }
    return at;
}

// Lock-free union towards the lower body index.
fn join_islands(a: u32, b: u32) {
    var x = island_root(a);
    var y = island_root(b);
    while (x != y) {
        let high = max(x, y);
        let low = min(x, y);
        let swap = atomicCompareExchangeWeak(&interval.activity[activity_index(high, ACTIVITY_PARENT)], high, low);
        if (swap.exchanged) { return; }
        x = island_root(high);
        y = island_root(low);
    }
}

fn thresholds_exceeded(body: Body) -> bool {
    let v = body.linear_velocity_inv_mass.xyz;
    let w = body.angular_velocity.xyz;
    return dot(v, v) > interval.sleep.x * interval.sleep.x || dot(w, w) > interval.sleep.y * interval.sleep.y;
}

fn moving_support(id: u32) -> bool {
    if (id >= interval.body_count) { return false; }
    let body = bodies[id];
    return body.angular_velocity.w == BODY_KINEMATIC &&
        (any(body.linear_velocity_inv_mass.xyz != vec3<f32>(0.0)) || any(body.angular_velocity.xyz != vec3<f32>(0.0)));
}

// The union and wake passes visit the same edges: joints first, then manifolds.
fn activity_edge(index: u32) -> vec2<u32> {
    let none = vec2<u32>(0xffffffffu);
    if (index < interval.joint_count) {
        if (index >= interval.first_constraint &&
            graph[interval.history_lane + index * HISTORY_LANES].y != 0u) { return none; }
        return joint_lanes[index * 10u].xy;
    }
    let pair = index - interval.joint_count;
    if (interval.pair_lane != 0xffffffffu && pair >= graph[interval.pair_lane].x) { return none; }
    let contact = pair * 8u * CONTACT_LANES;
    if (contact >= arrayLength(&trial_contacts)) { return none; }
    let ids = trial_contacts[contact];
    if (ids.z == 0u) { return none; }
    return vec2<u32>(collider_lanes[(ids.x + 1u) * COLLIDER_LANES].x, collider_lanes[(ids.y + 1u) * COLLIDER_LANES].x);
}

@compute @workgroup_size(64)
fn activity_reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    if (id.x == 0u) {
        atomicStore(&interval.awake, 0u);
        atomicStore(&interval.asleep, 0u);
        atomicStore(&interval.islands, 0u);
    }
    if (id.x >= interval.body_count) { return; }
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_PARENT)], id.x);
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_WAKE)], 0u);
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_MOVING)], 0u);
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_ELAPSED)], bitcast<u32>(interval.sleep.z));
}

@compute @workgroup_size(64)
fn activity_union(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    let edge = activity_edge(id.x);
    if (dynamic_body(edge.x) && dynamic_body(edge.y)) { join_islands(edge.x, edge.y); }
}

// Collect the reasons to wake at each island's root.
@compute @workgroup_size(64)
fn activity_wake(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    if (dynamic_body(id.x)) {
        let root = island_root(id.x);
        let label = atomicLoad(&interval.activity[activity_index(id.x, ACTIVITY_LABEL)]);
        var reason = 0u;
        if (bodies[id.x].angular_velocity.w != BODY_ASLEEP) { reason = WAKE_ISLAND; }
        // A topology change or an edit restarts the quiet time.
        if (label != root + 1u || interval.wake != 0u) { reason = WAKE_ISLAND | WAKE_RESTART; }
        atomicOr(&interval.activity[activity_index(root, ACTIVITY_WAKE)], reason);
    }
    let edge = activity_edge(id.x);
    if (dynamic_body(edge.x) && moving_support(edge.y)) {
        atomicOr(&interval.activity[activity_index(island_root(edge.x), ACTIVITY_WAKE)], WAKE_ISLAND | WAKE_RESTART);
    }
    if (dynamic_body(edge.y) && moving_support(edge.x)) {
        atomicOr(&interval.activity[activity_index(island_root(edge.y), ACTIVITY_WAKE)], WAKE_ISLAND | WAKE_RESTART);
    }
}

@compute @workgroup_size(64)
fn activity_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u || !dynamic_body(id.x)) { return; }
    let root = island_root(id.x);
    let reason = atomicLoad(&interval.activity[activity_index(root, ACTIVITY_WAKE)]);
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_LABEL)], root + 1u);
    if ((reason & WAKE_RESTART) != 0u) { atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_QUIET)], 0u); }
    if (reason != 0u && bodies[id.x].angular_velocity.w == BODY_ASLEEP) {
        // The prediction of this substep skipped the body while it slept.
        bodies[id.x].angular_velocity.w = 0.0;
        predict_body(id.x);
        let free = candidates[id.x];
        let target_lane = id.x * BODY_LANES;
        graph[target_lane] = bitcast<vec4<u32>>(free.position_radius);
        graph[target_lane + 1u] = bitcast<vec4<u32>>(free.orientation);
        graph[target_lane + 2u] = bitcast<vec4<u32>>(free.linear_velocity_inv_mass);
        graph[target_lane + 3u] = bitcast<vec4<u32>>(free.angular_velocity);
        graph[target_lane + 4u] = bitcast<vec4<u32>>(free.force);
        graph[target_lane + 5u] = bitcast<vec4<u32>>(free.torque);
        graph[target_lane + 6u] = bitcast<vec4<u32>>(free.principal_inertia);
    }
}

@compute @workgroup_size(64)
fn activity_measure(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u || !dynamic_body(id.x)) { return; }
    let root = island_root(id.x);
    if (thresholds_exceeded(bodies[id.x])) {
        atomicStore(&interval.activity[activity_index(root, ACTIVITY_MOVING)], 1u);
    }
    // Nonnegative floats keep their order as integers.
    atomicMin(&interval.activity[activity_index(root, ACTIVITY_ELAPSED)],
        atomicLoad(&interval.activity[activity_index(id.x, ACTIVITY_QUIET)]));
}

@compute @workgroup_size(64)
fn activity_settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if (atomicLoad(&status.fault) != 0u) { return; }
    if (id.x == 0u) { interval.wake = 0u; }
    if (!dynamic_body(id.x)) { return; }
    let root = island_root(id.x);
    var quiet = 0.0;
    if (atomicLoad(&interval.activity[activity_index(root, ACTIVITY_MOVING)]) == 0u) {
        let elapsed = bitcast<f32>(atomicLoad(&interval.activity[activity_index(root, ACTIVITY_ELAPSED)]));
        quiet = min(interval.sleep.z, elapsed + params.dt);
    }
    atomicStore(&interval.activity[activity_index(id.x, ACTIVITY_QUIET)], bitcast<u32>(quiet));
    if (root == id.x) { atomicAdd(&interval.islands, 1u); }
    if (quiet >= interval.sleep.z) {
        atomicAdd(&interval.asleep, 1u);
        bodies[id.x].linear_velocity_inv_mass = vec4<f32>(0.0, 0.0, 0.0, bodies[id.x].linear_velocity_inv_mass.w);
        bodies[id.x].angular_velocity = vec4<f32>(0.0, 0.0, 0.0, BODY_ASLEEP);
    } else {
        atomicAdd(&interval.awake, 1u);
    }
}
