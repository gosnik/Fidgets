// Deterministic small-graph coloring ported from constraint_schedule.glsl.
// robot_scratch and robot_contacts are declared by the host concatenation.

const ROBOT_COLOR_UNASSIGNED: u32 = 0xffffffffu;
const ROBOT_COLOR_LIMIT: u32 = 64u;
const ROBOT_COLOR_ROUNDS: u32 = 256u;

var<workgroup> robot_color_previous: array<u32, ROBOT_COLOR_BODY_CAPACITY>;
var<workgroup> robot_color_next: array<u32, ROBOT_COLOR_BODY_CAPACITY>;
var<workgroup> robot_color_writable: array<u32, ROBOT_COLOR_BODY_CAPACITY>;
var<workgroup> robot_color_fault: atomic<u32>;
var<workgroup> robot_color_remaining: atomic<u32>;
var<workgroup> robot_color_rounds: u32;
var<workgroup> robot_color_cached: bool;

fn robot_color_priority(value: u32) -> u32 {
    var hash = value;
    hash = hash ^ (hash >> 16u);
    hash = hash * 0x7feb352du;
    hash = hash ^ (hash >> 15u);
    hash = hash * 0x846ca68bu;
    return hash ^ (hash >> 16u);
}

fn robot_color_constraint_active(constraint: u32) -> bool {
    if ((constraint & 0x80000000u) != 0u) { return true; }
    if (constraint > 0x1fffffffu) {
        atomicStore(&robot_color_fault, 1u);
        return false;
    }
    let pair = constraint * 8u;
    if (pair >= arrayLength(&robot_contacts)) {
        atomicStore(&robot_color_fault, 1u);
        return false;
    }
    return robot_contacts[pair].ids.z != 0u;
}

fn color_robot_group(lane: u32, publish_to_solver: bool) {
    let count = params.body_count;
    if (lane == 0u) {
        robot_color_cached = atomicLoad(&robot_scratch.schedule.dirty) == 0u;
    }
    // The accepted bodies keep their inverse masses until reset. Topology
    // is immutable, and preparation invalidates changed dynamic edges.
    if (workgroupUniformLoad(&robot_color_cached)) { return; }
    if (lane == 0u) {
        atomicStore(&robot_color_fault, select(0u, 1u, count > ROBOT_COLOR_BODY_CAPACITY || arrayLength(&robot_scratch.adjacency) < 257u ||
            atomicLoad(&status.fault) != 0u));
        atomicStore(&robot_color_remaining, 0u);
        robot_color_rounds = 0u;
    }
    workgroupBarrier();

    if (lane < ROBOT_COLOR_BODY_CAPACITY) {
        robot_color_previous[lane] = ROBOT_COLOR_UNASSIGNED;
        robot_color_next[lane] = ROBOT_COLOR_UNASSIGNED;
        robot_color_writable[lane] = 0u;
        robot_scratch.colors[lane] = ROBOT_COLOR_UNASSIGNED;
    }
    if (lane < count && atomicLoad(&robot_color_fault) == 0u) {
        if (lane >= arrayLength(&bodies) || !finite_scalar(bodies[lane].linear_velocity_inv_mass.w) ||
            bodies[lane].linear_velocity_inv_mass.w < 0.0) {
            atomicStore(&robot_color_fault, 1u);
        } else if (bodies[lane].linear_velocity_inv_mass.w > 0.0) {
            robot_color_writable[lane] = 1u;
        }
        let start = robot_scratch.adjacency[lane];
        let end = robot_scratch.adjacency[lane + 1u];
        let arc_words = arrayLength(&robot_scratch.adjacency) - 257u;
        if (end < start || end > robot_scratch.adjacency[256u] || robot_scratch.adjacency[256u] > arc_words / 2u) { atomicStore(&robot_color_fault, 1u); }
    }
    workgroupBarrier();

    // Fixed vertices remain unassigned and consume no colors.
    for (var round = 1u; round <= ROBOT_COLOR_ROUNDS; round += 1u) {
        if (lane == 0u) { atomicStore(&robot_color_remaining, 0u); }
        workgroupBarrier();
        var candidate = ROBOT_COLOR_UNASSIGNED;
        if (lane < count && robot_color_writable[lane] != 0u && robot_color_previous[lane] == ROBOT_COLOR_UNASSIGNED &&
            robot_color_rounds == 0u && atomicLoad(&robot_color_fault) == 0u) {
            let start = robot_scratch.adjacency[lane];
            let end = robot_scratch.adjacency[lane + 1u];
            let rank = robot_color_priority(lane);
            var used_low = 0u;
            var used_high = 0u;
            var blocked = false;
            for (var arc = start; arc < end; arc += 1u) {
                let base = 257u + 2u * arc;
                let constraint = robot_scratch.adjacency[base];
                let neighbor = robot_scratch.adjacency[base + 1u];
                if (!robot_color_constraint_active(constraint)) { continue; }
                if (neighbor == ROBOT_STATIC_BODY) { continue; }
                if (neighbor >= count) {
                    atomicStore(&robot_color_fault, 1u);
                    break;
                }
                if (robot_color_writable[neighbor] == 0u) { continue; }
                let other = robot_color_previous[neighbor];
                if (other == ROBOT_COLOR_UNASSIGNED) {
                    let other_rank = robot_color_priority(neighbor);
                    if (other_rank > rank || (other_rank == rank && neighbor > lane)) { blocked = true; }
                } else if (other < 32u) {
                    used_low = used_low | (1u << other);
                } else if (other < ROBOT_COLOR_LIMIT) {
                    used_high = used_high | (1u << (other - 32u));
                } else {
                    atomicStore(&robot_color_fault, 1u);
                }
            }
            if (!blocked && atomicLoad(&robot_color_fault) == 0u) {
                for (var color = 0u; color < ROBOT_COLOR_LIMIT; color += 1u) {
                    var used = false;
                    if (color < 32u) { used = (used_low & (1u << color)) != 0u; }
                    else { used = (used_high & (1u << (color - 32u))) != 0u; }
                    if (!used) { candidate = color; break; }
                }
                if (candidate == ROBOT_COLOR_UNASSIGNED) { atomicStore(&robot_color_fault, 1u); }
            }
        }
        workgroupBarrier();
        if (lane < count) {
            robot_color_next[lane] = select(robot_color_previous[lane], candidate,
                candidate != ROBOT_COLOR_UNASSIGNED && atomicLoad(&robot_color_fault) == 0u);
        }
        workgroupBarrier();
        if (lane < count) {
            robot_color_previous[lane] = robot_color_next[lane];
            if (robot_color_writable[lane] != 0u && robot_color_next[lane] == ROBOT_COLOR_UNASSIGNED) {
                atomicAdd(&robot_color_remaining, 1u);
            }
        }
        workgroupBarrier();
        if (lane == 0u) {
            if (robot_color_rounds == 0u && (atomicLoad(&robot_color_remaining) == 0u ||
                atomicLoad(&robot_color_fault) != 0u)) {
                robot_color_rounds = round;
            }
        }
        if (workgroupUniformLoad(&robot_color_rounds) != 0u) { break; }
    }

    if (lane < ROBOT_COLOR_BODY_CAPACITY) { robot_scratch.colors[lane] = robot_color_previous[lane]; }
    workgroupBarrier();
    if (lane == 0u) {
        var maximum = 0u;
        var remaining = 0u;
        for (var body = 0u; body < count; body += 1u) {
            let color = robot_color_previous[body];
            if (robot_color_writable[body] != 0u) {
                if (color == ROBOT_COLOR_UNASSIGNED) { remaining += 1u; }
                else { maximum = max(maximum, color + 1u); }
            }
        }
        if (remaining != 0u) { atomicStore(&robot_color_fault, 1u); }
        if (robot_color_rounds == 0u) { robot_color_rounds = ROBOT_COLOR_ROUNDS; }
        if (atomicLoad(&robot_color_fault) != 0u) {
            // Keep the higher code of an interval that is already complete.
            atomicMax(&status.fault, 1u);
        } else {
            robot_scratch.schedule.colors = maximum;
            robot_scratch.schedule.rounds = select(0u, robot_color_rounds, maximum != 0u);
            atomicStore(&robot_scratch.schedule.dirty, 0u);
        }
    }
    // In the fused path the next operation consumes the schedule in
    // this workgroup. Cached colors used the preceding dispatch boundary.
    if (publish_to_solver) { storageBarrier(); }
}

@compute @workgroup_size(256)
fn robot_color(@builtin(local_invocation_id) local_id: vec3<u32>) {
    color_robot_group(local_id.x, false);
}
