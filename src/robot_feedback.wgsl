// Compact accepted observations after the final publish. The aggregate variant
// reads every active aggregate slot, including holes left by inactive manifold
// points, and leaves its full tail intact for an overflow fallback.
var<workgroup> feedback_count: atomic<u32>;

fn compact_feedback(aggregate: bool, lane: u32) {
    if (lane == 0u) { atomicStore(&feedback_count, 0u); }
    workgroupBarrier();
    let history_end = arrayLength(&robot_contacts);
    let aggregate_start = robot_colliders[0].ids.y;
    let compact_header = history_end + 1u;
    let end = select(arrayLength(&robot_observations), aggregate_start, aggregate_start != 0u);
    let capacity = end - compact_header - 1u;
    if (aggregate) {
        // Aggregate slots match the public pair/manifold layout. Scan every
        // slot instead of stopping at the first inactive point, because a
        // contact can be active in an earlier batch phase and absent later.
        for (var source = lane; source < history_end; source += 64u) {
            let contact = robot_observations[aggregate_start + source];
            if (contact.ids.z != 0u) {
                let index = atomicAdd(&feedback_count, 1u);
                if (index < capacity) {
                    robot_observations[compact_header + 1u + index] = contact;
                }
            }
        }
    } else {
        for (var first = lane * ROBOT_MANIFOLD_CAPACITY; first < history_end;
             first += 64u * ROBOT_MANIFOLD_CAPACITY) {
            for (var point = 0u; point < ROBOT_MANIFOLD_CAPACITY; point += 1u) {
                let contact = robot_observations[first + point];
                if (contact.ids.z == 0u) { break; }
                if (contact.normal_force.w > 0.0 || contact.point_gap.w <= 0.0) {
                    let index = atomicAdd(&feedback_count, 1u);
                    if (index < capacity) {
                        robot_observations[compact_header + 1u + index] = contact;
                    }
                }
            }
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        let schedule = select(
            robot_observations[history_end].ids,
            robot_observations[aggregate_start + history_end].ids,
            aggregate);
        // Normal compact feedback keeps its legacy [count, colors, rounds,
        // 0] header. Aggregate feedback records [count, accepted, colors,
        // rounds] so the host can retain exact multi-step normalization.
        robot_observations[compact_header].ids = select(
            vec4<u32>(atomicLoad(&feedback_count), schedule.xy, 0u),
            vec4<u32>(atomicLoad(&feedback_count), schedule.xyz),
            aggregate);
    }
}

@compute @workgroup_size(64)
fn robot_feedback(@builtin(local_invocation_index) lane: u32) {
    compact_feedback(false, lane);
}

@compute @workgroup_size(64)
fn robot_feedback_aggregate(@builtin(local_invocation_index) lane: u32) {
    compact_feedback(true, lane);
}
