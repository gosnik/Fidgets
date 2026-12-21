// A dispatch boundary makes every candidate and the aggregate fault visible.
// One rejected body prevents all candidates from publishing for that interval.
@compute @workgroup_size(64)
fn commit(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if (atomicLoad(&status.fault) != 0u) {
        return;
    }
    commit_accepted_candidate(i);
}

fn commit_accepted_candidate(i: u32) {
    if (i < params.body_count) {
        bodies[i] = candidates[i];
    }
    if (i == 0u) {
        atomicAdd(&status.completed_steps, 1u);
    }
}
