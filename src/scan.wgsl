// Prefix sums in the module's `index` array. Expects `batch` and `scan_skipped`.
// `half` marks sums that the module may skip.
struct Batch { base: u32, count: u32, stride: u32, half: u32, }

// Prefix sums in place. Every lane sums a run of 64 words at the batch's stride,
// from narrow strides to wide ones, and then spreads the sums back.
@compute @workgroup_size(64)
fn scan_up(@builtin(global_invocation_id) id: vec3u) {
    let first = id.x * 64u;
    if (first >= batch.count || scan_skipped()) { return; }
    var sum = 0u;
    for (var i = first; i < min(first + 64u, batch.count); i++) {
        let at = batch.base + (i + 1u) * batch.stride - 1u;
        sum += atomicLoad(&index[at]);
        atomicStore(&index[at], sum);
    }
}
@compute @workgroup_size(64)
fn scan_down(@builtin(global_invocation_id) id: vec3u) {
    let first = (id.x + 1u) * 64u;
    if (first >= batch.count || scan_skipped()) { return; }
    let before = atomicLoad(&index[batch.base + first * batch.stride - 1u]);
    for (var i = first; i < min(first + 63u, batch.count); i++) {
        atomicAdd(&index[batch.base + (i + 1u) * batch.stride - 1u], before);
    }
}
