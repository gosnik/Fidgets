// Prefix sums in the module's `index` array. Expects `batch` and `scan_base`,
// the first word. `half` tells the module where that is.
struct Batch { base: u32, count: u32, stride: u32, half: u32, }

// Prefix sums in place. Every lane sums a run of 64 words at the batch's stride,
// from narrow strides to wide ones, and then spreads the sums back.
@compute @workgroup_size(64)
fn scan_up(@builtin(global_invocation_id) id: vec3u) {
    let first = id.x * 64u;
    if (first >= batch.count) { return; }
    let base = scan_base();
    var sum = 0u;
    for (var i = first; i < min(first + 64u, batch.count); i++) {
        let at = base + (i + 1u) * batch.stride - 1u;
        sum += atomicLoad(&index[at]);
        atomicStore(&index[at], sum);
    }
}
@compute @workgroup_size(64)
fn scan_down(@builtin(global_invocation_id) id: vec3u) {
    let first = (id.x + 1u) * 64u;
    if (first >= batch.count) { return; }
    let base = scan_base();
    let before = atomicLoad(&index[base + first * batch.stride - 1u]);
    for (var i = first; i < min(first + 63u, batch.count); i++) {
        atomicAdd(&index[base + (i + 1u) * batch.stride - 1u], before);
    }
}
