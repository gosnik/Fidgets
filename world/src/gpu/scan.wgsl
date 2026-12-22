// Replaces every number by the sum of all before it, for up to 65,536.

@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;
@group(0) @binding(1) var<storage, read_write> sums: array<u32>;
// Zero if there is nothing to do.
@group(1) @binding(0) var<uniform> wanted: vec4<u32>;

const LANES: u32 = 256u;
var<workgroup> shared_numbers: array<u32, LANES>;

fn number_at(at: u32) -> u32 {
    if (at < arrayLength(&numbers)) { return numbers[at]; }
    return 0u;
}

// Leaves the sums up to and including each lane.
fn add_up(lane: u32) {
    for (var width = 1u; width < LANES; width *= 2u) {
        workgroupBarrier();
        let half = (lane / width) % 2u;
        if (half == 1u) { shared_numbers[lane] += shared_numbers[(lane / width) * width - 1u]; }
    }
    workgroupBarrier();
}

@compute @workgroup_size(LANES)
fn sum_blocks(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    if (wanted.x == 0u) { return; }
    shared_numbers[lane] = number_at(group.x * LANES + lane);
    add_up(lane);
    if (lane == LANES - 1u) { sums[group.x] = shared_numbers[lane]; }
}

@compute @workgroup_size(LANES)
fn sum_sums(@builtin(local_invocation_index) lane: u32) {
    if (wanted.x == 0u) { return; }
    let own = sums[lane];
    shared_numbers[lane] = own;
    add_up(lane);
    sums[lane] = shared_numbers[lane] - own;
}

@compute @workgroup_size(LANES)
fn spread_sums(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    if (wanted.x == 0u) { return; }
    let at = group.x * LANES + lane;
    let own = number_at(at);
    shared_numbers[lane] = own;
    add_up(lane);
    if (at < arrayLength(&numbers)) { numbers[at] = sums[group.x] + shared_numbers[lane] - own; }
}
