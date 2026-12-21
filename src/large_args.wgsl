// Indirect dispatch sizes. An interval that has failed or already finished
// dispatches nothing further.
struct LargeStatus { fault: u32, completed_steps: u32, }
@group(0) @binding(0) var<storage, read> status: LargeStatus;
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<vec4<u32>>;
// schedule word, digit starts, blocks per digit, body count
@group(0) @binding(3) var<uniform> layout_words: vec4<u32>;

const SERIAL_COLOR: u32 = 8u;
fn groups(count: u32, size: u32) -> vec4<u32> { return vec4<u32>((count + size - 1u) / size, 1u, 1u, 0u); }

@compute @workgroup_size(1)
fn large_pair_args() {
    args[0] = groups(select(scratch[layout_words.x + 4u], 0u, status.fault != 0u), 64u);
}

@compute @workgroup_size(1)
fn large_color_args() {
    var colors = 0u;
    for (var color = 0u; color <= SERIAL_COLOR; color += 1u) {
        // The scanned histogram of the color sort holds each class's start.
        let start = scratch[layout_words.y + color * layout_words.z];
        let end = scratch[layout_words.y + (color + 1u) * layout_words.z];
        scratch[layout_words.w + color] = start;
        scratch[layout_words.w + color + 1u] = end;
        var count = end - start;
        if (count != 0u) { colors = color + 1u; }
        if (status.fault != 0u) { count = 0u; }
        // The serial class runs in one invocation.
        args[1u + color] = groups(select(count, min(count, 1u), color == SERIAL_COLOR), 64u);
    }
    if (status.fault == 0u) { scratch[layout_words.x] = colors; }
}
