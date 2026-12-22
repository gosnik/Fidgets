// Indirect dispatch sizes. An interval that has failed or already finished
// dispatches nothing further.
struct LargeStatus { fault: u32, completed_steps: u32, }
@group(0) @binding(0) var<storage, read> status: LargeStatus;
@group(0) @binding(1) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<vec4<u32>>;
// schedule word, digit starts, blocks per digit, body count
@group(0) @binding(3) var<uniform> layout_words: vec4<u32>;

const USUAL_COLORS: u32 = 8u;
const SERIAL_COLOR: u32 = 14u;
const COLOR_BATCH: u32 = 4u;
const COLOR_LANES: u32 = 32u * COLOR_BATCH;
// Most contacts of a body that one lane takes by itself.
const FEW_ROWS: u32 = 12u;
fn groups(count: u32, size: u32) -> vec4<u32> { return vec4<u32>((count + size - 1u) / size, 1u, 1u, 0u); }

@compute @workgroup_size(1)
fn large_pair_args() {
    args[0] = groups(select(scratch[layout_words.x + 4u], 0u, status.fault != 0u), 64u);
}

@compute @workgroup_size(1)
fn large_color_args() {
    var colors = 0u;
    var rest = 0u;
    let crowded = scratch[layout_words.x + 6u] > FEW_ROWS;
    scratch[layout_words.x + 6u] = 0u;
    scratch[layout_words.x + 7u] = u32(crowded);
    let batch = select(COLOR_LANES, COLOR_BATCH, crowded);
    for (var color = 0u; color <= SERIAL_COLOR; color += 1u) {
        // The scanned histogram of the color sort holds each class's start.
        let start = scratch[layout_words.y + color * layout_words.z];
        let end = scratch[layout_words.y + (color + 1u) * layout_words.z];
        scratch[layout_words.w + color] = start;
        scratch[layout_words.w + color + 1u] = end;
        var count = end - start;
        if (count != 0u) { colors = color + 1u; }
        if (status.fault != 0u) { count = 0u; }
        // One workgroup takes the rare colors.
        if (color < USUAL_COLORS) { args[1u + color] = groups(count, batch); } else { rest += count; }
    }
    args[1u + USUAL_COLORS] = groups(min(rest, 1u), 1u);
    if (status.fault == 0u) { scratch[layout_words.x] = colors; }
}
