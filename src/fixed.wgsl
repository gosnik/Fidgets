// 64-bit fixed-point numbers, whose sums do not depend on the order.

// Low and high words, then whether the value fits.
fn fixed_split(value: f32) -> vec3u {
    let size = abs(value);
    if (!(size < 2.0e9)) { return vec3u(0u); }
    var high = u32(size);
    var low = u32(fract(size) * 4294967296.0);
    if (value < 0.0) {
        low = ~low + 1u;
        high = ~high + u32(low == 0u);
    }
    return vec3u(low, high, 1u);
}

fn fixed_value(words: vec2u) -> f32 {
    var low = words.x;
    var high = words.y;
    let negative = (high & 0x80000000u) != 0u;
    if (negative) {
        low = ~low + 1u;
        high = ~high + u32(low == 0u);
    }
    let size = f32(high) + f32(low) / 4294967296.0;
    return select(size, -size, negative);
}
