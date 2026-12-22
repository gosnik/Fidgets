// Adapted from the archived oit_resolve shader.
@group(0) @binding(0) var layers: texture_2d<f32>;
@group(0) @binding(1) var weights: texture_2d<f32>;

@vertex
fn whole_view(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn resolve(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(at.xy);
    let sum = textureLoad(layers, pixel, 0);
    let weight = textureLoad(weights, pixel, 0).r;
    let average = select(vec3f(0.0), clamp(sum.rgb / max(weight, 1.0e-6), vec3f(0.0), vec3f(1.0)), weight > 0.0);
    return vec4f(average, 1.0 - clamp(sum.a, 0.0, 1.0));
}
