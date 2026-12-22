// Adapted from the archived scene, mpm_surface_display and oit_resolve shaders.
struct View {
    view_projection: mat4x4f,
    // Eye, and opacity of the material.
    eye: vec4f,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var pattern_texture: texture_2d<f32>;
@group(0) @binding(2) var pattern_sampler: sampler;

struct Fragment {
    @builtin(position) position: vec4f,
    @location(0) normal: vec3f,
    @location(1) towards_eye: vec3f,
    @location(2) color: vec4f,
    @location(3) uv: vec2f,
    @location(4) finish: vec2f,
}

@vertex
fn mesh_vertex(
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) model_x: vec4f,
    @location(4) model_y: vec4f,
    @location(5) model_z: vec4f,
    @location(6) model_w: vec4f,
    @location(7) tint: vec4f,
    @location(8) material: vec4f,
) -> Fragment {
    let world = mat4x4f(model_x, model_y, model_z, model_w) * vec4f(position, 1.0);
    let cofactors = mat3x3f(
        cross(model_y.xyz, model_z.xyz),
        cross(model_z.xyz, model_x.xyz),
        cross(model_x.xyz, model_y.xyz),
    );
    var out: Fragment;
    out.position = view.view_projection * world;
    out.normal = normalize(cofactors * normal);
    out.towards_eye = view.eye.xyz - world.xyz;
    out.color = tint;
    out.uv = uv * material.z;
    out.finish = material.xy;
    return out;
}

@vertex
fn material_vertex(@location(0) position: vec4f, @location(1) normal: vec4f) -> Fragment {
    let world = position.xyz;
    let height = smoothstep(0.3, 0.9, world.z);
    var out: Fragment;
    out.position = view.view_projection * vec4f(world, 1.0);
    out.normal = normal.xyz;
    out.towards_eye = view.eye.xyz - world;
    out.color = vec4f(mix(vec3f(0.12, 0.86, 0.74), vec3f(0.66, 0.34, 1.0), height), view.eye.w);
    out.uv = world.xy * 3.0 + world.z;
    out.finish = vec2f(0.08, 1.0);
    return out;
}

fn lit(in: Fragment, front: bool) -> vec3f {
    let sample = textureSample(pattern_texture, pattern_sampler, in.uv).rgb;
    var pattern = sample.b;
    if (in.finish.y < 0.5) { pattern = sample.r; } else if (in.finish.y < 1.5) { pattern = sample.g; }
    var n = normalize(in.normal);
    if (!front) { n = -n; }
    let light = normalize(vec3f(-0.4, -0.5, 1.0));
    let eye = normalize(in.towards_eye);
    let roughness = in.finish.x;
    let diffuse = max(dot(n, light), 0.0);
    let specular = pow(max(dot(n, normalize(light + eye)), 0.0), mix(120.0, 18.0, roughness));
    let rim = pow(1.0 - max(dot(n, eye), 0.0), 3.0);
    let fill = vec3f(0.16, 0.21, 0.26) * max(0.0, dot(n, normalize(vec3f(1.0, 1.0, 0.5))));
    return in.color.rgb * pattern * (0.38 + 0.62 * diffuse + fill) +
        vec3f(0.42) * specular * (1.0 - roughness) + in.color.rgb * 0.12 * rim;
}

@fragment
fn surface(in: Fragment, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return vec4f(lit(in, front), in.color.a);
}

// Transparent layers in any order: colors add up while the alphas multiply.
struct Layer {
    @location(0) color: vec4f,
    @location(1) weight: vec4f,
}

@fragment
fn layer(in: Fragment, @builtin(front_facing) front: bool) -> Layer {
    let color = clamp(lit(in, front), vec3f(0.0), vec3f(1.0));
    let alpha = clamp(in.color.a, 0.0, 1.0);
    let weight = 0.25;
    return Layer(vec4f(color * alpha * weight, alpha), vec4f(alpha * weight, 0.0, 0.0, alpha));
}
