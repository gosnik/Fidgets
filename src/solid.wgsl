// Boxes and spheres around grains and material points.
// `w` lanes hold the shape, the bounding radius, inverse mass, friction, the
// generation and the largest inverse inertia.
struct Solid {
    position_shape: vec4f,
    half_radius: vec4f,
    rotation: vec4f,
    velocity_mass: vec4f,
    spin_friction: vec4f,
    inertia: vec4f,
    // Category, mask, group and generation.
    filter_bits: vec4u,
}

const SPHERE = 1.0;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    let t = cross(q.xyz, v) * 2.0;
    return v + t * q.w + cross(q.xyz, t);
}
fn unrotate(q: vec4f, v: vec3f) -> vec3f { return rotate(vec4f(-q.xyz, q.w), v); }
fn turned(q: vec4f, v: vec3f) -> vec4f {
    let next = q + 0.5 * vec4f(q.w * v + cross(v, q.xyz), -dot(v, q.xyz));
    return next * inverseSqrt(dot(next, next));
}

// A prescribed solid after a step. Coupling moves the others.
fn solid_moved(solid: Solid, dt: f32) -> Solid {
    var next = solid;
    if (solid.velocity_mass.w == 0.0) {
        next.position_shape += vec4f(solid.velocity_mass.xyz * dt, 0.0);
        if (any(solid.spin_friction.xyz != vec3f(0.0))) {
            next.rotation = turned(solid.rotation, solid.spin_friction.xyz * dt);
        }
    }
    return next;
}
