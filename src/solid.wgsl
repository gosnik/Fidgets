// Shapes around grains and material points.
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
// Coupled worlds also have solids on the negative side of the local Y axis, and
// capsules along it with their radius and half length in `half_radius.xy`.
const HALF_SPACE = 2.0;
const CAPSULE = 3.0;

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

struct Surface { normal: vec3f, distance: f32, }

// Signed distance of a point to a solid, and the normal there.
fn surface_of(solid: Solid, point: vec3f) -> Surface {
    var local = unrotate(solid.rotation, point - solid.position_shape.xyz);
    let half = solid.half_radius.xyz;
    let shape = solid.position_shape.w;
    var surface: Surface;
    if (shape == HALF_SPACE) {
        surface.normal = vec3f(0.0, 1.0, 0.0);
        surface.distance = local.y;
    } else if (shape == SPHERE || shape == CAPSULE) {
        if (shape == CAPSULE) { local.y -= clamp(local.y, -half.y, half.y); }
        let radius = length(local);
        surface.normal = vec3f(0.0, 0.0, 1.0);
        if (radius > 1.0e-8) { surface.normal = local / radius; }
        surface.distance = radius - half.x;
    } else {
        let delta = local - clamp(local, -half, half);
        surface.distance = length(delta);
        if (surface.distance > 0.0) {
            surface.normal = delta / surface.distance;
        } else {
            var axis = 0u;
            for (var k = 1u; k < 3u; k++) {
                if (half[k] - abs(local[k]) < half[axis] - abs(local[axis])) { axis = k; }
            }
            surface.normal[axis] = select(-1.0, 1.0, local[axis] >= 0.0);
            surface.distance = abs(local[axis]) - half[axis];
        }
    }
    surface.normal = rotate(solid.rotation, surface.normal);
    return surface;
}
