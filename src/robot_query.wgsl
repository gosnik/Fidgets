// Batched nearest-ray queries for the robot collision slice.
// Capsule/box hits report the outward surface normal.  A ray beginning inside
// a shape returns its exit hit; a half-space reports its outward normal.

struct Ray {
    origin_max: vec4<f32>,
    direction: vec4<f32>,
    options: vec4<u32>,
};

struct RayResult {
    point_distance: vec4<f32>,
    normal: vec4<f32>,
    ids: vec4<u32>,
};

@group(2) @binding(0) var<storage, read> rays: array<Ray>;
@group(2) @binding(1) var<storage, read_write> ray_results: array<RayResult>;

fn query_miss() -> RayResult {
    return RayResult(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<u32>(0xffffffffu));
}

fn query_hit(t: f32, point: vec3<f32>, normal: vec3<f32>, collider: u32, body: u32) -> RayResult {
    return RayResult(vec4<f32>(point, t), vec4<f32>(normal, 0.0), vec4<u32>(collider, body, 0u, 0u));
}

struct SurfaceHit { distance: f32, normal: vec3<f32>, }

fn surface_miss() -> SurfaceHit {
    return SurfaceHit(-1.0, vec3<f32>(0.0));
}

fn in_ray_range(ray: Ray, distance: f32) -> bool {
    return distance >= 0.0 && distance <= ray.origin_max.w;
}

fn query_box(ray: Ray, box: RobotGeometry) -> SurfaceHit {
    let origin = transpose(box.orientation) * (ray.origin_max.xyz - box.center);
    let direction = transpose(box.orientation) * ray.direction.xyz;
    var near = -1.0e30;
    var far = 1.0e30;
    var entry_normal = vec3<f32>(0.0);
    var exit_normal = vec3<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let speed = direction[axis];
        if (abs(speed) < 1.0e-12) {
            if (abs(origin[axis]) > box.extents[axis]) { return surface_miss(); }
            continue;
        }
        let start = (-box.extents[axis] - origin[axis]) / speed;
        let end = (box.extents[axis] - origin[axis]) / speed;
        let sign = select(1.0, -1.0, speed > 0.0);
        if (min(start, end) > near) {
            near = min(start, end);
            entry_normal = sign * box.orientation[axis];
        }
        if (max(start, end) < far) {
            far = max(start, end);
            exit_normal = -sign * box.orientation[axis];
        }
        if (near > far) { return surface_miss(); }
    }
    if (in_ray_range(ray, near)) { return SurfaceHit(near, entry_normal); }
    if (near < 0.0 && in_ray_range(ray, far)) { return SurfaceHit(far, exit_normal); }
    return surface_miss();
}

fn query_capsule(ray: Ray, capsule: RobotGeometry) -> SurfaceHit {
    let axis = capsule.orientation[1];
    let origin = ray.origin_max.xyz - capsule.center;
    let direction = ray.direction.xyz;
    let origin_axis = dot(origin, axis);
    let direction_axis = dot(direction, axis);
    let origin_radial = origin - axis * origin_axis;
    let direction_radial = direction - axis * direction_axis;
    let speed_squared = dot(direction_radial, direction_radial);
    var best = 1.0e30;
    if (speed_squared > 1.0e-14) {
        let transverse = cross(origin_radial, direction_radial);
        let discriminant = speed_squared * capsule.radius * capsule.radius - dot(transverse, transverse);
        if (discriminant >= 0.0) {
            let along = -dot(origin_radial, direction_radial);
            let root = sqrt(discriminant);
            for (var k = 0u; k < 2u; k += 1u) {
                let distance = (along + select(-root, root, k == 1u)) / speed_squared;
                if (in_ray_range(ray, distance) && abs(origin_axis + distance * direction_axis) <= capsule.half_length) {
                    best = min(best, distance);
                }
            }
        }
    }
    for (var cap = 0u; cap < 2u; cap += 1u) {
        let sign = select(-1.0, 1.0, cap == 1u);
        let relative = origin - axis * (capsule.half_length * sign);
        let transverse = cross(relative, direction);
        let discriminant = capsule.radius * capsule.radius - dot(transverse, transverse);
        if (discriminant < 0.0) { continue; }
        let along = -dot(relative, direction);
        let root = sqrt(discriminant);
        for (var k = 0u; k < 2u; k += 1u) {
            let distance = along + select(-root, root, k == 1u);
            let axial = sign * dot(relative + distance * direction, axis);
            if (in_ray_range(ray, distance) && axial >= -capsule.radius * 1.0e-6) {
                best = min(best, distance);
            }
        }
    }
    if (!in_ray_range(ray, best)) { return surface_miss(); }
    let point = origin + direction * best;
    let spine = axis * clamp(dot(point, axis), -capsule.half_length, capsule.half_length);
    return SurfaceHit(best, normalize(point - spine));
}

fn query_plane(ray: Ray, plane: RobotGeometry) -> SurfaceHit {
    let normal = robot_plane_normal(plane);
    let denominator = dot(normal, ray.direction.xyz);
    if (abs(denominator) < 1.0e-12) { return surface_miss(); }
    let distance = dot(normal, plane.center - ray.origin_max.xyz) / denominator;
    if (!in_ray_range(ray, distance)) { return surface_miss(); }
    return SurfaceHit(distance, normal);
}

@compute @workgroup_size(64)
fn raycast(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= arrayLength(&rays) || index >= arrayLength(&ray_results)) { return; }
    let ray = rays[index];
    var best = query_miss();
    let ignored = ray.options.x;
    let terrain_only = ray.options.y != 0u;
    let mask = ray.options.z;
    let requested_collider = ray.options.w;
    for (var i = 0u; i < robot_colliders[0].ids.x; i += 1u) {
        if (requested_collider != ROBOT_STATIC_BODY && i != requested_collider) { continue; }
        let collider = robot_colliders[i + 1u];
        let body_index = collider.ids.x;
        if ((ignored != ROBOT_STATIC_BODY && body_index == ignored) || (collider.ids.z & mask) == 0u) { continue; }
        let is_terrain = body_index == ROBOT_STATIC_BODY;
        if (terrain_only && !is_terrain) { continue; }
        var body = Body(vec4<f32>(0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0),
            vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        if (!is_terrain) { body = bodies[body_index]; }
        let geometry = robot_geometry(collider, body);
        var hit = surface_miss();
        switch geometry.kind {
            case 0u: { hit = query_capsule(ray, geometry); }
            case 1u: { hit = query_box(ray, geometry); }
            case 2u: { hit = query_plane(ray, geometry); }
            case 3u: { hit = query_heightfield(ray, collider); }
            case 4u: {
                let result = robot_convex_ray(collider, geometry, ray.origin_max.xyz, ray.direction.xyz, ray.origin_max.w);
                hit = SurfaceHit(result.w, result.xyz);
            }
            default: {}
        }
        if (hit.distance >= 0.0 && finite3(hit.normal) &&
            (best.ids.x == ROBOT_STATIC_BODY || hit.distance < best.point_distance.w)) {
            let point = ray.origin_max.xyz + ray.direction.xyz * hit.distance;
            best = query_hit(hit.distance, point, hit.normal, i, body_index);
        }
    }
    ray_results[index] = best;
}
