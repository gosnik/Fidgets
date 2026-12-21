// Deformable terrain is carried in each static collider record. A zero
// sinkage exponent denotes the rigid-contact path.
struct RobotSoilMaterial {
    id: u32,
    friction: f32,
    friction_limit: f32,
    restitution: f32,
    pressure: vec4<f32>, // k_c, k_phi, exponent, viscous damping
    flow: vec4<f32>, // creep speed, maximum sinkage, minimum radius, bulldozing gain
};

fn robot_soil_material(collider: ColliderRecord, point: vec3<f32>) -> RobotSoilMaterial {
    if (collider.terrain.y == 0u || collider.terrain.z == 0u) {
        return RobotSoilMaterial(collider.terrain.x, collider.half_friction.w,
        collider.material.x, collider.material.y, collider.soil_a, collider.soil_b);
    }
    let geometry = robot_geometry(collider, robot_body(collider.ids.x, false));
    let local = transpose(geometry.orientation) * (point - geometry.center);
    var uv = vec2<f32>(0.5 + local.x / max(2.0 * geometry.extents.x, 1.0e-6),
        0.5 + local.z / max(2.0 * geometry.extents.z, 1.0e-6));
    if (geometry.kind == 3u) {
        uv = local.xz / max(vec2<f32>(collider.half_friction.x *
            f32(u32(collider.half_friction.y) - 1u), collider.half_friction.z *
            f32(u32(collider.center_radius.w) - 1u)), vec2<f32>(1.0e-6));
    }
    let rows = collider.terrain.y;
    let columns = collider.terrain.z;
    let extent = vec2<u32>(columns - 1u, rows - 1u);
    let cell = min(vec2<u32>(floor(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(extent) + 0.5)), extent);
    let sample = cell.y * columns + cell.x;
    let packed = robot_colliders[collider.terrain.w + sample / 32u];
    let lane = (sample % 32u) / 2u;
    var word = 0u;
    if (lane < 4u) { word = packed.ids[lane]; }
    else if (lane < 8u) { word = bitcast<u32>(packed.center_radius[lane - 4u]); }
    else if (lane < 12u) { word = bitcast<u32>(packed.rotation[lane - 8u]); }
    else if (lane < 16u) { word = bitcast<u32>(packed.half_friction[lane - 12u]); }
    else if (lane < 20u) { word = bitcast<u32>(packed.material[lane - 16u]); }
    else if (lane < 24u) { word = packed.terrain[lane - 20u]; }
    else if (lane < 28u) { word = bitcast<u32>(packed.soil_a[lane - 24u]); }
    else { word = bitcast<u32>(packed.soil_b[lane - 28u]); }
    let palette = (word >> (16u * (sample % 2u))) & 0xffffu;
    let material_offset = collider.terrain.w + (rows * columns + 31u) / 32u + palette;
    let material = robot_colliders[material_offset];
    return RobotSoilMaterial(material.ids.x, material.center_radius.x, material.center_radius.y,
        material.center_radius.z, material.rotation, material.half_friction);
}

// Extends a finite static terrain backing down to its firm layer without
// changing the authored upper face. Terrain contact generation consumes this.
fn robot_soil_depth(collider: ColliderRecord) -> f32 {
    return max(collider.material.z, collider.soil_b.y);
}
