// Bekker pressure-sinkage, with the rounded-foot patch area and flow law
// used by RNE. All distances are measured along the contact normal.
fn soil_contact_area(depth: f32, radius: f32) -> f32 {
    let z = min(depth, radius);
    return 3.14159265359 * z * (2.0 * radius - z);
}

fn soil_static_bearing(depth: f32, radius: f32, pressure: vec3<f32>) -> f32 {
    if (depth <= 0.0) { return 0.0; }
    return soil_contact_area(depth, radius) *
        (pressure.x / radius + pressure.y) * pow(depth, pressure.z);
}

fn soil_equilibrium_depth(load: f32, radius: f32, pressure: vec3<f32>, max_depth: f32) -> f32 {
    if (load <= 0.0) { return 0.0; }
    var low = 0.0;
    var high = max_depth;
    // 20 iterations give sub-micrometre resolution for metre-scale layers.
    for (var i = 0u; i < 20u; i += 1u) {
        let middle = 0.5 * (low + high);
        if (soil_static_bearing(middle, radius, pressure) < load) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return high;
}

struct SoilStep {
    depth: f32,
    creep: f32,
    capacity: f32,
    bulldozing: f32,
    offset: f32,
}

fn soil_step(gap: f32, speed: f32, radius: f32, pressure: vec4<f32>, flow: vec4<f32>,
    previous: vec4<f32>, previous_load: f32, matched: bool) -> SoilStep {
    let sinkage = max(0.0, -gap);
    let max_depth = flow.y;
    let bulldozing = flow.w * min(1.0, sinkage / radius);
    let bearing_depth = max(0.0, sinkage - previous.y);
    let static_load = soil_static_bearing(bearing_depth, radius, pressure.xyz);
    var reference_depth = sinkage;
    if (matched) {
        let yielded = soil_equilibrium_depth(previous_load, radius, pressure.xyz, max_depth) + previous.y;
        reference_depth = max(previous.x, min(sinkage, yielded));
    }
    var load_ratio = 0.0;
    if (previous_load > 0.0) {
        load_ratio = min(1.0, previous_load / max(1.0e-12, static_load));
    }
    let creep = min(max_depth, previous.y + flow.x * load_ratio * params.dt);
    if (sinkage >= max_depth) {
        return SoilStep(max_depth, creep, CONTACT_UNCAPPED, bulldozing, max_depth);
    }
    let depth = min(max_depth, reference_depth);
    if (gap + min(0.0, speed * params.dt) <= -max_depth) {
        // A speculative firm-layer contact must never record plastic
        // displacement ahead of the currently observed soil penetration.
        return SoilStep(depth, creep, CONTACT_UNCAPPED, bulldozing, max_depth);
    }
    let capacity = static_load + soil_contact_area(bearing_depth, radius) * pressure.w * max(0.0, -speed);
    return SoilStep(depth, creep, min(capacity, CONTACT_UNCAPPED), bulldozing, depth);
}
