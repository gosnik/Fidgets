// Combined staging and rigid prediction. The rigid shader supplies group 0.
// A lane records its accepted interior state, installs its own new wrench,
// and predicts from that body. Prediction reads no other body's state.
const JOINT_LANES: u32 = 10u;
const PHASE_COUNT: u32 = 5u;

// The joint records contain integer IDs and f32 payloads; copy as raw lanes.
@group(1) @binding(0) var<storage, read_write> live_joints: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read> phase_joints: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> phase_wrenches: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> interior_history: array<Body>;
// x = phase, y = actual body count, z = padded joint count, w = reserved.
@group(1) @binding(4) var<uniform> microstep: vec4<u32>;

@compute @workgroup_size(64)
fn microstep_predict(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let id = invocation.x;
    let phase = microstep.x;
    let body_count = microstep.y;
    let joint_count = microstep.z;
    if (phase >= PHASE_COUNT) { return; }

    if (id < joint_count) {
        let destination = id * JOINT_LANES;
        let source = (phase * joint_count + id) * JOINT_LANES;
        if (destination + JOINT_LANES <= arrayLength(&live_joints)
            && source + JOINT_LANES <= arrayLength(&phase_joints)) {
            for (var lane = 0u; lane < JOINT_LANES; lane += 1u) {
                live_joints[destination + lane] = phase_joints[source + lane];
            }
        }
    }

    if (id < body_count && id < arrayLength(&bodies)) {
        // Snapshot the previous accepted pose before applying this phase.
        if (phase > 0u) {
            let slot = (phase - 1u) * body_count + id;
            if (slot < arrayLength(&interior_history)) {
                interior_history[slot] = bodies[id];
            }
        }
        let wrench = (phase * body_count + id) * 2u;
        if (wrench + 2u <= arrayLength(&phase_wrenches)) {
            bodies[id].force = phase_wrenches[wrench];
            bodies[id].torque = phase_wrenches[wrench + 1u];
        }
    }
    predict_body(id);
}
