struct Particle {
    position_mass: vec4f, // xyz and inverse mass
    velocity: vec4f,
}

struct Params {
    gravity_dt: vec4f,
    grab_target: vec3f,
    grab_index: u32,
    rest_length: f32,
    alpha: f32,
    decay: f32,
    iterations: u32,
}

struct Status {
    fault: atomic<u32>,
    completed: u32,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> status: Status;

// One workgroup owns a chain. The accepted buffer remains untouched until
// every lane has checked its candidate. Workgroup memory starts zeroed,
// so link multipliers persist across iterations only within this interval.
var<workgroup> predicted: array<vec4f, 256>;
var<workgroup> lambda: array<f32, 256>;

@compute @workgroup_size(64)
fn chain_step(@builtin(local_invocation_index) lane: u32) {
    let count = arrayLength(&particles);
    let dt = params.gravity_dt.w;
    for (var i = lane; i < count; i += 64u) {
        let p = particles[i];
        var x = p.position_mass.xyz;
        if (p.position_mass.w > 0.0) {
            var v = p.velocity.xyz * params.decay + params.gravity_dt.xyz * dt;
            if (i == params.grab_index) {
                v += (120.0 * (params.grab_target - x) - 8.0 * v) * dt;
            }
            x += v * dt;
        }
        predicted[i] = vec4f(x, p.position_mass.w);
    }
    workgroupBarrier();

    for (var iter = 0u; iter < params.iterations; iter++) {
        for (var color = 0u; color < 2u; color++) {
            // Same-color links have disjoint endpoints.
            for (var i = 2u * lane + color; i + 1u < count; i += 128u) {
                let a = predicted[i];
                let b = predicted[i + 1u];
                let delta = b.xyz - a.xyz;
                let len = length(delta);
                let weight = a.w + b.w;
                if (len >= 1e-7 && weight > 0.0) {
                    let dl = (params.rest_length - len - params.alpha * lambda[i])
                           / (weight + params.alpha);
                    lambda[i] += dl;
                    let correction = dl * (delta / len);
                    predicted[i] = vec4f(a.xyz - a.w * correction, a.w);
                    predicted[i + 1u] = vec4f(b.xyz + b.w * correction, b.w);
                }
            }
            workgroupBarrier();
        }
    }

    for (var i = lane; i < count; i += 64u) {
        let x = predicted[i].xyz;
        let v = (x - particles[i].position_mass.xyz) / dt;
        if (!(all(abs(x) <= vec3f(1073741824.0)) && all(abs(v) <= vec3f(1048576.0)))) {
            atomicStore(&status.fault, 1u);
        }
    }
    storageBarrier();
    if (atomicLoad(&status.fault) == 0u) {
        for (var i = lane; i < count; i += 64u) {
            let v = (predicted[i].xyz - particles[i].position_mass.xyz) / dt;
            particles[i] = Particle(predicted[i], vec4f(v, 0.0));
        }
        if (lane == 0u) {
            status.completed++;
        }
    }
}
