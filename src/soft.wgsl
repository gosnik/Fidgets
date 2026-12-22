// Colored XPBD over any number of workgroups. Ported from elastic_solve.glsl
// and the node limits of elastic.glsl.
struct Accepted { position_mass: vec4f, velocity: vec4f, }
struct Work {
    position: vec4f,
    predicted: vec4f,
    // Velocity after gravity and forces, which the constraints then correct.
    inertial: vec4f,
    // Set by the host or a coupling stage.
    force: vec4f,
}
struct Constraint {
    nodes: vec4u,
    // Rest length or volume and compliance. Targets hold their slot in `slot`.
    rest: f32, compliance: f32, kind: u32, slot: u32,
}
struct Multiplier { trial: vec4f, accepted: vec4f, }
struct Params {
    gravity_dt: vec4f,
    counts: vec4u, // nodes, constraints, held node, iterations
    limits: vec4f, // decay, speed, displacement, floor friction factor
    planes: vec4f, // floor and platen heights, platen half extents
    held: vec4f,   // target and gain
}
// One color, or for soft_project_colors the place of its batches behind the
// constraints, whether to take all iterations and whether nodes have limits.
struct Batch { first: u32, count: u32, repeated: u32, limited: u32, }
struct Status { fault: atomic<u32>, completed: u32, }

@group(0) @binding(0) var<storage, read_write> accepted: array<Accepted>;
@group(0) @binding(1) var<storage, read_write> work: array<Work>;
@group(0) @binding(2) var<storage, read> constraints: array<Constraint>;
@group(0) @binding(3) var<storage, read_write> multipliers: array<Multiplier>;
@group(0) @binding(4) var<storage, read> targets: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> status: Status;
@group(0) @binding(6) var<uniform> params: Params;
@group(1) @binding(0) var<uniform> batch: Batch;

const EDGE = 0u;
const VOLUME = 1u;
const TARGET = 2u;
const SURFACE = 3u;

// Comparisons with NaN are false, so this refuses NaN and infinity.
fn finite3(v: vec3f) -> bool { return all(abs(v) <= vec3f(3.4e38)); }
fn fail() { atomicStore(&status.fault, 1u); }
fn live() -> bool { return atomicLoad(&status.fault) == 0u; }

@compute @workgroup_size(64)
fn soft_predict(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || !live()) { return; }
    let p = accepted[id.x].position_mass;
    let dt = params.gravity_dt.w;
    var velocity = accepted[id.x].velocity.xyz;
    var next = p.xyz;
    var inertial = vec3f(0.0);
    if (p.w > 0.0) {
        velocity += work[id.x].force.xyz * (dt * p.w);
        inertial = velocity + params.gravity_dt.xyz * dt;
        // Rounded like the prediction of a body, so what is attached to one
        // stays with it even if a step moves it by less than its last digit.
        next += inertial * dt;
    }
    if (!finite3(next) || !finite3(inertial)) { fail(); return; }
    work[id.x].position = vec4f(next, p.w);
    work[id.x].predicted = vec4f(next, p.w);
    work[id.x].inertial = vec4f(inertial, 0.0);
}

// Begin or repeat the solve at the prediction.
@compute @workgroup_size(64)
fn soft_reset(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x < params.counts.x) {
        work[id.x].position = vec4f(work[id.x].predicted.xyz, work[id.x].position.w);
    }
    if (id.x < params.counts.y) { multipliers[id.x].trial = vec4f(0.0); }
}

fn move_node(node: u32, correction: vec3f) {
    // Fixed nodes may be shared by lanes of one color, so never write them.
    if (work[node].position.w > 0.0) {
        work[node].position = vec4f(work[node].position.xyz + correction, work[node].position.w);
    }
}

fn project_edge(c: Constraint, index: u32) {
    let a = work[c.nodes.x].position;
    let b = work[c.nodes.y].position;
    let delta = b.xyz - a.xyz;
    let len = length(delta);
    let dt = params.gravity_dt.w;
    let alpha = c.compliance / (dt * dt);
    let response = a.w + b.w + alpha;
    if (len < 1e-7 || response <= 0.0) { return; }
    let lambda = multipliers[index].trial.x;
    let step = (-(len - c.rest) - alpha * lambda) / response;
    multipliers[index].trial.x = lambda + step;
    move_node(c.nodes.x, -delta * (a.w * step / len));
    move_node(c.nodes.y, delta * (b.w * step / len));
}

fn project_volume(c: Constraint, index: u32) {
    let pa = work[c.nodes.x].position;
    let pb = work[c.nodes.y].position;
    let pc = work[c.nodes.z].position;
    let pd = work[c.nodes.w].position;
    let b = pb.xyz - pa.xyz;
    let c_edge = pc.xyz - pa.xyz;
    let d = pd.xyz - pa.xyz;
    let gb = cross(c_edge, d) / 6.0;
    let gc = cross(d, b) / 6.0;
    let gd = cross(b, c_edge) / 6.0;
    let ga = -gb - gc - gd;
    let dt = params.gravity_dt.w;
    let alpha = c.compliance / (dt * dt);
    let response = alpha + pa.w * dot(ga, ga) + pb.w * dot(gb, gb) + pc.w * dot(gc, gc) + pd.w * dot(gd, gd);
    if (response <= 0.0) { return; }
    let lambda = multipliers[index].trial.x;
    let volume = dot(b, cross(c_edge, d)) / 6.0;
    let step = (-(volume - c.rest) - alpha * lambda) / response;
    multipliers[index].trial.x = lambda + step;
    move_node(c.nodes.x, ga * (pa.w * step));
    move_node(c.nodes.y, gb * (pb.w * step));
    move_node(c.nodes.z, gc * (pc.w * step));
    move_node(c.nodes.w, gd * (pd.w * step));
}

fn project_target(c: Constraint, index: u32) {
    let goal = targets[c.slot];
    if (goal.w <= 0.0) { return; }
    let p = work[c.nodes.x].position;
    let dt = params.gravity_dt.w;
    let alpha = 1.0 / (goal.w * dt * dt);
    let lambda = multipliers[index].trial.xyz;
    let step = (-(p.xyz - goal.xyz) - lambda * alpha) / (p.w + alpha);
    multipliers[index].trial = vec4f(lambda + step, 0.0);
    move_node(c.nodes.x, step * p.w);
}

// Four lanes per slot: weights and stiffness, normal and limit, tangential
// anchor and friction bound, and an unused one. Zero stiffness is inactive.
fn project_surface(c: Constraint, index: u32) {
    let weights = targets[c.slot];
    if (weights.w <= 0.0) { return; }
    let plane = targets[c.slot + 1u];
    let friction = targets[c.slot + 2u];
    let pa = work[c.nodes.x].position;
    let pb = work[c.nodes.y].position;
    let pc = work[c.nodes.z].position;
    let dt = params.gravity_dt.w;
    let alpha = 1.0 / (weights.w * dt * dt);
    let response = alpha + pa.w * weights.x * weights.x + pb.w * weights.y * weights.y + pc.w * weights.z * weights.z;
    let point = pa.xyz * weights.x + pb.xyz * weights.y + pc.xyz * weights.z;
    let old = multipliers[index].trial;
    let gap = plane.w - dot(point, plane.xyz);
    let normal = max(0.0, old.x + (-gap - alpha * old.x) / response);
    var tangential = vec3f(0.0);
    if (friction.w > 0.0) {
        let offset = point - friction.xyz;
        let error = offset - plane.xyz * dot(offset, plane.xyz);
        tangential = old.yzw + (-error - old.yzw * alpha) / response;
        let size = length(tangential);
        if (size > friction.w) { tangential *= friction.w / size; }
    }
    multipliers[index].trial = vec4f(normal, tangential);
    let correction = -plane.xyz * (normal - old.x) + (tangential - old.yzw);
    move_node(c.nodes.x, correction * (pa.w * weights.x));
    move_node(c.nodes.y, correction * (pb.w * weights.y));
    move_node(c.nodes.z, correction * (pc.w * weights.z));
}

@compute @workgroup_size(64)
fn soft_project(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < batch.count && live()) { project(batch.first + id.x); }
}

fn project(index: u32) {
    let c = constraints[index];
    switch (c.kind) {
        case EDGE: { project_edge(c, index); }
        case VOLUME: { project_volume(c, index); }
        case TARGET: { project_target(c, index); }
        default: { project_surface(c, index); }
    }
}

const LANES = 128u;

// Small colors one after the other in one workgroup, which is much shorter than
// waiting for that many dispatches.
@compute @workgroup_size(LANES)
fn soft_project_colors(@builtin(local_invocation_index) lane: u32) {
    let running = live();
    let turns = select(1u, params.counts.w, batch.repeated == 1u);
    for (var turn = 0u; turn < turns; turn++) {
        for (var color = 0u; color < batch.count; color++) {
            // First constraint and their number.
            let members = constraints[batch.first + color].nodes.xy;
            if (running) {
                for (var i = lane; i < members.y; i += LANES) { project(members.x + i); }
            }
            storageBarrier();
            workgroupBarrier();
        }
        if (batch.limited == 1u) {
            if (running) {
                for (var node = lane; node < params.counts.x; node += LANES) { limit_node(node); }
            }
            storageBarrier();
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(64)
fn soft_limit(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < params.counts.x && live()) { limit_node(id.x); }
}

// The held node, the floor and the platen act directly on positions.
fn limit_node(node: u32) {
    var p = work[node].position;
    if (p.w == 0.0) { return; }
    if (node == params.counts.z) {
        p = vec4f(p.xyz + (params.held.xyz - p.xyz) * params.held.w, p.w);
    }
    p.z = max(p.z, params.planes.x);
    if (abs(p.x) < params.planes.z && abs(p.y) < params.planes.w) { p.z = min(p.z, params.planes.y); }
    work[node].position = p;
}

@compute @workgroup_size(64)
fn soft_check(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x || !live()) { return; }
    let w = work[id.x];
    var velocity = vec3f(0.0);
    if (w.position.w > 0.0) {
        velocity = (w.inertial.xyz + (w.position.xyz - w.predicted.xyz) / params.gravity_dt.w) * params.limits.x;
        if (w.position.z <= params.planes.x + 0.001) {
            velocity = vec3f(velocity.xy * params.limits.w, velocity.z);
        }
    }
    let moved = w.position.xyz - accepted[id.x].position_mass.xyz;
    if (!(finite3(w.position.xyz) && length(velocity) <= params.limits.y && length(moved) <= params.limits.z)) {
        fail();
        return;
    }
    work[id.x].inertial = vec4f(velocity, 0.0);
}

@compute @workgroup_size(64)
fn soft_commit(@builtin(global_invocation_id) id: vec3u) {
    if (!live()) { return; }
    if (id.x < params.counts.x) {
        accepted[id.x] = Accepted(work[id.x].position, work[id.x].inertial);
    }
    if (id.x < params.counts.y) { multipliers[id.x].accepted = multipliers[id.x].trial; }
    if (id.x == 0u) { status.completed += 1u; }
}
