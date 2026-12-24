// The elements of soft bodies, see matter/soft.rs. Those of a color share no
// point, and every color is a dispatch.

struct Element {
    // The third is NONE for a spring.
    nodes: vec4<u32>,
    // The columns of a matrix. Safari can't read one from a buffer.
    rest: array<vec4<f32>, 3>,
    // How strains along the axes answer to a stress. A spring has its length.
    give: vec3<f32>,
    // Compliances of the shape, and of the volume.
    soft: f32,
    turn: vec4<f32>,
    // The stress in the frame of the element, across and beside the diagonal.
    // A spring has its direction, and its push.
    stress: vec3<f32>,
    soft_volume: f32,
    shear: vec3<f32>,
    damping: f32,
}

@group(0) @binding(49) var<storage, read_write> elements: array<Element>;
@group(0) @binding(50) var<storage, read> element_order: array<u32>;

const SOFTEST: f32 = 0.4;

// `pass_number` has where the color starts and how many elements it has.
fn element_at(id: u32) -> u32 {
    if (id >= pass_number.y) { return NONE; }
    let at = element_order[pass_number.x + id];
    if (pieces[piece_of(elements[at].nodes.x)].asleep != 0u) { return NONE; }
    return at;
}

fn rest_of(e: u32) -> mat3x3<f32> {
    return mat3x3<f32>(elements[e].rest[0].xyz, elements[e].rest[1].xyz, elements[e].rest[2].xyz);
}

// How the stretch changes with each corner.
fn slopes_of(rest: mat3x3<f32>) -> mat4x3<f32> {
    let b = transpose(rest);
    return mat4x3<f32>(-(b[0] + b[1] + b[2]), b[0], b[1], b[2]);
}

fn symmetric(diagonal: vec3<f32>, beside: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(diagonal.x, beside.x, beside.z), vec3<f32>(beside.x, diagonal.y, beside.y),
        vec3<f32>(beside.z, beside.y, diagonal.z));
}

fn push_node(node: u32, push: vec3<f32>) {
    pulls[node] += vec4<f32>(push, 0.0);
    speeds[node] += vec4<f32>(pulls[node].w * push, 0.0);
}

// Move a node by an impulse that acted for the whole substep.
fn shift_node(node: u32, push: vec3<f32>) {
    pulls[node] += vec4<f32>(push / matter.step, 0.0);
    spots[node] += vec4<f32>(pulls[node].w * push, 0.0);
}

@compute @workgroup_size(64)
fn warm_elements(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = element_at(id.x);
    if (at == NONE) { return; }
    let nodes = elements[at].nodes;
    if (nodes.z == NONE) {
        let push = elements[at].shear.x / matter.step * elements[at].stress;
        push_node(nodes.x, -push);
        push_node(nodes.y, push);
        return;
    }
    let slopes = slopes_of(rest_of(at));
    let stress = matrix(elements[at].turn) * symmetric(elements[at].stress, elements[at].shear);
    for (var k = 0u; k < 4u; k += 1u) { push_node(nodes[k], stress * slopes[k] / matter.step); }
}

// Follow the rotation in a stretch, starting from the last one.
fn follow(from_turn: vec4<f32>, stretch: mat3x3<f32>) -> vec4<f32> {
    var turn = from_turn;
    for (var round = 0u; round < 4u; round += 1u) {
        let r = matrix(turn);
        let twist = cross(r[0], stretch[0]) + cross(r[1], stretch[1]) + cross(r[2], stretch[2]);
        let size = dot(r[0], stretch[0]) + dot(r[1], stretch[1]) + dot(r[2], stretch[2]);
        let change = twist / (abs(size) + 1.0e-9);
        turn = normalize(times(vec4<f32>(0.5 * change, 1.0), turn));
        if (dot(change, change) < 1.0e-10) { break; }
    }
    return turn;
}

struct Stress { diagonal: vec3<f32>, beside: vec3<f32>, }

// The stress that takes back a strain as far as its softness lets it.
fn answer(strain: mat3x3<f32>, give: vec3<f32>, soft: f32) -> Stress {
    let beside = 0.5 * vec3<f32>(strain[0].y + strain[1].x, strain[1].z + strain[2].y, strain[2].x + strain[0].z);
    return Stress(-vec3<f32>(strain[0].x, strain[1].y, strain[2].z) / (give + soft),
        -beside / (0.5 * (give + give.yzx) + soft));
}

@compute @workgroup_size(64)
fn solve_elements(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = element_at(id.x);
    if (at == NONE) { return; }
    let e = elements[at];
    let square = matter.step * matter.step;
    if (e.nodes.z == NONE) {
        let apart = spots[e.nodes.y].xyz - spots[e.nodes.x].xyz;
        let long = length(apart);
        if (long <= 1.0e-9) { return; }
        let along = apart / long;
        let give = pulls[e.nodes.x].w + pulls[e.nodes.y].w;
        let soft = max(e.soft / square, SOFTEST * give);
        let more = -(long - e.give.x + soft * e.shear.x) / (give + soft);
        elements[at].stress = along;
        elements[at].shear.x = e.shear.x + more;
        shift_node(e.nodes.x, -more * along);
        shift_node(e.nodes.y, more * along);
        return;
    }
    let rest = rest_of(at);
    let slopes = slopes_of(rest);
    // The sum of the slopes is zero, so that the first corner can be the
    // origin, which keeps small strains far from it exact.
    let origin = spots[e.nodes.x].xyz;
    var edges: mat3x3<f32>;
    for (var k = 0u; k < 3u; k += 1u) { edges[k] = spots[e.nodes[k + 1u]].xyz - origin; }
    let stretch = edges * rest;
    let turn = follow(e.turn, stretch);
    let r = matrix(turn);
    let straight = transpose(r) * stretch;
    let ease = max(SOFTEST * max(e.give.x, max(e.give.y, e.give.z)) * square / e.soft, 1.0);
    let soft = ease * e.soft / square;
    let soft_volume = ease * e.soft_volume / square;
    // The strain without the stress so far.
    var strain = straight;
    for (var k = 0u; k < 3u; k += 1u) { strain[k][k] -= 1.0 + e.stress[k] * e.give[k]; }
    // `answer` takes the mean of both sides.
    let around = e.shear * (e.give + e.give.yzx);
    strain[1].x -= around.x;
    strain[2].y -= around.y;
    strain[0].z -= around.z;
    let own = vec3<f32>(strain[0].x, strain[1].y, strain[2].z);
    let parts = 1.0 / (e.give + soft);
    let volume = -soft * dot(own, parts) / (soft_volume + soft * dot(e.give, parts));
    for (var k = 0u; k < 3u; k += 1u) { strain[k][k] += volume * e.give[k]; }
    var push = answer(strain, e.give, soft);
    push.diagonal += volume;
    let more = r * symmetric(push.diagonal - e.stress, push.beside - e.shear);
    elements[at].turn = turn;
    elements[at].stress = push.diagonal;
    elements[at].shear = push.beside;
    for (var k = 0u; k < 4u; k += 1u) { shift_node(e.nodes[k], more * slopes[k]); }
}

// The velocity that the elements gave.
@compute @workgroup_size(64)
fn follow_elements(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= matter.points || kept[i].w <= 0.0) { return; }
    speeds[i] += vec4<f32>((spots[i].xyz - next[i].xyz) / matter.step, 0.0);
}

// Slow down changes of the strain, but no rotation.
@compute @workgroup_size(64)
fn damp_elements(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = element_at(id.x);
    if (at == NONE) { return; }
    let e = elements[at];
    if (e.damping == 0.0) { return; }
    let soft = e.soft / (matter.step * e.damping);
    if (e.nodes.z == NONE) {
        let rate = dot(speeds[e.nodes.y].xyz - speeds[e.nodes.x].xyz, e.stress);
        let push = -rate / (pulls[e.nodes.x].w + pulls[e.nodes.y].w + soft);
        push_node(e.nodes.x, -push * e.stress);
        push_node(e.nodes.y, push * e.stress);
        return;
    }
    let rest = rest_of(at);
    let slopes = slopes_of(rest);
    let r = matrix(e.turn);
    let origin = speeds[e.nodes.x].xyz;
    var edges: mat3x3<f32>;
    for (var k = 0u; k < 3u; k += 1u) { edges[k] = speeds[e.nodes[k + 1u]].xyz - origin; }
    let found = answer(transpose(r) * (edges * rest), e.give, soft);
    let push = r * symmetric(found.diagonal, found.beside);
    for (var k = 0u; k < 4u; k += 1u) { push_node(e.nodes[k], push * slopes[k]); }
}

@compute @workgroup_size(64)
fn carry_elements(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= matter.elements) { return; }
    if (elements[at].nodes.z == NONE) {
        elements[at].shear.x *= matter.stress_carry;
    } else {
        elements[at].stress *= matter.stress_carry;
        elements[at].shear *= matter.stress_carry;
    }
}
