// Slime, see matter/slime.rs. The grid is in blocks of 4 x 4 x 4 nodes, which
// are found through a hash table. The sums at its nodes are whole numbers.

struct Flow {
    // The columns of a matrix. Safari can't read one from a buffer.
    affine: array<vec4<f32>, 3>,
    strain: vec3<f32>,
    // Over that at rest.
    volume: f32,
    beside: vec3<f32>,
    // NONE if there is no slime in this place.
    point: u32,
    // How much farther the point gets than its final speed says.
    off: vec3<f32>,
    padding: u32,
}

@group(0) @binding(51) var<storage, read_write> flows: array<Flow>;
// The point and corner that a block was made for, counted from 2. Before that is
// written, whoever comes first puts CLAIMED there.
@group(0) @binding(52) var<storage, read_write> block_keys: array<atomic<u32>>;
// Momentum and mass.
@group(0) @binding(53) var<storage, read_write> nodes: array<atomic<i32>>;
// Eight blocks per point, packed flat to keep dynamic indexing simple in Metal.
@group(0) @binding(54) var<storage, read_write> corners: array<u32>;

const BLOCK: u32 = 256u;
const CLAIMED: u32 = 1u;

fn affine_of(flow: u32) -> mat3x3<f32> {
    return mat3x3<f32>(flows[flow].affine[0].xyz, flows[flow].affine[1].xyz, flows[flow].affine[2].xyz);
}

@compute @workgroup_size(64)
fn clear_nodes(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (atomicLoad(&block_keys[group.x]) == 0u) { return; }
    for (var k = 0u; k < 4u; k += 1u) { atomicStore(&nodes[group.x * BLOCK + 4u * lane + k], 0); }
}

@compute @workgroup_size(64)
fn clear_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x <= matter.block_mask) { atomicStore(&block_keys[id.x], 0u); }
}

fn base_of(place: vec3<f32>, cell: f32) -> vec3<i32> { return vec3<i32>(floor(place / cell - 0.5)); }

fn corner_bits(k: u32) -> vec3<i32> { return vec3<i32>(vec3<u32>(k & 1u, (k >> 1u) & 1u, k >> 2u)); }

fn block_of(base: vec3<i32>) -> vec3<i32> {
    return vec3<i32>(base.x >> 2u, base.y >> 2u, base.z >> 2u);
}

fn flows_now(i: u32) -> bool {
    return i < matter.flows && flows[i].point != NONE && pieces[piece_of(flows[i].point)].asleep == 0u;
}

// Find or make the blocks that a point reaches.
@compute @workgroup_size(64)
fn mark_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!flows_now(id.x)) { return; }
    let point = flows[id.x].point;
    let piece = piece_of(point);
    let base = base_of(spots[point].xyz, pieces[piece].cell);
    let home = block_of(base);
    // A three-node stencil crosses a block boundary on an axis when
    // its first node is at offset 2 or 3. Keep one bit per axis.
    let axes = u32(((base.x & 2) >> 1u) | (base.y & 2) | ((base.z & 2) << 1u));
    for (var k = 0u; k < 8u; k += 1u) {
        corners[8u * id.x + k] = NONE;
        if ((k & axes) != k) { continue; }
        let block = home + corner_bits(k);
        let p = vec3<u32>(block);
        var h = (p.x * 0x8da6b343u) ^ (p.y * 0xd8163841u) ^ (p.z * 0xcb1ab31fu) ^ (piece * 0x9e3779b1u);
        h ^= h >> 15u;
        h *= 0x2c1b3c6du;
        h ^= h >> 13u;
        for (var probe = 0u; probe < 64u; probe += 1u) {
            let at = (h + probe) & matter.block_mask;
            var key = atomicLoad(&block_keys[at]);
            // Not atomicCompareExchangeWeak, which Safari can't compile.
            if (key == 0u) { key = atomicMax(&block_keys[at], CLAIMED); }
            if (key == 0u) {
                key = 8u * id.x + k + 2u;
                atomicStore(&block_keys[at], key);
            }
            // The one who claimed it stores the key next.
            for (var wait = 0u; key == CLAIMED && wait < 4096u; wait += 1u) { key = atomicLoad(&block_keys[at]); }
            if (key == CLAIMED) { break; }
            let owner = flows[(key - 2u) / 8u].point;
            let other = piece_of(owner);
            if (other == piece &&
                all(block_of(base_of(spots[owner].xyz, pieces[piece].cell)) + corner_bits((key - 2u) % 8u) == block)) {
                corners[8u * id.x + k] = at;
                break;
            }
        }
        if (corners[8u * id.x + k] == NONE) { atomicAdd(&status.lost_blocks, 1u); }
    }
}

// Strained slime is stiffer, and needs more cycles.
@compute @workgroup_size(64)
fn measure_flows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!flows_now(id.x)) { return; }
    let piece = piece_of(flows[id.x].point);
    let long = max(flows[id.x].strain.x, max(flows[id.x].strain.y, flows[id.x].strain.z));
    let volume = flows[id.x].volume;
    let small = min(volume, 1.0);
    let stiff = (max(pieces[piece].lame, 0.0) * max(1.0 - log(volume), 1.0) + 2.0 * pieces[piece].shear * max(long, 1.0)) /
        (small * small);
    let cycles = matter.step * sqrt(stiff / pieces[piece].density) / (0.3 * pieces[piece].cell);
    atomicMax(&pieces[piece].tight, u32(clamp(ceil(cycles), 1.0, 64.0)));
}

@compute @workgroup_size(64)
fn plan_flows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= matter.pieces) { return; }
    let needed = atomicExchange(&pieces[id.x].tight, 0u);
    atomicMax(&status.cycles, needed);
    if (needed > matter.cycles) { atomicAdd(&status.strained, 1u); }
    pieces[id.x].cycles = clamp(needed, 1u, matter.cycles);
}

struct Stencil { base: vec3<i32>, weights: mat3x3<f32>, delta: vec3<f32>, }

fn stencil(place: vec3<f32>, cell: f32) -> Stencil {
    let q = place / cell;
    let base = floor(q - 0.5);
    let f = q - base;
    return Stencil(vec3<i32>(base), mat3x3<f32>(0.5 * (1.5 - f) * (1.5 - f), 0.75 - (f - 1.0) * (f - 1.0),
        0.5 * (f - 0.5) * (f - 0.5)), -f);
}

// Where a node of a point is in the list, or NONE.
fn node_at(flow: u32, base: vec3<i32>, step: vec3<u32>) -> u32 {
    let at = vec3<u32>(base & vec3<i32>(3)) + step;
    let side = at >> vec3<u32>(2u);
    let block = corners[8u * flow + side.x + 2u * side.y + 4u * side.z];
    if (block == NONE) { return NONE; }
    let inside = at & vec3<u32>(3u);
    return block * BLOCK + 4u * (inside.x + 4u * (inside.y + 4u * inside.z));
}

fn flow_stress(flow: u32, piece: u32, part: f32) -> mat3x3<f32> {
    let affine = affine_of(flow);
    // More would swing up.
    let damping = min(pieces[piece].damping, 2.0 * part);
    let rate = (0.5 * damping) * (affine + transpose(affine));
    let growth = rate[0].x + rate[1].y + rate[2].z;
    let shear = pieces[piece].shear;
    let round = pieces[piece].lame * (log(flows[flow].volume) + growth) - shear;
    return shear * (symmetric(flows[flow].strain, flows[flow].beside) + 2.0 * rate) + mat3x3<f32>(
        vec3<f32>(round, 0.0, 0.0), vec3<f32>(0.0, round, 0.0), vec3<f32>(0.0, 0.0, round));
}

const MOMENTUM: f32 = 262144.0;
const MASS: f32 = 16777216.0;

// Add the momentum of the points to the grid, once, and their stress. All in
// multiples of the mass of a point.
@compute @workgroup_size(64)
fn fill_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!flows_now(id.x)) { return; }
    let point = flows[id.x].point;
    let piece = piece_of(point);
    let cycle = pass_number.x;
    let cycles = pieces[piece].cycles;
    if (cycle >= cycles) { return; }
    let part = matter.step / f32(cycles);
    let cell = pieces[piece].cell;
    var affine = flow_stress(id.x, piece, part) * (-part * 4.0 / (cell * cell * pieces[piece].density));
    var speed = vec3<f32>(0.0);
    if (cycle == 0u) {
        affine += affine_of(id.x);
        speed = speeds[point].xyz;
    }
    let s = stencil(spots[point].xyz, cell);
    for (var at = 0u; at < 27u; at += 1u) {
        let step = vec3<u32>(at % 3u, at / 3u % 3u, at / 9u);
        let node = node_at(id.x, s.base, step);
        if (node == NONE) { continue; }
        let share = s.weights[step.x].x * s.weights[step.y].y * s.weights[step.z].z;
        let push = share * (speed + affine * (cell * (s.delta + vec3<f32>(step))));
        let whole = vec3<i32>(round(clamp(MOMENTUM * push, vec3<f32>(-3.0e7), vec3<f32>(3.0e7))));
        atomicAdd(&nodes[node], whole.x);
        atomicAdd(&nodes[node + 1u], whole.y);
        atomicAdd(&nodes[node + 2u], whole.z);
        if (cycle == 0u) { atomicAdd(&nodes[node + 3u], i32(round(MASS * share))); }
    }
}

// Take the velocities back from the grid.
@compute @workgroup_size(64)
fn read_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!flows_now(id.x)) { return; }
    let point = flows[id.x].point;
    let piece = piece_of(point);
    let cycle = pass_number.x;
    let cycles = pieces[piece].cycles;
    if (cycle >= cycles) { return; }
    let part = matter.step / f32(cycles);
    let cell = pieces[piece].cell;
    let s = stencil(spots[point].xyz, cell);
    var speed = vec3<f32>(0.0);
    var affine = mat3x3<f32>();
    for (var at = 0u; at < 27u; at += 1u) {
        let step = vec3<u32>(at % 3u, at / 3u % 3u, at / 9u);
        let node = node_at(id.x, s.base, step);
        if (node == NONE) { continue; }
        let mass = atomicLoad(&nodes[node + 3u]);
        if (mass <= 0) { continue; }
        let share = s.weights[step.x].x * s.weights[step.y].y * s.weights[step.z].z;
        let momentum = vec3<f32>(vec3<i32>(atomicLoad(&nodes[node]), atomicLoad(&nodes[node + 1u]), atomicLoad(&nodes[node + 2u])));
        let velocity = (share * (MASS / MOMENTUM) / f32(mass)) * momentum;
        let delta = s.delta + vec3<f32>(step);
        speed += velocity;
        affine += mat3x3<f32>(velocity * delta.x, velocity * delta.y, velocity * delta.z);
    }
    affine *= 4.0 / cell;
    for (var k = 0u; k < 3u; k += 1u) { flows[id.x].affine[k] = vec4<f32>(affine[k], 0.0); }
    var off = part * speed;
    if (cycle > 0u) { off += flows[id.x].off; }
    if (cycle + 1u == cycles) {
        off -= matter.step * speed;
        speeds[point] = vec4<f32>(speed, speeds[point].w);
    }
    flows[id.x].off = off;
    // The strain follows.
    let growth = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0) + part * affine[0], vec3<f32>(0.0, 1.0, 0.0) + part * affine[1],
        vec3<f32>(0.0, 0.0, 1.0) + part * affine[2]);
    let change = dot(growth[0], cross(growth[1], growth[2]));
    if (!(change > 0.1)) {
        // It was turned inside out. Start afresh.
        flows[id.x].strain = vec3<f32>(1.0);
        flows[id.x].beside = vec3<f32>(0.0);
        flows[id.x].volume = 1.0;
        return;
    }
    let volume = clamp(flows[id.x].volume * change, 0.2, 5.0);
    let x = part * pieces[piece].flow;
    let relaxed = select(1.0 - exp(-x), x * (1.0 - 0.5 * x * (1.0 - x / 3.0)), x < 0.05);
    let round = pow(volume, 2.0 / 3.0);
    let strain = growth * symmetric(flows[id.x].strain, flows[id.x].beside) * transpose(growth);
    flows[id.x].strain = (1.0 - relaxed) * vec3<f32>(strain[0].x, strain[1].y, strain[2].z) + relaxed * round;
    flows[id.x].beside = (1.0 - relaxed) * vec3<f32>(strain[0].y, strain[1].z, strain[2].x);
    flows[id.x].volume = volume;
}

// Points have to move as their strain does, or fine slime tears itself apart.
@compute @workgroup_size(64)
fn advance_flows(@builtin(global_invocation_id) id: vec3<u32>) {
    if (!flows_now(id.x)) { return; }
    let point = flows[id.x].point;
    spots[point] += vec4<f32>(flows[id.x].off, 0.0);
    next[point] += vec4<f32>(flows[id.x].off, 0.0);
}
