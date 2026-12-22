// A triangle surface around material points, after mpm_surface_field.glsl and
// mpm_surface_mesh.glsl. Points add their smoothed volume and its gradient to a
// grid, and marching tetrahedra extract one level of it.
struct Point {
    position_mass: vec4f,
    velocity_rest: vec4f,
    // The first last lane holds the volume ratio.
    affine: array<vec4f, 3>,
    strain: array<vec4f, 3>,
}
struct Vertex { position: vec4f, normal: vec4f, }
struct Params {
    origin_spacing: vec4f,
    size: vec4u,   // nodes per axis, points
    kernel: vec4f, // radius, normalization, value and gradient scales
    level: vec4f,
    counts: vec4u, // nodes, cells, triangle capacity
}

@group(0) @binding(0) var<storage, read_write> points: array<Point>;
@group(0) @binding(1) var<storage, read_write> sums: array<atomic<u32>>;
// Gradient, then value.
@group(0) @binding(2) var<storage, read_write> field: array<vec4f>;
// Triangles up to the end of each cell.
@group(0) @binding(3) var<storage, read_write> index: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> vertices: array<Vertex>;
// Arguments of an indirect draw, then the triangle count and a fault.
@group(0) @binding(5) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(6) var<uniform> params: Params;
@group(1) @binding(0) var<uniform> batch: Batch;

const TRIANGLES = 4u;
const FAULT = 5u;

fn scan_base() -> u32 { return batch.base; }

fn add_sum(at: u32, value: f32) {
    let split = fixed_split(value);
    if (split.z == 0u) {
        atomicStore(&status[FAULT], 1u);
        return;
    }
    let carry = u32(atomicAdd(&sums[at], split.x) > 0xffffffffu - split.x);
    atomicAdd(&sums[at + 1u], split.y + carry);
}
fn read_sum(at: u32) -> f32 {
    return fixed_value(vec2u(atomicLoad(&sums[at]), atomicLoad(&sums[at + 1u])));
}

fn node_index(node: vec3u) -> u32 {
    return (node.z * params.size.y + node.y) * params.size.x + node.x;
}

@compute @workgroup_size(64)
fn surface_clear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x == 0u) {
        for (var i = 0u; i < 8u; i++) { atomicStore(&status[i], 0u); }
    }
    if (id.x >= params.counts.x) { return; }
    for (var i = 0u; i < 8u; i++) { atomicStore(&sums[8u * id.x + i], 0u); }
}

@compute @workgroup_size(64)
fn surface_gather(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.size.w) { return; }
    let center = points[id.x].position_mass.xyz;
    let volume = points[id.x].velocity_rest.w * points[id.x].affine[0].w * params.kernel.y;
    let radius = params.kernel.x;
    let spacing = params.origin_spacing.w;
    let q = (center - params.origin_spacing.xyz) / spacing;
    let last = vec3f(params.size.xyz) - 1.0;
    let low = vec3u(clamp(ceil(q - radius / spacing), vec3f(0.0), last));
    let high = vec3u(clamp(floor(q + radius / spacing), vec3f(0.0), last));
    for (var z = low.z; z <= high.z; z++) {
        for (var y = low.y; y <= high.y; y++) {
            for (var x = low.x; x <= high.x; x++) {
                let node = vec3u(x, y, z);
                let delta = params.origin_spacing.xyz + vec3f(node) * spacing - center;
                let t = 1.0 - dot(delta, delta) / (radius * radius);
                if (t <= 0.0) { continue; }
                let at = 8u * node_index(node);
                add_sum(at + 6u, volume * t * t * t * params.kernel.z);
                let gradient = delta * (-6.0 / (radius * radius) * volume * t * t);
                for (var axis = 0u; axis < 3u; axis++) {
                    add_sum(at + 2u * axis, gradient[axis] * params.kernel.w);
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn surface_field(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.x) { return; }
    let at = 8u * id.x;
    let gradient = vec3f(read_sum(at), read_sum(at + 2u), read_sum(at + 4u)) / params.kernel.w;
    field[id.x] = vec4f(gradient, read_sum(at + 6u) / params.kernel.z);
}

// Six tetrahedra around one diagonal. Corner bits are X, Y and Z.
const TETRAHEDRA = array<vec4u, 6>(
    vec4u(0u, 1u, 3u, 7u), vec4u(0u, 3u, 2u, 7u), vec4u(0u, 2u, 6u, 7u),
    vec4u(0u, 6u, 4u, 7u), vec4u(0u, 4u, 5u, 7u), vec4u(0u, 5u, 1u, 7u));

fn cell_of(id: u32) -> vec3u {
    let size = params.size.xyz - 1u;
    return vec3u(id % size.x, (id / size.x) % size.y, id / (size.x * size.y));
}
fn corner_node(cell: vec3u, corner: u32) -> vec3u {
    return cell + vec3u(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
}

@compute @workgroup_size(64)
fn surface_count(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let cell = cell_of(id.x);
    var inside: array<u32, 8>;
    for (var corner = 0u; corner < 8u; corner++) {
        inside[corner] = u32(field[node_index(corner_node(cell, corner))].w >= params.level.x);
    }
    var tetrahedra = TETRAHEDRA;
    var count = 0u;
    for (var i = 0u; i < 6u; i++) {
        let t = tetrahedra[i];
        let n = inside[t.x] + inside[t.y] + inside[t.z] + inside[t.w];
        count += min(n, 4u - n);
    }
    atomicStore(&index[id.x], count);
}

// The point where an edge crosses the level. Cells that share an edge evaluate
// it in the same direction, so their vertices are identical.
fn crossing(a: vec3u, b: vec3u) -> Vertex {
    var from_node = a;
    var to_node = b;
    if (node_index(a) > node_index(b)) {
        from_node = b;
        to_node = a;
    }
    let first = field[node_index(from_node)];
    let second = field[node_index(to_node)];
    let t = clamp((params.level.x - first.w) / (second.w - first.w), 0.0, 1.0);
    let place = mix(vec3f(from_node), vec3f(to_node), t);
    let position = params.origin_spacing.xyz + place * params.origin_spacing.w;
    return Vertex(vec4f(position, 1.0), vec4f(-mix(first.xyz, second.xyz, t), 0.0));
}

@compute @workgroup_size(64)
fn surface_emit(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.counts.y) { return; }
    let total = atomicLoad(&index[params.counts.y - 1u]);
    if (id.x == 0u) {
        atomicStore(&status[TRIANGLES], total);
        let valid = total <= params.counts.z && atomicLoad(&status[FAULT]) == 0u;
        atomicStore(&status[0], select(0u, 3u * total, valid));
        atomicStore(&status[1], 1u);
    }
    if (total > params.counts.z) { return; }
    var place = 0u;
    if (id.x > 0u) { place = atomicLoad(&index[id.x - 1u]); }
    if (atomicLoad(&index[id.x]) == place) { return; }
    let cell = cell_of(id.x);
    var tetrahedra = TETRAHEDRA;
    for (var i = 0u; i < 6u; i++) {
        var inside: array<vec3u, 4>;
        var outside: array<vec3u, 4>;
        var n = 0u;
        var m = 0u;
        for (var k = 0u; k < 4u; k++) {
            let node = corner_node(cell, tetrahedra[i][k]);
            if (field[node_index(node)].w >= params.level.x) {
                inside[n] = node;
                n++;
            } else {
                outside[m] = node;
                m++;
            }
        }
        if (n == 0u || m == 0u) { continue; }
        // Points from the inner corners to the outer ones.
        var outward = vec3f(0.0);
        for (var k = 0u; k < n; k++) { outward -= vec3f(inside[k]) / f32(n); }
        for (var k = 0u; k < m; k++) { outward += vec3f(outside[k]) / f32(m); }
        var corners: array<Vertex, 4>;
        if (n == 2u) {
            corners[0] = crossing(inside[0], outside[0]);
            corners[1] = crossing(inside[0], outside[1]);
            corners[2] = crossing(inside[1], outside[1]);
            corners[3] = crossing(inside[1], outside[0]);
        } else {
            for (var k = 0u; k < 3u; k++) {
                if (n == 1u) {
                    corners[k] = crossing(inside[0], outside[k]);
                } else {
                    corners[k] = crossing(inside[k], outside[0]);
                }
            }
        }
        for (var k = 0u; k < min(n, m); k++) {
            var triangle = array<Vertex, 3>(corners[0], corners[k + 1u], corners[k + 2u]);
            var face = cross(triangle[1].position.xyz - triangle[0].position.xyz,
                triangle[2].position.xyz - triangle[0].position.xyz);
            if (dot(face, outward) < 0.0) {
                let swapped = triangle[1];
                triangle[1] = triangle[2];
                triangle[2] = swapped;
                face = -face;
            }
            for (var v = 0u; v < 3u; v++) {
                var normal = triangle[v].normal.xyz;
                if (dot(normal, normal) <= 1.0e-24) { normal = face; }
                if (dot(normal, normal) <= 1.0e-30) { normal = outward; }
                triangle[v].normal = vec4f(normalize(normal), 0.0);
                vertices[3u * place + v] = triangle[v];
            }
            place++;
        }
    }
}
