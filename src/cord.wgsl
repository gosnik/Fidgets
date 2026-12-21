// Translation-only AVBD distance blocks. Ported from avbd_cord.glsl, adapted
// from AVBD Demo3D:
//
// Copyright (c) 2026 Chris Giles
//
// Permission to use, copy, modify, distribute and sell this software
// and its documentation for any purpose is hereby granted without fee,
// provided that the above copyright notice appear in all copies.
// Chris Giles makes no representations about the suitability
// of this software for any purpose.
// It is provided "as is" without express or implied warranty.
struct Node { position_mass: vec4f, velocity: vec4f, }
struct Params { target_stiffness: vec4f, }
struct Status { fault: atomic<u32>, completed: u32, }

@group(0) @binding(0) var<storage, read_write> nodes: array<Node, 33>;
// Multiplier and penalty.
@group(0) @binding(1) var<storage, read_write> edges: array<vec2f, 32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> status: Status;

const COUNT = 33u;
const ITERATIONS = 12u;
const DT = 1.0 / 120.0;
const REST = 0.1545;
const ALPHA = 0.95;

var<workgroup> positions: array<vec3f, 33>;
var<workgroup> inertial: array<vec3f, 33>;
// Multiplier, penalty and starting error.
var<workgroup> links: array<vec3f, 32>;

fn span(edge: u32) -> vec3f { return positions[edge] - positions[edge + 1u]; }

fn solve(index: u32) {
    let mass = nodes[index].position_mass.w;
    if (mass == 0.0) { return; }
    let inertia = mass / (DT * DT);
    let x = positions[index];
    var force = (x - inertial[index]) * inertia;
    var rows = mat3x3f(inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia);
    // Only interior nodes have mass, so both links exist.
    for (var edge = index - 1u; edge <= index; edge++) {
        let link = links[edge];
        let delta = span(edge);
        let len = max(length(delta), 1e-6);
        let normal = delta / len;
        let scalar = link.y * (len - REST - ALPHA * link.z) + link.x;
        force += normal * select(-scalar, scalar, index == edge);
        let geometric = abs(scalar) / len;
        for (var axis = 0u; axis < 3u; axis++) {
            rows[axis] += normal * (link.y * normal[axis]);
            rows[axis][axis] += geometric;
        }
    }
    let grip = params.target_stiffness;
    if (index == COUNT / 2u && grip.w > 0.0) {
        force += (x - grip.xyz) * grip.w;
        for (var axis = 0u; axis < 3u; axis++) { rows[axis][axis] += grip.w; }
    }
    let a = cross(rows[1], rows[2]);
    let b = cross(rows[2], rows[0]);
    let c = cross(rows[0], rows[1]);
    positions[index] = x - (a * force.x + b * force.y + c * force.z) / dot(rows[0], a);
}

@compute @workgroup_size(33)
fn cord_step(@builtin(local_invocation_index) lane: u32) {
    let node = nodes[lane];
    positions[lane] = node.position_mass.xyz;
    workgroupBarrier();
    if (lane + 1u < COUNT) {
        let old = edges[lane];
        links[lane] = vec3f(old.x * ALPHA * 0.99, clamp(old.y * 0.99, 1.0, 1e6), length(span(lane)) - REST);
    }
    workgroupBarrier();
    if (node.position_mass.w > 0.0) {
        let next = node.position_mass.xyz + node.velocity.xyz * (exp(-0.2 * DT) * DT)
            + vec3f(0.0, 0.0, -4.0) * (DT * DT);
        inertial[lane] = next;
        positions[lane] = next;
    }
    workgroupBarrier();
    for (var iteration = 0u; iteration < ITERATIONS; iteration++) {
        // Neighbours always differ in parity.
        for (var color = 0u; color < 2u; color++) {
            if (lane % 2u == color) { solve(lane); }
            workgroupBarrier();
        }
        if (lane + 1u < COUNT) {
            let link = links[lane];
            let residual = length(span(lane)) - REST - ALPHA * link.z;
            links[lane] = vec3f(link.x + link.y * residual, min(link.y + abs(residual) * 5000.0, 1e6), link.z);
        }
        workgroupBarrier();
    }
    let velocity = (positions[lane] - node.position_mass.xyz) / DT;
    if (!(all(abs(positions[lane]) <= vec3f(1073741824.0)) && all(abs(velocity) <= vec3f(1048576.0)))) {
        atomicStore(&status.fault, 1u);
    }
    storageBarrier();
    if (atomicLoad(&status.fault) == 0u) {
        nodes[lane] = Node(vec4f(positions[lane], node.position_mass.w), vec4f(velocity, 0.0));
        if (lane + 1u < COUNT) { edges[lane] = links[lane].xy; }
        if (lane == 0u) { status.completed += 1u; }
    }
}
