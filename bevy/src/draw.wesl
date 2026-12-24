// Vertices that follow what the physics holds on the GPU, without the detour
// through the CPU. All else about the mesh and its material is Bevy's.

import bevy_pbr::render::{
    mesh_functions,
    mesh_view_bindings::view,
    view_transformations::position_world_to_clip,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
@else
import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};

struct State {
    center: vec3<f32>,
    idle: f32,
    rotation: vec4<f32>,
    velocity: vec4<f32>,
    spin: vec4<f32>,
}

// How one mesh follows.
struct Row {
    // The axes of the mesh, seen from those of the body.
    x: vec3<f32>,
    kind: u32,
    y: vec3<f32>,
    // The body, or the first point.
    index: u32,
    z: vec3<f32>,
    // From which step on there is something to draw.
    since: u32,
    // From the center of mass, along the axes of the body.
    place: vec3<f32>,
    // Of balls.
    radius: f32,
}

struct Moment {
    // Where the last two steps are in the buffers.
    states: vec2<u32>,
    points: vec2<u32>,
    // The part of the way between them, now and a frame ago.
    part: f32,
    part_before: f32,
    // The number of the step before the last.
    step: u32,
    unused: u32,
}

struct Look {
    size: f32,
    variation: f32,
    unused: vec2<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> moment: Moment;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage, read> rows: array<Row>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<storage, read> states: array<State>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<storage, read> points: array<vec4<f32>>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var<uniform> look: Look;

const BODY: u32 = 1u;
const BALLS: u32 = 2u;
const SKIN: u32 = 3u;
// Only ever where a step left it.
const SHARP_BODY: u32 = 4u;

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn part_of(row: Row, part: f32) -> f32 {
    return select(1.0, part, row.since <= moment.step && row.kind != SHARP_BODY);
}

struct Place {
    center: vec3<f32>,
    turn: vec4<f32>,
}

fn body_at(row: Row, part: f32) -> Place {
    let last = states[moment.states.x + row.index];
    let now = states[moment.states.y + row.index];
    let way = part_of(row, part);
    let near = select(-1.0, 1.0, dot(last.rotation, now.rotation) >= 0.0);
    let turn = normalize(mix(near * last.rotation, now.rotation, way));
    return Place(mix(last.center, now.center, way), turn);
}

fn on_body(row: Row, body: Place, point: vec3<f32>) -> vec3<f32> {
    return body.center + rotate(body.turn, row.place + mat3x3<f32>(row.x, row.y, row.z) * point);
}

fn point_at(row: Row, point: f32, part: f32) -> vec3<f32> {
    let index = row.index + u32(point + 0.5);
    let last = points[moment.points.x + index].xyz;
    return mix(last, points[moment.points.y + index].xyz, part_of(row, part));
}

// Out of balls, only the side is drawn that one can see.
fn facing(center: vec3<f32>) -> mat3x3<f32> {
    let straight = view.clip_from_view[3][3] == 1.0;
    let to_eye = select(view.world_position - center, view.world_from_view[2].xyz, straight);
    let z = normalize(to_eye);
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(z.y) > 0.9);
    let x = normalize(cross(helper, z));
    return mat3x3<f32>(x, cross(z, x), z);
}

// Between -1 and 1, always the same for a point.
fn chance(point: f32) -> f32 {
    var x = u32(point + 0.5) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((x >> 22u) ^ x) / 2147483648.0 - 1.0;
}

@vertex
fn vertex(given: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let vertex = decompress_vertex(given, given.instance_index);
    let row = rows[mesh_functions::get_tag(given.instance_index)];
    let world_from_local = mesh_functions::get_world_from_local(given.instance_index);

    var world = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vertex.position, 1.0));
    var before = world;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
@if(VERTEX_NORMALS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)) {
    normal = mesh_functions::mesh_normal_local_to_world(vertex.normal, given.instance_index);
}
@if(MOTION_VECTOR_PREPASS) {
    let previous = mesh_functions::get_previous_world_from_local(given.instance_index);
    before = mesh_functions::mesh_position_local_to_world(previous, vec4<f32>(vertex.position, 1.0));
}
@if(VERTEX_TANGENTS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)) {
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(world_from_local, vertex.tangent, given.instance_index);
}
@if(VERTEX_COLORS) {
    out.color = vertex.color;
}

    if (row.kind == BODY || row.kind == SHARP_BODY) {
        let body = body_at(row, moment.part);
        let axes = mat3x3<f32>(row.x, row.y, row.z);
        let side = sign(determinant(axes));
        world = vec4<f32>(on_body(row, body, vertex.position), 1.0);
@if(VERTEX_NORMALS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)) {
        let across = mat3x3<f32>(cross(row.y, row.z), cross(row.z, row.x), cross(row.x, row.y));
        normal = normalize(rotate(body.turn, side * (across * vertex.normal)));
}
@if(VERTEX_TANGENTS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)) {
        out.world_tangent = vec4<f32>(normalize(rotate(body.turn, axes * vertex.tangent.xyz)), side * vertex.tangent.w);
}
@if(MOTION_VECTOR_PREPASS) {
        let old = body_at(row, moment.part_before);
        before = vec4<f32>(on_body(row, old, vertex.position), 1.0);
}
    }

// Meshes of matter tell the numbers of points as a color.
@if(VERTEX_COLORS) {
    if (row.kind == BALLS || row.kind == SKIN) {
        let own = point_at(row, vertex.color.x, moment.part);
        if (row.kind == BALLS) {
            // Where a smaller ball is that is drawn for this one.
            let small = look.size * row.radius * vertex.color.yzw;
            let axes = facing(own + small);
            normal = axes * vertex.position;
            world = vec4<f32>(own + small + look.size * row.radius * normal, 1.0);
        } else {
// The normal goes along with a triangle of its neighbors. The balls of the
// nodes end at the surface.
@if(VERTEX_UVS_A) {
            let a = point_at(row, vertex.color.y, moment.part) - own;
            let b = point_at(row, vertex.color.z, moment.part) - own;
            let sum = vertex.uv.x * a + vertex.uv.y * b + vertex.color.w * cross(a, b);
            normal = sum / max(length(sum), 1.0e-12);
}
            world = vec4<f32>(own + look.size * row.radius * normal, 1.0);
        }
@if(MOTION_VECTOR_PREPASS) {
        before = vec4<f32>(world.xyz - own + point_at(row, vertex.color.x, moment.part_before), 1.0);
}
        let shade = 1.0 + look.variation * chance(vertex.color.x + 8.0 * floor(500.0 * abs(vertex.color.y))) * select(0.0, 1.0, row.kind == BALLS);
        out.color = vec4<f32>(vec3<f32>(shade), 1.0);
    }
}

    out.world_position = world;
    out.position = position_world_to_clip(world.xyz);
@if(!PREPASS_PIPELINE && VERTEX_NORMALS) {
    out.world_normal = normal;
}
@if(PREPASS_PIPELINE && NORMAL_PREPASS_OR_DEFERRED_PREPASS) {
    out.world_normal = normal;
}
@if(MOTION_VECTOR_PREPASS) {
    out.previous_world_position = before;
}
@if(PREPASS_PIPELINE && UNCLIPPED_DEPTH_ORTHO_EMULATION) {
    out.unclipped_depth = out.position.z;
    out.position.z = min(out.position.z, 1.0);
}
@if(VERTEX_UVS_A) {
    out.uv = vertex.uv;
}
@if(VERTEX_UVS_B) {
    out.uv_b = vertex.uv_b;
}
@if(VERTEX_OUTPUT_INSTANCE_INDEX) {
    out.instance_index = given.instance_index;
}
@if(VISIBILITY_RANGE_DITHER) {
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(given.instance_index, world_from_local[3]);
}
    return out;
}
