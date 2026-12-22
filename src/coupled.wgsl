// Shared data of the stages that couple rigid bodies, soft bodies, grains and
// material points. Every stage binds what it uses of group zero.
struct Body {
    position: vec4f,
    rotation: vec4f,
    // Velocity and inverse mass.
    velocity: vec4f,
    // Angular velocity and mode.
    spin: vec4f,
    force: vec4f,
    torque: vec4f,
    inertia: vec4f,
}
struct Params {
    counts: vec4u,     // bodies, solids, triangles, soft nodes
    sizes: vec4u,      // attachments, pairs, grains, grid nodes
    gravity_dt: vec4f,
    // Grain stability limit, farthest travel, impulse scale, largest residual.
    limits: vec4f,
    grid: vec4f,       // origin and spacing
    grid_size: vec4u,  // nodes per axis, material contacts
    // First lanes of the triangles, surface nodes and links in `scene`, and the
    // number of surface nodes.
    lanes: vec4u,
    // First target of the attachments, first word of the terms of the bodies.
    places: vec4u,
    scales: vec4f,     // material impulse
}
// Five lanes per solid.
struct Shape {
    // In coordinates of the body.
    center: vec3f,
    kind: f32,
    rotation: vec4f,
    // Half size as in `Solid`, and the bounding radius.
    half_radius: vec4f,
    friction: f32,
    bits: vec3u,
    body: u32,
}
struct Accepted { position_mass: vec4f, velocity: vec4f, }
struct Work { position: vec4f, predicted: vec4f, inertial: vec4f, force: vec4f, }
struct Attachment {
    ids: vec4u,       // body and node
    local_mass: vec4f, // anchor in coordinates of the body, mass of the penalty
    dual: vec4f,
    before: vec4f,    // node before the soft solve
}
struct SurfaceContact {
    // From the surface to the body.
    normal_penalty: vec4f,
    // Surface point before the soft solve and radius of a round body.
    point_radius: vec4f,
    // Surface point in the last accepted state.
    initial_friction: vec4f,
    // Material point of the body and scaled normal multiplier.
    local_dual: vec4f,
    // Center of a round body, and the bound of the soft tangential multiplier.
    center_bound: vec4f,
    tangent_dual: vec4f,
    weights_limit: vec4f,
    anchor: vec4f,
    // Normal and tangential multipliers of the soft solve.
    multiplier: vec4f,
    nodes: vec4u,     // and the body
    key: vec4u,       // solid, triangle, side and body feature, active
}
struct MaterialContact {
    point_friction: vec4f,
    normal_mass: vec4f,   // mass of the node
    center: vec4f,        // of the partner, and its inverse mass
    impulse: vec4f,       // on the node, and inverse inertia of a grain
    ids: vec4u,           // node, partner, kind of partner
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> candidates: array<Body>;
@group(0) @binding(3) var<storage, read_write> backup: array<Body>;
@group(0) @binding(4) var<storage, read_write> rigid_status: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> soft_status: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> grain_status: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> material_status: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> report: array<atomic<u32>>;
// Shapes, triangles, surface nodes, then first solid and attachment per body.
@group(0) @binding(9) var<storage, read> scene: array<vec4u>;
// Accepted solids, solids in work, triangles.
@group(0) @binding(10) var<storage, read_write> solids: array<Solid>;
@group(0) @binding(11) var<storage, read_write> grain_sums: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> soft_accepted: array<Accepted>;
@group(0) @binding(13) var<storage, read_write> soft_work: array<Work>;
@group(0) @binding(14) var<storage, read_write> soft_targets: array<vec4f>;
// First pair of every solid, two words per pair, then a hash table.
@group(0) @binding(16) var<storage, read_write> pairs: array<u32>;
@group(0) @binding(17) var<storage, read_write> contacts: array<SurfaceContact>;
// Eight words per soft node: correction and number of contacts.
@group(0) @binding(18) var<storage, read_write> node_sums: array<atomic<u32>>;
@group(0) @binding(19) var<storage, read_write> attachments: array<Attachment>;
// Target with stiffness and anchor per body.
@group(0) @binding(21) var<storage, read> grabs: array<vec4f>;
@group(0) @binding(22) var<storage, read_write> robot_words: array<u32>;
@group(0) @binding(23) var<storage, read_write> grid_nodes: array<vec4f>;
@group(0) @binding(24) var<storage, read_write> material_contacts: array<MaterialContact>;
// Eight words per grid node, sixteen per body and per grain.
@group(0) @binding(25) var<storage, read_write> material_sums: array<atomic<u32>>;
@group(0) @binding(26) var<storage, read_write> grain_states: array<GrainState>;
@group(0) @binding(27) var<storage, read> grain_records: array<Grain>;
@group(0) @binding(28) var<storage, read_write> dispatches: array<vec4u>;
@group(0) @binding(29) var<storage, read> impulses: array<vec4f>;

struct GrainState { position: vec4f, velocity: vec4f, spin: vec4f, rotation: vec4f, }
struct Grain {
    radius: f32, mass: f32, inertia: f32, generation: u32,
    coefficients: vec4f,
    friction: f32, category: u32, mask: u32, group: i32,
}

const FAULT = 0u;
const COMPLETED = 1u;
const RESIDUAL = 2u;
const UPDATE = 3u;
const TRIAL_RESIDUAL = 4u;
const TRIAL_UPDATE = 5u;
const NEEDED_PAIRS = 6u;
const SURFACE_CONTACTS = 7u;
const MATERIAL_CONTACTS = 8u;
// Set once a step was refused.
const FROZEN = 9u;

const NONFINITE = 1u;
const SEARCH = 2u;
const STABILITY = 8u;
const INTERFACE = 16u;

const NONE = 0xffffffffu;
const KINEMATIC = 1.0;
const MARGIN = 0.01;

fn fail(reason: u32) { atomicOr(&report[FAULT], reason); }
fn live() -> bool { return atomicLoad(&report[FAULT]) == 0u; }
fn finite(v: vec3f) -> bool { return all(abs(v) <= vec3f(3.4e38)); }

fn allowed(a: vec3u, b: vec3u) -> bool {
    if (a.z != 0u && a.z == b.z) { return bitcast<i32>(a.z) > 0; }
    return (a.x & b.y) != 0u && (b.x & a.y) != 0u;
}

// Filter of the soft surface, which is in front of its triangles. The last word
// is the friction, or -1 less the friction if only round bodies touch it.
fn surface_filter() -> vec4u { return scene[params.lanes.x - 1u]; }
fn surface_is_round() -> bool { return bitcast<f32>(surface_filter().w) < 0.0; }
fn surface_friction() -> f32 {
    let value = bitcast<f32>(surface_filter().w);
    return select(value, -1.0 - value, value < 0.0);
}

fn shape_of(solid: u32) -> Shape {
    let at = 5u * solid;
    let first = bitcast<vec4f>(scene[at]);
    let last = scene[at + 4u];
    return Shape(first.xyz, first.w, bitcast<vec4f>(scene[at + 1u]), bitcast<vec4f>(scene[at + 2u]),
        bitcast<f32>(scene[at + 3u].x), last.xyz, last.w);
}

fn times(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn inverse_inertia(body: Body, moment: vec3f) -> vec3f {
    return rotate(body.rotation, unrotate(body.rotation, moment) / body.inertia.xyz);
}

// A kinematic body where the step takes it.
fn moved(body: Body) -> Body {
    var next = body;
    if (body.velocity.w == 0.0 && body.spin.w == KINEMATIC) {
        let dt = params.gravity_dt.w;
        next.position += vec4f(body.velocity.xyz * dt, 0.0);
        let turn = body.spin.xyz * dt;
        let angle = length(turn);
        if (angle > 0.0) {
            let half = vec4f(turn * (sin(0.5 * angle) / angle), cos(0.5 * angle));
            next.rotation = normalize(times(half, body.rotation));
        }
    }
    return next;
}
