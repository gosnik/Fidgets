# Global colored GPU XPBD

`physics_engine/compute/elastic_solve.*` is a reusable elastic domain stage under
P3. It accepts the common `DeformableDesc` topology and externally owned device
node state. Edge and signed tetrahedral-volume constraints run across multiple
workgroups, with a separate dispatch for each static color. It does not retain
a CPU simulation-state mirror or use the lattice toy's single-workgroup arrays.

Recycled storage bindings use read/write access declarations even in passes that
only read their contents. Sokol's OpenGL dirty-buffer tracking otherwise loses
write-after-read dependencies when a later dispatch overwrites those allocations.
This includes dynamically repacked topology, predictions, targets, state and
control buffers. Only immutable batch parameters remain read-only in the elastic
shader. Attachment coupling follows the same rule, retaining read-only access for
its immutable definitions, adjacency and parameters. These declarations preserve
device-side ordering without host waits, new buffers or changes to solver math.

## Construction and data ownership

`setup(description, iterations, target_nodes, surface_nodes, dynamic_surfaces)` is an explicit topology/upload boundary. The
description can supply `edge_compliances` and `volume_compliances` in authoring
order. Empty arrays use scalar defaults; nonempty arrays must match the associated
topology count and contain finite nonnegative values. Coloring retains each
constraint's material, allowing multiple meshes with different materials in one
resident domain. The CPU solver uses the same override rules. The
common CPU domain validates geometry, node mass and material inputs without
stepping. The stage computes rest lengths and signed rest volumes from those
same initial positions. It colors edges and tetrahedra separately and preserves
edge-before-volume-before-point-target-before-surface-target iteration order. The optional target slots
identify nodes; their current positions/stiffnesses remain in a caller-owned
device buffer. Multiple targets on one node are allowed and colored separately.
Static surface slots identify three distinct nodes, with their own conflict-free colors.
For these construction-time batches, every vertex, including fixed vertices, is
reserved by at most one constraint in a color. Color batches are compact, so a
dispatch processes only that batch's constraints rather than scanning all colors.

The configured limits are 131,072 nodes, 262,144 total constraints, 256 static
colors and 256 iterations, including target slots and dynamic capacity. The
optional dynamic pool has a separate budget of at most 256 colors. Empty topology is valid; an empty node domain is not.
Topology beyond these declared limits fails at construction. Contact-enabled
descriptions are rejected explicitly because automatic GPU elastic contact generation
is not connected yet; coupling operators can supply surface targets explicitly.
The immutable color catalogue is available for diagnostics and CPU reference
ordering; it is not a query of current GPU state.

The owning world supplies four non-aliasing `Storage` allocations:

| Buffer | Layout |
| --- | --- |
| Positions | One record/node: FP32 position.xyz, inverse mass in w; zero mass is fixed |
| Velocities | One record/node: FP32 velocity.xyz, preserved opaque bits in w |
| Settings | `{dt, gravity.xyz}`, `{damping, max_speed, max_displacement, 0}`, FP32 |
| Metadata | `{node_count, valid_count, sticky_errors, preserved_word}` |

The node count must match the internal topology. Active-set compaction and edits
to internal edges/tetrahedra are not implemented by this stage. Settings,
authoritative node state and internal topology must remain unchanged throughout a prepared interval. The
stage owns predicted/working positions, proposed velocities, trial/accepted
multipliers and immutable batch descriptors. `resident_bytes()` includes all
these allocations, excluding externally owned state.

## Interval and coupling boundary

1. `begin(input)` validates device counts/settings and predicts from the current
   positions and velocities, applying gravity once. Fixed nodes retain position.
   Working positions initially contain this prediction for coupling assembly.
2. `solve(input, targets, surfaces, dynamic_surfaces)` restarts working positions from that same prediction and clears
   XPBD multipliers. It projects every edge color and then every tetrahedron color
   and every point/surface target color for each configured iteration. Point targets contain one FP32
   `{position.xyz, stiffness}` record per configured slot. Target stiffness must
   be finite and positive; target constraints use three-component multipliers.
   Repeating this proximal solve does not advance
   time, repeat gravity, or retain multipliers from the previous proximal solve.
3. `prepare_finish(input)` reconstructs velocities using exponential damping and
   checks finite state, fixed supports, unchanged inverse masses, speed and travel
   limits. It does not publish positions, velocities or multiplier history.
4. The owner may merge other-domain failures into metadata, then `commit(input)`
   publishes positions, velocities and history through one common acceptance
   gate. A rejected interval leaves all three authoritative buffers bit-exact.

Coupling stages may modify `working()` before velocity preparation. After
preparation, working state and multipliers must remain unchanged until commit;
only failure metadata may be merged. The resident target interface is used by the
[rigid–elastic attachment driver](gpu-rigid-elastic-attachments.md). The
[surface interface](gpu-rigid-elastic-surfaces.md) also supplies two-way rigid
reaction forces and barycentric targets. The [GPU geometry stage](gpu-surface-narrowphase.md)
generates compact rigid–triangle contacts. Dynamic rigid-side adjacency and the
shared driver are implemented, with a [GPU owner adapter](gpu-surface-contact-slots.md)
for raw samples/materials. Validating the full generated-contact chain and enabling
authored surface collision scenes remain open.

## Resident surface targets

The optional surface buffer contains four 16-byte records per configured slot:

| Record | Layout |
| --- | --- |
| 0 | FP32 barycentric weights.xyz, positive finite stiffness |
| 1 | FP32 unit normal.xyz, plane limit |
| 2 | FP32 tangent target.xyz, nonnegative maximum tangent multiplier |
| 3 | UINT active (0 or 1), three reserved zeros |

For the interpolated point `p`, the nonpenetrating half-space is
`dot(p, normal) <= limit`. The normal multiplier is projected onto the
nonnegative half-line. Tangential multipliers are projected onto the supplied
friction disk; the coupling owner must derive that disk's radius from its normal
reaction and friction coefficient. Corrections distribute through barycentric
weights and node inverse masses. Each slot stores its normal multiplier in x
and its three tangent components in yzw. These follow the same interval reset
and accepted-history gate as edges, tetrahedra and point attachments.

Weights must be finite/nonnegative and sum to one within `1e-4`; normals must
have squared length within `1e-4` of one. All active scalar/vector payloads and
intermediate results are validated on device. Invalid payloads set the common
elastic-state error and hold authoritative nodes, velocities and history exactly.
Inactive slots ignore their three payload records, including stale NaNs, and
publish zero multipliers on an accepted interval. Their activation words are
still validated. The owner can change payloads and activation entirely on GPU
between proximal solves, without resizing buffers or changing node indices.

Binding 6 supplies point targets during point batches and surface targets during
surface batches, preserving the eight-storage-binding baseline. No additional
pipeline, runtime upload or host count query is needed. The static colors protect
the union of configured triangle slots, including shared fixed nodes, regardless
of activation. Arbitrary node-index changes use the separate dynamic pool below.
Persistent contact identity, connection to generated rigid reactions, CCD and
elastic self-contact remain separate work.

Each method validates buffer sizes, aliases, matching input identities and host
submission phase before dispatching. Every phase owns its compute pass and
leaves frame submission to the caller. It allocates no runtime GPU buffers, sends
no uniforms/state, reads no GPU results and waits on no queue. Dispatch dimensions
come from immutable topology bounds; acceptance/error masks remain on device.
All kernels fit eight storage bindings and use 32- or 128-lane workgroups.

Metadata error bit 1 marks a count/capacity mismatch; bit 524,288 marks invalid
elastic settings or state; bit 1,048,576 marks excessive speed/displacement.
Existing error bits are preserved. Faults remain sticky until the owner performs
an explicit recovery/reset; this stage does not implement timestep retries.

## Dynamic surface pool

The final setup argument is `DynamicSurfaceConfig{capacity, max_colors,
max_rounds, max_visits}`. Capacity zero keeps the original static path. A positive
capacity allocates a retained [incidence scheduler](gpu-incidence-schedule.md),
node write flags, topology snapshots and multiplier/history slots. Default
budgets are 64 colors, 64 rounds and 4,096 incidence visits per constraint.
Dynamic capacity counts toward the 262,144 total-constraint limit.

`solve` optionally accepts `DynamicSurfaceTargets{topology, values, metadata}`:

| Buffer | Contents |
| --- | --- |
| topology | One `{node A, B, C, UINT_MAX}` record per capacity slot, or all UINT_MAX for unused |
| values | Four records per capacity slot, in the surface-target layout above |
| metadata | Node count, active slot count, sticky errors, opaque word |

All three allocations must be distinct from each other, other inputs and solver
workspaces. Node count must match the domain; slot count must fit capacity.
Malformed triples, including repeated indices or a non-sentinel fourth index,
reject the interval. Inactive capacity, all-unused triples and fixed-only triples
have no writable projection. Unused triples ignore their payloads. Other valid
slots use the ordinary target activation/physical validation rules.

On the first proximal solve of an interval, GPU kernels snapshot the supplied
topology/count and derive writable flags from authoritative inverse masses.
The incidence scheduler colors the current shared-node graph. Its private
metadata errors merge into the ordinary elastic acceptance gate before any
projection can commit. No generated node indices, colors or counts reach the CPU.
The supplied metadata is preserved; internal schedule metadata owns the
output color count.

Further proximal solves reuse that snapshot and coloring. Their target values
remain live device inputs, so a coupling operator can refine planes, friction
bounds and stiffness without rebuilding the graph or advancing prediction time.
Topology/count edits take effect at the next interval; the two source allocation
identities must remain the same during the current one. Source error flags are
also sampled on every solve. The owner must merge any later failures before
commit, as for the other domains.

Each XPBD iteration processes static edge/tetrahedron/point/surface batches and
then dynamic surface colors. A bounded dispatch is submitted per configured
dynamic color. A resident color-count mask skips unused color passes before
reading per-contact topology; active passes mask lanes by their assigned color.
This permits changes across workgroups with no host count query. Fixed nodes are
read but never written by a projection, allowing contacts to share fixed supports
without imposing artificial conflicts.

Dynamic multipliers reset with the other XPBD multipliers on each proximal
solve. Accepted history is stored in current pool-slot order, after static
history; it is not a persistent contact warmstart cache. Schedule-budget errors
use 262144, malformed topology uses 4, and count overflow uses 1. Failed schedules,
invalid targets and late velocity failures all preserve authoritative positions,
velocities and previously accepted history bit-for-bit.

## Numerical checks and limits of the evidence

The fixture has 68 cases in three modes (204 checks), comparing GPU results with
the actual CPU `DeformableDomain` in the same color order. A separate schedule
check requires complete constraint coverage and disjoint writes within every
batch. This validates colored Gauss–Seidel equations; it does not claim equality
with the CPU world's original serial constraint ordering at finite iterations.

Coverage includes free/fixed nodes, gravity/damping, edge momentum, unequal
masses, compliant and zero-compliance edges, signed tetrahedra, all-fixed
constraints and repeated proximal solves. Scale cases include a connected
1,025-node chain, 129 tetrahedra in one color (516 nodes), a connected 405-node
solid with 2,196 edges and 1,536 tetrahedra, and 16,385 free nodes. These exceed
workgroup boundaries in both node and constraint kernels.

Failure cases include count underflow/overflow/zero, NaN/infinite positions and
velocities, invalid inverse masses/timesteps, excessive speed/travel, prediction
overflow, a late common error after velocity preparation and an invalid coupling
correction. Device snapshots prove exact rejection after two accepted steps,
including nonzero accepted multiplier history. Readback occurs only after the
audited execution is paused, inside the test executable.

A stiff 102.4 m chain exposed sensitivity to GPU division/square-root rounding.
Fused-residual corrections in edge projections and velocity division brought
the existing trajectory checks within tolerance without shortening the chain or
relaxing its tests. Native GLSL also preserves arithmetic order with `precise`.
This is not a claim of bitwise cross-backend determinism or general IEEE behavior
for all subnormal/extreme inputs.

All 75 final checks passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe software
OpenGL and WebGPU. WebGPU recorded 94,837 dispatches and zero runtime allocations,
state/uniform uploads, mappings, readbacks or queue waits. Its largest sampled
position difference was 0.473 mm in the stiff chain; velocity difference there
was 0.00367 m/s. All fourteen Release CPU tests passed. Generated GLSL, HLSL,
Metal and WGSL headers compile through the pinned tool; native Metal/D3D11
runtime remains unverified. Reports are retained under
`build/validation/global-xpbd/`.

The additional material and surface checks extend the original 75-check result.
All 126 checks passed on NVIDIA OpenGL and WebGPU; the 45 new surface checks also
passed on Mesa llvmpipe. These include unequal/fixed masses, vertex and face
weights, tilted normals, separation, sticking/sliding friction, shared vertices,
129 contacts in one color alongside point targets and edges, inactive poisoned
payloads, GPU-toggled activation, repeated proximal solves and late rejection.
Surface normal and tangent multipliers are checked against the actual CPU
solver, including the sliding disk boundary and exact zero force in separating
or inactive slots. WebGPU audited 168,987 dispatches and zero runtime allocations,
state/uniform uploads, maps, readbacks or waits. New reports are retained under
`build/validation/gpu-elastic-surface-targets/`.

The attachment driver connects this stage to the rigid primal solver, and the
GPU `RigidWorld` adapter owns authored elastic meshes and their attachments.
The playable lattice retains its existing GPU specialization. Automatic GPU
elastic contact/self-collision, the common world facade/lifecycle, picking,
complete surface rendering and mixed-world performance gates remain open.

The dynamic pool adds cases 42–67, bringing the suite to 204 checks. All passed
on NVIDIA OpenGL and WebGPU; all 78 new checks also passed on Mesa llvmpipe.
They exercise device topology rewiring and active-count changes, fixed-node
sharing, inactive poisoned slots, live target refinement across repeated solves,
static/dynamic surface coexistence, topology/count/arity errors, color/round/visit
exhaustion, upstream failures and exact rejection after prior accepted steps.
One case corrupts source topology after the first proximal solve: the current
interval uses its snapshot, while the next interval rejects the changed input.

CPU comparisons use the actual deformable solver in sequential priority-derived
color order, with normal and friction multipliers mapped back to pool slots.
The WebGPU audit explicitly asserts one dynamic snapshot and incidence build
per interval, even with three proximal solves. The full suite recorded 2,298,495
dispatches and zero runtime allocations, state/uniform uploads, maps, readbacks
or waits. The largest position difference among the new cases was below 10 µm;
these fixtures do not establish production throughput or convergence budgets.
The 120 native coupled regressions and all 16 Release CPU tests also passed.
Evidence is retained under `build/validation/gpu-dynamic-elastic-surfaces/`.

## External nodal forces

The optional force input to `begin` adds a resident velocity kick once before
forming the shared prediction. Repeated proximal solves do not reapply it. See
[external elastic loads](gpu-elastic-loads.md) for the ABI, acceptance contract,
252-check regression evidence and remaining DEM coupling work.
