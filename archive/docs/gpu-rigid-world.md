# Authored rigid and elastic scenes on device

`compute/rigid_world.*` owns the device backend for an authored rigid/elastic
`SceneDescription`. Rigid and node positions/velocities, previous positions,
contacts, AVBD/XPBD/attachment histories and the accepted-step clock stay on the GPU. The collision board
(scene 17) runs this backend where compute is available and instantiates the same
scene on the CPU for WebGL2. This is an adapter under construction: the existing
CPU `PhysicsWorld` facade still rejects direct `Backend::gpu` construction.
The adapter also supports [authored rigid/grain worlds](gpu-granular-world.md),
including shared AVBD–DEM motion, generated rigid contacts, clock/command
acceptance and previous grain positions. Mixed rigid/elastic/grain scenes and device grain rendering are also supported.

The adapter also supports [one resident MPM domain with rigid bodies](gpu-mpm-resident-world.md),
including common acceptance, checkpoint rollback and device timestep retries.
The combined sandbox also supports resolved grain boundaries in the same material
contact solve and renders accepted material state on device. XPBD–MPM coupling
remains unsupported. See [the sandbox guide](physics-playground.md).

## Construction and supported scope

`setup(scene, {pair_capacity, contact_capacity, max_colors, coloring_rounds})`
is a declared scene upload/reset boundary. It uses the common scene constructors
to validate descriptions, compute sphere/box mass and inertia, and reserve unique
world/generation handles. This temporary CPU instance never steps and is destroyed
before setup returns. No mutable CPU simulation mirror is retained.
`bodies()`, `deformables()` and `contains()` use immutable handle metadata. Each
deformable entry supplies its typed handle and contiguous global node range.
Reset replaces the world identity, invalidating both body and mesh handles.

Current support is sphere/box rigid bodies, dynamic/fixed/prescribed motion,
linear/angular AVBD joints, finite distance springs, collision filters, damping, preauthored/live impulses,
elastic edge/tetrahedral meshes and point attachments between rigid bodies and
dynamic nodes. Multiple authored meshes flatten into a single resident node
domain; local indices are offset once during setup. Per-constraint compliance
preserves each mesh's material when topology is flattened and colored. Pure
elastic scenes are supported using the internal fixed anchor as the only rigid slot.
A fixed internal body represents world anchors; it is excluded from collision and
rendering. Scene format limits remain 4,096 authored bodies, 65,536 constraints
and 65,536 commands, in addition to the nested solver allocation limits. Joint
anchors/stiffness and initial shape inertia use the same authored SI quantities
as the CPU reference. Contact margin/offset is currently 0.005 m per shape;
material and solver settings will become configurable through the shared facade.

Mesh policies `frictionless_spheres`, `frictional_spheres` and `frictional_shapes`
now generate rigid/triangle contacts through the shared GPU broadphase. The last
policy also permits boxes. Disabled meshes retain rendering and constraints but
create no collision proxies. General mesh/self collision remains
unsupported. Distance springs use the retained CPU equations, with explicit or
creation-resolved rest length and rotated local anchors. Custom mounted-spring
support forces and gear constraints are still unsupported. Scene retry
halvings may range from zero (the fixed-step path) to six. An elastic scene must request fixed-budget coupling
(`coupling_early_exit_tolerance=0`); its optional positive interface residual limit
rejects the whole interval. A rigid-only scene must disable that residual policy.
The adapter stops and holds
on a sticky error; GPU retries are not implemented. An unavailable compute backend
returns false so the application can create an entire CPU world. It does not run
a hidden CPU constraint or collision island alongside GPU bodies.

## Resident interval

1. Read the accepted 64-bit step counter and sticky failure flags. Reject counter
   overflow before execution. Initialize collision metadata from immutable scene
   capacities/counts.
2. Copy authoritative poses/velocities into trial buffers. Each dynamic body
   binary-searches an immutable command table sorted by 64-bit step and body,
   then gathers the matching impulses in stable authoring order. World-point
   impulses produce both linear velocity and world-inertia angular response.
   Invalid results fail the interval before authoritative state changes.
3. Apply the live impulse batch to trial velocities after authored impulses,
   using current device poses and world inertia. Generate bounds and broadphase
   pairs on device. Filter directly joint-connected
   body pairs using a sorted immutable exclusion table, compact surviving pairs,
   and restore the narrowphase pair ABI. Shape filters are handled by broadphase.
   Before narrowphase, rigid pairs with two fixed/kinematic participants are
   removed: neither participant accepts a contact response. Rigid/surface pairs
   remain eligible, and the separate grain boundary path retains these bodies.
   Such rigid pairs still count toward broadphase candidate capacity.
4. Generate sphere/box contact geometry and match persistent contact history.
   Worlds without dynamic rigid bodies or colliding surfaces assert an empty
   rigid contact set to skip its cache sorting. The device validates the assertion;
   collision validation and grain boundary work remain enabled.
   For colliding elastic meshes, gather rigid and node samples into shared device
   buffers and route filtered pairs into rigid and rigid/surface pools. Triangle
   geometry passes through `SurfaceNarrowphase` and `SurfaceContactSlots` into
   dynamic rigid/elastic coupling slots. Coincident contacts on shared features are reduced before owner mapping.
   Surface histories cold-start each interval.
   Rigid-only scenes run the combined joint/contact solver. Elastic scenes stage
   previous node positions and run the coupled rigid/elastic driver, including
   generated rigid contacts and joints in each rigid block. Its common gate rejects
   invalid geometry, exhausted pools, numerical errors, excessive motion and
   configured interface residual failures.
5. Commit contact history through the same gate. On acceptance, retain old rigid
   and node positions for rendering, publish new state, consume the live batch
   and increment the device step counter. Exponential damping runs exactly once:
   inside the coupled driver for elastic or granular scenes, at rigid publication
   otherwise. Rigid publication evaluates `exp(-damping * dt)` from the resident
   integration timestep; setup stores the damping rate rather than a baked factor.
   Coupled worlds supply a zero rate at this final publication to avoid applying
   damping twice. This adds no dispatch or storage and removes a fixed-timestep
   assumption, but does not implement adaptive retries. Prescribed-body previous
   linear velocity follows the CPU world's bookkeeping. On failure, bodies,
   current/previous node state, previous rigid poses, all histories and the accepted clock remain held.

Authored commands are addressed by accepted step, so rejection does not consume them or
advance their time. No per-step host counter controls whether state is accepted.
The integration settings contain the authoritative attempt timestep. Existing
world-begin, grain-staging and node-staging passes copy it into the rigid primal,
grain, elastic and interface settings before those solvers execute. Destination
timestep lanes start at zero at setup; other solver parameters are preserved.
World begin rejects nonpositive/nonfinite timesteps or unusable squared timesteps
with configuration error `524288`. Pointer preparation, grain–surface preparation
and final rigid damping also consume this resident value. This establishes a
common settings path. Nonzero `max_step_halvings` enables the resident retry
transaction described in [GPU retry scheduling](gpu-retry-schedule.md); the outer
accepted clock still advances once per complete interval.
On invalid input, begin replaces the timestep with the valid authored value for
the remaining rejected dispatches, while retaining the sticky error. This avoids
secondary invalid arithmetic; it cannot accept the interval or publish physical
state. Fixtures 106–107 exercise GPU replacement of a doubled setup timestep and
zero/NaN/infinity injection after an accepted interval, including rollback.
The application accumulates display elapsed time and submits a bounded number of
fixed intervals; it does not maintain an accepted-physics-time mirror.
The shared `scheduler.hpp` submission helper retains excess elapsed time beyond
`WorldConfig::max_substeps` for subsequent frames. Pausing adds and consumes no
time. The board samples `std::chrono::steady_clock` rather than Sokol's smoothed
and capped UI frame delta, and displays queued time when it falls behind. This
host backlog is
not the device's accepted clock; an asynchronously rejected interval remains a
device fault, and asynchronous fault reporting/recovery is still pending.

Public `clock()` storage has `{step_low, step_high, sticky_error, accepted_last}`;
`metadata()` has `{body_count_including_anchor, valid_count, sticky_error, 0}`.
`node_positions()`, `node_velocities()` and `previous_nodes()` expose resident
elastic buffers. `elastic_metadata()` uses `{node_count, valid_count, error, 0}`
and shares the rigid acceptance gate. `joint_history()` selects the active solver
regardless of whether elastic domains exist. These are device resources, not synchronous CPU query methods. Compact asynchronous
UI diagnostics and recovery commands remain to be implemented. Debug fixtures
read them only after pausing execution.

All compute passes use at most eight storage bindings. Dependencies cross dispatch
boundaries. `step()` performs no host allocation, state upload, readback,
queue wait or frame commit. With no new live commands it also uploads no uniforms.
It uses configured dispatch bounds and device masks.
The original device buffers are not touched by command/prediction failures.
`resident_bytes()` accounts for nested collision, sorting, history and solver
workspaces, as well as the world buffers. The full compute fixture executable
reserves larger Sokol resource pools because standalone stages, the combined
solver and this complete adapter coexist there; this is distinct from scene
capacity budgets.

## Live input and command budget

`enqueue(LiveRigidImpulse)` accepts a generation/world-checked dynamic body handle,
a world-space impulse and a local or world-space application point. The default
local origin follows the current center of mass without a CPU pose query. Local
points rotate with the current body orientation. Both point modes use the device's
current world inertia for angular response. Fixed, prescribed, stale/foreign and
nonfinite requests fail before changing the host batch.

The host batches up to 256 impulses until `step()`. Each uniform packet carries
up to 32 commands in 1,552 bytes, including its header. Eight packets occupy
12,416 logical bytes, or at most 14,336 bytes in the current WebGPU backend's
256-byte-aligned uniform arena. The frontend batches once per display frame;
the API does not yet enforce a shared budget across multiple worlds or repeated
batches in one frame. The plan's 16 KiB/frame gate therefore requires a production
frame audit, not just the per-batch bound.

A 12,304-byte device queue retains pending commands. Its header is
`{pending_count, last_accepted_count, sticky_queue_error, 0}` followed by three
records per command (handle/point mode, impulse, point). The upload pass checks
that the complete batch fits before writing any packet. Overflow preserves the
old queue and sets error bit 1. A rejected physics interval retains its pending
commands, accepted clock and authoritative state; acceptance clears the pending
count through the same gate that advances the clock. Reset clears host and device
queues. The adapter currently holds on sticky faults until reset, so retaining a
batch is restored by retry checkpoints, but is not a persistent reproducible command log.

## Direct rendering

`SceneRenderer::device_rigids()` consumes the device pose, previous-pose and shape
buffers as vertex-stage storage. It interpolates positions and quaternion
orientations, transforms mesh vertices/normals and applies stable component
colors and existing textures. Two bounded instanced draws cover sphere and box
meshes; shape masks suppress the other kind and the internal anchor. Camera,
interpolation and draw-kind constants are the only per-draw host inputs. There
is no body transform upload or readback for rendering.

The board uses opaque textured components. Scene 18 also renders elastic nodes
and strands directly from resident buffers; see [elastic visuals](gpu-elastic-rendering.md).
Scene 19 renders the elastic contact sheet as well. Scenes 17–19 support
[resident pointer dragging](gpu-world-pointer.md) of bodies and coloured node
markers, plus pause, orbit, replay and live Swing/Roll impulses. General visual
attachments, arbitrary meshes and transparent ordering remain open.

## Verification boundaries

The world fixture contains thirty-four cases in three modes (102 checks). CPU
comparisons cover gravity, scheduled impulses, off-center torque, world inertia,
prescribed motion, damping and 130 independently commanded bodies. Contact checks
cover a sphere resting on a floor, joint exclusions, mask exclusions and both
candidate/contact pool failure. An oversized command rejects after two previously
accepted steps, preserving the clock and the accepted trajectory. The authored
collision board runs up to 1,200 accepted intervals with generated contacts. At
120 and 1,200 intervals, its driven stack must move horizontally by more than
5 cm, while the identical unforced control must remain within 5 mm. Both must
retain their blocks above the tray. The CPU world suite checks the same driven
and unforced scenes, including a 600-interval checkpoint. These paired checks
distinguish pendulum impact from
settling or spontaneous stack drift; they do not require chaotic contact
trajectories to be bitwise equal across backends.

Live cases additionally cover authored/live ordering, local/world off-center
torque on a rotating asymmetric box, 33-command packet boundaries, a full
256-command batch across 130 bodies, invalid requests, reset of both queues,
retention after numerical failure and whole-batch overflow after a prior failure.
An independent queue oracle checks retained command payloads and order bit for
bit. A repeatedly commanded collision board runs 1,200 intervals and checks its
accepted clock, tower displacement and floor containment.

Eight additional cases exercise two disconnected elastic meshes, a suspended
rigid load, floor contacts plus elastic supports, differing mesh materials,
joint/contact/attachment coupling, scheduled/live impulses, a late elastic fault,
and contact-pool exhaustion. All compare rigid and node trajectories against the
real CPU world with generated contacts. The largest has 131 rigid slots including
the internal anchor, 258 nodes, 129 meshes/attachments and 129 sphere/floor contacts.
Failure snapshots compare current/previous rigid and node state, rigid and elastic
velocities, joint/contact/elastic/attachment histories and the accepted clock
bit-for-bit. Pending live command payloads remain intact.

The elastic mechanism board adds checks at 1, 120 and 600 intervals. Its falling
balls, platform, articulated pendulum and five elastic meshes share the generated
contact solve. Independent checks cover fixed supports, joint/attachment gaps
below 1 cm, bounded velocities, platform support, floor containment and load
compression. Different valid graph orders make exact CPU/GPU trajectories an
inappropriate oracle for this contact scene. The browser fixture submits four
intervals per frame and retains one execution audit across all 600 intervals;
it never queries current state to choose the next batch.

The fixture does not establish complete facade parity, arbitrary scene stability,
ten-minute combined-material behavior, or a performance advantage. Object
insertion/removal, other live command types, sleeping, retries,
checkpointing, asynchronous diagnostics, richer joints, full CCD, elastic surface
self-collision, complete elastic surface rendering and grain/continuum domains
remain required. Rendering parity and production residency
are tested separately from paused numerical fixture readbacks.

The automatic rigid/surface path is initially covered by nine cases at three
interval counts: dynamic and fixed triangles, sphere and box contacts, friction,
129 independent pairs, surface/pair/color capacity failures and a late elastic
fault. Rejection preserves surface history alongside all existing world snapshots
and retains live commands. These CPU comparisons disable surface warmstarting to
match the device's cold-slot policy. Initial previous linear velocity now matches
the CPU constructor, including rejection before the first accepted interval.

The reduction stage merges coincident shared-edge/vertex contacts within each
rigid/mesh pair, preserving distinct nearby points and separate meshes. Persistent
surface features and surface CCD remain unfinished. Its collision samples
are gathered before inertial prediction. Shared edges, vertices and the authored elastic contact tray have dedicated
checks. Arbitrary multi-face meshes and high-speed motion remain unvalidated;
passing these scenes does not establish general CCD or self-contact behavior.

The original 75 rigid checks passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe software
OpenGL and WebGPU after making the live error-flag read explicitly atomic on
all shader backends. WebGPU audited 5,396,271 dispatches with zero runtime
allocation, state upload, mapping, readback or queue wait. Command-only uniform
traffic is checked against each fixture's packet count. The largest fixture
uploads 17,920 aligned bytes across several time-separated batches in one
commit; this is not a display-frame workload. The production audit checks its
16 KiB/frame command budget separately. Native Metal/D3D11 execution remains
unverified; their generated shaders compile through the pinned shader tool.

Reports are retained under `build/validation/live-rigid-commands/` (ignored build
artifacts). The expanded 99 checks passed on NVIDIA OpenGL and WebGPU. The latter
audited 6,845,929 dispatches with zero runtime allocation, state upload, mapping,
readback or queue wait. The 24 added checks also passed on Mesa llvmpipe. Reports for the extension are retained under
`build/validation/gpu-world-elastic/`. This evidence covers the adapter, not the
complete unified engine or its mixed-material acceptance gates.


## Elastic contact tray

Scene 19 (`scenes::elastic_contact_tray`, `assets/scenes/elastic-contact-tray.fscene`)
contains nine authored rigid bodies, nine elastic nodes, twenty edges, eight
triangles, six attachments and two soft world joints. Two falling balls contact
the mesh; the load passes through attachments to movable rigid supports. The
support collision category is excluded from the mesh to avoid competing contact
and attachment constraints. Roll controls enqueue impulses on the heavier ball.
The sheet, nodes and edges render directly from resident GPU state. The CPU
fallback draws a two-sided textured sheet too.

This scene uses 1/120 s intervals, four local iterations and four outer coupling
iterations. Surface storage fits 32 raw contacts; eight scheduling colors/rounds
are declared limits, not counts read from the device. Loaded and empty versions
run 1, 120 and 600 intervals. Tests check containment, supported mesh height,
bounded speed and active contacts; the 600-interval comparison requires the loaded
mesh and both supports to sit at least 5 mm lower than the unloaded GPU scene.
The CPU test independently checks the same load path and recipe round-tripping.
Performance audits report these scene budgets explicitly; this is not the complete
P7 cross-material/device acceptance gate.

## Combined sandbox laws and commands

Scene 24 exports its initial recipe, including mounted spring shear/damping and
retained world-Z gear constraints. It uses `MpmWorldCoupling` when rigid, grain
and material families coexist. Occupied-node compaction bounds material candidate
storage to at most 27 times the particle capacity times boundary capacity.

Live command kinds 0/1 retain local/world-point impulses; kind 2 releases an
authored world-anchored joint, and kind 3 applies a world-space angular impulse.
Definitions are now checkpointed. Pair-joint removal is deliberately not exposed
by `release_constraint`, since removing it also requires collision-exclusion
maintenance. Nudge's trigger is world-anchored. Pending commands are still consumed
only on acceptance.


## Small-world submission fusion (2026-09-17)

Worlds with at most 256 rigid slots and 64 configured colors can combine joint
assembly, contact assembly, force combination and the primal body solve in one
256-lane workgroup per color. The graph guarantees that writable bodies of one
color are independent. Every lane reduces its error before any proposed pose is
committed. Joint/contact dual updates and interval rollback retain their existing
paths. Larger worlds and external elastic-force submissions use the separate
kernels, including the same checked force combination.

`RigidColor` copies current constraint state and graph data into retained packed
storage once per solver iteration. Aligned, precreated color views select static
parameters without uniform uploads. `tools/generate_rigid_color_shader.py`
derives numerical functions from the canonical joint, contact and primal shader
sources; run it before regenerating `rigid_color.glsl.h` with the pinned
`sokol-shdc`. The generated source is checked in for inspection.

The standalone primal solve also fuses proposal, error reduction and commit for
small capacities. Joint/contact/combined error publication reduces up to 4,096
records in one workgroup. Larger buffers retain hierarchical reduction.
The rigid reference fixtures cover capacity 256 with an inactive slot and the
258-body fallback, alongside color isolation, reference trajectories, force
limits and exact rejected-state preservation.

### Fixed matrix loops

The fused shader generator expands bounded integer loops in the canonical joint,
contact and primal equations. Constant matrix indices let the backend compiler
keep the small Hessian/factor arrays in registers instead of requiring dynamically
indexed private storage. Arithmetic and iteration order are retained; adjacency
loops with device-provided bounds remain loops. An entire expansion stays one
statement so unbraced conditionals retain their scope.

Run `python3 tests/shader_unroll_tests.py` from `fidgets/` for independent compiled
checks of conditional, nested, reverse, unsigned and runtime-bound loops.
Regenerate the fused GLSL with `tools/generate_rigid_color_shader.py`, then its
backend header with the pinned shader compiler. GPU reference fixtures remain
the numerical/rollback acceptance checks for the generated result.
