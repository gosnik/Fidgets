# Shared GPU rigid and grain intervals

`compute::RigidGrainStep` advances DEM grains and six-DOF AVBD rigid bodies in
one staged GPU transaction. Grain–grain and grain–rigid contacts generate one
impulse per interval. AVBD then resolves the rigid joints and supplied rigid
contact constraints. The shared gate covers motion, both DEM histories, joint
history and the supplied rigid contact cache.

This is a reusable solver component. The [authored granular world adapter](gpu-granular-world.md)
now connects generated rigid contacts, cache lifecycle, commands and the world
clock and direct GPU grain rendering. [Optional elastic participation](gpu-mixed-step.md)
now composes the rigid/elastic solver under the shared gate. Generated XPBD grain
boundaries in authored worlds and the full P4
platform/basket/sieve acceptance remain unfinished.

## Inputs

`RigidGrainInput` combines the eight-buffer
[`DemGrainInput`](gpu-dem-grain-step.md), the thirteen-buffer
[`RigidSolveInput`](gpu-rigid-solve.md), and four body descriptor buffers from
[`DemRigidInput`](gpu-dem-rigid-contacts.md): shapes, identities, filters and
materials. All 25 allocations must be distinct and have the exact configured
record counts. Exposed solver workspaces cannot substitute for input storage.

Grain/body metadata contain slot prefixes, valid prefixes, sticky errors and an
opaque word. Joint/contact metadata contain body prefix, active constraint count,
sticky errors and an opaque word. Prefixes and constraint counts must agree.
Inactive holes and past-prefix payload remain untouched. Constraints referencing
inactive body slots are rejected; rigid contact owner generations must match the
body identities. The joint ABI contains a constraint generation, so a world must
retire or replace incident joints when it reuses a body slot.

Grain settings own the shared timestep, gravity and velocity damping. Rigid
integration timestep/gravity must match. The caller supplies rigid integration,
primal, joint and contact settings using their existing contracts. A usable
interval must satisfy the intersecting operating ranges of all child solvers.
The smallest rigid timestep is 2^-20 seconds. Grain stability, overlap and travel
limits remain explicit; this component does not silently clamp or subdivide time.

`RigidGrainConfig` supplies the rigid body/joint/contact capacities and iteration
budget, the grain neighbour configuration, the separate grain–rigid candidate
capacity, broadphase visit budget and history matching visit budget. Capacities
are reserved at setup. Runtime counts remain on the GPU.

## Ordering and publication

1. Snapshot input counts/settings and merge incoming errors. Build resident
   grain–rigid contacts and reduce force/torque/stability contributions.
2. Copy dynamic bodies to private rigid state. Advance prescribed bodies once,
   then freeze those private bodies for AVBD. This matches the CPU world's
   kinematic-before-contact/constraint ordering. Fixed bodies and inactive holes
   use neutral private motion/properties. Hidden moving anchors still undergo
   finite-value, quaternion, speed and angular-travel validation; they have no
   collider and are exempt from DEM grain-travel bounds.
3. Apply each dynamic body's DEM force and world-inertia torque impulse once.
   Test the sum of its boundary stiffness/damping response contributions. The
   per-grain response checks alone are insufficient for a heavily loaded body.
4. Prepare grain dynamics with the boundary accumulator as its external load.
   Grain–grain and boundary loads share the grain's stability and integration
   checks. Gravity, drift, orientation update and damping occur once.
5. Run the configured AVBD iterations on private rigid state, including joints
   and supplied rigid contact constraints. Reconstruct candidate velocities.
   Reject dynamic body translations exceeding the minimum grain radius times
   the shared travel fraction, including displacement caused by constraints,
   when swept enclosing spheres can reach any collision-enabled grain. Include
   the validated grain travel bound when testing reach; always reject nonfinite
   displacement. Remote colliders cannot stall unrelated grain simulation.
6. Merge every numerical and metadata failure before any authoritative state or
   history publication. `commit` rechecks the shared gate, publishes child
   histories and grain motion, commits private rigid motion, and copies accepted
   rigid motion to caller state with damping applied once. Prescribed velocity
   records and fixed/inactive body records retain their original bits.

`prepare(in)` leaves authoritative kinetic data and saved histories unchanged.
It can replace an earlier uncommitted preparation. `RigidSolve::abandon` resets
its child integrator/joint/contact submission bookkeeping, without publishing
their private trials or clearing sticky caller errors. A new preparation starts
from accepted motion and histories, so repeated preparation does not accumulate
extra force impulses or advance physical time.

`commit(in)` requires a preparation and the same 25 allocation identities. Keep
input contents and topology stable between preparation and commit; only added
metadata errors are supported during that interval. A rejected step retains all
kinetic and saved history bits. A later device command can reset the shared
metadata gates (including any originating joint/contact error) and resubmit from
accepted state. The owning world is responsible
for command queues, clock publication, retry scheduling and cache lifecycle.
Consumers of accepted state must be submitted after the complete commit sequence.

The convenience `step(in)` submits prepare followed by commit. There are no
runtime buffer allocations, uniform/state uploads, readbacks, CPU contact counts,
floating-point atomics, frame commits or device waits in these methods. Work uses
bounded dispatches and no more than eight storage bindings. Recycled data bindings
remain read/write for Sokol OpenGL read-before-write ordering.

## Executable checks

`FIDGETS_COMPUTE_ONLY=rigid_grains` selects 54 cases at three capacities/iteration
budgets (162 checks); `dem_pipeline` includes this family after the component
families on native GL. The browser harness also includes it in `dem_pipeline`.
The native suffix variable `FIDGETS_RIGID_GRAIN_FIRST_CASE` is for diagnosis; omit
it for complete coverage.

The fixtures compare complete trajectories with `PhysicsWorld`, using matching
AVBD coefficients. They cover empty domains, single and many-body contacts,
rotated boxes, prescribed translation/rotation, gravity/damping, internal grain
contacts, inactive poison, a loaded/unloaded spring platform, repeated trials,
late failures from each metadata source, device-reset retries, and rejection
from invalid grain/body/constraint inputs. Additional cases exercise populated
histories in all four solver families, summed platform stability, post-AVBD
travel rejection and hidden prescribed anchor validation. Isolated sphere/box
cases check linear momentum; the rotating-box case also checks world-origin
angular momentum. Prescribed motion uses tighter tolerances to distinguish one
advance from two. The platform comparison requires extra sag under grain load.

Thirteen uniquely labelled snapshots capture five kinetic buffers and eight
saved history/cache buffers. Every preparation must preserve them exactly;
rejection must preserve them through commit. WebGPU reads frozen snapshots only
after ending the residency audit. Longer cases submit four intervals per frame
while one audit spans the entire run. Fixture families release their retained
debug workspaces when switching families, before the next audit begins.

The component's rigid contact cache rollback fixture uses a separated persistent
contact. The authored-world adapter additionally compares generated rigid floor
contacts under grain load with the CPU world. These bounded trajectories are not
long-duration pile settling, a playable
granular scene, broad device performance acceptance, or the P4 exit gate.

All 99 checks and the full 657-check granular pipeline passed on NVIDIA RTX 5080
OpenGL, Mesa llvmpipe OpenGL and WebGPU. The WebGPU audit recorded 2,303,589
dispatches, zero execution-time buffer allocations, state/uniform uploads,
readbacks or waits. Shader generation reproduced the checked-in header for GLSL,
HLSL, Metal and WGSL; native D3D/Metal execution remains unverified. Evidence is
in `build/validation/gpu-rigid-grain-step/`. Residency is verified here; a real-time
frame-rate or release performance target is not claimed.


## External grain loads

`prepare(input, grainTargets, grainLoads)` now accepts optional resident external
loads in the `DemGrainStep` 3N ABI: force.xyz/assigned energy, torque.xyz/zero,
and conservative stiffness/damping/zero/zero. An additional six-binding kernel
adds them to rigid-boundary loads before the grain solver combines grain/grain
and pointer-target contributions. Its existing timestep gate therefore sees the
combined bound, and its integrator applies the resulting force/torque once.
Repeated preparation still uses accepted motion and history without publication.

The merge buffer adds 48 bytes per configured grain, allocated at setup. Invalid
live payloads, negative energy/bounds, nonzero reserved words and overflowing
sums reject the common grain/body gate. Overflow is checked before addition.
Inactive/dead slots ignore external payloads and receive zero combined loads.
All optional inputs participate in count/alias validation, including simultaneous
pointer targets. The no-external-load path uses the original boundary buffer.

Cases 33–41 add 27 checks: 2/129/257 free grains under constant force/torque,
repeated preparation without a second kick, invalid live loads, stiff loads,
individually safe boundary/external stiffness or damping that becomes unsafe
when summed, rollback with nonzero saved friction history, and poisoned dead
slots. Constant acceleration uses an independent closed-form position/velocity
reference and summed analytic Cayley angles. Other trajectories retain the CPU
world oracle. The optional input is consumed during preparation; commit does
not need to rebind it.

The producer still owns the opposite reactions and must join the same acceptance
gate before either side publishes. Surface-to-grain sample routing, elastic load
integration and complete rigid/elastic/grain world orchestration remain open.
