# Authored granular worlds on the GPU

`compute::RigidWorld` now accepts authored rigid/grain scenes and connects
[`RigidGrainStep`](gpu-rigid-grain-step.md) to collision generation, rigid contact
cache lifecycle, queued commands, previous positions and the accepted world clock.
Pure grain scenes use only the internal fixed anchor in the rigid domain.
Grains and elastic meshes in one scene still return `false` for whole-world CPU
fallback until XPBD grain boundaries are connected. Grains now render directly
from resident state; individual grain picking is connected through the resident world pointer.

## Creation and ownership

Setup uses the shared scene constructor to validate grains and derive their
physical mass, inertia and normalized orientation. That temporary CPU world
never steps and is destroyed before setup returns. Grain position/radius,
linear/angular motion with mass/inertia, quaternion, material, identity and filter
records are uploaded once. Current and previous spheres, all contact histories
and the accepted-step clock then remain resident.

`grains()` returns immutable creation handles; `contains(GrainId)` checks world,
slot and generation through those handles. Reset invalidates old world handles.
`grain_spheres()`, `previous_grain_spheres()`, `grain_motion()`, `grain_rotations()`
and `grain_metadata()` expose device storage views for downstream GPU consumers.
They are not synchronous CPU queries. Grain state and settings retain the shared
[`DemGrainInput`](gpu-dem-grain-step.md) layouts. There is no mutable host pose or
accepted-clock mirror.

Additional `RigidWorldCapacity` fields reserve grain contact candidates, grain–body
candidates, grain neighbour visits, boundary visits and history matching visits.
Contact/visit allocations are capped by their scene granular policy limits.
The two contact families also share `scene.world.granular.max_contacts`: a device
check sums their accepted counts before publication and rejects overflow even
when each separate family fits its own allocation. Capacities never grow during
stepping and contacts are never silently discarded.

## Shared interval

1. Stage rigid commands into private motion as before. Merge grain, rigid,
   command and clock errors. Capture private previous grain spheres.
2. Generate a private collision-pose buffer. Prescribed bodies advance exactly
   once in this collision view; dynamic/fixed poses are copied. Original rigid
   trial poses stay available for `RigidGrainStep`, which performs its own matching
   prescribed advancement before constraint initialization.
3. Run rigid bounds, broadphase, exclusions, narrowphase and contact-cache prepare
   using those collision poses. Cache local witnesses therefore agree with the
   prescribed pose used inside the shared rigid/grain solve.
4. Prepare the shared AVBD–DEM interval, including internal grain contacts,
   rigid boundary forces, joint/contact constraints and both domain integrations.
   Merge the combined granular contact-budget check before committing it.
5. Commit rigid contact history and publish rigid poses/velocities, previous rigid
   poses and previous grain spheres only under the common gate. The shared solver
   already applies damping, so the world publication pass uses a unit damping
   multiplier for granular scenes.
6. Increment the accepted clock and consume queued live commands only on success.
   On failure, keep all motion, previous positions and accepted histories intact;
   hold the accepted clock and retain queued command payloads. Sticky errors
   continue to hold later intervals. Automatic GPU retry/recovery remains open.

All added runtime work uses bounded GPU dispatches and at most eight storage
bindings, without floating-point atomics or host contact counts. Input commands
use the existing bounded upload packets; simulation state is not uploaded or
read back. The four added world shader programs have GLSL/HLSL/Metal/WGSL output.

## Verification

World fixture cases 70–81 add 36 checks across three capacities/iteration budgets:

| Cases | Coverage |
| --- | --- |
| 70 | Pure grains, gravity, damping and previous spheres |
| 71–73 | Many independent sphere pairs, rotated boxes and prescribed boundaries |
| 74 | Grain load on a joint-supported platform |
| 75–76 | Generated rigid floor contacts under grain load, including a moving floor |
| 77–78 | Accepted command consumption and late command rejection/retention |
| 79–80 | Combined granular contact budget and boundary allocation overflow |
| 81 | Rejection after rigid, internal grain and grain–rigid histories are populated |

Complete grain and rigid trajectories are compared with the CPU `PhysicsWorld`.
Seventeen device snapshot buffers cover current/previous rigid motion, grain
motion/rotation/previous spheres, rigid joint/contact history, both granular
history families and the clock. Rejected intervals preserve all sixteen
kinetic/history snapshots exactly and preserve both accepted-clock words.
Creation/reset tests reject stale body, mesh and grain handles. Commands are
checked against the independent retained-packet oracle.

All 36 checks passed on NVIDIA RTX 5080 OpenGL, Mesa llvmpipe OpenGL and WebGPU.
The WebGPU audit recorded 414,092 dispatches, no runtime buffer allocation,
physics-state upload, readback or wait. Only the expected command packets uploaded
uniform data (maximum 3,584 bytes in a fixture). Evidence is under
`build/validation/gpu-granular-world/`. Native D3D/Metal execution and real-time
performance acceptance are not established by these checks.

The full native world suite also passed all 246 checks. WebGPU cases 51–81
passed all 93 checks, exercising existing elastic tray and pointer paths before
resetting into granular worlds. That regression audit recorded 4,572,280
dispatches with the same zero-state-transfer invariant and bounded command
uploads. The suffix is explicit; it is not a claim that all 246 world checks
were rerun on WebGPU or Mesa.

This completes the first authored rigid/grain adapter path. Elastic grain boundaries, the common public GPU
facade, lifecycle edits/checkpoints/retries, and the P4 long-duration
platform/basket/sieve/pile acceptance remain unfinished. MPM and later phases of
the full plan remain open.

## Direct rendering and interactive tray

Scene 20 (`?scene=20`, native `--scene 20`) uses the shared
`scenes::granular_platform()` recipe: 24 mixed-radius DEM grains, a dynamic
spring-supported tray, fixed rims and a catch floor. The buttons apply lateral
impulses to the tray; the resident pointer can grab rigid components. Grains
can now be picked individually on CPU/WebGL2 and GPU paths (see [prescribed grain grips](grain-pointer.md)). This small low-gravity scene is an integration
fixture, not a completed pile/sieve performance or long-duration acceptance gate.

`grain_world_display.glsl` reads current/previous sphere records, orientations,
identities and metadata directly in the vertex shader. A single instanced sphere
mesh draw uses each grain's physical radius and a six-colour textured palette.
No CPU reconstruction or intermediate transform upload is required. Inactive
identities are clipped. Rendering uses the allocated slot prefix, so a rejected
step's zero valid prefix does not hide the last accepted geometry. WebGL2 renders
the same recipe from the CPU reference.

World case 82 adds 1-, 240- and 2,400-step CPU trajectory comparisons. All three
passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU; the world fixture now contains
249 checks. This increment did not rerun the entire suite. The WebGPU case audit
recorded 1,735,239 dispatches without execution-time allocation, state upload,
readback or wait. Scene 20 also passed interactive pause/rebuild checks on
WebGPU and LAN WebGL2. Screenshots were inspected on both paths.

Evidence is in `build/validation/gpu-grain-rendering/`. The separate live audit
checks physics residency and instanced drawing without the debug readbacks used
by the paused browser state checks. Performance results are machine- and
scene-specific; the larger P7 budgets remain open.
