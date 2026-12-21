# Resident grain–rigid contact loads

`compute::DemRigidContacts` generates grain contacts with rigid spheres and boxes,
evaluates persistent friction, and reduces equal/opposite force and torque onto
both participants. Its grain accumulator can feed `DemGrainStep::prepare` as the
external-load input. It does not integrate rigid motion or advance a clock.
The [shared rigid/grain step](gpu-rigid-grain-step.md) connects these loads to both
domain integrators with common acceptance. The [authored granular world](gpu-granular-world.md)
now connects rigid/grain scenes to the shared clock and rigid contact cache.
Elastic grain boundaries and the full P4 acceptance scenes remain unfinished.

## Inputs and ownership

The grain input is the eight-buffer `DemGrainInput` contract in
[resident grain dynamics](gpu-dem-grain-step.md). Sphere orientation does not
affect boundary geometry; the grain integrator owns its orientation validation.
The additional `DemRigidInput` references nine distinct device allocations:

| Buffer | Records | Contents |
| --- | --- | --- |
| `poses` | 2M | M positions, then M XYZW quaternions |
| `velocities` | 3M | Linear XYZ/integer motion mode, angular XYZ, previous linear XYZ |
| `properties` | M | Mass and principal inertia XYZ |
| `shapes` | M | Full size XYZ, integer sphere=0 / box=1 / hidden anchor=2 |
| `identities` | M | Generation, alive flag, ignored, ignored |
| `filters` | M | Category, mask, signed group, ignored |
| `materials` | M | Friction in X; other fields ignored |
| `settings` | 2 | The `RigidIntegration` settings ABI; dt/gravity must equal the grain settings |
| `metadata` | 1 | Slot prefix, valid prefix, sticky errors, opaque word |

Motion modes match the GPU rigid solver: fixed=0, dynamic=1, prescribed=2.
Dynamic mass and all principal moments must be positive and finite. Fixed and
prescribed inertia payload is ignored; fixed velocity payload is also ignored.
The hidden anchor is excluded from this contact family. Other live colliders
require finite positive dimensions, a nonzero finite quaternion and valid
identities. Sphere dimensions must be equal. Inactive and past-prefix payload is
ignored, including poison. Actual body friction must be finite and nonnegative;
the mixed coefficient must satisfy the DEM law's supported range.

Setup supports nonzero grain/body capacities with a combined maximum of 131,072
slots, and 1–262,144 candidate/contact slots. Broadphase and history visit budgets
are configured separately. The same capacity bounds both broadphase candidates
and physical contacts; an overflow rejects the interval instead of dropping pairs.
Input allocations cannot alias one another or exposed component workspace/history.
Keep primary inputs allocated and stable through a prepared interval, except for
added metadata errors. Another preparation replaces an abandoned trial and starts
again from accepted friction history.

## Device pipeline

1. Snapshot prefixes/settings and merge incoming domain errors. Validate live
   grain geometry/motion and find the minimum grain radius with integer atomics
   on positive FP32 radius bits.
2. Build private rigid contact poses. Dynamic bodies use the start pose. Prescribed
   bodies advance position and quaternion by one interval, matching the CPU world's
   kinematic-before-DEM ordering. Fixed bodies remain at their input pose. Grain
   travel checks use the configured minimum-radius policy. Moving-body travel
   is bounded only when conservative swept spheres can reach a collision-enabled
   grain, including its maximum validated motion. Nonfinite travel always rejects.
3. Compact live grain/body proxies in stable slot order. Generate conservative
   AABBs with `ColliderBounds` and candidates with the shared GPU `Broadphase`.
   Family masks suppress grain–grain and body–body candidates. Actual symmetric
   masks/groups are checked before narrowphase acceptance. Disallowed cross-family
   pairs can still consume candidate/visit budget; that budget is explicit.
4. Compute sphere–sphere and sphere–oriented-box geometry in the body frame.
   Tangency is excluded by rounded distance; excess overlap rejects the interval.
   Outside contacts use the shared overlap-midpoint point. A grain deep inside
   a box exceeds the allowed overlap range and is rejected. Box face/edge/corner
   bit masks and both full generation IDs form persistent keys.
5. Compact physical contacts. Compute point velocities, twist, lever arms,
   geometrically mixed friction and combined inverse mass/inertia response.
   Match accepted history, evaluate `DemContacts` once, and validate trial history.
6. Emit opposite forces and each participant's contact-point torque. Stable sort
   and three segmented reductions accumulate force/energy, torque and conservative
   stiffness/damping response sums. No floating-point atomics or CPU counts are used.
7. Merge all stage failures into both domain metadata buffers. Only a later shared
   acceptance may publish the contact history.

The broadphase operates on compacted live proxies. Inactive holes do not become
zero-sized proxies clustered at the origin. Bounds use current samples only;
a separate allocated previous-sample buffer satisfies the bounds API's alias
contract but is never read by these unswept proxies.

The full contact key is the CPU DEM nine-word key, padded to three records:
`grain slot, grain generation, 1, body slot; body generation, feature, UINT_MAX,
UINT_MAX; 0, 0, 0, 0`. Sphere features use `UINT_MAX`; box features use one bit per
outside axis/sign, matching the CPU boundary implementation. State changes from
GPU producers invalidate history through generation or filtering, without host
contact matching.

## Loads and shared acceptance

`grain_accumulated()` and `body_accumulated()` have three interleaved records per
owner: force XYZ/half of the contact elastic energy, torque XYZ/zero, and
stiffness/damping response sums/zero/zero. A contact's response is the grain's
`1/m + |arm|²/I`, plus the dynamic body's `1/m + |arm|²/min(principal inertia)`.
It weights the larger normal/tangent stiffness and damping coefficients. The
combined bound is assigned to the grain and the responsive body.

Fixed and prescribed bodies retain their force/torque reaction and energy share,
but their stability accumulator is zero and they must not receive an integration
kick. Body torque is about its contact pose centre; convert with `centre × force`
for a reaction about the world origin. The grain and body reactions use the same
point, so their total world-origin torque balances.

These outputs are trial loads, invalid on any common error. This stage validates
contact/pre-travel data but does not enforce the final summed multi-family
stability bound or post-solve travel. The grain integrator checks its combined
internal/external load. The rigid integrator wrapper must similarly check the
body's total response and resulting motion before either domain commits.

`prepare` does not publish motion or history. After the domain solvers have
prepared, `merge_errors(grain_metadata, body_metadata)` merges late errors in
both directions. Then `commit` rechecks the same allocations/prefixes and publishes
only accepted contact history. Every domain must complete validation and merge
its errors before **any** authoritative state/history commit. A late failure
preserves every accepted history/key/count bit. This component has no independent
timestep, automatic retry or clock.

`geometry()` exposes four trial records per contact: grain slot/generation and
body slot/generation; normal XYZ/overlap; world point XYZ/feature; packed proxy
indices, combined body reduction owner and body motion mode. `contact_forces()`
is the DEM law's force XYZ/normal-force record. `control()[3].x` contains the
minimum live grain radius as FP32 bits, or zero when there are no live grains.
These are device views for integration/diagnostics, not runtime CPU mirrors.

## Ordering and validation

Reused scratch bindings are conservatively read/write for the pinned Sokol GL
hazard tracker, even when a kernel logically only reads them. Immutable setup
parameters remain read-only. This follows the existing primitive contract and
inserts device barriers without host waits. The new reduction consumer exposed a
read-before-reuse race: a later reduction could clear its metadata count while a
previous consumer still read it. Both this stage and `DemGrainStep` now preserve
that dependency in their reduction input bindings. No count snapshot, additional
allocation or extra dispatch was needed.

`FIDGETS_COMPUTE_ONLY=dem_rigid` runs 120 checks. Native GL also accepts
`FIDGETS_DEM_RIGID_FIRST_CASE` for a focused suffix; omit it for the full suite.
The fixture obtains initial boundary geometry/contact response from the shared
CPU world and evaluates subsequent frozen-state history with the CPU contact law.
It covers single/multiple workgroups, sphere and rotated box faces/edges/corners,
dynamic and prescribed bodies, many grains loading one body, masks/groups,
inactive holes, hidden anchors, ignored fixed payload, invalid state/settings,
deep overlap, travel, capacity/visit overflow and oversized prefixes. GPU-produced
identity/filter changes exercise full generation keys, cache retirement and
replaced preparations. Late failures on either domain preserve accepted history.

Thin-bar fixtures preserve the sieve gap: small grains have no contact; larger
grains contact the bars. Their rotated multi-workgroup version spans a long bar,
so near-cancellation is assessed using per-contact force errors and lever arms.
Per-contact force tolerance is 0.006 N plus 1e-4 relative. Reduction tolerances
propagate those separately checked force errors for a grain's combined force and
a body's torque. Other load channels use 0.003 absolute plus 1e-4 relative. A
separate force/world-origin torque balance check uses 5e-5 of the sum of absolute
terms plus its unit floor. History normal/displacement comparisons are tighter.
These bounds account for FP32 geometry and reductions, including the roughly
102 m long stress arrangement; they are not a production operating-range claim.

This fixture freezes kinetic state to isolate contact generation and persistent
history. It does not prove integrated moving-sieve passage, platform depression,
pile settling or a complete GPU world. Those P4 gates, elastic integration,
direct grain rendering, automatic device retries and performance calibration
remain open. The authored GPU scene adapter now accepts rigid/grain scenes;
grain scenes containing elastic meshes still require whole-world CPU fallback.


The earlier 558 combined `dem_pipeline` checks passed on NVIDIA OpenGL, Mesa llvmpipe
and WebGPU: 120 rigid-boundary, 165 grain-integration, 123 neighbour, 90 history
and 60 contact-law checks. The WebGPU audit recorded 1,322,743 dispatches with
zero execution-time buffer allocations, state/uniform uploads, readbacks or waits.
The largest 257-grain/257-body fixture with 1,028 candidate slots owns 1,529,424
bytes of workspace, excluding caller allocations and pipeline resources. This is
not a frame-rate or integrated pile benchmark. Shader headers reproduced for
GLSL/HLSL/Metal/WGSL; native D3D/Metal execution remains unverified. Logs, residency
and build evidence are in `build/validation/gpu-dem-rigid-contacts/`.
The shared rigid/grain interval adds 99 checks to that pipeline; its linked
report contains the current 657-check results and residency evidence.


## Proposed boundary geometry validation — 2026-09-13

`validate_proposal(grain_proposal, body_poses, grain_metadata, body_metadata)`
checks the proposed 4N grain state against the solved 2M body poses after the
coupled interval is prepared. It updates packed collision samples by their saved
owner indices, then reuses bounds, broadphase and geometry scratch. The same
sphere/box narrowphase and category/mask/group filtering enforce the configured
overlap fraction at the proposed poses. Broadphase overflow remains a common
failure, never a partially accepted contact set.

The rigid/grain scheduler calls this before publication. Errors propagate through
both domain metadata records and the coupled elastic gate. The original compact
contacts, contact forces, accumulators and working friction history remain intact:
this pass neither evaluates the force law nor advances history. Static poses and
already integrated kinematic poses are consumed directly; prescribed motion is
not advanced for a second interval. The new kernel uses six storage bindings,
adds no persistent buffers and performs no CPU state observation.

This adds another bounded collision search per interval, so it improves failure
containment rather than claiming a performance improvement. It is a discrete
proposal check, not CCD or automatic retry. Proposed grain/elastic geometry still
requires its own validation before the entire proposal-checking requirement is
complete.

Six new shared-step cases (54–59), each at three allocated sizes, cover a grain
moving into a fixed box/sphere, a dynamic box moving into a grain, a filtered
contact, kinematic motion ordering and accepted near-limit geometry. CPU reference
steps reject the three excessive cases. GPU rejection preserves both domains and
all published solver histories. All 180 rigid/grain checks pass on native NVIDIA
and NVIDIA WebGPU. The WebGPU audit records 3,201,670 dispatches and zero runtime
allocations, state/uniform uploads, readbacks or waits.
Evidence: `build/validation/gpu-proposed-rigid-grain-overlap/`.
