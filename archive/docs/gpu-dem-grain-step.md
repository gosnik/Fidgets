# Resident grain dynamics

`compute::DemGrainStep` connects mixed-radius neighbour generation, contact
kinematics/material assembly, persistent friction history, the DEM contact law,
force/torque reductions and grain integration. It also accepts externally
assembled force/torque and stability contributions, entirely on device buffers.
[Rigid boundary loads](gpu-dem-rigid-contacts.md) and the
[shared rigid/grain interval](gpu-rigid-grain-step.md) now connect both integrators.
The [authored GPU world](gpu-granular-world.md) now supports rigid/grain scenes.
Scenes combining grains and elastic meshes still require whole-world CPU fallback.
This component does not yet satisfy the P4 platform, basket and moving-sieve gate.

## Input and ownership

The caller owns eight allocations referenced by `DemGrainInput`. Each record is
16 bytes, with floating-point fields represented as FP32 bits:

| Buffer | Records | Contents |
| --- | --- | --- |
| `spheres` | N | Position XYZ, radius |
| `motion` | 2N | Interleaved velocity XYZ/mass and angular velocity XYZ/spherical inertia |
| `rotation` | N | Quaternion XYZW |
| `materials` | 2N | Normal/tangent stiffness and damping; friction in the next record's X |
| `identities` | N | Generation, alive flag, ignored, ignored |
| `filters` | N | Category, mask, signed group, ignored |
| `settings` | 2 | Timestep/gravity XYZ; damping/stability fraction/overlap fraction/travel fraction |
| `metadata` | 1 | Used slot prefix, valid prefix, sticky errors, opaque word |

There is one authoritative sphere, velocity, spin and orientation per live grain.
Inactive slots and entries beyond the used prefix ignore state/material payload
and retain their original bits. Live grains are dynamic spheres; mass and inertia
must be positive, finite and consistent with `I = 0.4 m r²` to relative tolerance
1e-4. Mass is bounded to 1e-12–1e9 kg and inertia to 1e-16–1e12 kg m². Position,
radius, generation and material checks match the other granular stages. Nonzero
finite orientations are normalized for integration.

Setup accepts 1–131,072 grain slots and 1–262,144 contacts. Visit budgets apply to
neighbour search and history matching. Buffers must have the documented sizes
and must not alias each other or component workspace. Keep inputs allocated and
unchanged from preparation through commit, except for additional common error
flags. Replacing a world requires replacing its history cache, not reinterpreting
old world-local keys as a different world's contacts.

## External domain contributions

`prepare(input, &external)` accepts an optional allocation of 3N interleaved
records per grain. The three records contain force XYZ/assigned elastic energy,
torque XYZ/zero, and nonnegative stiffness-response/damping-response/zero/zero.
Force and torque are physical loads; they have not been multiplied by the
substep duration. Response sums use the same combined inverse mass/inertia
weighting as the internal grain-contact contributions, not raw spring constants.
Boundary contact producers must supply those weights for both participants and
retain the opposite force and contact-point torque for the other domain.

A single additional dispatch validates and merges these records into the
internal reductions before the common stability test and integration. NaN,
infinity, negative energy/stability terms, nonzero padding, or nonfinite sums
set `invalid_dem_state`. Inactive slots and entries beyond the input prefix
ignore external payload, including poisoned records. Storage size and alias
checks run before dispatch. The no-external path incurs no additional dispatch;
the component allocates no extra scratch buffer for this path.

Each preparation begins from accepted state/history and clears its accumulators.
Replacing an external iterate and preparing again therefore replaces its load;
it does not add a second impulse or advance time/history twice. Commit does not
read the external values again: later queued GPU commands may overwrite their
contents after preparation. Keep their allocation alive through the submitted
work. All eight primary input buffers retain their normal prepare/commit contract.

This is the grain side of an interface. The producer must validate its boundary
state and opposite reaction and merge errors into the common metadata before
**any** domain publishes. Supplying external forces alone does not complete
AVBD–DEM or XPBD–DEM coupling, world integration or the P4 acceptance scenes.

## Interval pipeline

Preparation snapshots settings and the input prefix, clears private accumulators,
and validates live state and pre-contact travel. The device neighbour stage builds
canonical overlapping grain pairs. Contact assembly computes the normal, overlap,
shared overlap-midpoint contact point, both lever arms and relative contact-point
velocity, including spin. Materials mix geometrically; the relative frame twist
uses the average angular velocity projected onto the contact normal.

After exact-key history matching, the contact law evaluates each pair once. One
force is emitted with opposite signs for its two owners. Torque uses each lever
arm crossed with that force. Contact stiffness/damping bounds are emitted to
both owners using their combined inverse mass and lever-arm inertia response.

A stable radix sort groups two contributions per pair by grain slot. Three
segmented reductions sum force/energy, torque and stability coefficients. The
sorted index buffer is reused, and each reduction is gathered into its own
per-grain accumulator channel before the reduction workspace is reused. There
are no floating-point atomics or CPU count reads.

Integration applies the combined internal/external force and torque once, adds gravity, drifts the
centre, reconstructs spherical orientation with a Cayley update, and applies
exponential global damping once. It enforces the shared conservative stiffness
and damping criteria, configured overlap/travel fractions, a maximum angular
travel of 0.5 radians and finite bounded output. The maximum stability fraction
is 0.2, overlap fraction 0.5 and travel fraction 0.125. FP32 reduction order can
differ from the CPU's accumulation; these limits are safeguards, not a calibrated
operating envelope for every packing, stiffness or mass ratio.

`proposed()` contains four interleaved records per grain: sphere, linear/mass,
angular/inertia and quaternion. `accumulated()` contains three records per grain:
force plus half-contact energy shares, torque, and stiffness/damping sums. These
are private trial values and are invalid when the common gate reports an error.
They are not an additional authoritative state copy.

## Shared acceptance

`prepare(input)` performs the interval and validates state and history without
publishing either. It merges failures into the caller's metadata. Other domains
must also validate and merge their failures before **any** domain commits.
`commit(input)` refreshes late common failures and publishes all live grain state
and friction history only on acceptance. It requires the same input allocation
IDs used for preparation. Rejection preserves state and accepted history exactly.

A caller can abandon a preparation and prepare again from unchanged authoritative
inputs. History then starts from the accepted interval, preventing an extra
tangential-history increment. A parent-controlled retry can reset the error gate
at an explicit retry boundary and re-prepare; automatic GPU timestep selection,
retry scheduling, shared clock advancement and asynchronous fault UI remain work
for the common world scheduler.

Neighbour generation now uses the same rounded distance as contact assembly.
Squared-distance comparison alone could emit a pair whose computed overlap then
rounded to zero, causing an unnecessary rejection near tangency. Regression
fixtures distinguish tangent and very small positive-overlap pairs.

## Validation

Before prescribed targets, `FIDGETS_COMPUTE_ONLY=dem_grains` ran 165 checks, including 54 external-load
checks. The earlier `dem_pipeline` ran those with 120 rigid-boundary, 123
neighbour, 90 history and 60 law checks, for 558 total. All 558 passed on NVIDIA
OpenGL, Mesa llvmpipe and WebGPU. The combined WebGPU audit recorded 1,322,743
dispatches, zero execution-time buffer allocations, state/uniform uploads,
readbacks or waits. That evidence is in
`build/validation/gpu-dem-rigid-contacts/`.
The shared rigid/grain step adds 99 checks, bringing that pipeline to 657;
see its linked validation report for the latest three-backend audit.

The rigid-contact tests exposed an OpenGL read-before-reuse hazard affecting
consumers of the three reused segmented reductions. The grain accumulation
kernel now follows the primitive contract by declaring recycled segment, sum and
count bindings conservatively read/write. Sokol then orders the consumer before
the next reduction can clear the count. Logical accesses remain reads; no buffer,
snapshot, dispatch, readback or CPU wait was added. The complete suite was rerun
with this fix.

The grain reference runs the shared CPU `PhysicsWorld`. Free-flight fixtures
independently check arbitrary gravity, applied force, torque and damping using
double-precision discrete trajectories and a scalar orientation-angle reference.
A spatially uniform acceleration added to contacting CPU grains checks that the
external kick is composed with internal contact response exactly once. Cases include:

- Single and multiple workgroups, isolated pairs and a central grain with many
  simultaneous contacts; mixed radii and a 1,000:1 density ratio.
- Friction, spin, damping, masks/groups, inactive poisoned slots and used prefixes.
- Linear/angular momentum and 600-step undamped collision energy, with final
  kinetic-energy drift below 0.5% after separation.
- Invalid input, excessive overlap, pre/post-force travel, stiffness, spin and
  count/visit overflow, with exact state/history rollback.
- A late parent failure, explicit retry and abandoned repeated preparation.
- Exact preservation of authoritative state throughout preparation, before commit.
- External force/torque/energy validation, ignored inactive/past-prefix poison,
  post-load linear/angular travel, and allocation-size/workspace-alias rejection.
- Summed internal/external stiffness and damping rejection, with isolated-load
  controls proving that the external contribution itself is below the limit.
- Changed external iterates, recovery from a rejected external load, and a late
  common error after an accepted seed with persistent friction history.
- External values overwritten by a GPU producer after prepare, proving that
  commit consumes the prepared result without rereading or applying the load again.

The multi-contact fixture uses a smaller common timestep to satisfy the existing
damping bound. No safety limit was relaxed to accept it. The test harness submits
long runs in batches of eight intervals per frame, without state observation
between batches. Numerical reads occur only after the audited run finishes.

The largest current fixture (257 slots, 2,056 contact capacity) owns 1,961,520 bytes
of workspace buffers, excluding caller state and graphics pipeline resources.
This is neither a large-pile throughput result nor a frame-rate guarantee. Dense
pile settling, integration of elastic boundaries, coupled sieve passage, automatic GPU retries,
direct grain rendering, general world hookup and device/performance gates remain.
Initial evidence is in `build/validation/gpu-dem-grain-step/`; external-load
validation, rebuild and shader reproduction logs are in `build/validation/gpu-dem-external/`.

## Prescribed grain targets

`DemGrainStep::prepare(input, external, targets)` optionally consumes a resident
3N target buffer. Slot i contains world point/stiffness, grain-local
grip/damping, then `{expected generation, enabled, 0, 0}`. Disabled targets and
inactive grain slots do not consume floating payloads. Enabled live targets
validate generation, finite values, coefficient bounds and the physical grip
radius against the same CPU `WorldGrainTarget` contract.

The new `dem_grain_targets` kernel rotates the local grip and computes its point
velocity, spring/damper force, off-centre torque and spring energy. It adds these
to the contact/external accumulators, including the conservative rotational and
translational stiffness/damping response. Integration then checks their sum
before any publication. No extra state buffer, host reconstruction or runtime
upload is needed. Target storage must be distinct from all authoritative inputs,
external loads and solver workspace; like external loads, it is consumed during
prepare and is not re-read by commit. Late shared errors retain accepted motion
and histories. Repeated preparation rebuilds contributions from accepted state.

Cases 55–65 add 33 checks at capacities 2, 129 and 257: rotated off-centre grips,
combined grain contacts and targets, stale generations, nonfinite/invalid grips,
excessive stiffness and damping, late rejection, repeated prepare, inactive
slots, disabled poisoned target payloads, and invalid enable/reserved fields.
The CPU world is the trajectory oracle. The complete grain suite now contains
198 checks. This is the force-generation component for GPU picking; resident
ray selection and authored rigid/grain-world target wiring are now connected
through the [world pointer](gpu-world-pointer.md).


## Proposed grain overlap validation — 2026-09-13

After kick/drift, a second resident neighbour workspace searches the proposed
sphere positions using the same live identities and collision filters. Checking
only the old contact list would miss mixed-radius pairs that first meet during
legal individual travel. Separate scratch preserves the force-stage contact list,
friction history and interval statistics. Two new kernels pack proposed spheres
and check regenerated overlaps against the configured fraction of the smaller
radius. Search overflow and excessive overlap join the existing common error
gate before state/history publication. No second force or history update occurs.

The added scratch is included in `resident_bytes()`: the 257-slot fixture now
uses 2,063,552 bytes. This adds one neighbour rebuild and two dispatches per
interval; no speedup is claimed. The bounded schedule uses no active-count
readback or runtime allocation. Proposed grain/rigid and grain/elastic validation,
CCD and device retry remain separate unfinished work.

Four fixtures, each at 2/129/257 slots, cover an existing contact crossing the
limit, a new unequal-radius contact crossing it, an excluded pair, and an accepted
near-limit contact. CPU reference rejection agrees; failed proposals preserve
positions, motion, orientation and persistent history exactly. The full 210-check
native grain suite passes. The focused 12-check NVIDIA WebGPU audit records 4,312
dispatches and zero runtime allocations, state/uniform uploads, readbacks or waits.
The full 210-check WebGPU suite also passes, with 1,331,030 dispatches and the
same zero-transfer/allocation/wait audit.
Evidence: `build/validation/gpu-proposed-grain-overlap/`.
