# Shared granular physics

The CPU `PhysicsWorld` now owns dynamic spherical grains alongside AVBD bodies
and XPBD meshes. `GrainId` uses world identity, slot and generation; removal,
filter changes and slot reuse invalidate incident contact history. Scene format
version 5 stores initial grain state, materials, filters and capacity policy.
This is an engine increment, not a new playable collectible or completed P4.

## Contact model and coupling

The contact law combines a non-attractive Hooke normal spring/dashpot with
accumulated tangential displacement, tangential damping and Coulomb return
mapping. It transports saved displacement between contact normals and applies
the supplied contact-frame twist. Separation clears history. Re-evaluating from
the same saved history does not accumulate an extra timestep.

Normal/tangential stiffness is in N/m, damping in kg/s and friction is
dimensionless. Grain pairs mix coefficients geometrically. The model draws on
the spring/history formulation documented by
[LAMMPS](https://docs.lammps.org/pair_granular.html). The resident pair
matching and reduction pipeline are informed by
[LEDDS](https://arxiv.org/html/2512.04997v2); no LBM fluid solver is included.

CPU candidates use sorted spatial cells sized to twice the largest grain radius
and visit 27 neighbouring cells. Each grain pair is evaluated once. Rigid boxes,
rigid spheres and enabled elastic triangle surfaces receive equal/opposite
impulses. Rigid/grain contact uses a shared contact point for torque; elastic
contact distributes reaction to triangle nodes with barycentric weights at the
surface point. Coincident contacts on adjacent faces are deduplicated.

The current integration applies a gathered DEM velocity kick once per common
substep, followed by the AVBD/XPBD solve and grain drift/rotation. It does not yet
refine DEM forces against the final rigid/elastic outer iterates. Saved contact
history, grain poses, velocities, spin, statistics and the other domains roll
back together if the interval fails. Conservative stiffness/damping, overlap and
travel bounds reject the whole interval and use the existing smaller-step retry
policy. Capacity exhaustion also rejects instead of dropping contacts.

Boundary search currently traverses rigid bodies and enabled triangle faces per
grain, with a bounded visit budget. The model has no grain CCD, rolling-resistance
law, cohesion, fluid coupling or calibrated dense-pile operating envelope.
Extreme size ratios can make the largest-radius grid inefficient. Fixed and
kinematic boundary reactions are recorded rather than integrated into those bodies.

## Resident GPU contact-law stage

`compute::DemContacts` evaluates preassembled contact kinematics and materials
against saved friction history. Setup allocates private force, trial-history,
diagnostic and control buffers. Evaluation performs no state upload, readback or
runtime allocation. Commit publishes history only through the same metadata gate
and history buffer used for evaluation, after the caller merges all domain errors.

Each contact uses two 16-byte kinematic records, two material records and two
history records. Settings contain FP32 timestep; metadata is
`{capacity, active_prefix, error_bits, 0}`. Output contains force/normal force,
trial history and elastic-energy/sliding diagnostics. Private workspace occupies
`(2 + 4 * capacity) * 16` bytes. Capacity is 1–262,144 contacts, with at most eight
storage bindings and no floating-point atomics.

Outputs and the active prefix are consumable only when the common error bits
are zero. A failure found during evaluation may leave a nonzero prefix and partial
private trial output; commit leaves authoritative history unchanged. The stage
has separate resident neighbour and history stages described below. A connected
grain step adds force/torque reduction and integration. Resident grain–rigid
contact generation now produces both sides of the boundary load; connecting the
rigid integrator, elastic boundaries and `compute::RigidWorld` remains. GPU world setup explicitly rejects
scenes with grains, preventing silently omitted physics or per-step CPU exchange.

`compute::DemNeighbors` now supplies resident cell-key generation, maximum-radius
reduction, stable sorting, bounded traversal and pair compaction. A separate
`compute::DemHistoryCache` matches exact generation/feature keys and publishes
friction history only after validation and common acceptance. The history cache
is tested with the GPU contact law. See [GPU neighbours and history](gpu-dem-neighbors-history.md)
for buffer contracts, mixed-size handling, failure semantics and reproduction.

`compute::DemGrainStep` now connects these stages into a resident grain-only
interval, including material/kinematics assembly, force and torque reduction,
stability/travel checks and transactional motion/history publication. An optional
resident external accumulator supplies force, torque and stiffness/damping
response sums before the shared stability check and single integration. Boundary
loads from rigid spheres/boxes are now supplied by
[`DemRigidContacts`](gpu-dem-rigid-contacts.md), including the matching body
reaction. Both domain integrators and elastic boundaries remain to be connected. See
[resident grain dynamics](gpu-dem-grain-step.md) for its CPU trajectory,
conservation and rollback tests and the remaining world-integration work.

## Validation

The CPU granular executable covers analytic contact responses, elastic collision
energy, friction history transport, two-way linear/angular momentum, connected
groups, lifecycle/filter changes, rollback, smaller-step retries and serialization.
A box-bar sieve passes radius-0.045 grains while retaining radius-0.11 grains;
the material is calibrated for that fixture, not claimed as a general sand model.
A four-grain elastic tray test measures additional sag in the sheet and both
movable rigid supports against an otherwise identical unloaded world.

The GPU stage passed 60 checks each on NVIDIA OpenGL, Mesa llvmpipe and browser
WebGPU. Cases cover one and multiple workgroups, sticking, sliding, unloading,
separation, frame transport/twist, repeated accepted history, poisoned inactive
inputs, malformed active inputs, count errors and a late parent rejection.
The WebGPU run recorded 610 dispatches with zero execution-time allocations,
state uploads, readbacks, waits or uniform uploads. These are contact-law tests,
not an end-to-end granular simulation or a performance claim. Evidence is stored
under `build/validation/shared-granular/`.
