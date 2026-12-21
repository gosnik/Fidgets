# Resident world picking and dragging

`RigidWorldCapacity::pointer` reserves one interactive world joint and one optional
point-target slot per elastic node. The archived device scenes and scene 24 enable it. Press a rigid body, grain or
coloured node, drag in the plane of the initial hit, and release. Right drag or
Orbit with touch moves the camera. Rebuild releases the pointer.

The GPU keeps the selected object, local grip, drag plane, desired target and
bounded target in storage buffers. A validated input packet contains at most a
press and its latest subsequent move: six 16-byte records, submitted through
uniforms. Multiple moves coalesce; the press ray survives a move before the next
interval. Release supersedes pending input. Commands carry monotonically increasing
serials; simulation never reads the selected ID back to the host.

The bounded target advances by `max_target_speed * dt` using the resident rigid
integration timestep supplied to each `prepare`. Setup no longer caches a timestep.
The existing preparation dispatch copies and validates it on the GPU (finite,
positive, at most one second); invalid values set configuration error `524288`
before selection advances. Selection and command serials still publish only through
the common acceptance gate. This adds no dispatches, storage or host transfers.
The world's optional [resident retry transaction](gpu-retry-schedule.md) now
uses this path for smaller subdivisions and restores selection/command state
when restarting an interval. Fixture 120 covers grain dragging during recovery.

The query intersects oriented boxes, spheres, node markers and two-sided elastic
triangles. Fixed geometry and triangle interiors occlude; triangle interiors are
not draggable. Stable distance sorting breaks equal-distance ties in body, node,
face, then grain order. The hidden solver world anchor is excluded. Topology is immutable
until setup/reset. This is a bounded linear query plus radix sort, not a scene BVH;
its allocated work scales with bodies, nodes, faces and grains. Even an idle pointer
currently submits the query/sort stages with an empty active query count.

A rigid grab adds an AVBD world joint at the local hit point, so off-centre pulls
can rotate the body. An elastic grab preserves the node-centre offset and feeds a
point target into the shared XPBD solve, alongside authored attachments and surface
contacts. Optional targets use zero stiffness to disable a reserved slot; required
attachment targets continue to reject zero stiffness. Disabled optional payloads
are ignored. Negative/nonfinite stiffness and invalid active targets reject the
interval. Target multipliers reset with the elastic solve.

The selection publishes only through the world's common acceptance gate. A failed
interval retains the prior selection, accepted command serial and target, as well
as physical state, histories and clock. A pending command can be retried without a
new upload. Pointer joint generation changes on a new press, invalidating old warm
history; moves retain the generation. Commands received while paused take effect
on the next physics interval. Device fault recovery remains a separate open task.

`physics::WorldPointer` is the CPU reference/controller. Its world must outlive it;
release before destroying that world. It owns a temporary world joint and the
world's external node-target input list, replacing that list when grabbing a node
and clearing it on release. It is therefore a single-pointer controller, not a
multi-client target allocator. Repeating `advance` before the same accepted world
step recomputes the target from the same base instead of advancing it twice.
External targets are validated idle-boundary inputs, not serialized simulation
history. Removing a mesh invalidates its targets and releases a stale selection.

Default stiffness is 350, marker radius 0.08 and target speed 10 scene units/s.
API bounds are: ray origin/target components within ±1024, ray distance (0,1024],
nonzero finite direction, stiffness (0,10000], radius (0,1] and speed (0,50]. These
are input bounds, not calibrated stability guarantees for every mass or assembly.
Mesh face dragging, multiple simultaneous fingers, sleeping/waking, adaptive
retries and general topology lifecycle remain open.

## Grain selection and target generation

Granular worlds reserve three packed query records and three prescribed-target
records per grain, plus grain entries in the existing candidate/sort workspace.
The grain query tests physical radii and live identities, retaining the same
nearest-hit ordering as the CPU reference. Kind 6 identifies a grain. Selection
still occupies six records; its plane-normal record's unused fourth word stores
the selected generation. A generation mismatch or inactive slot releases the
trial selection. Published selection changes only after world acceptance.

The select kernel consumes packed position/orientation/identity records through
its eighth storage binding. A separate target kernel derives local grip damping
from physical mass/inertia and writes the resident `DemGrainStep` target ABI.
`RigidGrainStep` accepts these targets in addition to rigid boundary loads;
force, torque and stability contributions merge before integration. No extra
CPU command type, selected-ID readback or render-state reconstruction is needed.
All recycled pointer bindings preserve OpenGL resource ordering.

World cases 83–90 cover physical-radius selection across 2/129/257 grains,
rotated grips, fixed occlusion, misses, coalesced press/move, release, floor loads,
coalesced press/release and rejection caused by another body. The latter checks
exact rollback of the six selection/target records alongside all kinetic and
history buffers. The browser pointer test now includes scene 20 and verifies an
actual mouse-selected grain moves, retains a clear common gate, releases and
rebuilds. The separate residency harness checks the production loop without
adding debug readback usage to its buffers.

## Corrected rigid and elastic fixture coverage

An unconditional press/release assignment in world cases 53–69 was overriding
the intended drag sequences. It is now restricted to case 64, which deliberately
tests same-frame release. A duplicate unreachable surface setup was removed.
Each case also asserts its independently specified final selection kind before
using the CPU world as the GPU trajectory oracle. Earlier fixture results for
these cases did not establish the intended drag coverage; the separate live
browser drag checks were unaffected.

The equal-radius body/node tie fixture retains identical hit geometry but uses
a density of 1000 for its small sphere, keeping the real 350 N/m grab within the
10 ms angular-travel limit. Other fixtures still test rejection and rollback.
With actual grabs enabled, the suite exposed a WebGPU writable-view alias in
rigid-only worlds: empty node and grain inputs shared one dummy buffer. The
pointer now reserves a distinct 16-byte grain record when no grains exist, so
all writable bindings refer to distinct storage.

The corrected WebGPU cases 53–90 passed 114 checks with 4,825,927 dispatches,
no execution-time state uploads, buffer allocations, readbacks or waits, and
bounded command uniform uploads (maximum 3,584 bytes per submission). The full
273-check world suite was not rerun for this fix. Evidence is retained in
`build/validation/pointer-coverage/`.
The same corrected 114 checks also passed on NVIDIA OpenGL and Mesa llvmpipe.

## Sandbox material selection

The combined rigid/grain/MPM route appends material-volume candidates to the same
nearest-hit reduction (kind 7). It retains the initial local patch and per-point
offsets in checkpointed device storage. A speed-limited target drives frequency-8,
acceleration-limited forces through quadratic grid weights before material contact.
The patch and bounded target roll back with the accepted world. Material picking
is enabled only for the combined route that implements those forces; standalone
archived MPM worlds do not advertise an inactive material grab.

## Material grab stencil consistency

Material grab forces use the same integer 27-node stencil and polynomial weight
arithmetic as particle-to-grid mass transfer. Computing support independently
from world-space node distances can round a half-cell boundary into a tiny
nonzero impulse on a zero-mass node, rejecting an otherwise finite interval.
The zero-mass rejection remains enabled. Browser world case 147 reproduces this
failure with the old shader and checks acceptance and movement with the fix.

GPU grab targets retain a 2.5-cell edge margin, reduced for tiny grids to keep
the clamp interval valid. This allows more room for elastic/inertial overshoot.
The material focus camera uses a steeper view so dish walls do not obscure the
settled material. The sandbox browser test supports repeated alternating material
drags and records state diagnostics if an interval is rejected.

## Out-of-tray drag limits (2026-09-17)

Material grabs now clamp one translation for the retained patch, using its
stored minimum/maximum offsets. All selected points retain their relative
target offsets; independently clamping each point could compress the patch
against the grid boundary. The margin is symmetric about the first and last
grid nodes. Tiny grids and patches wider than the preferred margin use a
non-inverted, centered target interval.

The patch stage also writes the clamped anchor back to the trial pointer's
speed-limited target before commit. Previously only the force targets were
clamped: the stored anchor could travel far outside the grid while the material
stopped. Returning the mouse then required that hidden target to travel back,
creating a period of unresponsive dragging. The raw mouse target remains intact;
the accepted bounded anchor, patch offsets and bounds share world rollback.

The browser regression checks that an outside drag keeps the stored anchor
inside the grid and that the selected point starts returning within 12 frames.
The anchor check failed before this correction. It exercises both horizontal
and vertical excursions, return without release, re-grabbing and settling.
Test options: `FIDGETS_SANDBOX_MATERIAL_DRAG_SCALE`, `MATERIAL_DRAG_X`,
`MATERIAL_DRAG_Y`, and `MATERIAL_RETURN` (all with the `FIDGETS_SANDBOX_` prefix).
Diagnostic mouse coordinates stay inside the browser viewport so the test does
not accidentally release the grab by moving outside the browser window.

Native world cases 142–146 (15 operations) and WebGPU 142–147 (18 operations)
passed. Long vertical outside-and-back drags plus settling passed 20,270
intervals (76.0125 simulated seconds), with zero runtime state uploads,
allocations, maps, readbacks or waits. Shader/header regeneration matched exactly.
Evidence: `build/validation/outside-tray-drag/`.
