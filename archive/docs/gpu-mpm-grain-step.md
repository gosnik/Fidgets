# Shared resident MPM / DEM grain interval

`compute::MpmGrainStep` composes MPM transfer/contact, the grain bridge and DEM
force/integration stages behind one external publication gate. It handles one
material domain and a bounded grain set. It is not yet wired into `RigidWorld`
or the playground, and does not add an outer clock, timestep retry scheduler,
rigid contacts or XPBD/material contact.

## Partition and ownership

At setup, the stage owns material/contact/DEM workspaces, a resident copy of grain
motion, zero material grid impulses and private grain settings/metadata. It keeps
source allocations stable across prepare, merge and commit and rejects aliased
input/workspace buffers. No simulation call allocates, uploads or reads state on
the CPU.

The interval proceeds as follows:

1. Copy authoritative grain motion into resident scratch and validate matching
   material/grain timestep, acceleration and damping settings.
2. Transfer particle momentum/stress to the material grid and apply gravity there.
3. Build boundary views from grain state and solve material/grain contact. Contact
   preparation applies the same gravity kick to private grain velocities once.
4. Scatter contact-adjusted grain motion into scratch. DEM then evaluates grain
   forces and advances poses with zero additional gravity, followed by damping.
   Its original stability, travel and regenerated proposed-overlap guards remain.
5. Reconstruct and damp material particles from the contacted grid.
6. Merge material, contact and DEM errors into the external common gate before
   publication. Commit refreshes the private DEM gate again, covering errors
   reported by other participants after this stage's merge.
7. Publish grain pose/rotation/history, material particles and original grain
   motion only if the shared gate is clear. Accepted grain metadata is copied
   back; rejected authoritative grain motion/pose/rotation and particles remain.

This is a partitioned contact-first approximation. CPU world integration currently
applies DEM forces before material contact, so full CPU trajectories are not
expected to match. The fixture oracle reproduces the documented contact partition
using the CPU contact law. Grain-pair forces are tested simultaneously with
material exchange through equal/opposite force and total momentum checks.
Contact geometry is not refreshed after grain drift; stronger interface iteration
and position-level material exclusion remain future work.

## Coverage

Cases 117–127 exercise frictional contact with drift, shared free fall, mismatched
timestep, late material travel rejection, initial DEM overlap rejection, an existing
common error, matching nonzero damping, concurrent DEM pair forces and material
contact, a newly excessive proposed overlap, a later participant's error after
merge, and 1,000 repeated common-velocity intervals. Successful single-grain cases
compare against a CPU reference. Accepted cases check total linear momentum with
the expected gravity/damping; rejected cases require exact particle, sphere,
motion and rotation preservation. Mass, reference volume and grain inertia bits
are retained. The repeated fixture checks final translation/state and a clear
sticky gate, not a heavy-contact endurance scene.

The first pair-force assertion incorrectly inferred force direction from final
relative velocity despite simultaneous material contact. It was replaced by a
direct equal/opposite DEM force check while retaining total momentum validation.
The initial late-overlap fixture used an unsupported travel setting; it now uses
the existing travel cap and a stricter valid overlap threshold to reach the
proposed-geometry rejection. Production stability limits were not relaxed.

This component still needs shared timestep subdivision scheduling,
multi-family world scheduling, sustained loaded-contact studies and
interactive GPU integration. The playground remains the CPU reference while
those gaps are addressed. Evidence: `build/validation/gpu-mpm-grain-step/`.

## Recorded results

All 128 native GPU and WebGPU MPM fixtures passed, including cases 117–127.
The browser audit recorded 12,741,236 dispatches with zero runtime allocations,
uploads, copies, maps or waits. The repeated 1,000-interval fixture contributed
418,000 dispatches with the same zero-transfer audit. A normal composed interval
used 418 dispatches at this small fixture capacity; no speedup or real-time claim
is made from these figures.

Native, WebGPU and WebGL2 application and MPM fixture builds passed. The generated
shader header reproduced byte-for-byte; browser syntax and whitespace checks
passed. WebGL2 GPU fixtures provide build coverage only. The server remains on
port 8095 and the interactive playground's CPU path is unchanged by this stage.

## Resident rollback contract

`checkpoint_state(input)` enumerates 15 accepted-state buffers at an interval
boundary: material particles/metadata, common gate, grain pose/motion/rotation and
metadata, timestep/damping settings, published material reactions, and DEM friction
history with its keys, sorted lookup and metadata. Caller-owned clock, command and
mutable topology state must be added by the outer scheduler. Recomputed private
workspaces are excluded. This provides checkpoint composition, not a completed
material/grain retry scheduler.

Cases 128–129 warm a frictional material/grain contact, save accepted state, create
a second grain contact, then inject a late failure from another participant.
They verify that accepted friction history and material reactions are nonzero,
that the persistent history lookup changes, and that restoring every enumerated
buffer is bit exact. Replaying the accepted subinterval must reproduce the second
snapshot exactly. All snapshot, restore and replay work remains on the GPU.

The review also corrected `RigidWorld` checkpoints to include persistent sorted
history lookups for grain/grain, grain/rigid and grain/surface contact. The next
history match reads these lookups; restoring only keys and friction values could
otherwise use a stale contact index after a rejected attempt changed the set.
`StateCheckpoint::setup` accepts an optional diagnostic label prefix so separate
snapshots can be independently inspected after execution.

Both new cases passed on native GPU and WebGPU (3,028 browser dispatches and zero
runtime allocations, uploads, copies, maps or waits). Existing world recovery
cases 116–120 passed all three operations on both backends. Evidence:
`build/validation/gpu-mpm-grain-checkpoint/`.

Checkpoint regression completion: all 130 native GPU and WebGPU MPM fixtures
passed. The full browser suite recorded 12,744,264 dispatches with zero audited
runtime allocations, uploads, copies, maps or waits. Native, WebGPU and WebGL2
application builds passed; the development server continues on port 8095.

## Shared GPU timestep recovery

`MpmGrainRetry` borrows the component and stable input allocations, retaining a
resident root checkpoint, a one-record gate checkpoint and a `RetrySchedule`. It restarts the whole outer interval
at successively halved timesteps after recoverable validation failures. Material
and grains receive the same attempted timestep. Partial accepted subdivisions,
friction histories, sorted lookups and published reactions restore together.
After the schedule finishes, inactive submissions set the common failure gate
before preparation. That gate suppresses publication of motion, reactions and
history. Only the gate itself needs saving and restoring for these submissions.
Active retry failures still restore the entire root checkpoint. This follows the
GPU-side acceptance model described in [luma.gl's rigid-body world](https://luma.gl/docs/api-reference/graph/gpu-rigid-body-world).

The resident 64-bit clock increments once only when every subdivision accepts.
Exhausted or hard failures preserve root motion and publish the terminal error.
Original timestep settings return after completion. External forces and topology
must remain fixed during the outer interval; live commands, other physics
families and rendering still need world-level integration. Published reactions
currently describe the final accepted subdivision, not an interval-wide integral.

Cases 130–136 cover travel recovery, exhausted recovery, nonfinite material input,
initial overlap that cannot be repaired by subdivision, two successive outer
intervals, mismatched configured timestep and loaded material/grain contact. The
loaded case reaches level 4 with 24 active attempts, including a late rejection
after earlier subdivisions accepted. The seven cases passed native/WebGPU;
the browser recorded 35,704 dispatches with zero runtime allocations, uploads,
copies, maps or waits. Fixtures were corrected to isolate invalid input from
travel, keep repeated translation inside the grid and respect contact energy and
summed stiffness limits; production guards were not relaxed.
Evidence: `build/validation/gpu-mpm-grain-retry/`.

Shared material/grain retry regression completion: all 137 native GPU and WebGPU
MPM fixtures passed. The complete browser suite recorded 12,779,968 dispatches
with zero audited runtime allocations, uploads, copies, maps or waits. The retry
shader header reproduced byte for byte. The full engine objective remains open.
