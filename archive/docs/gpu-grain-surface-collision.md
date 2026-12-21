# Generated GPU grain–elastic contacts

`compute::GrainSurfaceCollision` composes resident sample packing, collider bounds,
broadphase, pair filtering/compaction, sphere–triangle narrowphase and
`SurfaceDemStep`. Immutable topology and capacity settings are uploaded at setup.
During stepping, geometry, velocities, contact counts, keys, friction history,
loads and validity gates remain on the device.

The contact timestep is read on the GPU at each `prepare` from the resident
grain and elastic settings (two records each, timestep in record zero's x lane).
It is no longer a setup argument. A single dispatch requires matching positive,
finite timesteps with a representable positive squared timestep, then copies the
value into the private contact-law settings while preserving the overlap limit.
Invalid or mismatched values set configuration error `524288` and join the common
rollback gate. This adds one dispatch per preparation, no storage allocation or
host transfer. The containing world now uses this path for its optional
[resident retry transaction](gpu-retry-schedule.md), with one common timestep
across materials during every attempt.

The current implementation supports complete live grain prefixes and fixed mesh
topology, with dynamic node positions. Broadphase filters retain authored category,
mask and group rules. A compacted pair is converted from the selection ABI to the
narrowphase ABI before dispatch. Bounds use a GPU snapshot of current samples;
this is discrete collision detection, not swept collision or CCD.

Before evaluating forces, generated contacts enforce the world's maximum overlap
fraction against each sphere radius. Excess overlap sets error `8388608`, matching
the CPU granular stability failure and the existing grain–grain/grain–rigid paths.
The configuration must be finite and in `(0, .5]`. This check does not replace
stiffness, damping, travel or angular-motion checks in the consuming solvers.

`prepare` produces routed grain force/torque/stability loads and elastic node
forces/stability bounds. `validate_finish` merges participant errors back into
contact metadata. `commit` publishes contact history only after the common gate.
The containing world must validate every participant before publishing any state.
Repeated prepare or commit out of sequence is rejected.

## Authored world integration

`RigidWorld` selects the mixed `RigidGrainStep` owner when a scene contains both
grains and deformables. That owner predicts rigid/elastic motion once and combines
internal grain contacts, rigid boundary contacts and the generated mesh loads.
Attachments transmit the mesh reaction to AVBD supports. The existing generated
rigid–elastic contact path remains active in the same interval.

The world applies its total contact budget across grain–grain, grain–rigid and
grain–mesh contacts. It merges rigid, grain, elastic and contact-history failures
before publishing state, previous transforms, histories or accepted time. Scene
21, **Grain membrane tray**, exercises this path with four grains, a nine-node
membrane and suspended rigid supports. Its fixed step resolves summed contact
stiffness. The containing world can enable bounded resident retries through
`max_step_halvings`; this collision owner participates in its common gate and
checkpointed history. The live GPU app enables one retry halving and submits one
outer interval per frame; the authored recipe remains the fixed-step reference.

## Validation scope

World fixtures 91–96 cover loaded/unloaded support reaction, damping, contact
capacity overflow, nonzero tangential-history rollback after an injected elastic
failure, and the combined contact budget. Fixture 97 exercises the authored tray.
Fixture 98 rejects excessive grain–triangle overlap at three world sizes and checks
that authoritative state/history do not publish. Test results and backend status
are recorded in `unified-physics-engine-progress.md`.

This integration does not close P4. General lifecycle changes, long-run resident
retry acceptance, sieve/pile/basket acceptance, energy/work accounting and the remaining plan
milestones still require implementation and validation. Runtime residency also
does not establish a frame-rate target.


## Proposed surface overlap validation — 2026-09-13

`validate_proposal` consumes the grain solver's four-record proposals and XPBD's
working node positions before the shared world commits. A GPU pass assembles the
proposed collision samples. Bounds span the old and proposed positions, then
broadphase, filtering, compaction and narrowphase run again at the proposed
geometry. The existing overlap law and finite/capacity checks contribute errors
to the original shared metadata without replacing its force-stage contact count.
This is conservative candidate generation plus a discrete final-geometry check;
it does not provide continuous collision detection through a thin surface.

Original samples and force-stage contacts are preserved for the prepared DEM
transaction. The implementation reuses collision scratch, retains six records per
contact in a saved contact buffer and adds one proposal metadata record. Added
storage is `16 * (6 * contact_capacity + 1)` bytes, accounted in resident memory.
Only the saved history proposal is committed; forces and tangential history are
not evaluated a second time. `diagnostics()` reflects the latest narrowphase
build, which can now be the proposal build; `metadata()` retains the original
force-stage count and the combined errors.

The world validates these errors through the grain, rigid and elastic domains
before publishing any state or history. Resident retries remain unfinished;
rejection currently holds the last accepted interval. Rebuilding collisions adds
dispatch/bandwidth cost, with no performance improvement claimed.

World cases 99–104 cover grain motion into a membrane, separating motion,
filter exclusion, a membrane moving into a grain, and new proposal contacts
exhausting the surface contact pool, and late overlap failure after an accepted
interval with nonzero tangential history. Each runs at 2, 16 and 43 independent patches
(the largest spans 129 elastic nodes). CPU oracles confirm numerical rejection
or acceptance; the GPU-only pool test has a valid CPU step and requires whole-world
GPU rollback. Native and NVIDIA WebGPU cases 98–104 pass all 21 checks. The main WebGPU
run records 796,860 dispatches and the seeded-history run records 169,950; both
report zero runtime allocations, state/uniform uploads, readbacks or waits. Previous mixed-world cases
91–96 still pass, including seeded nonzero friction-history rollback. The 4/512-step
tray comparisons pass; the 4096-step trajectory diagnostic retains precisely the
previous support-x discrepancy (-0.00263222 versus 0.00401243), with every interval
accepted. Long-run stability acceptance remains separate, per the user's priority.
Evidence: `build/validation/gpu-proposed-surface-overlap/`.


## Stability-first tray baseline — 2026-09-13

World case 97 retains CPU/GPU trajectory comparisons for 4 and 512 intervals. Its
4096-interval variant now independently validates CPU and GPU stability instead
of requiring the two final trajectories to match. This implements the user's
stability-over-accuracy priority. The earlier trajectory discrepancy remains in
the recorded evidence; the change does not claim to eliminate that difference.

Every accepted GPU interval runs a test-only device monitor. It requires the
accepted clock to advance exactly once, finite bounded support/node/grain state,
linear speeds at most 10 m/s, support spin at most 10 rad/s, horizontal coordinates
within ±1.5 m, support heights in [1, 2.5] m and mesh/grain heights in [0.8, 2.5] m.
Every authored grid edge must retain between 0.25 and 2.5 times its rest length.
These broad, scene-specific limits detect collapse, escape and runaway motion;
they are not constitutive-accuracy claims. Existing solver overlap, capacity and
finite-state checks remain active and any rejected interval fails the clock test.
The CPU oracle advances all 4096 intervals and independently checks the same
position/speed/edge envelope. Short comparison tolerances are unchanged.

The monitor stores one 16-byte metrics record on GPU and adds one dispatch per
interval. It never reads GPU state to the host during the run. Final verification
reads the metrics only after the audited run ends. Native NVIDIA passed all 4096
samples, with maximum linear speed 2.35645 m/s and maximum edge-length ratio
1.01225. Subsequent world cases 98–104 also passed.

At the authored 0.125 ms timestep this baseline covers only 0.512 simulated seconds.
It does not replace the ten-minute stress, heavy-input recovery, device retry,
energy/work or real-time performance gates. Evidence:
`build/validation/gpu-tray-stability/`.


The NVIDIA WebGPU rerun passes the same 4096 samples: maximum speed 2.29379 m/s
and maximum edge-length ratio 1.01215. All 24 checks from cases 97–104 pass on
native NVIDIA and WebGPU. The browser audit records 9,918,351 dispatches and zero
runtime allocations, state/uniform uploads, readbacks or waits. An initial audit
caught the test metrics buffer being allocated after audit start; that allocation
now occurs in setup, and the unchanged zero-allocation gate passes.


## Repeated-push stability fixture

World case 105 extends the same per-interval stability monitor with live support
impulses, using the interactive tray's first support and local centre. Pushes
alternate direction every 2000 intervals (0.25 seconds):

| Variant | Intervals | Simulated duration | Impulse magnitude |
| --- | ---: | ---: | ---: |
| Small | 4096 | 0.512 s | 0.15 N s (normal button) |
| Medium | 8192 | 1.024 s | 0.15 N s |
| Heavy | 16384 | 2.048 s | 0.75 N s (five times normal) |

Commands use the normal bounded GPU upload path. CPU and GPU must independently
accept every interval and remain in the existing envelope; the fixture does not
permit a safe pause in place of successful stepping. This remains shorter than
the planned ten-minute stress gate. Execution evidence is recorded separately in
`build/validation/gpu-tray-push-stability/` when each backend run completes.


Native NVIDIA results: normal-strength variants accept all 4096/8192 intervals,
with peak speeds 2.30011/2.39645 m/s and peak edge ratio 1.01125. The heavy variant
fails the accepted-clock monitor. Its bounded-state monitors remain clear (peak
speed 2.97523 m/s, edge ratio 1.01441), but at least one interval is rejected and
later submitted intervals cannot advance. The CPU oracle independently accepts
all 16384 heavy intervals within the same envelope. The heavy GPU test remains
failing and is a recovery regression, not an expected-failure success.

`FIDGETS_WORLD_FIRST_OPERATION` selects the initial variant (0/1/2) on native and
browser fixtures, alongside `FIDGETS_WORLD_FIRST_CASE`, allowing the heavy failure
to be replayed without rerunning the shorter variants. All remaining variants
and subsequent cases still run normally.


NVIDIA WebGPU completes the heavy variant: 16384 accepted intervals, peak speed
3.41514 m/s and peak edge ratio 1.01449. Its audit records 31,801,396 dispatches,
16,128 bytes of command uniforms over nine pushes, and zero runtime allocations,
state uploads, readbacks or waits. This does not resolve the native GL failure;
the backend-dependent rejection remains open. The same immutable scene, timestep
and command sequence were used for both backends.


The isolated native heavy rerun reproduces rejection after 5962 accepted intervals
(0.74525 simulated seconds), with common error `8388608`. That bit covers granular
stability/travel/overlap checks; this result alone does not identify which local
check fired. It fails before the fourth scheduled push at interval 6000. The last
accepted state remains within the monitored motion/deformation bounds, but the
world cannot resume advancing. The [resident first-failure trace](gpu-first-fault.md) now identifies stage 4,
coupled rigid/elastic preparation: the elastic load stability criterion requests
a smaller common timestep. Resident retries are now implemented and the stress
fixture permits one halving. The native recovery rerun passed all 16384 intervals
(2.048 simulated seconds), with the same first guard at interval 5962, maximum
linear speed 3.50779 m/s and maximum mesh edge ratio 1.01441. The matching WebGPU retry stress passed all 16384 intervals with maximum speed
3.415138 m/s and edge ratio 1.0144926. Its 102,285,364-dispatch audit had no runtime
allocations, simulation-state uploads, readbacks or waits. This remains 2.048
simulated seconds, not the plan's ten-minute acceptance. The original fixed-step
failure remains diagnostic evidence.
