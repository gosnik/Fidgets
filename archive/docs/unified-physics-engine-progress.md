# Unified physics engine implementation progress

## Out-of-tray drag response — 2026-09-17

Material pointer limiting now preserves one translation for the retained patch
instead of squeezing individual targets against the grid edge. Its bounds are
stored with the patch. The clamped anchor is written back to trial pointer state,
preventing the hidden speed-limited target from continuing outside the material
domain and delaying response when the mouse returns. All state stays on-device
and participates in the existing commit/rollback path.

The regression's bounded-anchor assertion failed before the stored-target fix.
Horizontal/vertical outside-and-back pulls now pass, including prompt return,
release, re-grab and settling. The long vertical run accepted 20,270 intervals
(76.0125 simulated seconds). Native 15 and WebGPU 18 affected world operations
passed, with zero residency-audit violations. Evidence:
`build/validation/outside-tray-drag/`.
The ordinary 600-frame WebGPU benchmark passed at 1.0442× real time
(17.50875 simulated seconds / 16.7669 completed wall seconds on RTX 5080).

## Material dish sizing correction — 2026-09-17

The GPU dish now starts with a 0.48 × 0.48 × 0.24 m slab, replacing the tiny
0.12 m sample. Forty-eight points sample the same enlarged rest volume at
unchanged density 100. A 13³ grid with 0.10 m cells reduces grid work; origin
(−0.60, 9.40, −0.1401) retains a supported floor plane. The profile uses a
3.75 ms timestep, three material iterations and material modulus scale 16.
The CPU/WebGL2 reference recipe is unchanged.

All 13 stations, three material drags, controls and 600 endurance frames passed
(58.11 simulated seconds). The larger, stiffer material also passed the full
sequence at 3.5 ms over 127.708 simulated seconds. Runtime state upload,
allocation, map, readback and wait audits were zero. Native, WebGPU and WebGL2
builds passed. The browser regression now checks material volume and density
and captures the dish after the interaction audit.

The ordinary final WebGPU launch completed 25.3575 simulated seconds in 24.5743
completed wall seconds over 600 frames: **1.0319× real time**, passing the 1.0×
gate on RTX 5080. Mean frame interval was 40.87 ms (about 24.5 rendered FPS).
This supersedes the throughput claims for the previous smaller sample below.
A denser four-iteration trial cost too much; two-iteration or softer-material
trials failed settling checks. No rejection or height bounds were weakened.
Evidence: `build/validation/material-dish-size/`.

## Previous small-sample real-time profile — 2026-09-17

The ordinary scene-24 WebGPU launch passes the completed-work 1.0× gate:
57.495 simulated seconds in 57.2362 wall seconds (1.0045×), including final GPU
completion over 600 frames on the RTX 5080. Mean frame interval was 94.98 ms
(about 10.5 rendered FPS); performance headroom is narrow. An equivalent explicit
32-interval candidate measured 1.0200×. Production uses a 3 ms step, one rigid
iteration, two material iterations, grab stiffness 85 and a 32-interval frame
budget. Grain damping is halved and the initial drop reduced to 0.08 m to retain
stability at 3 ms. Rejection and rollback gates remain intact.

All 13 station drags, three material drags and 600 endurance frames passed with
the final physics settings and a 24-interval cap: 52,809 accepted intervals
(158.427 simulated seconds). The final 32-interval cap separately passed repeated
grain/material dragging and 600 endurance frames (49.845 simulated seconds).
The earlier 2.5 ms measurements are superseded.

Implemented one-workgroup broadphase for <=256 proxies with exact Morton pair
order, fused capacity-specialized sort/scan validation and publication, and
one-workgroup rigid color sweeps with shared poses and occupied-color bounds.
Large-workload and restricted-traversal fallbacks retain existing algorithms.
Benchmark defaults now derive from the production profile. Compute-pass batching
remains enabled; `batch=2` is an optional interval-only diagnostic mode.

The final interaction audit exposed an intermittent material grab rejection:
independently computed world-distance weights could apply impulse to zero-mass
grid nodes. Material grabs now share the transfer stencil and weight arithmetic.
WebGPU fixture 147 reproduces the old failure and passes with the correction.
Targets keep a larger grid-edge margin, and the dish focus view is steeper.
The coarse grid places its support plane just inside the floor’s half-cell
contact margin (vertical origin −0.1601), and the floor footprint covers the
grid beneath the walls. A 600-frame corner-release test passed 17,551 accepted
intervals with material heights 0.10066–0.18887 m.

Native GL follow-up: the new single-point drag fixture also exposed missing grab
motion with both old and corrected shaders. Browser fixture 147 is currently
WebGPU-only; the native fixture count remains 147. Existing native suites pass,
but they do not establish native single-point material-grab parity. The native
failure evidence is retained with this validation batch.

Current optimized-kernel validation passed 2,136 native and 1,243 WebGPU
operations across primitives, broadphase, rigid solve, coupled rigid/grain solve
and combined-world fixtures. Execution audits reported zero state uploads,
allocations, readbacks and waits. Generated shader/header consistency and the
WebGL2 build passed. Evidence: `build/validation/gpu-sandbox-realtime/stable-interaction/`.

## Sustained interaction correction — 2026-09-17

The earlier 1.0596× profile below is superseded: selection-only interaction tests
missed freezes during longer drags. GPU travel checks now use conservative
spatial reach, matching the CPU approach, rather than restricting remote toys
and hidden grab anchors by grain size. Near-grain and nonfinite checks remain.
The default is now 2 ms, two rigid iterations and one material iteration. A
300-frame completed-work benchmark measured 0.4994× on the RTX 5080; real-time
performance is still open. Browser tests now assert actual object displacement
through sustained drags rather than selection alone.

## Earlier real-time GPU sandbox profile — 2026-09-17 (superseded)

The ordinary scene-24 WebGPU launch now meets the completed-work target on the
RTX 5080: **11.364 simulated seconds in 10.7251 seconds of wall time (1.0596×)**,
including the final GPU drain over 600 measured frames. The explicit 1.0× gate
passed. All 13 default-launch station interactions and a further 180-frame
post-interaction run passed, with finite bounded body/grain/material heights and
zero runtime state uploads, allocations, maps, readbacks or waits.

`PlaygroundGpuProfile` centralizes the validated settings: 6 ms, four rigid and
two material iterations, eight intervals/frame, larger grains, a coarser/stiffer
material grid, padded dish solids and grab stiffness 100. No retry halvings are
used by this profile; acceptance and rollback checks remain active. All 225
bodies, 24 grains, 27 material points and 13 stations remain. CPU/WebGL2 retains
its original reference recipe. The GPU endurance fixture now exercises the
actual production profile. Native and WebGPU each passed 27 world operations
and all 137 material fixtures. Native, WebGPU and WebGL2 builds passed, and both
changed shader headers reproduced exactly from source.

Material contact sorting and endpoint degrees are prepared once per solve,
with the stable permutation/FP32 reduction and all numerical gates retained.
Fixed supports no longer receive unnecessary degree-based under-relaxation;
kinematic and dynamic bodies retain their existing weighting. This distinction
passed the sustained driven-press suite, unlike the earlier broader experiment.
The original-settings dispatch count fell from 6,480 to 6,288 per frame before
applying the profile; most of the real-time gain comes from stable timestep and
detail tuning, not dispatch reuse alone.

The [Box3D review](box3d-optimization-reference.md) records the pinned source and
applicable preparation, occupied-color and sleeping-island patterns. No Box3D
code was copied. Reproduction details and the visible profile changes are in the
[playground guide](physics-playground.md). Evidence is under
`build/validation/gpu-contact-reuse/`.

## Compute pass batching — 2026-09-17

Resident world stages and all intervals submitted by a frame now share a compute
pass using nested `ComputeBatch` scopes. Dispatch order, physics settings, retry
checkpoints and acceptance gates are preserved. Standalone stages retain their
original pass boundaries; `batch=0` permits an explicit benchmark comparison.

A 30-frame A/B measurement reduced physical compute passes from 1,906 to five
per frame and mean CPU callback time from 6.27 to 3.68 ms. GPU-completed throughput
was 0.0763× unbatched and 0.0781× batched, so the real-time target remains unmet.
Larger-timestep/detail trials rejected steps. A contact-relaxation experiment
also failed a sustained press test and was reverted; physics defaults remain
unchanged. See [compute batching](gpu-compute-batching.md) for details and evidence.

Native and WebGPU world fixtures passed all 27 operations from cases 138–146,
including combined-sandbox endurance. All 13 browser stations passed interaction,
pause, rebuild and resume checks, with zero runtime simulation-state uploads,
allocations, maps, readbacks or waits. Native, WebGPU and WebGL2 builds passed.
All 137 native MPM fixtures also passed, including sustained press/retraction,
material/grain coupling and retry/rollback cases.

## Real-time performance work — 2026-09-17

The performance target is **at least 1.0 simulated second per wall second**,
including completion of queued GPU work. It remains unmet: the final 30-frame
run accepted 60 ms in 841.8 ms, **0.0713× real time**. A repeat with the explicit
1.0× threshold measured **0.0751×** and correctly failed the performance gate.
No timestep, iteration,
material or retry defaults were changed. Rendering FPS is not the acceptance
criterion.

Retained changes:

- Increased the WebGPU bind-group cache from 1,024 to 32,768 entries. The solver
  was repeatedly recreating bindings after cache collisions. Together with the
  dispatch reductions, mean CPU callback time fell from 12.35 to 4.91 ms in the
  recorded runs; whole-simulation throughput remains GPU-limited.
- Reduced segmented reductions through capacity 16,384 to three dispatches,
  preserving the FP32 tree and whole-batch overflow gate. A timestamp sample
  decreased from about 3.98 to 1.84 ms for this stage.
- Colored graphs through capacity 256 in shared memory, preserving exact
  deterministic assignment rounds. The sandbox uses one coloring dispatch in
  place of 64. Total dispatches per frame fell from 7,548 to 6,480.

Experiments that were removed: spreading color proposals across workgroups did
not improve throughput; a persistent rigid batch exceeded the current shader
translator's supported synchronization/translation paths; indirect GPU retry
dispatches incurred severe WebGPU overhead. Removing retries rejected grain
steps, and lowering rigid/material iterations also produced rejected states.
These are not acceptable ways to meet the target.

The timing probe counts bind-group creations and supports
`FIDGETS_BENCH_MIN_RATE=1`; it writes its report before failing an unmet target.
For isolated experiments, `?scene=24&benchmark=1` accepts `iterations`,
`material_iterations`, `retries`, `budget`, and `timestep_us`. Normal launches
retain their existing settings. Supply the matching timestep in
`FIDGETS_BENCH_TIMESTEP` when using the timing script; the probe rejects a
mismatch with the running scene settings. Benchmark overrides are
experimental, and a fast run with rejected physics is a failure.

Correctness coverage now includes 306 reduction operations and 105 graph
scheduling operations per backend, with exact dispatch checks, independent
numeric/coloring references, invalid input, budget failures, output reuse and
fast-path/fallback boundaries. All 27 coupled-world operations passed on each backend, including rollback
and 1,000-interval endurance. All 13 browser stations and Nudge/pause/rebuild/resume
passed with zero runtime allocations, state uploads, readbacks, maps or waits.
All 137 native MPM cases also pass, including 2,000-interval endurance and
retry/rollback coverage. Native, WebGPU and WebGL2 builds pass. Validation is recorded under `build/validation/gpu-sandbox-realtime/`.

The main remaining cost is the many serial rigid/color/constraint dispatches.
Reaching real time needs a substantially coarser GPU execution schedule while
retaining cross-material stability and rollback, followed by longer stability
and interaction runs at >=1.0×. Small cache and local-kernel changes alone have
not achieved that target.

## GPU reduction gather fusion — 2026-09-17

Segmented reduction now gathers indexed contributions directly into the leaf
scan's shared memory. Leaf and parent scans share the same function, preserving
the 128-lane addition tree, finite-range checks, error propagation and all-or-none
publication. This removes one dispatch and two temporary buffers per reduction;
at capacity 65,537, retained storage falls from 6,334,064 to 4,236,880 bytes and
execution from 12 to 11 dispatches. No physics or frame-budget settings changed.

The combined sandbox now submits 7548 dispatches per frame (previously 7,686).
A 30-frame run accepted 60 ms in 918.6 ms,
**6.53% of real time**, with mean frame spacing
27.38 ms. These timings do not establish a significant throughput
improvement; a fresh baseline run also slowed to 6.44%, compared with 7.10%
earlier. A repeat fused run measured 6.51%. Real-time simulation remains
unfinished. A separate vector-math
experiment showed no useful gain and was removed.

All 102 reduction operations and 27 combined-world operations passed on native
GPU and WebGPU, including overflow/cancellation, poisoned inactive inputs,
reused outputs, rollback and endurance. Browser reduction checks assert the exact
fused dispatch count and zero runtime allocations, uploads, maps, readbacks and
waits. All 13 sandbox stations and Nudge/pause/rebuild/resume controls passed.
Native, WebGPU and WebGL2 builds succeeded; the shader header reproduces across
all four compiled backends. Evidence: `build/validation/gpu-sandbox-reduction/`.

## GPU tiled graph sorting and frame budget — 2026-09-17

Primitive sorts through capacity 8,192 now sort 2,048-record tiles and merge
adjacent runs in at most two dispatches. Binary-search destinations use lower
bounds for the left run and upper bounds for the right, preserving duplicate-key
order across tiles. Existing retained output buffers are reused; larger lists
keep radix sorting. No physics equations or acceptance policy changed.

With one interval per frame, dispatches fell from 4,988 to 3,851 and mean host
callback cost from 8.05 to 6.60 ms. Throughput reached 5.82% of real time. The
sandbox now submits up to two intervals per frame: a clean 30-frame measurement
accepted 60 ms in 845.1 ms, **7.10% of real time**, about 33% above the previous
live default. Mean frame spacing is 25.32 ms (about 39 FPS), a rendering/simulation
tradeoff. Timestep, solver iterations and retry policy remain unchanged. The
real-time performance objective is still open.

Validation passed: 1,665 native and 769 WebGPU primitive operations; 27 combined
world operations on each backend including 1,000 intervals; all 137 native MPM
cases; and all 13 browser stations, Nudge, pause, rebuild and resume. The browser
also checks exact bounded sort-dispatch counts and zero execution-time state
allocation/upload/readback/wait activity. The shader header reproduces for all
four backends, and native, WebGPU and WebGL2 builds succeeded. GPU stress runs
were sequential. Evidence: `build/validation/gpu-sandbox-sorting/`.

## GPU matrix code-generation optimization — 2026-09-17

The fused rigid shader now expands fixed-size integer loops in its joint,
contact and primal equations. This exposes constant matrix indices to the GPU
compiler while preserving arithmetic order and conditional scope. Runtime-sized
adjacency loops remain unchanged. Independent compiled generator checks cover
conditional, nested, reversed, unsigned and runtime-bound loops.

A clean RTX 5080 WebGPU run completed 30 accepted 1 ms intervals in **563.9 ms**,
including queue drain, versus 967.5 ms before this change: about **72% higher
throughput**. Mean frame spacing was 16.70 ms, callback cost 8.05 ms and dispatch
count stayed at 4,988 per frame. The simulation rate is **5.32% of real time**;
the performance objective remains open. A two-interval budget barely improved
throughput and degraded frame spacing, so budget 1 remains in use.

All 69 rigid and 27 world operations passed on native GPU and WebGPU, including
1,000 sandbox intervals and exact rollback. All 137 native MPM cases passed,
including 2,000 material intervals. The 13-station interaction/residency audit,
generator semantic checks, shader reproduction and all three builds passed.
Heavy GPU stress checks were verified in isolation after a parallel run lost its
WebGPU device. Evidence: `build/validation/gpu-sandbox-matrix/`.

The timing harness now records workspace capacities and optional GPU compute-pass
timestamps, resolved only while frame submission is held. This identifies actual
GPU cost in addition to host dispatch counts.

## Combined sandbox GPU submission optimization — 2026-09-17

Fused joint/contact assembly and primal solves for rigid capacities through 256;
retained ordinary kernels for larger worlds and external elastic forces. Small
error reductions now publish directly, and workgroup sort/scan paths cover up to
2,048 records with stable ordering and checked overflow. Shader generation reuses
the canonical AVBD numerical functions. Native setup refreshes GL bindings after
reallocation, fixing the material rebuild regression.

A clean RTX 5080 WebGPU run reduced dispatches from 18,680 to 4,988 per frame and
host callback cost from 15.6 to 6.74 ms. Thirty accepted 1 ms intervals completed
in 967.5 ms, including queue drain, versus 1,362.4 ms previously: about 41% more
throughput. **3.10% of real time remains too slow**; this is an improvement, not
completion of the performance objective. Physics settings were unchanged.

Native/WebGPU parity and rollback checks passed, including the fused capacity
boundary and larger fallback, full sandbox 1,000-interval run, all 137 native MPM
cases and the 13-station browser interaction/residency audit. See
[the playground guide](physics-playground.md) and
`build/validation/gpu-sandbox-performance/` for detailed counts and evidence.

## Combined sandbox GPU integration — 2026-09-16

The default scene now uses resident GPU physics on compute-capable backends.
Completed distance springs, fixed-base mounted springs, retained gears, shared
rigid/DEM/MPM contact composition, rigid/grain/material picking, retained material
grab patches, Nudge commands and device rendering of the entire authored scene.
WebGL2 retains the CPU implementation. Scene format 8 preserves the added laws.

World fixtures 138–146 cover parity, longer full-scene runs, material dragging,
anchored-joint release and exact full-world checkpoint restoration. The browser
interaction test uses real rays across all 13 stations and reads GPU state only
outside held frame callbacks. See `physics-playground.md` and
`build/validation/gpu-sandbox/` for evidence and performance limits. The default
GPU scheduler remains below real time; the broader engine plan is not declared
complete by this integration.

Earlier entries below are historical and may describe the pre-integration route.

This tracks implementation of [the full plan](unified-physics-engine-plan.md).
**User priority (2026-09-13): stability over accurate physics.** The full plan
remains in scope; predictable, bounded interaction and recovery take precedence
over exact trajectories. See the plan for the revised acceptance policy.

The complete objective remains open. The shared world integrates rigid bodies,
XPBD meshes and CPU grains with tested two-way contact. The resident GPU world integrates rigid, elastic and granular state with two-way
loads and common proposal validation. The broader acceptance scenes, recovery,
MPM and remaining material pairs are unfinished.

## Milestone status

### Interactive playground and measured CPU speed improvement (2026-09-13)

Added direct ray-intersection dragging of bodies, grains and material patches,
plus empty-space orbiting. Per the user’s clarification, visible grab rings and
explicit selection overrides were removed. Material input is applied through the
shared MPM grid with bounded forces. CPU/browser coverage exercises actual
geometry picking, and material focus uses an overhead view of the dish.

Profiling led to conservative distant-boundary rejection and a lower-damping DEM
calibration with unchanged stiffness/acceptance guards. The native 1,000-interval
benchmark improved from 3,887 to 1,291 ms. Swept reachability now prevents remote CPU mechanisms from spuriously tripping
grain travel limits; nearby and newly crossing motions remain guarded and tested.
The GPU boundary guard remains more restrictive. The host budget is now at most 16 steps
and 12 ms per frame, with an achieved-speed readout. Actual WebGPU browser physics
ran about 52% real time here; full GPU playground integration is still required.
A high-performance adapter preference also fixes a false WebGL2 fallback on this
hybrid desktop. Details and limits: `physics-playground.md`.

### Shared material/grain GPU retries (2026-09-13)

Added whole-interval restart/subdivision with resident root/attempt checkpoints,
common material/grain timesteps and one accepted outer clock. New cases 130–136
passed native GPU and WebGPU, including a loaded case that rejects after earlier
subdivisions accepted. The browser audit recorded 35,704 dispatches with no
runtime allocations or CPU state transfers. World-level multi-family scheduling,
commands, interval-integrated reactions and GPU playground integration remain
open. Contract: `gpu-mpm-grain-step.md`.


### Resident material/grain checkpoint composition (2026-09-13)

Added an accepted-state checkpoint contract for the shared MPM/DEM component,
including particle/grain motion, gates/settings, published material reactions and
complete DEM friction history. Fixed existing world checkpoints to also restore
the persistent sorted history lookup for all three DEM contact families.

New native/WebGPU cases create an additional contact before a late failure, then
verify exact rollback and deterministic replay, including nonzero accepted
friction and reactions. Existing world recovery cases 116–120 pass all 15
operations on both backends. The two new browser fixtures perform 3,028 dispatches
without runtime allocation, upload, copy, map or wait. This is the rollback
foundation; shared material/grain timestep subdivision and playground GPU
integration remain open. Contract: `gpu-mpm-grain-step.md`. Evidence:
`build/validation/gpu-mpm-grain-checkpoint/`.


### Shared resident material/grain interval (2026-09-13)

Added an MPM/DEM interval with private grain motion, common gravity/damping,
material contact, DEM force/drift and proposed-overlap validation, followed by
one shared publication gate. Commit refreshes the DEM gate to include later
errors from other participants. Native/WebGPU fixtures verify CPU contact-oracle
agreement, momentum, single gravity/damping application, rejected state bits,
DEM repulsion alongside material contact, late proposed overlap, a later external
error and 1,000 repeated translation intervals.

All 128 native/WebGPU MPM fixtures passed. WebGPU recorded 12,741,236 dispatches
with zero runtime allocations/uploads/copies/maps/waits; the repeated fixture used
418,000 dispatches. All application/fixture builds and shader reproduction passed.
The contact-first partition differs from the CPU world's force-first ordering.
Shared timestep retries/history rollback, rigid/material/grain world integration,
stronger loaded-contact studies and GPU playground wiring remain unfinished.
The default playground continues to run CPU physics. See
[shared interval contract and evidence](gpu-mpm-grain-step.md).

### Resident DEM boundary bridge for MPM contact (2026-09-13)

Added a GPU bridge from authoritative grain buffers to temporary MPM contact
views, with staged velocity/spin scatter and common-gate publication. Inactive
slots and mass/inertia bits are preserved. It validates resolved radius, spherical
inertia, rotation, identity, prefix and finite returned motion. Existing contact
solving transfers material/grid impulses to grains without host observation.

The full 116-case native/WebGPU MPM suites passed; after the final minimum-radius
check, all nine bridge cases passed again on both backends. WebGPU audits recorded
12,318,747 dispatches for the full run and 2,745 for the final subset, with zero
runtime allocations/uploads/copies/maps/waits. All application/fixture builds and
shader reproduction passed. This is not yet a DEM/material world interval: gravity,
DEM force integration, proposed geometry validation, common retries and mixed
rigid/grain scheduling remain to be wired. The playground still uses CPU physics.
See [bridge contract and evidence](gpu-mpm-grain-bridge.md).

### Primary shared physics playground (2026-09-13)

Added default scene 24 with all 13 fidget concepts on one table and one CPU world.
Mechanical builders retain their joints/springs and translate world anchors with
station bodies. DEM grains and an MPM dish use the same clock and collision world.
Focus controls, bounded shared-world body/grain grabbing and a combined Nudge make
it the working scene. Existing scenes 0–23 remain in an archive section and keep
their IDs and regression coverage.

The initial grain landing exceeded the unchanged overlap bound; contact stiffness
and damping were calibrated to the grain mass/drop height. A subsequent 10,000
interval run passed shared-clock, family-presence, bounded-height and rebuild
checks. All 21 CPU CTests, application builds and WebGPU/WebGL2 interaction/rendering
checks passed, including the default route and archived press URL. The scene explicitly runs CPU physics, including AVBD spring elastic structures;
GPU combined-family support, XPBD/material contact, continuous CPU material skin
and the full gear-driven acceptance arrangement remain required. It does not
complete the engine plan. See [playground guide](physics-playground.md).

### CPU resolved DEM–MPM boundary exchange (2026-09-13)

The CPU world now supports material/grain contact for radii at least the MPM grid
spacing. It discovers occupied-grid/sphere contacts and exchanges conservative
linear/angular impulses using authoritative grain state, with shared transaction
rollback, filters, contact removal and interaction grouping. Small unresolved
grains and XPBD–MPM remain rejected. All 20 CPU CTests passed; additional final
MPM checks verified frictional spin, common free fall and deep-embedding rejection.
All application targets built. GPU MPM/grain worlds remain explicitly unsupported;
long-run exclusion and the full coupling matrix remain unfinished.
See [CPU contract and evidence](cpu-mpm-grain-contact.md).

The user's next priority is one combined physics playground as the primary work
and test scene, retaining the existing fidgets in a legacy/archive catalogue.
This is recorded in the plan and remains to be implemented after this round.

### Visible resident mechanism connector (2026-09-13)

Added a renderer connector between two body centres, using the existing textured
rod component. The GPU vertex shader reads accepted/previous poses directly and
constructs the rod frame and length; only body indices, width and interpolation
are sent as render uniforms. Scene 23 displays the connection from the prescribed
driver to the dynamic platen, with the same component on CPU/WebGL2. This adds
no physical constraint or host state observation. WebGPU scenes 17/23 and WebGL2
scene 23 passed interaction/rendering checks; both press screenshots were reviewed.
All application builds and shader-header reproduction passed. Mechanical load
reporting, gear actuation, cross-material coupling and full acceptance remain open.
See [interactive press display](interactive-material-press.md).

### Interactive joint-driven material press (2026-09-13)

Scene 23 now uses the validated dynamic platen and prescribed driver connected
by an AVBD joint. WebGPU completed 5,936 accepted intervals, returned both bodies
home and recovered material volume within 0.02% of reference, with a valid resident
surface. The browser regression now asserts the distinct driver and bounded joint
separation. WebGPU and WebGL2 interaction/pause/rebuild checks and all application
builds passed. The app introduces no host physics readback. The visible connecting
linkage, load display, gear actuation, combined scene and practical frame-time
requirements remain unfinished. See [interactive material press](interactive-material-press.md).

### Sustained material load through an AVBD joint (2026-09-13)

Added a dynamic-platen press driven through a finite-stiffness AVBD joint, with
an unloaded control that follows the same schedule. CPU and both GPU backends
accepted all 3,250 intervals, bounded joint separation and material motion, and
returned the platen home with recovered material volume. Loaded compression/hold
joint impulse estimates exceeded the unloaded control; GPU dynamic contact was
correctly excluded from prescribed-boundary work. The fixture records post-step
force estimates, not exact actuator work.

The CPU MPM suite and all 108 native/WebGPU MPM fixtures passed. WebGPU recorded
12,316,307 dispatches with zero audited runtime allocations/uploads/copies/maps/
waits. All three application and fixture builds and shader reproduction passed.
Interactive scene 23 retains its direct prescribed platen. Gear/lever actuation,
all material-pair coupling, heavy endurance and practical real-time performance
remain open; this benchmark does not complete P5/P6 or the full engine objective.
See [mechanism benchmark and evidence](gpu-mpm-mechanism-press.md).

### Playable material press and unavailable-WebGPU startup (2026-09-13)

Added scene 23 to the application selector, URL and native entry points. The
validated authored press cycle runs with pause, rebuild/replay and orbit controls;
its GPU surface uses an explicit bounded visual grid while physics keeps the full
domain. WebGPU completed the visible cycle, reaching 5,920 accepted intervals,
recovered volume and a valid surface, then passed pause/rebuild checks. WebGL2
rendering/interaction and native 120-frame auditing passed; native recorded zero
runtime allocations and state uploads. Freehand/live platen controls remain open.
See [interactive press](interactive-material-press.md).

A reported scene-22 abort was traced in the user's Chrome tab to an unavailable
WebGPU adapter during backend startup. The configured web shell now checks before
loading native code and automatically opens the same scene in WebGL2 if the API
is missing, returns no adapter or rejects. All three injected failures passed
render/rebuild checks; supported WebGPU scenes still passed. The user's tab was
visibly restored to working scene 22 in WebGL2. This handles unavailable startup;
it does not enable an adapter in that browser or implement device-loss recovery.
See [startup diagnosis and fallback](webgpu-startup-fallback.md).

### Clock-scheduled prescribed motion and GPU recovery (2026-09-13)

Added linear/angular velocity replacements for kinematic bodies, a transactional
CPU queue and format-7 scene serialization with versions 1–6 still accepted. GPU
setup merges the new commands into the existing resident schedule; execution uses
the accepted clock and first-substep retry gate without runtime uploads or new
simulation dispatches. A shared press cycle compresses, holds, retracts and stops,
then allows one second of material recovery. Every one of its 3,250 GPU intervals
passed bounds, pose, volume and work/reaction checks; recovered volume was within
0.03% of reference. CPU command rollback/order/validation/serialization and the same
cycle passed. GPU rejection and subdivision cases preserve or apply scheduled
linear/angular motion as required. All 20 CPU CTests, 106 native/WebGPU MPM fixtures
and 39 native/WebGPU rigid-world case/operation pairs passed. The MPM browser audit
recorded 8,988,307 dispatches and zero runtime allocations/uploads/copies/maps/waits.
An initial full-run shader-pool failure was fixed by releasing completed surface
test pipelines before retry-world setup, with limits and numerical gates unchanged.
All three application/fixture targets built and the world shader header reproduced.
Interactive press controls, live GPU velocity commands, repeated heavy-use cycles
and mechanism-driven acceptance remain open.
See [schedule semantics, cycle and evidence](gpu-kinematic-schedule.md).

### Shared CPU/GPU driven press benchmark (2026-09-13)

Extracted a common stationary/driven press recipe and exercised 1,000 accepted
1 ms intervals on CPU, native GPU and WebGPU. A fixture-only GPU shader records
every step's clock, finite state, mass/reference-volume preservation, bounds, J,
speed, material volume, platen pose and material reaction/work without readback
during stepping. Both GPU controls passed: driven volume fell about 2.1%, positive
reaction/work balanced, minimum J remained 0.9655 and maximum speed 0.1014. The CPU
compression/release checks also passed using the same recipe. All 103 native and
WebGPU MPM fixtures passed; browser auditing recorded 7,372,335 dispatches and zero
runtime allocations, uploads, copies, maps or waits. All three application/fixture
targets built and the diagnostic shader header reproduced. This is a one-second
benchmark with a prescribed platen; GPU release/recovery, safe stop/retraction,
interactive press controls and mechanism-driven acceptance remain open.
See [press recipe, bounds and evidence](gpu-mpm-press-benchmark.md).

### Accepted GPU material boundary reactions (2026-09-13)

Added resident per-body totals for material contact impulse, angular impulse,
dissipation and prescribed-motion work across every contact iteration. Publication
shares the physics acceptance gate; rejected solves retain the previous accepted
load, accepted equilibrium solves clear it, and world checkpoints include it.
The output describes the last accepted contact solve, not a full outer interval
aggregated across retry subdivisions. Dynamic momentum-change checks and three
new driven-boundary cases verify reaction, work/energy, rejection preservation,
clearing and off-centre torque. All 101 native/WebGPU MPM fixtures passed, with
6,380,335 browser dispatches and zero audited runtime allocations, uploads, copies,
maps or waits. All three application/fixture targets built; native scene-22 render
auditing also found zero state uploads or runtime allocations. A sustained driven
press, material leakage/volume benchmarks and broader P5 acceptance remain open.
See [reaction contract and evidence](gpu-mpm-boundary-reactions.md).

### Resident material transparency (2026-09-13)

Added GPU accumulation and compositing for scene 22's generated material surface,
with opaque-depth occlusion and a paused-safe Translucent toggle. Shared MRT blend
states support native OpenGL as well as WebGPU. The dedicated browser fixture
passed draw-order permutation, foreground occlusion with a depth-disabled control,
empty-state comparison, state restoration, display toggles and resize. Its initial
failure found the display checkbox disabled during pause; the UI was fixed and
that evidence retained. Native 120-frame auditing recorded zero runtime resource
allocations and zero simulation-state or compute-uniform uploads. WebGL2 fallback
interaction/rebuild passed, all application targets built, and both shader headers
reproduced. The 60-frame probe averaged 17.35 ms between frames and 0.107 simulated
seconds per wall second. Transparency is approximate, with no refraction; general
transparent object mixing, CPU continuous rendering, throughput and broader engine
acceptance remain open. See [contract and evidence](gpu-mpm-transparency.md).

### Closed curved surfaces and direct GPU mesh rendering (2026-09-13)

Connected accepted particles through field generation and mesh extraction to a
direct storage-buffer draw in scene 22. The GPU view now shows an opaque glossy
continuous material surface; WebGL2 retains the CPU particle view. Surface data
and active triangle counts remain resident. Closed spherical tests exposed
inconsistent endpoint rounding across shared edges; ordering interpolation by
global grid-node IDs fixed it without relaxing the closed-edge check.
All 98 native/WebGPU MPM fixtures passed. The browser suite recorded 6,310,572
dispatches and zero runtime allocations, uploaded bytes, copies, maps or waits.
Native render auditing found zero state uploads and runtime allocations over 120
frames. Browser image checks verify rejection visibility, empty-state clearing,
pause, interaction and rebuild. All application/fixture targets built and shader
headers reproduced. The 60-frame surface probe accepted 120 intervals with mean
frame spacing 17.41 ms and 0.107 simulated seconds per wall second; it is not a
real-time result. WebGL2 interaction/rebuild also passed with its particle view.
See [curved display and evidence](gpu-mpm-curved-display.md).
Transparency was added in the subsequent stage above. Wider topology/curved cases, CPU continuous rendering,
practical performance and the remaining engine milestones remain open.

### GPU triangle extraction, normals and stable compaction (2026-09-13)

Added consistent six-tetrahedron cell extraction from the resident material
field, outward winding and unit normals, local-error merging, stable active
triangle compaction and a zeroed unused vertex tail. Capacity/counts stay on GPU;
invalid input suppresses the whole render mesh without modifying physical state.
Seven fixtures check axial/diagonal cut area, exact-isovalue cases, normal
fallback, shared-edge incidence, empty input and error clearing. All 95 native
GPU/WebGPU fixtures passed. The browser audit recorded 6,310,476 dispatches and
zero runtime allocations, uploaded bytes, copies, maps or waits. All three
fixture targets built and both shader headers reproduced. See
[mesh contract and evidence](gpu-mpm-surface-mesh.md).
Curved particle-field integration, continuous rendering and transparency remain
unfinished. These planar tests do not complete P5 or establish broader endurance
or performance; the full engine goal and earlier backend anomalies remain open.

### GPU volume field and gradients for material surfaces (2026-09-13)

Added a render-only compact-support field from accepted MPM particle volumes,
with analytic gradients for subsequent surface normals. Three GPU stages build
and validate the field without runtime transfers or allocations. Empty material
and invalid input clear the whole field; a prior physics rejection retains the
accepted source particles for rendering. The exhaustive gather has explicit
capacity/work bounds and setup-owned storage.
Six fixtures compare density to a double CPU calculation and gradients to finite
differences, including overlapping particles, empty/rejected state, overflow and
NaN input. All 88 native/WebGPU MPM fixtures passed. The browser audit recorded
6,310,350 dispatches and zero runtime allocations, uploaded bytes, copies, maps
or waits. All three fixture targets built and the generated header reproduced.
See [field contract and evidence](gpu-mpm-surface-field.md).
Triangle extraction, active compaction, continuous rendering and transparency
preparation remain open; this does not yet change the playable particle view.
The full engine goal and earlier unresolved backend anomalies remain active.

### Two-second GPU material scene with repeated impulses (2026-09-13)

Added the authored material spring-plate replay: 2,000 intervals, two scheduled
plate impulses, accepted-clock and finite/bounded state checks, exact particle
mass/reference-volume preservation and supported plate bounds. WebGPU passed
all 82 fixtures with 6,310,314 dispatches and zero runtime allocations, uploaded
bytes, copies, maps or waits. Native isolated, post-retry and full serial runs
passed; the first concurrent native run failed with a zero clock and remains an
unexplained diagnostic anomaly. Matching CPU replay and the full CPU MPM suite
passed. See [scope, commands and evidence](gpu-mpm-sustained-scene.md).
The two-second run does not satisfy the ten-minute heavy-use requirement.
Continuous surfaces, performance, remaining couplings and broader native
reliability remain open; no solver tolerance was loosened.

### Resident MPM particle display and material spring plate (2026-09-13)

Added scene 22 with the shared CPU/GPU recipe, rigid plate picking and impulses,
pause/rebuild, and textured particles rendered directly from resident MPM buffers.
The GPU draw masks unused capacity without downloading a particle count and keeps
accepted geometry visible after rejection. CPU material motion passed 2,000
intervals with two pushes; browser image checks cover active-prefix visibility
and rejection, plus both WebGPU/WebGL2 interaction and rebuild. Native rendering
has zero simulation-state uploads and runtime allocations in its 120-frame audit.
See [implementation, scope and evidence](gpu-mpm-display.md).
Continuous surface extraction and transparency, sustained GPU scene acceptance,
real-time performance and the remaining P5/P6–P9 work remain open.

### Authored GPU MPM world and resident retry (2026-09-13)

Integrated one MPM domain with the resident world's rigid trial state, contact
cache, joint history, checkpoint and common publication gate. Attempt settings
and previous-state handling remain on device. Added the MPM travel/step bound to
the default retry mask; invalid material state still rejects the interval.
All 81 native GPU/WebGPU MPM fixtures passed, including two-way momentum,
terminal rejection and recovery through two half steps with one outer clock
increment. The browser audit covered 62,314 dispatches with zero runtime
allocations, uploaded bytes, copies, maps or waits. Native application and all
three MPM test targets built. Six non-MPM WebGPU world smoke operations also
passed after moving the large fixture rejection probe off the WASM stack; the
initial shader-initialization abort is retained as diagnostic evidence.
See [contract and evidence](gpu-mpm-resident-world.md).
Rendering, sustained scene acceptance, multiple material domains and MPM with
elastic/granular participants remain unfinished. The coupled WebGPU x=256
regression remains open; this work does not establish broad stability or P5
completion.

### Active GPU joint under material loading (2026-09-13)

Added an unrestrained control, an established finite-stiffness joint to a fixed
anchor, and late material rejection. The joint restrains reaction-driven body
motion, carries finite load and updates accepted history; rejection preserves
particles, rigid state and seeded joint history exactly. All 77 native/WebGPU
fixtures passed; 56,468 audited dispatches used zero runtime allocations,
uploaded bytes, copies, maps or waits. All three test targets built. See
[active-joint scope and evidence](gpu-mpm-active-joint.md).
Fresh-joint convergence, broader mechanisms/contact chains, post-correction
contact quality, resident-world scheduling/retries and endurance remain
unfinished. The coupled WebGPU x=256 regression remains open.

### Synchronized GPU MPM/rigid gravity (2026-09-13)

Moved dynamic rigid gravity into private contact working state before evaluation,
matching material grid timing. AVBD uses resident zero-gravity settings afterward
to avoid double application. Shared freefall, fixed-boundary gravity and late
rejection tests pass. All 74 native/WebGPU fixtures passed; 54,989 audited
dispatches used zero runtime allocations, uploaded bytes, copies, maps or waits.
All three test targets built. See [gravity ordering and limits](gpu-mpm-shared-gravity.md).
Active mechanisms, contact quality after pose corrections, resident-world
scheduling/retries and endurance remain unfinished. The coupled WebGPU x=256
regression remains open.

### Reusable GPU MPM/AVBD interval stage (2026-09-13)

Added `MpmRigidStep` with setup-owned workspaces, prepare/merge/commit phases,
input/phase guards and GPU shared dt/acceleration validation. The reusable API
passes accepted, timestep-mismatch and late-material-rejection fixtures. All 71
native/WebGPU fixtures passed; 53,513 audited dispatches used zero runtime
allocations, uploaded bytes, copies, maps or waits. All three test targets built.
See [API, evidence and current limits](gpu-mpm-rigid-step.md).
Tests use zero gravity. Shared gravity must be synchronized before contact
solving without double application; this is the next open integration issue.
Resident-world scheduling, active mechanisms, retry/contact-quality/endurance
coverage and the coupled WebGPU x=256 regression remain unfinished.

### Shared GPU MPM and AVBD integration evidence (2026-09-13)

Composed full rigid solve stages with contact-adjusted private velocity storage
and MPM reconstruction under one common publication decision. Three new fixtures
check reaction-driven body displacement and rejection from either material or
rigid validation, preserving poses, velocities and particles. All 68 native and
WebGPU fixtures passed; 52,043 audited dispatches used zero runtime allocations,
uploaded bytes, copies, maps or waits. All three test targets built. See
[shared interval ordering and scope](gpu-mpm-avbd-interval.md).
New fixtures have no active joints or rigid contacts. Constrained-mechanism
coupling, the resident scene scheduler, common retries, travel/contact-quality
bounds and sustained scenes remain unfinished. The coupled WebGPU x=256
regression remains open.

### Contact-coupled GPU MPM particle reconstruction (2026-09-13)

Connected the private contact-solved grid to material reconstruction without
publication or host transfer. Four new pipeline fixtures compare static/dynamic
contact particle fields and rigid velocities with CPU reference iterations.
External rejection and a late particle reconstruction failure preserve both
participants. All 65 native/WebGPU fixtures passed; the audited 50,576 dispatches
used zero runtime allocations, uploaded bytes, copies, maps or waits. All three
test targets built. See [material/contact interval](gpu-mpm-material-contact.md).
AVBD pose and resident-world scheduling, travel/contact-quality bounds, retries
and scene endurance remain unfinished. The coupled WebGPU x=256 regression
remains open.

### Refreshed GPU MPM contact iterations (2026-09-13)

Composed the contact stages into a fixed-geometry velocity solver with private
resident working state, refreshed responses each iteration, sticky local energy
acceptance and explicit outer common-gate publication. Five new fixtures cover
one/eight iterations on shared contacts, external rejection, upstream errors and
deep embedding. All 61 native/WebGPU fixtures passed; the audited 49,336
dispatches used zero runtime allocations, uploaded bytes, copies, maps or waits.
All three test targets built. See [composed contact solver](gpu-mpm-contact-solve.md).
Full MPM/AVBD interval integration, travel/contact-quality bounds and scene
endurance remain unfinished. The coupled WebGPU x=256 regression remains open.

### Runtime GPU MPM contact energy acceptance (2026-09-13)

Moved the combined kinetic/work/dissipation-bound check onto the GPU trial path,
using actual proposed velocities and rotated inertia. Seven adversarial fixtures
verify energy rejection, valid dissipative/driven responses, invalid accounting
and unchanged rejected state through common publication. All 56 native/WebGPU
fixtures passed. The audited 48,121 dispatches used zero runtime allocations,
uploaded bytes, copies, maps or waits; all three test targets built. See
[runtime contact energy acceptance](gpu-mpm-contact-energy.md).
Travel/contact-quality validation, refreshed iterations and resident-world
integration remain unfinished. The coupled WebGPU x=256 regression remains open.

### GPU MPM contact common-gate publication (2026-09-13)

Added explicit error merge and common-gated grid/rigid velocity commit. Host
ordering guards reject premature or duplicate publication and changed sources.
All 49 native/WebGPU fixtures passed: accepted trials publish bit-exactly,
external errors reject nontrivial changes to both states, and local failures
propagate without corrupting common metadata. The audited 48,079 dispatches used
zero runtime allocations, uploaded bytes, copies, maps or waits. All three test
targets built. See [publication contract](gpu-mpm-contact-application.md).
This is the transaction mechanism only; runtime combined acceptance checks,
refreshed iterations and resident-world integration remain unfinished. The
coupled WebGPU x=256 regression remains open.

### GPU MPM contact trial velocity application (2026-09-13)

Added private grid/rigid velocity proposals from dense owner impulses, including
rotated inverse-inertia response and sticky GPU error reduction. Original state
remains untouched. All 49 native/WebGPU fixtures passed, including repeated
application and a rotated dynamic body with anisotropic inertia. The audited
48,045 dispatches used zero runtime allocations, uploaded bytes, copies, maps or
waits. All three test targets built. See [trial velocity application](gpu-mpm-contact-application.md).
Combined validation, refreshed iteration storage, common acceptance and resident
world integration remain unfinished. The coupled WebGPU x=256 regression remains
open.

### GPU MPM owner impulse accumulation (2026-09-13)

Added stable GPU owner sorting, segmented impulse reduction and dense grid/rigid
scatter, with contact-gate propagation for failures. All 49 combined native and
WebGPU fixtures passed, including repeated reductions and independent checks of
every dense owner record. The audited 47,949 dispatches used zero runtime
allocations, uploaded bytes, copies, maps or waits. All three test targets built.
See [owner accumulation](gpu-mpm-contact-reduction.md). Trial velocity application,
combined validation, refreshed iterations and common world acceptance remain
unfinished. The coupled WebGPU x=256 regression remains open.

### GPU MPM simultaneous-response stability (2026-09-13)

Added degree-weighted contact response relaxation using resident integer endpoint
counts. Shared contacts retain matched opposite impulses; scaled dissipation is
explicitly a lower bound. All 49 native/WebGPU fixtures passed. The browser also
checked the combined linear/angular kinetic-energy bound using GPU-produced
responses, including 208 contacts on two grid nodes and 129 bodies. The audited
47,325 dispatches used zero runtime allocations, uploaded bytes, copies, maps or
waits. All three test targets built. See [relaxation contract and evidence](gpu-mpm-contact-relaxation.md).
GPU reduction/application, refreshed iterations and shared-world acceptance are
still unfinished. This stage does not establish scene contact quality or
endurance; the coupled WebGPU x=256 regression remains open.

### GPU MPM contact packing and discovered response (2026-09-13)

Connected discovered grid/body contacts to the GPU contact law through resident
packing passes using existing rigid state. Static, dynamic and kinematic modes,
friction and rotational inertia are covered. All 49 combined native/WebGPU
fixtures passed; WebGPU recorded 47,253 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits. All three test targets built. An initial
WGSL reserved-name failure was diagnosed and fixed; its evidence is retained.
See [contact packing](gpu-mpm-contact-pack.md). Conflict scheduling, conservative
impulse application and resident-world integration remain unfinished; the coupled
WebGPU x=256 regression is still open.

### GPU MPM boundary discovery (2026-09-13)

Added resident occupied-grid-node discovery against rigid spheres and oriented
boxes, with stable candidate compaction, body filtering and sticky rejection for
invalid inputs or deep embedding. Native GPU and WebGPU passed all 49 combined
MPM fixtures, including twelve boundary cases and bit-exact source preservation.
The WebGPU audit recorded 47,145 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits. All three test targets built. See
[boundary ABI, bounds and evidence](gpu-mpm-boundaries.md).
Contact packing, conflict scheduling, opposite grid/rigid response and resident
world integration remain unfinished. Discovery currently uses bounded exhaustive
node/body visits; larger-world performance is unproven. The coupled WebGPU x=256
regression remains open.

### GPU MPM–rigid contact law (2026-09-13)

Added a parallel supplied-contact impulse law matching the CPU operator, with
rotated rigid effective mass, friction, normal repair, opposite linear/angular
impulses and dissipation/prescribed-work output. Geometry discovery and impulse
application remain separate. Ten new cases cover 129 mixed-mass/friction contacts,
prescribed/separating cases, invalid inputs/capacity, poisoned inactive slots and
scaled/zero quaternions. All 37 combined native GPU and WebGPU cases passed.
The browser audit covered 46,973 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits. All three builds passed. Evidence is under
`build/validation/gpu-mpm-rigid-exchange/`; see [GPU contact law](gpu-mpm-rigid-exchange.md).
GPU contact discovery, scheduling, rigid/grid reductions and resident-world
coupling remain unfinished. The prior x=256 coupled WebGPU regression remains open.

### Repeated GPU MPM intervals (2026-09-13)

Added stress-free translation runs covering 1,000 resident intervals for two
unequal-mass particles and 128 intervals for 129 particles. All interval errors
merge into a persistent common gate that is never cleared during the run. Final
zero errors, exact mass/rest-volume preservation, analytic translation, volume
and momentum gates passed. All 27 native GPU and WebGPU cases passed, retaining
the short CPU comparisons. The browser audited 46,913 dispatches with zero
runtime allocations, uploaded bytes, copies, maps or waits. All builds passed;
logs are under `build/validation/gpu-mpm-transfer/sustained-*.log`.
This proves resident continuation for uniform translation; stressed-material
endurance, GPU rigid contact and integration with common world clocks/retries
remain unfinished.

### MPM errors reach the common GPU gate (2026-09-13)

Added device-side atomic propagation of MPM diagnostics into an external common
gate before participant commits. Repeated merges preserve earlier errors and
unrelated gate metadata. New tests combine an existing common error with a late
particle failure and prove unchanged authoritative state; a valid merge/commit
control passes. All 25 native GPU and WebGPU cases passed. The browser audit
covered 1,553 dispatches with zero runtime allocations, uploaded bytes, copies,
maps or waits, and all three builds passed. Logs are under
`build/validation/gpu-mpm-transfer/merge-*.log`. Actual resident-world integration,
shared rollback/retry and sustained MPM simulation remain unfinished.

### Gated GPU MPM commit (2026-09-13)

Added an explicit GPU commit checking both local MPM diagnostics and an external
common error gate. Successful publication copies exact active proposal records;
local or common failure leaves authoritative particles unchanged. Duplicate
commit is rejected through command-stage tracking, without a GPU readback.
All 23 native GPU and WebGPU cases passed. New fixtures cover 129-particle commit,
a late failing particle alongside an earlier valid proposal, common-gate rejection
and clean-control recovery without applying the interval twice. WebGPU audited
1,487 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits. All three builds passed; logs are under `build/validation/gpu-mpm-transfer/`.
Sustained material simulation, accepted clocks, shared retries and mixed-world
contact integration remain unfinished; this is the isolated interval pipeline.

### GPU MPM reconstruction and material proposal (2026-09-13)

Added resident 27-node velocity/affine reconstruction, volume and strain advection,
relaxation, position update and finish damping into separate particle proposal
storage. Per-particle diagnostics merge into the stage error gate after every
proposal is evaluated. Invalid damping, late stencil escape and excessive cell
travel reject without changing authoritative particles. All 19 native GPU and
WebGPU fixtures passed with CPU comparisons of all proposed fields. WebGPU audited
958 dispatches with zero allocations, uploaded bytes, copies, maps or waits; all
three target builds passed. Logs are under `build/validation/gpu-mpm-transfer/`.
This remains a single-interval proposal pipeline. GPU commit/retry, sustained MPM
runs, rigid/material contacts and shared-world integration remain required.

### Resident MPM grid velocity and impulses (2026-09-13)

Added a resident grid-velocity proposal from mass/momentum, vector acceleration
and a dense explicit grid-impulse array. Repeated calls recompute the proposal;
source grid momentum and particle state remain unchanged. Invalid empty-node
impulses and nonfinite data set sticky errors. A shared shader translation issue
was avoided by validating proposal output independently while preserving upstream
error flags; no failed output is eligible for consumption.
All 16 native and WebGPU fixtures passed, including CPU velocity/impulse checks
and immediate workspace reuse. WebGPU audited 836 dispatches with zero allocated
buffers, uploaded bytes, copies, maps or waits. All three builds passed. The extra
velocity buffer brings the 129-particle/4096-node workspace to 813,520 bytes.
Evidence: `build/validation/gpu-mpm-transfer/grid-update-*.log`. GPU G2P/material
updates, contact coupling and common-world commit are still unfinished.


### WebGPU MPM transfer and residency audit (2026-09-13)

The dedicated MPM transfer executable now runs in the browser with paused CPU
comparisons and an execution audit. All seven initial WebGPU cases passed across
570 dispatches, with zero allocated buffers, uploaded bytes, copies, maps or waits.
One zero-byte framework write per fixture is recorded explicitly. The expanded
13-case suite adds exact error flags, matrix/nonfinite/capacity checks and a
non-diagonal strain reference. All 13 native GPU cases and all target builds
passed. All 13 WebGPU cases also passed, auditing 726 dispatches with the same
zero-transfer/allocation/wait guarantees. Logs are under
`build/validation/gpu-mpm-transfer/`. This tests the transfer stage only;
the remaining GPU MPM simulation stages are still required.

### Native GPU MPM particle-to-grid transfer (2026-09-13)

Implemented fixed-capacity contribution generation, device radix sorting,
segmented reduction and dense-grid publication using the MPM state ABI. All
runtime work is submitted through resident buffers; particles remain unchanged.
Seven native GPU fixtures passed, including a 129-particle multi-workgroup CPU
comparison, mass/momentum balance and invalid-state/timestep/stencil/upstream
error cases. Scratch is 747,984 bytes for the 129-particle/4096-node fixture.
Native/WebGPU/WebGL2 builds passed. All seven fixtures also passed two consecutive
transfer calls without intervening observation, proving grid clearing and workspace
reuse for these inputs. Shader-header reproduction and whitespace checks passed;
evidence is under `build/validation/gpu-mpm-transfer/`. WebGPU runtime and audit
are pending. The codec limit is 65,536
particles but the present sort workspace limits this stage to 38,836 explicitly.
GPU grid contact, constitutive/G2P updates and shared-world transactions remain
open. See [GPU MPM state and transfer](gpu-mpm-state.md).

### MPM device state ABI (2026-09-13)

Extracted the shared 16-byte compute record into a graphics-independent header and
added a validated nine-record particle codec for GPU MPM setup/diagnostics. It
preserves explicit mass/volume, APIC affine rows, strain rows and material state.
All 20 CPU tests passed, including bit-exact field round trips, matrix ordering,
identical continuation and malformed-input rejection. Native/WebGPU/WebGL2 builds
and both WASM MPM suites passed. Evidence is under `build/validation/mpm-device-layout/`.
This is device-layout preparation;
GPU MPM transfer/contact/update kernels and resident world integration remain open.
See [device state layout](gpu-mpm-state.md).

### Explicit unsupported MPM pair errors (2026-09-13)

World authoring now rejects XPBD–MPM and DEM–MPM combinations in either creation
order instead of letting the domains overlap without interaction. Rejection
occurs before publishing an object; removing the conflicting domain permits
supported authoring again. All 20 native CPU tests passed, including both orders,
unchanged ownership and recovery after removal. Both WASM MPM suites and all
three target builds also passed. These are temporary capability
errors until the P6 adapters exist; both pairs remain required by the full plan.
The guard applies to domain coexistence regardless of initial separation/filtering.

### Multi-particle MPM compression (2026-09-13)

Added a 27-particle press and stationary control with one-second bounded-motion,
positive reaction/work and volume-compression gates. It exposed reciprocal
mass overflow on tiny positive stencil contributions. The contact solve now uses
impulse divided by grid mass as its unknown, avoiding that reciprocal without
skipping contacts. A direct subnormal-mass regression retains a finite velocity
response and positive impulse/dissipation. The press passed with unchanged gates:
control/driven volume 0.046656/0.0450996, work 0.57528 and reaction impulse 4.794.
All 20 CPU tests, both WASM MPM suites and all target builds passed. Original
failure and successful runs are preserved under `build/validation/mpm-world-velocity/`.
Removing the platen and advancing another second recovered volume to 0.0465835
within the bounded recovery envelope; native and both WASM runs passed. This
advances CPU P5 benchmarks; GPU MPM, repeated cycles and constrained actuator/load
acceptance remain unfinished.

### MPM world contact and velocity precision (2026-09-13)

CPU world MPM now discovers box/sphere contacts and applies two-way linear/angular
impulses before AVBD prediction. Contact graph/filter/lifecycle integration and
transactional contact statistics accompany the material state. Native tests passed
co-falling boundaries, late G2P failure rollback and clean-control recovery, in
addition to momentum, prescribed work and 600-step fixed-floor retention. This is
partitioned coupling; constrained-body feedback, full slime acceptance and GPU
MPM remain open. See [world contact details](cpu-mpm-rigid-exchange.md).

AVBD and XPBD finish now preserve analytic predicted velocity and add only solver
position corrections. This prevents small velocities disappearing through
subtraction of large world coordinates. GPU XPBD stores one additional 16-byte
predicted-velocity record per node, including external forces, allocated at setup.
The corrected implementation passed all 20 native CPU tests, 93 native rigid
integration checks and 288 native elastic checks. WebGPU passed the same 93
integration and 288 elastic checks, auditing 44,096 and 2,346,379 dispatches
respectively with zero runtime allocations/uploads/readbacks/waits. Both WASM
MPM suites passed the new world-contact tests. Shader headers reproduced exactly.
These results do not revalidate earlier long basket/sieve GPU runs.
The full native coupled rigid/elastic family passed all 294 checks against the
corrected implementation. WebGPU passed cases 0–23, then failed case 24 operation
2 at velocity record 388 axis 1: 0.0308296643 versus CPU 0.0239935685. This fixture
replicates 65 joint/contact/elastic groups at x offsets up to 256; native passed
with maximum velocity error 0.000762177. The WebGPU discrepancy is unresolved;
no tolerance was changed. Evidence: `webgpu-coupled-failure.log` in the directory
below. Resolve it before longer shared-world GPU sieve validation.
Further diagnostics sampled copies at x=0,124,128,252,256. CPU/WebGPU positions
matched for the first four; at x=256 the final x values were 256.0003662109375
and 256.0004577636719 (three float position increments). Angular y velocities
were 0.0239935685 and 0.0308296643. Reordering joint anchor subtraction and adding
integration precision qualifiers independently left the failure unchanged; both
experiments were reverted. Their logs are preserved alongside the original failure.
The browser harness now accepts `FIDGETS_COUPLED_LAST_CASE` for bounded diagnostic
runs without changing its default 98-case coverage, and trace output samples the
translated groups before the original comparison gate. The solver discrepancy
remains open; no numerical tolerance or supported-coordinate range was changed.
Further isolated experiments refined integration division, matched the timestep
factor expression, and refined block-factorization divisions/square roots. None
resolved case 24; all were reverted, with diagnostic logs preserved. The original
WebGPU discrepancy remains a regression to resolve.


The corrected CPU sieve uses edge compliance 0.0001 and grain density 60. Its
unchanged passage, retention, opening/stretch and 2 mm load-sag gates passed at
one/two seconds, with sag 0.00259201/0.00594724 m. The earlier GPU sieve run was
stopped because it used the obsolete velocity implementation; full current native
and WebGPU sieve validation remains pending. Evidence for this update is under
`build/validation/mpm-world-velocity/`.

### CPU MPM–rigid exchange operator (2026-09-13)

Added a supplied-contact inelastic impulse operator with rigid rotational
effective mass, Coulomb-limited tangential response, closing-normal repair and
explicit dissipation/prescribed-boundary work accounting. CPU tests passed exact
normal/friction cases and 27 mass/inertia/friction combinations, checking linear
and angular momentum, energy, final normal velocity and the friction bound.
A particle/grid/contact/particle composition also passed momentum checks,
including APIC affine spin. This does not yet discover or apply material contacts
inside PhysicsWorld; actual load scenes and GPU execution remain pending. Native
and both WASM tests passed, together with all three builds. Evidence is under
`build/validation/cpu-mpm-contact/`. See
[MPM–rigid exchange](cpu-mpm-rigid-exchange.md).

### Authored MPM scenes and WASM tests (2026-09-13)

Scene format 6 now carries MPM grids, full particle fields and material parameters,
with aggregate grid/particle bounds checked before allocation. Versions 1–5
remain readable. Round-trip/replay, malformed input, capacity and compatibility
checks passed, together with existing authored scene tests. A new two-particle
example passed 600 steps; the headless runner reports positions, mass and volume.
All three builds passed, and both WASM builds ran the MPM test suite in Node.
The GPU world now explicitly rejects MPM descriptions; its setup rejection probe
is compiled but awaits the next GPU fixture run. This is CPU/WASM MPM authoring
and lifecycle progress, not GPU material execution or contact completion.
See [scene format](scene-format.md) and `build/validation/cpu-mpm-scenes/`.

### Shared CPU MPM ownership and retries (2026-09-13)

PhysicsWorld now owns MPM domains with generational handles, includes them in
interaction inventory, and advances them with common time, gravity and damping.
Transactions capture all committed material fields. MPM rejection now retries
the whole interval; earlier domains, earlier substeps and rigid impulses restore
together. Tests prove two-level material-driven subdivision without repeated
impulses, exhausted-retry recovery, and rollback after an earlier retry substep
succeeded. MPM, world, transaction, interaction and granular CTests all passed,
as did both WebGL2/WebGPU builds.
Actual material contacts, authored scene serialization and GPU MPM remain open;
the domains currently form independent interaction components. See
[CPU MPM stages](cpu-mpm-stages.md).

### CPU MPM stages (2026-09-13)

Started P5 with an explicit-mass/rest-volume APIC/MPM domain, deterministic sorted
grid contributions, caller-supplied grid acceleration/impulses, material update,
and separate proposal/commit storage. The new dependency-free MPM tests passed
mass, momentum, affine transfer, stress magnitude/sign, relaxation, applied
impulse and rejected-state preservation checks. A late stencil failure cannot
publish earlier particles. This is a CPU stage reference, not shared-world or
GPU MPM completion. See [CPU MPM stages](cpu-mpm-stages.md) for equations, guards,
limits and remaining integration work. The final CPU test and both WebGL2/WebGPU
builds passed; browser compilation is not GPU MPM execution evidence.

### Deforming sieve CPU reference (2026-09-13)

Added a reusable XPBD sieve recipe with a resolved square opening and automated
empty/small-grain/oversized-grain controls. The full CPU granular suite passed:
the small grain passed through, the larger grain remained above the moving rim
and received upward reaction, and its load depressed the mean rim by 0.00288281 m.
Per-interval motion, opening-size and edge-stretch gates also passed over one
and two simulated seconds; the latter measured 0.00331426 m load sag. Shared GPU
fixtures 127–129 and resident measurements now implement the same acceptance
contract, keeping numerical comparisons for short runs. Native/WebGL2/WebGPU builds,
shader reproduction, syntax and whitespace checks passed. All nine CPU references
used by the GPU harness also passed with surface warm-starting disabled. The short
and one-second empty native GPU cases passed. The latter accepted all 8,000
intervals with zero stability flags, mean rim 0.493096888 and maximum edge ratio
1.00387. That run predates the velocity correction above and was stopped as obsolete.
WebGPU runtime validation remains pending.
See [sieve acceptance](gpu-sieve-acceptance.md) and evidence under
`build/validation/cpu-elastic-sieve/`.

### Loaded elastic basket and empty control (2026-09-13)

Added shared-world cases 125/126 from the existing CPU load-transfer recipe.
They compare final-second mean mesh/support heights after three simulated
seconds, require upward grain response and continuous retention, and retain
short numerical comparisons plus long stability envelopes. Both controls use
the same geometry and timestep/retry policy; only grains are removed.
Device-only metrics and the generalized zero/four-grain stability sampler keep
all measurement feedback outside simulation.

The initial candidate budgets rejected at clock zero (error 64). The fixture now
reserves both full candidate sets, including pairs filtered after broadphase,
while retaining smaller force/contact pools. The short and half-second loaded
native checks passed. The latter accepted all 4000 intervals, retained every
grain, and measured upward grain speed 0.533007, peak motion speed 2.35645 and
maximum edge ratio 1.01225. The three-second loaded run also passed all 24,000
intervals: final-second means were 1.36966586 (mesh), 1.68958044 and 1.680444
(supports), with upward grain speed 0.725865 and peak motion speed 2.86384.
The empty control also passed, completing all six native checks. Removing the
grains raised mean mesh/support heights by 0.0287438/0.0250946/0.0141940 on CPU
and 0.0408065/0.0426444/0.0180019 on native GPU, each above the 0.005 load gate.
All six WebGPU runs passed. The three-second loaded run retained every grain with no stability
flags, peak upward speed 0.897871 and maximum edge ratio 1.012145. Its mean
mesh/support heights were 1.37160840/1.68946362/1.67816528. Removing grains raised
these means by 0.0177395/0.00608044/0.0180291, each above the 0.005 gate. The
residency audit recorded 273,207,154 dispatches and zero runtime allocations,
uniform/state uploads, readbacks or waits. This is acceptance evidence, not a
real-time performance claim.
Contract: [GPU basket acceptance](gpu-basket-acceptance.md). Evidence:
`build/validation/gpu-basket/`. The full remaining plan stays open.


### Prescribed moving-sieve acceptance (2026-09-13)

Added fixture 124: the full box-bar sieve translates uniformly while its two
original grains are dropped and its catch floor remains fixed. Per-interval
passage/retention bounds are supplemented with every bar's prescribed displacement
and forward transport of the oversized grain. Long runs retain the existing
settling-speed bound and CPU/GPU state comparisons. World damping rate 2 is
explicit calibration for stability; an undamped diagnostic still oscillated at
three seconds and failed transport. The final 0.6- and three-second native runs passed, including CPU/GPU state
comparisons. At three seconds the bars travelled 0.06 and the retained grain
reached x=0.760064; the minimum retained height was 0.58647102, above the 0.52
bar top. The six-second continuation also passed all 12,000 intervals: sieve
travel 0.12, retained grain x=0.820153 and the same minimum height. The extra
0.060089 grain displacement tracks the extra 0.06 sieve travel. WebGPU also
passed all three runs and strict CPU state comparisons: retained x was
0.760064125 at three seconds and 0.820153296 at six seconds. Its audit recorded
26,227,302 dispatches and zero runtime allocations, uniform/state uploads,
readbacks or waits. All three builds and syntax/whitespace checks passed. The
LAN server remains running. This establishes prescribed rigid-sieve motion;
it does not complete the XPBD/deforming-sieve requirement or P4. Contract and diagnostics:
[gpu-sieve-acceptance.md](gpu-sieve-acceptance.md),
`build/validation/gpu-moving-sieve/`. Deforming sieve geometry and elastic basket
acceptance remain open, as do the broader engine milestones.


### Eliding known-empty rigid contact sorts (2026-09-13)

`ContactCache::prepare` accepts an optional immutable-topology assertion that the
contact set is empty. The GPU rejects nonzero counts with error 1, so the hint
cannot silently discard contact response. Valid empty sets use the existing
validation pass followed by a compact kernel for keys, inactive matches, errors
and metadata. This bypasses the two radix sorts, key conversion and separate
matching/apply/reduction passes. Transactional history commit remains enabled. The world
selects this path only without dynamic rigid bodies or colliding surfaces;
bounds/broadphase/narrowphase checks and all grain-boundary work still execute.
No new buffers or runtime CPU/GPU transfers are added.

All 108 cache checks passed on native and WebGPU, including 129-slot empty sets,
contact disappearance/reappearance, invalid settings and wrong-assertion rollback.
The initial sort-only variant passed all 84 selected world checks on both
backends and reduced case-122 dispatches from 3216 to 3048. The final compact
variant has passed all 108 cache checks on both backends and all 84 native world
checks (0–10, 34–37, 70–81, 122). The final WebGPU world checks also passed.
Case 122 now uses 2880 dispatches versus the original 3216: a 10.4% reduction
for the identical 24 accepted prescribed-body intervals. All execution audits
had zero runtime allocations, state uploads, readbacks and waits; the grain
world range retained its bounded command-only uniform uploads (up to 3584 bytes).
All three builds, generated-header reproduction and syntax/whitespace checks
passed. The LAN server remains running. This is
an incremental reduction in unnecessary work, not completion of the real-time
performance gate. Evidence: `build/validation/gpu-empty-contact-cache/`.


### Shared-world mixed-size pile acceptance (2026-09-13)

Added fixture 123: 27 DEM grains of radii 0.08/0.10 in five rigid box boundaries,
with independent all-pairs overlap, containment, finite motion and linear/angular
surface-speed checks on CPU and GPU. Long runs require a settled stack across
the final half-second, not just a low-speed final snapshot. Short numerical
comparison remains; long trajectory differences are retained as diagnostics.
The device metric pass uses three records and does not drive simulation.

Calibration exposed two concrete bounds: high contact damping exhausted the
initial retry depth, and soft contacts exceeded the fixture's 20% floor-overlap
limit at interval 754. The final authored operating point uses density 2500,
stiffness 80000/32000, contact damping 40/20, world damping rate 2, and two retry
halvings. Acceptance tolerances were not relaxed. The three-second CPU run stayed
bounded but was still rearranging (final-window peak speed 0.410940); settling
is now tested at six seconds with continuation to twelve seconds. The long
native six-second run passed all 12,000 intervals: peak speed 1.78398, maximum
grain overlap ratio 0.1795, final-window speed 0.00077633, 40 stacked grain
contacts and top height 0.274594. The twelve-second continuation also passed
all 24,000 intervals, ending with window speed 0.000227868, 40 contacts and top
height 0.274592. Native long state-component deltas versus CPU were retained
as diagnostics (about 0.595; these mix position, velocity and quaternion units).
WebGPU passed the short comparison and six-second run: overlap ratio
0.17950013, final-window speed 0.00105651, 40 contacts and top height 0.2683813.
Its twelve-second continuation also passed all 24,000 intervals, with final-window
speed 0.00034123, 40 contacts and top height 0.26838094. Across all three cases the
WebGPU audit recorded 121,932,390 dispatches and zero runtime allocations,
uniform/state uploads, readbacks or waits. All three target builds, shader-header
reproduction and syntax/whitespace checks passed. The LAN server remains running.
This closes the bounded mixed-size pile fixture on CPU and both tested GPU
backends; it does not close P4 or the full engine plan. Original
diagnostics are preserved under `build/validation/gpu-pile/`.
Contract: [GPU pile acceptance](gpu-pile-acceptance.md). Broader operating ranges,
moving sieves, elastic baskets, throughput and the full remaining plan stay open.


### Shared GPU sieve acceptance (2026-09-13)

Added shared-world sieve fixture 121 with the existing CPU bar geometry and two
DEM grain sizes, plus per-interval device bounds/retention metrics and settling
checks at three and six simulated seconds. Native OpenGL passed all 19,000
intervals across the three variants, along with CPU state comparisons. The
oversized grain's minimum centre height was 0.58160126, above the 0.52 bar top;
the passing grain reached the catch floor. WebGPU passed all six new checks,
with 26,755,318 dispatches and zero runtime allocations, uniform/state uploads,
readbacks or waits.

The test exposed contact-capacity failure at clock zero from intersecting fixed
bars. The GPU world now removes rigid pairs with no dynamic participant before
narrowphase, retaining rigid/surface candidates and DEM boundary collisions.
Three short native and WebGPU regressions passed for fixed/fixed, fixed/kinematic and
kinematic/kinematic overlapping boxes with a single-contact capacity and CPU
motion comparisons. These pairs still consume broadphase candidate capacity.

An exploratory 1.5-second CPU settling check failed with residual speeds
0.319525 and 0.411447. The final fixture uses the original CPU sieve's three-second
settling horizon and adds six-second continuation, preserving the speed limits
and checking bounds/oversized-grain retention throughout. The original failure
and diagnostics are preserved with the passing native/WebGPU logs in
`build/validation/gpu-sieve/`. Contract: [GPU sieve acceptance](gpu-sieve-acceptance.md).
The existing rigid/contact and deforming-surface ranges 0–10 and 43–47
also passed all 48 checks on each GPU backend, including retained capacity
failures, collision masks, joint exclusions and surface feature reduction.
All three builds, shader-header reproduction and syntax/whitespace checks passed.
The browser harness now selects grain checks from the actual fixture grain count
instead of assuming every case numbered 70 or later contains grains.
The LAN server remains running. Moving sieves, piles, baskets, operating ranges, performance and the full remaining
plan are still open.


### Live tray recovery and measured submission budget (2026-09-13)

The retry-enabled 16,384-interval stress fixture has now passed on both native
OpenGL and WebGPU, including native recovery from the original stage-4 failure
at interval 5962. Added and runtime-validated an instrumented live WebGPU
[frame-budget probe](gpu-frame-budget-probe.md), with paused boundary clock reads
and no inspection/waits within measured frame callbacks.

The old 64-step live GPU budget produced roughly 545 ms mean frame spacing in a
30-frame sample. Isolated 60-frame retry-enabled samples compared one versus two
outer intervals per frame: 16.724/32.222 ms mean frame spacing, 22.5/57.2 ms p95,
and .007173/.007398 simulated seconds per completed wall second. The two-interval
budget provided little throughput gain while hurting responsiveness. The app now
enables one retry halving for scene 21 and submits at most one GPU outer interval
per frame. The CPU fallback retains its existing scheduling/recovery behavior.
These are live scheduling measurements with different physical warmup states,
not a controlled solver speedup or general 60-FPS guarantee.

All three builds passed. The live scene passed 60 repeated clicks, continued
frame callbacks and rebuild on WebGPU and WebGL2; rebuilt WebGPU rendering was
visually inspected. This smoke test permits safe holding after extreme input and
does not replace physical acceptance checks. The server remains available on
port 8095. Evidence: `build/validation/gpu-frame-budget/`,
`build/validation/gpu-live-retry/` and `build/validation/webgl2-live-retry/`.

GPU simulation time is still far below real time, and backlog is retained and
displayed. Substantial dispatch/bandwidth/solver optimization remains required;
ten-minute acceptance and the rest of P0–P9 are not complete. The full goal remains
active with stability taking precedence over physical accuracy.

### Integrated resident world retry transactions (2026-09-13)

WebGPU heavy-run follow-up: the browser harness reached its default 180-second
fixture deadline and exited, closing the browser; no completed physics verdict
was returned. The original log is preserved as
`build/validation/gpu-world-retry-heavy/webgpu-default-timeout.log`. The harness
now accepts validated `FIDGETS_WORLD_TIMEOUT_MS` (default unchanged). The identical
16,384-interval rerun with 600,000 ms passed: all stability samples accepted,
maximum speed 3.415138 m/s, maximum edge ratio 1.0144926, and no terminal error.
The audit recorded 102,285,364 dispatches and 16,128 command uniform bytes, with
zero runtime allocations, simulation-state uploads, readbacks or waits. Physical
assertions and residency checks were unchanged. Review of live
submission also identified a preexisting .008 simulated-seconds-per-frame ceiling
from 64 steps at .000125 seconds; performance validation must assess that budget
alongside retry overhead before changing live defaults.

`RigidWorld` now accepts zero through six retry halvings. Nonzero values select
the bounded GPU schedule: flush input, capture root state, prepare each attempt,
restore the root after active failure, and restore per-attempt state after masked
inactive slots. Authored impulses are enabled only on the first subdivision; live
packets are consumed once and restored for restarted trials. Only the final
accepted subdivision advances the outer clock. Successful publication uses root
positions as render history and restores the authored integration timestep.
Exhaustion retains root state with a terminal fault. First-fault diagnostics ignore
the internal inactive marker but retain real failures recovered by retries.

Fixtures 116–120 passed all 15 checks on native OpenGL and WebGPU. They exercise
real mixed-world full/half-step rejection followed by four accepted quarter-steps,
overlap exhaustion, fatal capacity rejection, once-only authored/live impulses and
pointer dragging. The recovery cases required six active attempts and two restarts
on native; the accepted outer clock advanced once. CPU state, render history,
rollback and pointer serial checks passed. WebGPU audit: 2,650,621 dispatches,
at most 1,792 command uniform bytes, zero runtime allocations, simulation-state
uploads, readbacks or waits. Generated shaders reproduced; all three builds passed.
Evidence: `build/validation/gpu-world-retry/`.

The former failing heavy-push fixture 105 now permits one halving. Its 16,384-step
native run passed (2.048 simulated seconds): the same stage-4 guard occurred at
interval 5962, recovery continued to completion, maximum linear speed was
3.50779 m/s and maximum edge ratio 1.01441. All interval stability checks passed.
Evidence: `build/validation/gpu-world-retry-heavy/`. The matching WebGPU recovery
stress run also passed as recorded above. The live GPU tray
now uses one halving and one outer interval per frame following the frame-budget
validation recorded above. The bounded
implementation submits solver passes and checkpoint copies even for inactive
slots, and stores two state backups; it is a correctness baseline with significant
cost, not a real-time performance claim. Long-run/backend acceptance, performance
work and the remaining P0–P9 requirements remain open.

### Resident bounded retry schedule (2026-09-13)

Added `compute::RetrySchedule`, a 96-byte device control state for whole-interval
restart with up to six timestep halvings. It emits timestep, active, first and
last subdivision flags; success advances device progress, retryable failure
requests root restoration and a smaller step, and exhaustion or nonretryable
errors terminate. A fixed host submission budget bounds work without polling GPU
progress. Completed schedules mask later control slots. The default retry mask
excludes capacity and invalid-state errors.

Fixtures 114–115 test immediate success, a failed second half followed by four
successful quarters, exhaustion and three fatal error combinations. They verify
exact dt bits, subdivision flags, attempt/restart counts and terminal status.
All six checks passed on native OpenGL and WebGPU. Browser audit: 745,314
dispatches including surrounding mixed-world fixtures, zero runtime allocations,
uploads, readbacks or waits. All three builds passed, the schedule shader header
reproduced, and the server returned HTTP 200. Evidence:
`build/validation/gpu-retry-schedule/`; contract:
[GPU retry schedule](gpu-retry-schedule.md).

Errors in these schedule tests are synthetic. Connecting the schedule to masked
world attempts, root checkpoint restoration, once-only subdivision commands and
outer clock/render publication is still unfinished. This does not resolve the
native heavy-push failure or close the full P0–P9 goal.

### Input publication before checkpoint capture (2026-09-13)

Added `RigidWorld::flush_commands()` and the corresponding pointer operation.
Pending packets can now become resident before checkpoint capture without
advancing physics or consuming resident commands. `step()` retains automatic
publication; empty repeated flushes submit no work. This establishes the input
boundary needed by an outer retry transaction without mirroring device state.

Fixtures 112–113 checkpoint an uploaded off-centre impulse and coalesced grain
press/move, execute two steps, rewind and replay four accepted steps against the
CPU oracle. They flush twice before capture and check exact restoration of the
inventory plus pointer selection/serials. All six checks passed on native OpenGL
and WebGPU. Browser audit: 1,025,136 dispatches, at most 1,792 command uniform bytes,
zero runtime allocations, simulation-state uploads, readbacks or waits. All three
builds passed and the running server returned HTTP 200. Evidence:
`build/validation/gpu-checkpoint-input/`.

These checks cover whole-step command replay, not multiple accepted subdivisions
within one outer interval. Device subdivision progress, once-only impulses across
those subdivisions, outer clock publication and bounded retry scheduling remain
unfinished. The native heavy-push failure and full P0–P9 goal remain open.

### Coupled world checkpoint inventory and replay (2026-09-13)

Added `RigidWorld::checkpoint_state()` to enumerate complete-step resident
simulation state: motion/render history, solver histories and keys, persistent
metadata, clock, timestep settings and resident commands (including optional
pointer selection/commands). Recomputed collision/solve scratch and first-fault
diagnostics are excluded. The inventory is built at setup by the checkpoint owner;
the running application does not yet enable retry transactions.

Fixtures 109–111 rewind actual coupled worlds to initial state, to a state with
established history, and from an injected elastic failure. They replay to an
independent CPU four-step result. Every listed buffer is also compared bit for bit
immediately before capture and after restoration. All nine checks passed on native
OpenGL and WebGPU. Browser audit: 1,529,553 dispatches including verification copies,
zero runtime allocations, uploads, readbacks or waits. All three builds passed and
the running server returned HTTP 200. Evidence:
`build/validation/gpu-world-checkpoint/`; contract and limitations are documented
in [resident checkpoints](gpu-state-checkpoint.md).

Host input is not checkpointed: the production owner must capture after command
upload and prevent new input during its transaction. Pointer/impulse replay,
changing timesteps across subdivisions, outer clock accounting and bounded GPU
retry scheduling remain unimplemented or unverified. The native heavy-push
failure and full P0–P9 goal remain open.

### Resident checkpoint primitive (2026-09-13)

Added `compute::StateCheckpoint`: setup-owned exact storage snapshots and
conditional GPU restoration. It latches the metadata error before copying any
saved buffer, so restoring the predicate itself cannot prematurely stop later
restores. A zero error leaves all sources untouched. It rejects missing captures,
duplicate sources and changed allocations before dispatch. Memory is one equal
backup per source plus 16 bytes; save costs N dispatches and conditional restore
N+1. No runtime allocation, transfer, uniform or host polling is required.

Fixture 108 covers 1-record restoration, 129-record inactive restoration and
257-record restoration with the predicate restored first. Synthetic records
include NaN payloads and integer patterns, compared exactly; restore-before-save
is rejected. All three cases passed on native OpenGL and WebGPU. Browser audit:
372,612 dispatches including the surrounding mixed worlds, zero runtime
allocations, uploads, readbacks or waits. A reserved WGSL field name was corrected
after browser shader validation caught it. All three builds passed, the generated
header reproduced and the running server returned HTTP 200. Evidence:
`build/validation/gpu-state-checkpoint/`; contract:
[resident checkpoints](gpu-state-checkpoint.md).

This tests the checkpoint primitive, not the completeness of an engine state
inventory. Wiring accepted world state/history/commands/clocks into checkpoints,
restoring earlier accepted subdivisions and scheduling bounded resident retries
remain unfinished. The native heavy-push failure and full P0–P9 goal remain open.

### GPU timestep replacement and invalid-input rejection (2026-09-13)

Added world cases 106–107 and a fixture-only GPU timestep command. Case 106 starts
with twice the intended setup timestep, replaces it on the GPU before solving,
then compares four coupled intervals against an independent CPU world configured
with the intended step. Case 107 accepts one interval, injects zero, NaN or
infinity (one per world-size variant), then checks two rejected attempts and exact
rollback of accepted state/history. The command is allocated before the execution
audit and requires no runtime uniform or state upload.

The first invalid-value run exposed secondary errors: a zero timestep rejected
correctly but continued through downstream validators, yielding error 4,726,784.
World begin now keeps configuration error 524288 sticky and substitutes the valid
authored timestep for remaining rejected dispatches. No physical state or accepted
clock can publish; the new tests require exactly the configuration error and
preserved accepted data. Original evidence is retained in the before-fix log.

All six new checks passed on native OpenGL and WebGPU. The browser audit recorded
594,486 dispatches with zero runtime allocations, uniform/state uploads, readbacks
or waits. All three builds passed, both generated headers reproduced, and the
server returned HTTP 200. Evidence: `build/validation/gpu-changing-timestep/`.
This verifies replacement before the first solve and invalid-input rejection
after an accepted solve. Valid mid-run subdivisions, GPU retry selection and
rollback across accepted subdivisions remain unimplemented/unverified; the native
heavy-push failure and the full P0–P9 goal remain open.

### Common resident attempt timestep (2026-09-13)

The integration timestep now supplies rigid primal, grain, elastic and interface
settings during existing world-begin and staging dispatches. Destination timestep
lanes are initialized to zero, so execution depends on the GPU preparation path
rather than independently baked setup values. Other settings are preserved. World
begin validates a positive finite timestep and usable squared timestep, reporting
configuration error `524288` before state staging on failure. This adds bindings
but no dispatches, storage or transfers. Together with the preceding pointer,
grain–surface and damping changes, this gives the retry controller one timestep
source to update before an attempt.

All 27 checks (world cases 98–104, 13 and 25) passed on native OpenGL and WebGPU.
They cover mixed-world acceptance/history rollback, damped rigid-only motion and
elastic execution with absent grain storage. WebGPU dispatch counts were 967,186,
52,268 and 17,352, with zero runtime allocations, uniform/state uploads, readbacks
or waits. All three builds passed, shader output reproduced and the running
server returned HTTP 200. Evidence: `build/validation/gpu-common-timestep/`.
These are fixed-step regressions, not changing-step or invalid-setting injection
tests. Resident timestep selection, bounded retries, rollback of earlier accepted
subdivisions and the heavy-push failure remain unfinished. The full goal is open.

### Resident rigid damping prerequisite (2026-09-13)

Rigid-only publication now evaluates exponential damping from the resident
integration timestep and the authored damping rate. Setup no longer bakes the
factor using its initial timestep. Coupled elastic/granular worlds retain their
own damping and use a zero rate in final rigid publication. The existing commit
dispatch consumes one additional storage binding; no dispatch or storage was
added. GPU exponential evaluation may differ slightly from the previous host
evaluation, so damped CPU/GPU comparisons were rerun.

All 27 world checks (case 13 and cases 25–32) passed on native OpenGL and WebGPU,
covering damped rigid motion, coupled motion and rejection rollback. Browser
audits recorded 52,268 and 1,444,411 dispatches with zero runtime allocations,
state uploads, readbacks or waits; command uniform maxima were zero and 1,792
bytes. Native, WebGPU and WebGL2 builds passed, the shader header reproduced, and
the running server returned HTTP 200. Evidence:
`build/validation/gpu-resident-damping/`. These fixed-step checks do not establish
changing-step recovery. Common timestep selection, retry scheduling and rollback
across accepted subdivisions remain required; the heavy-push failure and full
P0–P9 goal remain open.

### Resident pointer timestep prerequisite (2026-09-13)

Pointer preparation now consumes the resident rigid integration settings and
updates its bounded-target timestep in the existing GPU preparation dispatch.
Setup no longer takes or stores a timestep. Invalid values join world metadata;
the existing acceptance gate retains selection and command serials on rejection.
No dispatch, allocation or transfer was added. This removes another fixed setup
dependency before resident recovery; retry scheduling and rollback across accepted
subdivisions are still unfinished, and the native heavy-push failure remains open.

World cases 53–63 and 83–90 passed all 57 checks on both native OpenGL and WebGPU:
rigid/elastic picking and dragging, grain interaction, command coalescing/release
and rejection rollback. WebGPU recorded 1,136,183 and 1,412,316 dispatches with zero
runtime allocations, state uploads, readbacks or waits. Command uniform maxima
were 1,280 and 2,304 bytes respectively. These remain fixed-step regressions;
changing-step and invalid-timestep injection tests are not yet covered. Native,
WebGPU and WebGL2 builds passed, the shader header reproduced, and the server
returned HTTP 200. Evidence: `build/validation/gpu-resident-pointer-timestep/`.

### Resident grain–surface timestep prerequisite (2026-09-13)

Removed the setup-time contact timestep from `GrainSurfaceCollision`. Every
preparation now reads the resident grain and elastic timesteps, checks that they
match and are positive/finite with a usable squared timestep, and copies the
common value into the contact-law settings on the GPU. The overlap limit remains
unchanged. Invalid settings join the common error gate. The extra dispatch uses
existing storage and requires no CPU state transfer or polling.

All 21 world checks 98–104 passed on native OpenGL and WebGPU, including accepted
friction history followed by rejected proposed overlap. The WebGPU audit recorded
967,186 dispatches and zero runtime allocations, uniform/state uploads, readbacks
or waits. Native, WebGPU and WebGL2 builds passed; the generated shader header
reproduced exactly. Evidence: `build/validation/gpu-resident-surface-timestep/`.
These are fixed-common-step regressions, not a test of changing timesteps or
invalid-setting injection. The native heavy-push failure remains unresolved:
the resident retry controller, transactional subdivisions and remaining fixed
timestep consumers still need implementation. The full P0–P9 goal remains open.

User testing: keep the HTTP server running across implementation updates and
rebuild both browser bundles when changes are ready to test. The current server
serves `fidgets/build` on `0.0.0.0:8095`; the LAN WebGL2 URL is
`http://192.168.78.116:8095/webgl2/fidgets.html?scene=19`. Do not revert the bind to
loopback: the user tests on another device. WebGPU remains available on localhost;
remote WebGPU needs a trusted HTTPS origin. The LAN address may change with DHCP.

| Phase | Status | Remaining gate |
| --- | --- | --- |
| P0: baselines and residency instrumentation | In progress | Lower-level native transfer/wait instrumentation, full device matrix, mixed-world GPU workloads and long audits |
| P1: common world and recipes | In progress | Material domains, complete recipe extraction, material/checkpoint serialisation and queued general commands |
| P2: collision and rigid–elastic CPU coupling | In progress | Attachments, sphere contact/cache/sweeps, CPU BVH/groups, atomic intervals and bounded CPU retries work; box/sphere surface manifolds work; compounds, mesh/self collision, operating-range gates, full-world CCD and broad retry operating-range acceptance remain |
| P3: GPU infrastructure and general rigid/elastic world | In progress | Resident rigid collision/AVBD, authored rigid/elastic adapter, live impulses, direct rendering, colored XPBD and dynamic surface coupling work; automatic surface contacts, shared-feature reduction and a playable elastic tray work; resident retries now work; general mesh/self contact, common facade, richer joints, lifecycle and broader acceptance remain |
| P4: shared CPU/GPU DEM | In progress | CPU grain/rigid/elastic reaction and resident GPU grain dynamics work, including neighbours, contact law, history, reductions and transactional integration; GPU rigid/elastic boundary loads, coupled world integration and resident recovery work; fixed sieve passage/retention/settling and bounded mixed-size pile settling pass on both backends; prescribed rigid-sieve motion passes; deforming sieves, basket acceptance and broader operating-range gates remain |
| P5: shared CPU/GPU MPM | In progress: CPU stages, ownership, retries and serialization | GPU stages, grid/body reaction, multi-material contact and resident surfaces |
| P6: complete core coupling matrix | Not started | XPBD–MPM, DEM–MPM and combined acceptance scene |
| P7: core release and performance | In progress | Residency audits and live frame-budget probes exist; real-time physics throughput, full lifecycle/platform coverage and release gates remain |
| P8: water and air | Not started | Pressure/viscous coupling and phase-interaction fixtures |
| P9: fields and learned corrections | Not started | Defined physical models and their validation gates |

## Implemented foundation — 2026-09-11

- `physics_engine/world.*` owns the CPU AVBD solver and allocates rigid bodies
  behind world-specific, generation-checked handles. Removal deletes incident
  forces before deleting the body; queued commands cannot act on reused slots.
- Dynamic, fixed and velocity-prescribed kinematic bodies have explicit motion
  modes. Body descriptions validate geometry, density, friction, pose and mass
  range. General GPU world requests fail explicitly instead of silently running
  on the CPU under a GPU label.
- The world applies timestamped impulse commands at simulation boundaries,
  including off-centre torque, and retains a replay log. Reset clears pending
  commands and time while invalidating old handles.
- One fixed-step clock retains excess elapsed time when a frame exhausts its
  substep budget. Pausing neither accumulates nor consumes simulation time.
- All bodies in existing `AvbdToy` recipes are now allocated by the world and
  advanced through its clock. The vendor linked-list state remains authoritative;
  there is no duplicated state array or GPU mirror. Explicit reference access is
  temporary migration infrastructure, not the final device-independent API.
- `scenes/rigid_recipes.*` provides append-only tower and pendulum constructors.
  The playable **Shared physics world** scene (`?scene=14`, native `--scene 14`)
  combines these recipes with the common floor. It supports dragging, nudge and
  reset on the CPU in both browser renderers.
- `world_tests.cpp` checks lifecycle/stale handles, foreign handles, force cleanup,
  off-centre commands, frame-partition-independent replay, pause/backlog handling,
  static/kinematic distinction, input validation and coexisting assemblies.

The existing elastic, sand and slime classes still own separate clocks and toy
boundaries. They have not been migrated merely because the rigid class has been.
Existing pointer-based joints, grabs, gear logic and direct state edits also need
conversion to generic handles/commands. The original foundation had no new coupling
pair; the attachment increment described below adds partial AVBD–XPBD interaction.

## GPU residency evidence

`tests/webgpu_residency.cjs` intercepts actual browser GPU calls without changing
production buffer usage. It records uploads by buffer, device buffer allocation,
compute dispatches by pipeline, host-readable copies, read mappings, queue
completion requests and browser frame intervals. A real drag exercises the
interaction path. An isolated scratch-buffer copy/map is deliberately injected
afterward and must cause the detector to reject the contaminated measurement.

The initial 120-frame samples on each existing GPU scene recorded:

| Scene | Compute dispatches | State uploads | Read mappings / staging readback / queue waits | New buffers during sample |
| --- | --- | --- | --- | --- |
| 27-node XPBD lattice | 156 | 0 bytes | 0 / 0 bytes / 0 | 0 |
| 33-node AVBD cord | 6,084 | 0 bytes | 0 / 0 bytes / 0 | 0 |

Both deliberate readback probes were detected. These are baseline samples for
existing specialisations, not the plan's 10,000-frame mixed-world audit. Array
labels prefixed `physics-state-` are reserved for new authoritative state buffers
so future upload checks can recognise them. All new device state buffers must be
labelled; extend coverage as resource APIs and backends are introduced.

After the world migration, a longer run covered 601 lattice frames (638 compute
dispatches) and 600 cord frames (24,804 dispatches), again with no state upload,
read mapping, host-readable staging copy or queue completion request. Both probe
readbacks were detected. Counts vary with application timing and are evidence of
execution, not fixed expected iteration totals per rendered frame.

Measured resident buffer allocation was approximately 13.49 MB for the whole
browser application, excluding textures and driver allocations. Total uploads
included ImGui and graphics uniforms/instances; they are reported separately from
known simulation-state uploads. The audit does not yet isolate the plan's entire
physics-command budget from all render traffic. Browser frame intervals are
presentation-paced and must not be reported as kernel timings.

Hardware observed: Intel Core Ultra 7 270K Plus CPU; NVIDIA RTX 5080 and Intel
integrated graphics present. Chrome 151.0.7922.71 selected the NVIDIA/Blackwell
WebGPU adapter in the audit. The adapter advertised timestamp queries/subgroups,
but the application's device must request features before using them. Full native
device identification remains open; the Sokol trace now reports the compute
capability and storage binding limit.

Inspection of the pinned Sokol public API confirms compute/storage and direct
dispatch/draw entry points. It does not expose general indirect dispatch/draw
entry points in this revision. P3 should start with masked bounded work or add a
narrow backend adapter after capability tests; do not add a counter readback.

## CPU reference fixtures

Native `--gpu-audit-frames 120` tracing on the existing lattice recorded 239
compute dispatches, zero state uploads, zero new buffer allocations and a maximum
of 192 compute-uniform bytes per frame. The current OpenGL backend reported
compute support and 32 storage-buffer bindings. These are Sokol API observations,
not driver wait instrumentation or GPU timestamps. Tracing is opt-in at runtime;
normal application execution does not install the trace hooks.

The equivalent native cord run recorded 9,243 dispatches and at most 2,304 compute
uniform bytes per frame, again with no state upload or new buffer allocation.

`tests/world_benchmark.cpp` creates deterministic 21-, 81- and 321-body tower
worlds, advances 240 steps at 1/120 s with twelve AVBD iterations, validates final
finite state/floor bounds, and emits step-time percentiles as JSON. A first Release
run measured p50 times of approximately 0.109, 0.412 and 1.565 ms respectively.
These are preliminary timings with other processes active, not acceptance numbers
or a GPU comparison. Repeat on an idle named device for performance gates.

Commands and browser prerequisites are documented in [runtime checks](../tests/smoke.md).
Keep raw reports in `build/` or a temporary output directory; do not commit generated
browser captures and build outputs.

## Verification completed for this foundation

- Release CPU suite: physics, AVBD, collectibles and new world checks passed.
- Native Debug suite passed; world checks also passed after the final input-range
  validation changes.
- AddressSanitizer/UndefinedBehaviorSanitizer suite passed; the updated world checks
  were rebuilt and rerun after the final validation changes.
- Native, WebGL2 and WebGPU applications built. All fifteen scene entries passed
  interaction/rebuild browser smoke checks on WebGL2 and WebGPU. The new shared
  scene was visually inspected and shows the pendulum and both towers.
- Native OpenGL lattice/cord API audits exited normally with no graphics validation
  output. The longer browser residency audit passed after the final rebuild.
- The cross-platform CI configuration now includes the world tests. Windows/macOS
  runtime and hardware GPU checks have not been performed locally.

## Next implementation work

1. Finish common scene/state descriptions, command coverage and serialisation;
   remove remaining scene construction and mutable reference access from callers.
2. Extend the staged contact/attachment prototype with general collision geometry,
   general persistent manifolds and full-world CCD; complete the remaining P2 sling gates.
   Preserve the vendored AVBD reference and add rollback/convergence gates.
3. In parallel with that sequence of local work, extend measurement to native
   backends and label/upload accounting. Do not declare P0 complete using only the
   browser specialisations.
4. Proceed through P3–P9 in the original plan, including all six core cross-family
   pairs and the later fluid/field deliverables. The baseline work does not replace
   any of those requirements.

## Portable rigid scene descriptions and managed constraints

The next implementation increment adds `physics_engine/scene.*` and
[the version 1 scene format](scene-format.md). It serialises authored rigid-body
descriptions, point/angular joints, springs and timestep-indexed impulses. Runtime
handles are replaced by scene-local references and regenerated when instantiated.
Loading builds a new world rather than partially overwriting an existing one.

`PhysicsWorld::create_joint` and `create_spring` return generation-checked constraint
handles. Explicit removal, body removal and world reset invalidate those handles;
incident constraints are removed before their body. The shared pendulum recipe
now creates its attachment through this API instead of constructing a vendor
joint directly. Other legacy toy constraints still need migration.

The parser enforces a version, bounded input and element counts, valid physical
parameters, valid references and complete input consumption. Scene order and
same-step command order are preserved. Tests compare joint/spring replay after a
text round trip and under different render-frame schedules, and cover invalid
versions, truncated input, bad references, fixed-body impulses, excessive counts
and explicit rejection of an unsupported GPU world request.

`fidgets_scene_runner` loads and advances scenes headlessly or emits canonical
text. The committed `assets/scenes/shared-mechanisms.fscene` fixture is replayed by
CTest. The full five-test Release suite passed, and the updated world/scene-file
tests passed under ASan/UBSan. Native, WebGL2 and WebGPU builds succeeded.

This format does **not** capture live solver/contact history and is not a checkpoint
format. It does not yet represent deformable/material domains, custom gear/mounted
spring forces or generic commands beyond impulses. These remain required work;
P1 and the full plan remain incomplete. Parsing/serialisation is an explicit
authoring operation, with no new transfers in the GPU simulation loop.

## Shared deformable domain and two-way attachments

See [the attachment implementation and validation notes](rigid-elastic-coupling.md).
The world now owns an XPBD domain with explicit masses, edges, tetrahedra and
rest geometry. Rigid and deformable prediction/finalisation happen once on a
shared substep. An approximate ADMM-style boundary solve exchanges response between
a rigid body's local anchor and an elastic vertex through both solvers.

The new **Coupled elastic supports** scene (`?scene=15`, native `--scene 15`) is
playable on the CPU, suspending a platform from four strands. Heavy balls load it
through AVBD contact. This is an attachment milestone, not the surface-contact
sling or general GPU engine. The P2 status remains in progress.

Verification for this increment: the full six-test Release CPU suite passed;
native Debug and ASan/UBSan world/coupling/scene-file checks passed. Native and
both WASM builds succeeded. All sixteen scene entries passed browser interaction
and rebuild checks in WebGL2 and WebGPU, and the new coupled scene was visually
inspected. No general GPU coupling or ten-minute mixed-material stress result is
claimed by these tests.

## Normal surface contact and the sling

The explicit `frictionless_spheres` collision mode now connects rigid sphere
contact to barycentric XPBD surface response through a unilateral interface solve.
The **Elastic sling** diagnostic (`?scene=16`) uses that response and four
attachments to transfer a caught ball's load into two swinging AVBD supports.
The surface is rendered as a coloured translucent sheet, with visible elastic
edges, suspension rods and frame. See [the coupling notes](rigid-elastic-coupling.md)
for the equations and limitations.

New CPU tests cover impact mass ratios, separation, tangential freedom, a shared
triangle edge, static support, oblique momentum balance and timestep refinement.
A ten-second loaded/unloaded sling comparison measures approximately 0.146 m
maximum support displacement difference, minimum ball height 1.767 m and maximum
interface residual 1.67e-5 m. These are fixture results, not a general stability bound.

This remains a CPU implementation with discrete, substep-frozen contact geometry.
Friction, full shape coverage, persistent feature manifolds, broadphase/CCD,
deformable self-contact and rollback/retry are still required before P2 completes.
The GPU port and its resident collision, coupling and render preparation are still
P3 work; this increment adds no hidden CPU/GPU iteration transfers.

Verification: all six Release CPU tests passed (2.30 s total); Debug and ASan/UBSan
world/coupling/scene-file checks passed. Native, WebGL2 and WebGPU builds succeeded.
All seventeen scene entries passed the browser interaction/rebuild script on both
browser renderers. After the final frame/sheet rendering changes, the sling was
rechecked on both backends for advancing, ball drop and reset, and its WebGPU
screenshot was visually inspected. The oblique-impact angular residual decreased
from 8.24e-4 to 3.94e-4 to 1.67e-4 at timesteps 1/120, 1/240 and 1/480 seconds;
linear residuals remained below 2.2e-4 in that fixture. These tests do not close the
plan's full coupling, GPU residency or long-duration mixed-material gates.

## Tangential friction and sphere spin

The CPU surface interface now has an explicit `frictional_spheres` mode alongside
the normal-only mode. It stamps tangential forces and lever-arm torque into AVBD,
distributes the opposite reaction through XPBD barycentric weights, and projects
the shared tangential multiplier into a Coulomb disk. The normal reaction sets
the disk radius. Sticking/sliding and prescribed translating/rotating rigid motion
are handled within the repeated interface solve without another integration or
post-solve velocity damping. See [the coupling notes](rigid-elastic-coupling.md)
for the actual equations, coefficient mixing, tests and limits.

The sling now selects frictional contact. Its ten-second loaded/unloaded comparison
still catches the ball and transfers load: minimum ball height 1.773 m, maximum
support response 0.137 m and maximum interface residual 2.36e-5 m. A new
`surface_friction` CTest checks analytic impulse/spin response, energy, circular
friction bounds, separation, rolling, kinematic driving and static/sliding thresholds.
The oblique-impact angular residual halves under timestep refinement; exact angular
conservation is not claimed for this discrete frozen-patch prototype.

No GPU physics paths changed. Contact persistence, general shapes, CCD, deformable
self-collision and rollback/retry remain necessary for P2. P3 still requires the
resident device implementation of this coupling and its collision/render paths.

Verification for the friction increment: all seven Release CPU tests passed
(2.47 s total). Debug and ASan/UBSan world, coupling, surface-friction and scene-file
checks passed; the final rotating-kinematic fixture was also rebuilt and passed
in both configurations. Native, WebGL2 and WebGPU builds passed. All seventeen
scenes passed the browser interaction/rebuild script on both browser backends,
and the frictional sling screenshot was visually inspected. Formatting and diff
whitespace checks passed. These results establish this CPU increment, not P2/P3
completion or a general GPU physics result.

## Persistent surface contact identity and warm starting

The CPU sphere/surface path now retains canonical feature keys, non-reused contact
IDs and the actual linked solver forces across substeps. It refreshes geometry,
rescales compatible force estimates when the effective penalty changes and rotates
tangential history into the updated contact plane. Incompatible normals or large
point changes start cold; separation and body/mesh removal unlink stale forces.
Reset clears owned cached forces before deleting the solver participants.

The new `contact_cache` CTest checks identity persistence, canonical duplicate/shared
features, removal/reset/generation changes, world isolation, separation/recontact,
feature transitions, face reversal and a moving contact normal. In a resting
support fixture, reuse reduces the measured interface iteration sum from 1,971
to 1,314 while keeping the settled position within 1e-5 m of the cold solve. The
rotating-triangle fixture reuses history in 79 steps, preserves the tangent plane
and Coulomb bound and differs from the cold trajectory by at most 4.2e-6 m.

The implementation remains a sphere-only CPU cache with linear lookup, discrete
geometry and no cross-feature history matching. General manifold reduction,
contact groups, CCD and rollback-safe commits are still required by P2. The GPU
cache will need bounded resident pools and device sorting/matching in P3.

Verification: all eight Release CPU tests passed (2.18 s total). Debug and
ASan/UBSan world, coupling, friction, contact-cache and scene-file checks passed.
Native, WebGL2 and WebGPU builds passed. All seventeen scenes passed browser
interaction/rebuild checks in WebGPU on localhost and WebGL2 through the LAN
address. The server remained running on `0.0.0.0:8095` with both updated bundles;
LAN HTML requests returned HTTP 200. Formatting and diff whitespace checks passed.
The full plan remains active; these results complete this cache increment only.

## Swept sphere–triangle candidate detection

The CPU surface path now tests initially separated sphere/triangle pairs across
their complete linear predicted trajectories. A bounded conservative-advancement
query supplies the arrival-side normal and barycentric weights to the existing
two-way contact solve, catching fast through-flights that endpoint checks miss.
Swept bounds prune distant pairs. The closest-point calculation now uses double
precision predicates to avoid unstable separating normals near triangle edges.
Every search explicitly distinguishes a hit, a miss and an unresolved numerical
budget; unresolved searches raise an error instead of dropping the contact.

The new `sphere_sweep` test covers analytic face/edge/vertex times, grazing and
near misses, moving/deforming and collapsed triangles, scale/translation, and
budget exhaustion. Its 200 seeded deforming traces include 111 sampled hits with
none missed. Fixed/free sheet fixtures catch a sphere moving 4 m in one prediction;
the free sheet receives the opposite momentum reaction.

This is CPU linear-path candidate detection with a frozen end-of-step response,
not complete event-based CCD. Full-world rollback/retry, geometry refresh,
repeated impacts, other shapes and self-contact remain open. The GPU implementation
must validate its own precision and keep search, candidate counts and failure
flags resident; no new GPU physics or transfers are introduced by this CPU work.
See [the coupling notes](rigid-elastic-coupling.md#linear-swept-sphere-candidates)
for tolerances and velocity/failure limitations.

Verification: all nine Release CPU tests passed (2.04 s). The six relevant Debug
and ASan/UBSan checks passed (6.86 s and 30.98 s). Native, WebGL2 and WebGPU builds
succeeded. All seventeen scenes passed browser interaction/rebuild checks on
WebGL2 through the LAN URL and WebGPU through localhost, and the WebGL2 sling
capture was visually inspected. The server stayed on `0.0.0.0:8095` with both
updated bundles. Whitespace checks passed. P2 and the full plan remain incomplete.

## Shared CPU collision broadphase

An indexed BVH now prunes rigid candidate pairs and sphere/deforming-surface
candidates. The two paths share bounds construction, balanced building, refitting
and stackless traversal. The world retains tree storage, refreshes moving bounds
each step and periodically rebuilds; sorted candidate IDs preserve reference
force insertion and contact order. Rigid-only worlds now use the staged AVBD path
with this broadphase, while the unchanged vendor solver remains the independent
all-pairs reference.

The `broadphase` fixture compares tree queries with exhaustive bounds tests,
checks a 600-step trajectory against the vendor solver, and exercises empty,
degenerate, invalid, moving and changing-count inputs. A sparse 1,024-body world
produces zero candidate pairs with 21,504 node visits. A sphere querying 1,024
surface triangles produces one candidate with 21 node visits; its response
matches a single-triangle fixture through impact and persistent contact.

The world exposes candidate/node-visit counters through CPU diagnostics; the
Physics & camera panel and headless benchmark report them. See
[the broadphase notes](collision-broadphase.md) for construction, ordering,
complexity and numeric limits. Rigid contact remains discrete, the surface
response still freezes patches for a step, and the BVH is not yet GPU-resident.
General narrowphase/manifolds, filtering/groups, rollback/retry and the remaining
P2 gates are still open. This does not complete P3 or any later material phase.

Verification: all ten tests passed in Release (2.29 s), Debug (24.79 s) and
ASan/UBSan (112.26 s). Native and both browser builds succeeded; all seventeen
scenes passed interaction/rebuild checks in LAN WebGL2 and localhost WebGPU.
Visual inspection exposed a minimum-viewport-height issue with expanded controls;
the viewport now fits the remaining space. After that layout adjustment, all
three apps were rebuilt and diagnostics/portrait rendering was rechecked on
both browser backends. The portrait view keeps the scene and backend footer visible.
The server remained on `0.0.0.0:8095`. Diff whitespace checks passed.

The headless benchmark now records mean broadphase candidate/node-visit counts.
Its 21/81/321-body tower fixtures averaged 48/192/768 candidates per step.
A preliminary timing sample is stored in `build/physics-tests/broadphase-benchmark.json`;
concurrent builds/tests were active, so it is not a performance acceptance result.

## Collision policy and connected interaction groups

Rigid bodies and deformable domains now carry category/mask/group filters.
The CPU broadphase and surface path apply them before narrowphase, and boundary
edits immediately unlink newly excluded cached contacts. Joints and attachments
remain explicit connections. A reverse body-handle registry supplies filters
without a linear slot search per pair and is maintained across removal/reset/reuse.

The world can now extract responsive interaction groups through constraints and
contacts. Shared fixed/kinematic boundaries do not merge independent assemblies;
responsive supports, springs, attachments and active contacts do. The snapshot
excludes ignore-collision forces, records world anchors, removes duplicate boundary
references and updates naturally after topology/filter edits. Domains currently
form conservative graph vertices; per-vertex partitioning and scheduling remain open.
See [the interaction notes](interaction-groups.md) for exact semantics and limits.

Scene serialization writes version 2 with initial rigid filter fields, reads
version 1 with defaults, and rejects out-of-range bit masks/groups. The headless
runner also reports the interaction-group count. Runtime filter edits are still
synchronous CPU edits, not queued/replayed commands. General material and live
checkpoint serialization, group scheduling/sleeping, and resident GPU graph and
filter execution remain unfinished. No GPU execution path or transfer changed.

A retirement regression exposed a stale managed handle after AVBD internally
deleted a broken joint. The staged solver now notifies the world before deletion
so the constraint slot is invalidated. The test covers graph splitting, retirement,
repeated removal and slot reuse. The vendored reference remains unchanged.

Verification: all eleven Release tests passed after the retirement fix (2.20 s).
The full Debug and ASan/UBSan suites passed (25.43 s and 113.10 s); after the final
retirement change, the five affected world/coupling/broadphase/interaction/scene
checks were rebuilt and passed again (7.89 s and 34.73 s). Native and both browser
builds succeeded. All seventeen scenes passed interaction/rebuild checks through
LAN WebGL2 and localhost WebGPU; the WebGL2 sling capture was visually inspected.
The existing version 1 example replay reports two groups and canonicalises to
version 2. Formatting and diff whitespace checks passed. Both updated browser
bundles remain served on `0.0.0.0:8095`; the full implementation plan remains open.

## Transactional CPU world steps

The world now snapshots mutable rigid, force, XPBD, attachment, contact, command,
handle and clock state before applying a step. Inactive forces are retained while
unlinked until acceptance. Exceptions and non-finite final state/history restore
original ownership, force identity/list order, cached multipliers, handles,
commands and diagnostics. New forces are discarded, contact sequence allocation
is restored, and BVH scratch is invalidated for rebuilding.

The generic engine registers exact history adapters for its supported force types;
the application separately registers gear and mounted-spring history. Unknown
force types fail before prediction, and public world edits during a tentative
step are rejected. The vendored reference remains unchanged. See
[transactional stepping](transactional-stepping.md) for the adapter contract,
saved state and restoration guarantees.

The new `transactions` fixture injects initialisation/primal/dual/validation errors,
non-finite response and an in-step edit. It verifies existing/new contact lifetimes,
retired joints, full original field images, replay, rejected-command counts and
backlog. A failure after an earlier accepted step preserves that step, then resumes
to the same trajectory as a clean run. Current snapshots allocate on the CPU;
bounded timestep retries, finite-but-inaccurate solve rejection, application fault
controls and resident device rollback remain unfinished. The full plan stays open.

## Bounded CPU timestep retries and fault recovery

A rejected clock interval now restores its checkpoint and retries with 2, 4, …
uniform smaller substeps, within a configurable 0–8 halving budget (default 3).
Commands apply once at the original interval boundary, and only a completely
accepted interval advances the clock. Deferred retirement spans all its physical
substeps, including forces created and retired within the same attempt. Exhaustion
restores the interval entry state and leaves elapsed time pending.

The world distinguishes retryable numerical/collision failures from programming,
configuration, ownership and allocation errors. A positive configured interface
residual limit rejects finite but inaccurate coupling, using both the final primal/
friction residual and the final interface displacement update. Zero retains legacy
residual-only reporting; it is not a declaration that all finite solves are accurate.
The application displays exhausted numerical faults, pauses without accumulating
new wall-clock time, and offers explicit retry or rebuild. Attempt/committed-substep
counts are visible in physics diagnostics.

Attachment penalties now use the actual substep; compatible force history and
surface penalty rescaling remain consistent with the clean small-step reference.
Authored scene version 3 records the retry and acceptance policy. Versions 1 and 2
remain readable with retries disabled, preserving their prior fixed-step behaviour.
See [transaction and retry details](transactional-stepping.md).

Tests compare successful retries to clean small steps with off-centre, stale and
future impulses, moving/rotating boundaries, elastic attachments and surface cache
history. They reject a later small step after prior contact/joint retirement and
exercise a new contact created and retired within one attempt. A real one-iteration
attachment fixture triggers residual-driven subdivision and matches its reference;
an unattainable limit restores after exhaustion. Application tests cover pause,
backlog recovery and rebuild, and reject unexpectedly paused collectibles.

Browser failure testing exposed that Emscripten exception catching was disabled.
Both builds now compile and link with `-fexceptions`; standalone Node/WASM
transaction and collectible tests run against the same physics library and are
included in web CI. Passing normal browser rendering alone did not prove rollback
worked, so WASM fault injection is now an explicit gate.

This is the CPU retry implementation. It does not implement resident GPU snapshots,
retry masks, overflow handling or asynchronous faults, and does not replace full
collision coverage/CCD or calibrated energy, penetration and operating-range gates.
P2, P3 and the complete implementation objective remain open.

Verification: all twelve Release, Debug and ASan/UBSan tests passed (2.41 s,
27.29 s and 124.71 s). Native and both WASM applications built. Transaction and
collectible fixtures passed as WASM/Node executables with Emscripten 3.1.69 and
6.0.9, including deliberately injected failures and recovery. All seventeen
scenes passed interaction/rebuild browser checks on LAN WebGL2 and localhost
WebGPU; the updated WebGL2 diagnostics capture was visually inspected. Formatting
and diff whitespace checks passed. Both pages returned HTTP 200, and the server
remained on `0.0.0.0:8095`. These checks establish this CPU retry increment, not
full-plan completion or GPU-resident retry.

## Box contact and torque on deformable surfaces

The CPU surface path now accepts oriented boxes alongside spheres through the
explicit `frictional_shapes` policy. An engine-owned SAT/closest-feature query
provides a bounded box/triangle manifold, barycentric surface witnesses and stable
box feature keys. The shared surface adapter adds the normal angular Jacobian and
matching opposite XPBD reaction, while retaining tangential friction and sphere
specialisation. Persistence, filter invalidation and transactions include box keys.

The sling has a **Block** control. Its attachment rails are explicitly excluded
from sheet collision because the authored edge vertices lie inside them; the
attachment solve owns those connections. Other box and sphere contacts remain
active. A five-second block-load fixture measures approximately 0.136 m maximum
support response and retains the block above 1.83 m. Isolated interface momentum
and energy tests, friction, geometric clipping comparisons and cache/failure tests
are detailed in [box/surface contact](box-surface-contact.md).

Box detection remains discrete and its response patch is frozen for a substep.
Momentum fixtures use isotropic cubes; the retained angular inertia approximation
still needs generalisation/validation for rotating anisotropic bodies.
Compounds, mesh/self contact, full CCD, manifold refresh, calibrated global
acceptance gates and all resident GPU work remain incomplete. This extends P2;
it does not complete the core coupling matrix or P3–P9.

Verification: all thirteen Release tests passed (2.61 s). The twelve existing
Debug and ASan/UBSan checks passed; after correcting the new fixture to expect an
invalid-input exception from the broadphase, the final box/surface check was
rebuilt and passed in both configurations (1.71 s and 7.32 s). Native and both
browser applications built. Box/surface and transaction fixtures passed as
Node/WASM executables with both Emscripten toolchains. All seventeen scenes passed
browser interaction/rebuild checks on LAN WebGL2 and localhost WebGPU, including
the new Block control; the WebGL2 sling capture was visually inspected. Formatting
and diff whitespace checks passed. Both served pages returned HTTP 200 and the
server remained on `0.0.0.0:8095`. The full implementation objective remains open.

## Orientation-aware rigid inertia and gyroscopic motion

The default engine-owned AVBD stages now use the rotated principal-inertia tensor
and an implicit-midpoint/Cayley free predictor. The final angular state comes from
initial world momentum plus the angular impulse represented by the solved inertial
correction, rather than treating midpoint pose displacement as endpoint velocity.
Double local tensor/residual arithmetic avoids systematic float quaternion drift;
public state remains float and no persistent momentum mirror is introduced.

The bounded angular predictor rejects excessive travel or failed convergence into
the existing interval retry schedule. Its history is entirely within already saved
body state. The unchanged vendor solver and an explicit retained-reference staged
mode remain available for independent broadphase-order checks. All shared worlds
use the new rotation model, including older authored scenes loaded by this engine.

The new `rotation` fixture covers free-top conservation and RK4 refinement,
constant torque, world-frame covariance, off-centre commands, subdivision and
exhaustion. Box/surface momentum tests now also cover a rotating rectangular body
with unequal principal inertias; the playable Block control uses a rectangular
shape. See [rigid rotation](rigid-rotation.md) for equations, measured errors and
limits. This resolves the inertia approximation noted in the preceding increment;
it does not implement resident GPU angular dynamics, general CCD or the remaining
P2–P9 acceptance gates.

Verification: all fourteen Release, Debug and ASan/UBSan tests passed (2.66 s,
30.69 s and 134.68 s). Native and both WASM applications built. Rotation,
box/surface and transaction fixtures passed as Node/WASM executables under both
Emscripten toolchains, with the same reported rotation metrics. All seventeen
scenes passed interaction/rebuild browser checks through LAN WebGL2 and localhost
WebGPU; the rectangular block in the WebGL2 sling was visually inspected.
Formatting and diff whitespace checks passed. Both browser pages returned HTTP
200 and the server stayed on `0.0.0.0:8095`. No GPU-resident physics or full-plan
completion is claimed by this CPU rotation increment.

## Resident integer GPU work-list infrastructure

`physics_engine/compute/primitives.*` now provides pooled multi-workgroup unsigned
exclusive scan/total reduction, stable predicate compaction, stable 1–32-bit radix
sorting and device output-count promotion. Metadata, prefixes, overflow flags,
scatter addresses and records remain on the device. Configured capacities choose
a bounded dispatch schedule; no active-count readback controls its submission.
An overflow or upstream error makes the result invalid and suppresses scatter.

Scan tiles contain 128 lanes and recurse across workgroups. Scratch and parameter
views are retained across calls. Moving capacity/bit/level constants into a static
GPU parameter buffer eliminated the initial padded uniform traffic (up to 115,200
bytes per two-sort fixture chain). At capacity 65,537 the workspace uses 4,220,944
storage bytes including parameters, excluding caller buffers and graphics resources.

Native testing found and resolved a read-to-write ordering problem in the pinned
Sokol GL hazard tracker through conservative storage declarations. Browser testing
also caught a generated WGSL reserved identifier. The final sources generate GLSL,
HLSL, Metal and WGSL. The shader tool's success alone is not treated as runtime
validation. See [GPU work-list details](gpu-compute-primitives.md) for API/lifetime
rules, the pass access table, capacity policy and performance limits.

The explicit native graphics fixture passed 703 cases on both NVIDIA GeForce RTX
5080 (OpenGL 4.3, driver 595.84) and Mesa llvmpipe (LLVM 21.1.8, Mesa 26.0.3,
OpenGL 4.5). Browser WebGPU on the NVIDIA/Blackwell adapter passed 127 cases and
22,051 dispatches. Its execution intervals measured zero state uploads, uniform
uploads, buffer allocations, readback copies/mappings or queue waits. Initial
uploads and subsequent paused parity readback are explicitly outside those
intervals. Capacities 1, 127, 128, 129 and 65,537, duplicate/high-bit keys, every
key width, hierarchy boundaries, overflow and compaction/count/sort chaining are
covered. Native Linux software execution is now configured in CI; that workflow
has not been run remotely. Windows/macOS runtime validation remains outstanding.

P3 is now in progress. Segmented floating-point reductions, spatial key/bounds and
contact generation, shared device state, general six-DOF AVBD and XPBD, device
rollback and the rest of the original P0–P9 gates remain required. The new adapter
has not been wired into `PhysicsWorld`; its general GPU mode continues to reject.
One-bit radix is a portable correctness baseline with 258 dispatches at capacity
65,537, not a measured performance win or a completed mixed-world residency gate.

Final verification: the 703-case native GPU suite passed again on both drivers
after the parameter-buffer and scratch-alias protections. The final 127-case
WebGPU suite retained the zero-transfer results above. All fourteen Release CPU
tests passed (2.73 s). Native, WebGL2 and WebGPU applications and graphics fixtures
built; all seventeen toy scenes passed interaction/rebuild browser smoke checks
through LAN WebGL2 and localhost WebGPU. Generated shader output reproduced
exactly, C++ formatting and diff whitespace checks passed, and both served app
pages returned HTTP 200. The server remains on `0.0.0.0:8095` for user testing.

## Resident segmented FP32 contributions

`compute/segmented_reduction.*` now gathers indexed four-component contributions,
reduces consecutive equal-key runs across workgroups, and emits compact key/range
descriptors and vector sums. A GPU radix-sort → reduction chain handles arbitrary
key order. Metadata counts, range addresses and errors stay resident; repeated
reductions retain allocations and require no uniform or state uploads.

The 128-lane inclusive scan recursively combines tile totals and then applies
parent prefixes. Head indices and counts travel with vectors, providing unique
segment output addresses without a separate compaction pass. An additional error
fold covers every prefix level after offsets, including intermediate overflow
that a finite final total would hide. Invalid indices are checked before loading,
non-finite input bits before conversion, and exact finite-range gaps before
equal-sign addition. Subnormal inputs/results follow an explicit zero policy.
See [segmented reduction](gpu-segmented-reduction.md) for the ABI, pass access table,
numerical contract, tests and limits.

At capacity 65,537, the reducer owns 6,334,064 storage bytes and submits twelve
dispatches. A single run spanning all 65,537 contributions differed from the
double-precision reference by at most 2.98023224e-5 in the native NVIDIA fixture.
The indexed, sorted paired-contribution fixture routes 65,536 contributions to
62 keys, checks net cancellation, and measured at most 2.5331974e-5 error in an
individual reduced component. These are accumulation checks, not complete-world
momentum/energy validation or performance measurements.

The graphics suite now contains 805 native fixtures: the existing 703 integer
cases plus 102 reduction cases (34 inputs, each unsorted, sorted on GPU, and
sorted with repeated reduction). All passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. The browser WebGPU
suite passed 229 fixtures, including the same 102 reductions, on NVIDIA/Blackwell.
Its 39,967 dispatches had zero state/uniform uploads, buffer allocations, copies,
read mappings or queue waits in the measured execution intervals. Explicit setup
uploads and paused parity readback remain outside those intervals. Linux CI's
existing graphics-fixture invocation includes the new tests automatically; remote
CI and native Metal/D3D11 runtime validation have not been performed here.

The CPU Release suite's fourteen tests passed (2.67 s); native, WebGL2 and WebGPU
applications and fixtures built. Spatial keys, bounds/contact generation, device
world/solver integration and all other unfinished P0–P9 gates remain required.
The shared `PhysicsWorld` still explicitly rejects general GPU execution.

Both rebuilt browser bundles passed all seventeen scene interaction/rebuild
checks through LAN WebGL2 and localhost WebGPU. Shader regeneration reproduced the
checked-in header exactly; C++ formatting, JavaScript syntax and diff whitespace
checks passed. Both app pages returned HTTP 200 and the testing server remains on
`0.0.0.0:8095`. This completes the segmented-accumulation increment, not the full
engine plan or P3's general GPU-world exit gate.

## Resident GPU broadphase candidates

`compute/broadphase.*` now builds a complete balanced BVH over device-sorted
30-bit Morton keys. It generates filtered AABB candidates using stackless
bounded queries, a resident count/scan and a second traversal into unique output
ranges. Input counts, query counts, offsets, validation flags and candidate counts
remain on the device. Repeated builds retain allocations and require no uniform
or state uploads. The workspace includes 15,760,416 storage bytes at capacity
65,537 with a 65,536-pair pool, excluding input buffers and driver allocations.

Bounds validation rejects nonfinite/reversed coordinates before arithmetic;
subnormal endpoints expand outward to avoid lost overlap on FTZ backends. Signed
collision groups and both category/mask directions match the CPU filter. Pair
pool exhaustion, integer total overflow or traversal-budget exhaustion invalidate
the complete result and suppress scatter. No partial candidate set is published
as valid. The [broadphase report](gpu-broadphase.md) specifies layouts, access
ordering, diagnostic lifetime and the limits of this balanced Morton hierarchy.

The added 28 inputs each run in three modes, including a GPU producer that moves
129 proxies between builds and changes their graph from zero to 64 pairs.
Independent C++ and JavaScript sweep oracles compare complete canonical pair
sets, including dense overlap, mixed sizes, filters, invalid inputs, extreme
coordinates and 65,537-object cases. Coexisting primitive workspaces now have
distinct capture labels, fixing a browser fixture that otherwise inspected a
different workspace's same-named buffer.

All 889 native graphics fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. All 313 browser
WebGPU fixtures passed on NVIDIA/Blackwell, including 84 broadphase cases. The
67,373 audited dispatches made zero buffer allocations, state/uniform uploads,
copies, mappings or queue waits during execution. Setup and paused parity reads
are explicit exceptions outside those intervals; this is not yet the mixed-world
10,000-frame audit. Native Metal/D3D11 runtime parity and remote CI remain untested.

All fourteen Release CPU tests passed (2.63 s). Native, WebGL2 and WebGPU targets
built, generated broadphase/producer headers reproduced exactly, and C++ format,
JavaScript syntax and diff whitespace checks passed.
All seventeen scenes passed interaction/rebuild/render checks in both rebuilt
browser bundles. The LAN WebGL2 and localhost WebGPU pages returned HTTP 200;
the user testing server remains on `0.0.0.0:8095`.

This increment generates AABB candidates only. World pose/surface bound
generation, narrowphase, persistent generation/feature keys, contact history,
device world failure/retry and general AVBD/XPBD GPU solves remain required.
`PhysicsWorld` continues to reject general GPU execution. P3 and the complete
P0–P9 objective remain open.

## Device state to collider bounds to candidates

`compute/bounds.*` now produces current and swept AABBs directly from indexed
device positions and orientations. It covers spheres, oriented boxes, deforming
triangles and capsule segments. State buffers contain separate position and
quaternion ranges; shared vertex indices preserve surface connectivity. A
hierarchical error reduction validates the entire proxy set before downstream
broadphase work. Counts and errors stay resident, and repeated builds reuse
buffers and immutable parameter views.

Swept vertex/centre envelopes assume linear trajectories. Swept boxes use their
half-diagonal radius, covering intermediate rotations that endpoint box unions
can miss. Raw-bit geometry/index/count checks and a declared coordinate range
prevent invalid arithmetic from becoming plausible bounds. Numerical padding
allows FP32 rounding and FTZ; it is separate from physical contact margin.
See [collider bounds](gpu-collider-bounds.md) for layouts, pass access, numeric
limits and remaining CCD/world integration. At capacity 65,537, this stage owns
2,106,512 storage bytes and submits five dispatches, excluding caller state and
the separate candidate generator.

The added 41 inputs run once, twice, and through repeated bounds/broadphase chains.
The resulting 123 checks cover every proxy kind, sweeps, rotations, quaternion
scales, poisoned padding, invalid state and late errors across workgroups.
Independent double references check geometry containment and bounded padding,
including all eight rotated box corners. A GPU-only producer moves 129 sphere
samples between chains, changing the graph from zero to 64 canonical pairs with
no CPU reconstruction of poses or bounds. The standalone fixture's shader pool
is explicitly sized for all primitive/reduction/broadphase/bounds programs to
coexist.

All 1,012 native graphics checks passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. All 436 browser
WebGPU fixtures passed on NVIDIA/Blackwell. Across 80,814
audited dispatches, execution made zero buffer allocations, state/uniform
uploads, copies, mappings or queue waits. Setup and paused debug validation are
outside those execution intervals. This still does not meet the complete-world
10,000-frame audit or demonstrate a physics speedup.

All fourteen Release CPU tests passed (2.62 s). Native, WebGL2 and WebGPU targets
built; generated collider/producer headers reproduced exactly, and C++ formatting,
JavaScript syntax and diff whitespace checks passed. General GPU `PhysicsWorld`
creation remains unsupported: narrowphase, contact history, six-DOF AVBD, global
XPBD and their world scheduling/render integration are still required. The full
P0–P9 objective remains open.

Both rebuilt browser bundles passed all seventeen scene interaction, rebuild and
render checks. The server remains on `0.0.0.0:8095` for LAN testing. Native
Metal/D3D11 runtime parity and remote CI have not been verified locally.

## Resident sphere/box narrowphase

`compute/narrowphase.*` now turns device candidate pairs into compact discrete
sphere–sphere, sphere–box and box–box contact geometry. The port retains the CPU
reference's face/edge SAT selection, clipped face manifolds, edge support and
sphere containment behaviour. World witnesses and an A-to-B normal/separation
are generated in a translated pair frame. Vendor sources remain unchanged; the
adapted shader retains the original collision implementation's permission notice.

The stage counts contacts, reduces geometry errors, scans offsets and recomputes
manifolds into unique reserved ranges. A second error reduction gates final
publication. Scatter must agree with each reserved count before writing; pool,
local manifold or count/scatter faults invalidate the complete contact set.
Unknown proxy encodings and unsupported shape pairs fail explicitly. Geometry
arrays, counts, offsets and error flags remain resident, with immutable parameter
views and retained allocations. At 65,537 candidate capacity and a 262,144-contact
pool, this workspace reports 22,056,112 storage bytes, including its scan scratch.

The [narrowphase report](gpu-narrowphase.md) specifies the ABI, error/ownership
contract, reference tolerances, margin distinction and limits. Feature tokens are
provisional reference identifiers, not generation-aware persistent friction keys.
Box–box detection remains discrete overlap; sphere contact uses explicit geometry
margins. Surface/segment narrowphase, compounds and CCD remain unfinished. This
stage generates geometry, not forces, friction updates or a general GPU world.

The added 42 fixtures run in three modes (126 checks), including a complete
state → bounds → broadphase → narrowphase chain for valid inputs. A GPU-only
position edit creates a contact between calls. Cases cover face and edge
manifolds, a 64-pair orientation sweep, mixed pairs, 127/128/129 boundaries,
16,385/65,537 candidates, translated/scaled-quaternion state, poison and late
errors, unsupported pairs, bad counts/indices and contact-pool exhaustion.
The separately compiled retained CPU collision routines provide a paused oracle
before audited GPU work, with independent participant/count and unit-normal/gap
checks. This oracle is confined to the graphics fixture, not a production CPU
mirror. Contact geometry comparisons allow documented FP32 tolerances and do not
require bitwise feature tokens at numerical clipping ties.

Invocation-private manifold arrays avoid the pinned WGSL translator's aggregate
function argument failure. Real WebGPU validation also caught and fixed a field
name reserved by current WGSL. After those fixes, all 1,138 native graphics
fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver 595.84 and Mesa llvmpipe/
LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. The complete browser suite passed 562 fixtures
on NVIDIA/Blackwell. Its 88,029 dispatches had zero execution-time buffer
allocations, state/uniform uploads, copies, mappings or queue waits. Setup and
paused parity reads remain separately scoped exceptions. These geometry tests
do not establish solver conservation, long-run stability or a physics speedup.

All fourteen Release CPU tests passed (2.66 s). Native, WebGL2 and WebGPU targets
built; both new shader headers regenerated exactly. C++ formatting, JavaScript
syntax and diff whitespace checks passed. P3 still requires persistent contact
history, six-DOF AVBD, general multi-workgroup XPBD, surface coupling and world
scheduling/render integration. The full P0–P9 objective remains open.

All seventeen scenes passed interaction/rebuild/render smoke checks in both
rebuilt browser bundles. LAN WebGL2 and localhost WebGPU returned HTTP 200; the
server remains on `0.0.0.0:8095` for user testing. Native Metal/D3D11 runtime and
remote CI remain unverified locally.

## Resident six-DOF rigid primal iteration

`compute/rigid_primal.*` now combines world-space inertial terms and supplied
force Hessians/gradients in a coupled translation/angular solve. Diagonal
scaling, checked Cholesky pivots, a normalised residual and correction budgets
control acceptance. It applies the CPU stage's Cayley quaternion update and
preserves exact rest orientation. The new [primal report](gpu-rigid-primal.md)
specifies layouts, numeric admission ranges, pass ownership and limitations.

The complete body batch is proposed into scratch, then a hierarchy reduces errors
before pose commit. A late error leaves all authoritative poses byte-identical,
including otherwise valid bodies. Counts, step settings and errors stay on the
GPU. Repeated calls reuse allocations and immutable reduction parameter views;
execution requires no uploads, uniform updates, copies, mappings or queue waits.
At 65,537-body capacity this stage owns 3,154,848 storage bytes and submits six
passes, excluding caller state and force blocks.

The 43 new fixtures run in three modes (129 checks). They compare against the
retained CPU AVBD primal stage, including dense translation/angular cross blocks,
fixed and inactive poisoned entries, quaternion scales/signs, 127/128/129,
16,385/65,537 bodies, numeric limits, indefinite and small-pivot matrices,
residual/correction rejection and late batch failure. A GPU-only off-centre load
translates and rotates a sphere; its updated pose flows through resident bounds,
broadphase and narrowphase to produce a box contact. The collision reaction is
not yet solved in that fixture. Reference data and debug staging reads are
explicitly outside execution audit intervals.

The complete WebGPU suite passed 691 checks on NVIDIA/Blackwell. Across 89,145
GPU dispatches, audited execution performed zero buffer allocations, state or
uniform uploads, readbacks, mappings and queue waits. All fourteen Release CPU
tests passed (2.66 s). These checks establish this stage's parity and residency,
not full-world stability, speedup or the plan's 10,000-frame mixed-world audit.

General GPU world creation remains unsupported. Primal inputs currently come from
fixture linearisation or a device load producer; P3 still needs inertial and
gyroscopic prediction, velocity updates, force/Jacobian assembly, joints,
dual/penalty/friction history, conflict-safe scheduling, global XPBD coupling,
world transactions, picking/sleeping and resident rendering. The full P0–P9
objective remains open.

All 1,267 native graphics fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. Native, WebGL2
and WebGPU builds succeeded. Both new generated shader headers reproduced
exactly; C++ formatting, JavaScript syntax and diff whitespace checks passed.
Native Metal/D3D11 runtime parity and remote CI remain unverified locally.

All seventeen scene interaction/rebuild/render checks passed in each rebuilt
browser bundle. The testing server remains on `0.0.0.0:8095`; the LAN WebGL2
page returned HTTP 200. No commit or push was made for this increment.

## Resident rigid prediction and velocity reconstruction

`compute/rigid_integration.*` now brackets the primal solver with inertial
prediction and velocity reconstruction. Dynamic translation includes vector
gravity and an adaptive warmstart. Free asymmetric rotation uses a bounded Euler
midpoint solve in body coordinates and its matching Cayley orientation update.
A pivoted nonsymmetric solve handles the angular predictor; the primal stage
retains its separate SPD solve. Final angular velocity combines initial world
momentum with the solved correction's angular impulse.

Working and inertial poses remain in device buffers. Original poses and velocities
stay untouched until a global error reduction accepts the complete step. Errors
from prediction, intervening primal work or final speed checks prevent both
arrays from committing. Fixed bodies retain every state bit; prescribed bodies
advance at their supplied linear/angular velocities. Host lifecycle checks reject
missing or duplicate begin and mismatched finish, without reading GPU counters.
The [integration report](gpu-rigid-integration.md) records the ABI, equations,
admission ranges, pass dependencies and transaction boundary.

The 30 new cases execute one, two and multiple complete device steps (90 checks),
including two 512-step asymmetric-spin runs and up to 65,537 moving/rotating bodies.
The retained CPU AVBD stages provide paused dynamic-state comparisons. Separate
ballistic, angular momentum and energy checks bound the fixture behavior. Tests
also cover prescribed/fixed mixtures, poisoned unused data, vector gravity,
quaternion scales/signs, invalid counts/settings, angular travel rejection,
primal failure and late velocity rejection. Rejected steps preserve every pose
and velocity word. These tests use supplied zero/constant force blocks; contact
and joint assembly have not been implemented by this increment.

At capacity 65,537, integration owns 8,397,824 storage bytes and submits five
prediction plus seven finish/commit dispatches. Two separate primal iterations
add twelve dispatches. Buffers and aligned parameter views persist across calls;
normal execution has no allocation, upload, mapping, readback or queue wait.

This extends the resident rigid pipeline but does not enable generic GPU world
creation. P3 still requires contact/joint Jacobians and force assembly,
dual/penalty/friction histories, conflict-safe scheduling, global XPBD coupling,
world adapters/transactions, picking/sleeping and render preparation. The current
transaction covers rigid poses and velocities, not histories, other materials,
world time or retry bins. Full P0–P9 implementation remains open.

All 1,357 native graphics checks passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. The complete
WebGPU suite passed 781 fixtures on NVIDIA/Blackwell. Across 128,465 audited
compute dispatches, execution made zero buffer allocations, state/uniform
uploads, readbacks, mappings or queue waits. All fourteen Release CPU tests
passed (2.65 s). These results do not establish a physics speedup or satisfy the
full-world 10,000-frame audit.

Native, WebGL2 and WebGPU targets built. The new shader header regenerated
exactly for the pinned four-language compiler invocation; C++ formatting,
JavaScript syntax and diff whitespace checks passed. Native Metal/D3D11 runtime
parity and remote CI remain unverified locally.

Both rebuilt browser bundles passed all seventeen scene interaction, rebuild and
render checks. The server remains on `0.0.0.0:8095` for LAN testing; the LAN
WebGL2 page returned HTTP 200. No commit or push was made for this increment.

## Resident constraint adjacency and coloring

`compute/constraint_schedule.*` now expands device constraint edges into stable
sorted directed adjacency and colors writable vertices in global GPU passes.
Each vertex waits for higher-priority neighbors and chooses the first available
color. A color contains no edge between writable participants. The result matches
sequential priority-ordered greedy coloring, without relying on workgroup-local
barriers for global dependencies. Fixed vertices are excluded from the conflict
ordering while their adjacency remains available to future force gather kernels.

Counts, validation flags, adjacency ranges, colors and assignment rounds remain
resident. A shared radix sorter and hierarchical reductions produce the output.
Count/index/flag failures and exhausted round/color budgets invalidate the entire
schedule; metadata publishes zero valid colors. Repeated builds reuse allocations
and aligned immutable parameter views. The [schedule report](gpu-constraint-schedule.md)
specifies the input/output ABI, ordering proof, pass access and limits. At 65,537
vertices and 65,536 edge capacity, the workspace owns 15,797,504 storage bytes.
Assigned vertices skip neighbor reads but still copy ping-pong records, and
high-degree adjacency scans remain serial within an invocation.

The 33 new cases run in three modes (99 checks), including paths, cycles, stars,
a 33×33 grid, complete 32/64-vertex graphs, a 65-vertex palette failure,
131,072 vertices, 65,537 duplicate edges, poison, fixed/dynamic mixtures and
late validation failures. The paused CPU oracle uses sequential greedy ordering;
independent checks also reject every same-color writable edge and verify unique
ownership of every directed arc. A GPU edge producer turns 129 isolated vertices
from one color into a path using three colors in five rounds.

An end-to-end failure fixture predicts and solves two rigid bodies, captures the
changed working pose on the GPU, then exhausts a one-color graph budget. The
same device error metadata reaches rigid integration finish and prevents any
pose or velocity commit. This extends the tested transaction chain, but does not
yet execute a successful colored contact solve. Force/Jacobian assembly and the
application of colors to primal iterations remain unfinished.

The standalone fixture now reserves 128 shader and pipeline slots so all compute
families coexist. A full native run exposed the previous pipeline-pool limit;
the adjusted pool then passed the expanded suite. Scalar atomic error fields
retain the shared 16-byte ABI and avoid the pinned shader translator's inability
to take an atomic address of a vector component. Vendor sources are unchanged.

General GPU world creation remains unsupported. P3 still needs colored force/
primal execution, joint/contact dual and friction histories, global XPBD coupling,
world adapters and complete transactions, picking/sleeping and resident rendering.
The full P0–P9 objective remains open.

All 1,456 native graphics fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. The full browser
WebGPU suite passed 880 checks on NVIDIA/Blackwell. Across 171,637 audited
dispatches, execution made zero buffer allocations, state/uniform uploads,
readbacks, mappings or queue waits. All fourteen Release CPU tests passed
(2.67 s). These checks do not establish full-world stability, speedup or the
10,000-frame mixed-world audit.

Native, WebGL2 and WebGPU targets built. Both new generated shader headers
reproduced exactly; C++ formatting, JavaScript syntax and diff whitespace checks
passed. Native Metal/D3D11 runtime parity and remote CI remain unverified locally.

Both rebuilt browser bundles passed all seventeen scene interaction, rebuild
and render checks. The server remains on `0.0.0.0:8095` for LAN testing; LAN
WebGL2 and local WebGPU pages returned HTTP 200. No commit or push was made for
this increment.

## Resident colored AVBD joint solving

`compute/rigid_joints.*` now connects resident constraint colors to six-DOF force
gather and primal execution. It implements the retained reference's linear
ball-socket constraint and optional angular lock, with finite/hard stiffness,
off-center torque, geometric stiffness, warm starting, dual/penalty updates and
fracture. The vendor reference remains unchanged. General hinge/gear/motor/limit
laws and contact/friction assembly are still separate work.

The GPU holds starting constraints, current multipliers/penalties, compact
adjacency descriptors and committed generation-checked history. Every color
assembles fresh geometry and masks all other body properties to zero mass.
Integration continues to use original properties. The graph's color count and
physics body's output count have distinct device metadata allocations. No color
count, residual or intermediate state is read by the host.

History is committed only after rigid integration's final acceptance gate. Invalid
inputs, graph mismatch or a late velocity rejection preserve poses, velocities
and joint history together. Generation reuse resets old history, including a
previously broken slot. This extends the rigid transaction; world time, commands,
other solver families, contact history and device retries are not yet included.
The [joint report](gpu-rigid-joints.md) specifies storage, pass access, equations,
numerical limits, caller sequencing and validation tolerances.

There are 26 joint cases in three modes (78 checks), with retained CPU AVBD
comparisons and independent pair momentum/response checks. A resident probe
verifies that color execution only updates selected bodies, that property masks
are exact and that every writable body is selected once per sweep. Cases include
130-body graphs crossing workgroup boundaries, a 16-step chain, 32-step spring,
fracture/history reuse, poisoned data and late rejection after history changed.

Position, rotation and velocity checks remain tight. Penalty comparison allows
.02 + .02 times the reference magnitude because beta=1e6 magnifies small FP32
constraint differences over many iterations. On the native NVIDIA chain run,
maximum error divided by one plus reference magnitude was about .00833. The
multiplier gate is .002 + .003 times reference magnitude. Exact integer history
keys, padding, fixed/inactive preservation and rollback remain bitwise checks;
the earlier diagnostic-only history pass has been replaced by these gates.

All 1,534 native GPU fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. All fourteen
Release CPU tests passed (2.62 s). The focused browser WebGPU run passed all
78 joint checks on NVIDIA/Blackwell across 200,025 audited dispatches, including
test probes, with zero execution-time buffer allocations, uploads, uniform bytes,
readbacks, mappings and waits.

The full browser WebGPU suite then passed 958 fixtures across 371,662 audited
dispatches with the same zero-allocation/transfer/wait requirements. The new joint
and color-probe shader headers reproduced exactly from the pinned compiler for
GLSL, HLSL, Metal and WGSL; C++ formatting and JavaScript syntax checks passed.
These checks do not establish native Metal/D3D11 runtime parity, a GPU speedup or
the plan's full-world 10,000-frame audit.

Native, WebGL2 and WebGPU targets built. Both rebuilt browser bundles passed all
seventeen scene interaction/rebuild/render checks; the WebGL2 run used the LAN
address. The elastic sling capture was visually inspected. The server remains
running on `0.0.0.0:8095`, and the LAN page returned HTTP 200. No commit or push
was made for this increment.

General GPU world creation remains unsupported. P3 still needs contact/friction
force assembly and persistent history, remaining mechanical joint types, world
adapters and complete transactions, global XPBD/coupling, picking/sleeping and
resident rendering. P0–P9 completion and the full mixed-world residency/performance
gates remain open.

## Resident contact matching and friction-frame history

`compute/contact_cache.*` now connects narrowphase contact records to owning rigid
body edges and a persistent device history. It uses proxy and body generations,
local geometric anchors, material law and compatible normals to match old points.
Clipping feature tokens are not treated as stable identities. Two stable radix
sorts form complete collider-pair ranges, and mutual nearest matching prevents two
new contacts from inheriting the same history. Ambiguous unmatched points start
cold. Searches are limited to eight points per manifold, with explicit failure
for larger groups.

Matched tangent frames rotate with the contact normal. AVBD multiplier and penalty
components stay in that transported frame. Box–box sticking anchors are retained;
sphere and sliding anchors refresh. Separate geometric anchors keep matching
independent of sticking displacement. Generation/material changes, distant points,
incompatible normals and accepted disappearance retire old history. These are
history and geometry operations; contact force assembly, cone projection,
stick/slip decisions and contact dual updates remain unfinished.

The cache stages eleven records per point and publishes body graph edges/counts
without a host query. Matching selection and history application have separate
passes to avoid reading frames while another invocation changes them. Sorting
faults propagate through both key passes into the final gate. Cache or external
physics errors preserve committed history, sorted indices and live count together.
The caller must run all solver/integration checks before commit; this is not yet
whole-world rollback or validation of arbitrary writes by an external solver.

The [cache report](gpu-contact-cache.md) documents layouts, matching/transport
rules, pass sequencing, numerical limits and remaining integration work. The
32 cases run in three modes (96 checks), covering reorder with changed feature
tokens, one-to-one arbitration, generation reuse, normal rotation, stick/slip,
disappearance, material changes, invalid data, manifold limits and late rejection.
The largest matching fixture has 1,025 pairs. A 129-pair fixture executes poses →
bounds → broadphase → narrowphase → cache entirely on the GPU. Fixture-only GPU
writes simulate prior solver history; they do not establish contact-force parity.

All 1,630 native graphics fixtures passed on NVIDIA RTX 5080/OpenGL 4.3 driver
595.84 and Mesa llvmpipe/LLVM 21.1.8, OpenGL 4.5 Mesa 26.0.3. The initial full
run exposed the standalone fixture's buffer-pool limit when all families coexisted;
its explicit budget is now 256 buffers and 1,024 views, with 128 shader/pipeline
slots. The final full runs passed after that adjustment and sticky-sort-error
propagation. All fourteen Release CPU tests passed (2.62 s).

The focused WebGPU suite passed 96 cache checks on NVIDIA/Blackwell across 47,919
compute dispatches, including the fixture producer, with zero execution-time
allocations, uploads, uniform bytes, readbacks, mappings and queue waits.
P3 still requires contact forces/dual updates, combined joint/contact execution,
world adapters, full transactions, global XPBD/coupling, picking/sleeping and
resident rendering. The full P0–P9 objective remains open.

The final full WebGPU suite passed 1,054 fixtures across 419,581 audited dispatches,
with the same zero-allocation/transfer/wait gates. Native, WebGL2 and WebGPU targets
built. Both cache shader headers reproduced exactly with the pinned four-language
compiler, and C++ formatting, JavaScript syntax and diff whitespace checks passed.
Native Metal/D3D11 runtime parity, contact-force accuracy, full-world stability and
the 10,000-frame mixed-world residency/performance gates remain unverified.

Both rebuilt browser bundles passed all seventeen scene interaction, rebuild and
render checks. The WebGL2 smoke run used the LAN address. The server remains
running on `0.0.0.0:8095`, and the LAN page returned HTTP 200. No commit or push
was made for this increment.

## Resident AVBD contact forces and dual updates

`compute/rigid_contacts.*` now assembles contact gradients and coupled six-DOF
Hessians from current geometry, applies graph colors to primal solves, projects
repulsive normal forces and Coulomb friction, and updates multipliers/penalties
on the GPU. Beginning snapshots original poses and C0 before prediction; one
integration interval contains all color/dual iterations. Finishing transfers only
accepted lambda, penalty and stick state into the prepared cache, followed by the
cache's guarded commit.

The contact equations come from the retained AVBD manifold implementation, which
remains unchanged. The engine explicitly clears stick on open/sliding contacts;
the retained class can leave a stale flag when projection is active. The CPU
fixture calls retained primal/dual code with supplied contact geometry and the
same explicit stick policy. The [contact report](gpu-rigid-contacts.md) specifies
signs, contact-offset penetration, local/world Jacobians, warm starting, pass
access, limits and the required caller sequence.

The 35 cases in three modes provide 105 contact checks. Most compare 1, 8 or 64
iterations of one interval; three run 1, 4 or 32 complete intervals with geometry
regeneration and cache reuse. They include 130 bodies, 129-contact chains, loaded
pairs, moving prescribed boundaries, sliding, off-center torque, mass contrast,
rotating bodies, warm history and late errors. A sphere sliding on a box floor
refreshes its rotating contact anchors and checks conversion to spin plus a
bounded tangential kinetic-energy budget. Its CPU geometry oracle uses exact
sphere/plane witnesses.

Full resident fixtures execute poses → bounds → broadphase → narrowphase → cache
matching → graph coloring → integration prediction → colored force/primal/dual
iterations → velocity acceptance → solver history finish → cache commit. The
32-step/130-body fixture retains authoritative poses, velocities and histories
throughout. A late velocity failure is checked after nonzero contact multipliers
and penalties have been staged; original body state and committed history remain
unchanged. Separate device probes verify color masks and unselected pose bits.
Checks also enforce force cones, penalty limits, pair linear momentum, frictional
slowdown, off-center torque and absence of tensile force.

General GPU world creation remains unsupported. Contact and joint stages currently
consume separate edge domains; their forces must be combined under a shared graph
before mixed mechanical assemblies can run as one GPU world. Restitution/CCD,
timestep-change history policy, world commands/time/retries, global elastic
coupling, remaining material pairs, picking/sleeping and resident rendering also
remain unfinished. The full P0–P9 goal stays open.

Final validation passed all 1,735 native GPU fixtures on both NVIDIA RTX 5080
OpenGL and Mesa llvmpipe, including 105 contact checks. All fourteen Release CPU
tests passed (2.63 s). The full WebGPU suite passed 1,159 fixtures across 678,635
audited dispatches, with zero execution-time allocations, state uploads, uniform
upload bytes, readbacks and queue waits. These component checks do not establish
full-world stability or the planned 10,000-frame mixed-world performance gate.

Native, WebGL2 and WebGPU targets built successfully. The contact shader header
reproduced exactly with the pinned four-language compiler; C++ formatting,
JavaScript syntax and diff whitespace checks passed. Native Metal/D3D11 runtime
parity remains unverified.

Both browser bundles passed all seventeen scene interaction, rebuild and render
checks after the contact update. WebGL2 was tested through the LAN address and
WebGPU through localhost. The server remains bound to `0.0.0.0:8095`; the LAN
HTML, JavaScript and WASM requests returned HTTP 200. UFW was inactive. These
same-host checks do not establish reachability from a second device. No commit
or push was made for this increment.

## Combined joint/contact rigid intervals

`compute/rigid_solve.*` now executes both AVBD constraint domains in one resident
integration interval. Device code derives writable flags, concatenates active
joint/contact edges, colors the union graph, and builds domain-local adjacency.
Both assemblers use those common colors and the same current poses. Their six-DOF
blocks are added before one primal solve, so the inertial block is included once.
Both dual stages run after the color sweep. Rigid integration acceptance gates
joint history and contact lambda/penalty/stick; the caller commits its prepared
contact cache with that same gate.

`ConstraintSchedule::build_adjacency()` preserves endpoint/flag validation and
sorted ranges while skipping unused domain coloring. Configurable labels separate
coexisting graph workspaces. The driver still sorts three graphs and does not yet
cache static adjacency; its [report](gpu-rigid-solve.md) records this memory and
dispatch cost, allocation limits, input ABI, acceptance scope and remaining work.
Prediction and primal settings must use the same timestep. Unselected/stale force
records are not read, selected masks must agree, and the combined blocks pass a
numeric reduction before the primal update.

The 21 cases in three modes provide 63 mixed checks. They compare retained CPU
joint/manifold equations, body trajectories and both histories, including a
135-body/135-constraint graph, hard joints, mass contrast, friction, prescribed
motion, 32 intervals and late velocity rejection. A compute producer introduces
a contact after a two-color joint interval; the next interval observes the new
count and builds the required three-color union without host transfers. This is
a supplied-geometry fixture, not yet a mixed-world collision lifecycle test.

The full P0–P9 goal remains open. General GPU world construction, collision/cache
lifecycle integration with this driver, richer joint types, complete world
transactions and retries, global XPBD/coupling, picking/sleeping and resident
render transforms remain. Shared DEM/MPM and subsequent material/field milestones
also remain unfinished.

Final compute validation passed all 1,798 fixtures on NVIDIA RTX 5080/OpenGL and
Mesa llvmpipe, including all 63 combined rigid checks. The full WebGPU suite passed
1,222 fixtures across 858,069 audited dispatches, with zero execution-time buffer
allocations, state uploads, uniform upload bytes, mappings, readbacks and queue
waits. All fourteen Release CPU tests passed (2.66 s). These are component and
rigid-interval checks, not the planned mixed-world performance/lifecycle gates.

Native, WebGL2 and WebGPU targets built. The schedule, driver and fixture shader
headers reproduced exactly with the pinned four-language compiler. C++ formatting,
JavaScript syntax and diff whitespace checks passed. Native Metal/D3D11 runtime
parity remains unverified.

Both rebuilt browser bundles passed all seventeen scene interaction, rebuild and
render checks. WebGL2 used the LAN address; WebGPU used localhost. The server is
still running on `0.0.0.0:8095`, and the LAN page returned HTTP 200. No commit or
push was made for this increment.

## Authored rigid device world and direct rendering

`compute/rigid_world.*` now owns a complete authored rigid scene on device:
initial body/joint conversion, staged commands, bounds, broadphase, mechanical
exclusion compaction, narrowphase, contact history, shared rigid solving and an
accepted-step clock. The temporary CPU constructor is used only at setup for
shared validation/calibration and unique handle identities; it never steps and
is not retained as a state mirror. Failed intervals preserve body state and time.

Scene 17, the rigid collision board, uses this adapter and the same scene on the
CPU fallback. `SceneRenderer::device_rigids()` consumes current/previous device
poses and immutable shape data directly, using textured sphere/box instancing.
The board supports orbit, pause and replay; body picking/grabbing is not wired.
The [device-world report](gpu-rigid-world.md) records its scope and limitations.

The existing CPU `PhysicsWorld` facade still rejects direct GPU construction.
This adapter currently requires authored joints, zero retry halvings and no
elastic interface; springs and other material domains are explicit unsupported
features. General lifecycle/commands, asynchronous diagnostics, retry/checkpoint
handling, richer joints, CCD and elastic/material coupling remain. P0–P9 stays
open; this is not a claim that the generic engine is complete.

The first native world run caught prescribed-body previous-velocity bookkeeping,
which now follows the CPU world at commit. WebGPU additionally caught `target`
as a reserved WGSL identifier; the command lookup helper was renamed. All 42
world cases then passed on native and WebGPU, including 600 accepted board steps.
The authored board is available for user testing at
`http://192.168.78.116:8095/webgl2/fidgets.html?scene=17` (CPU fallback) and at
`http://127.0.0.1:8095/webgpu/fidgets.html?scene=17` for the device path.

A preliminary production audit on NVIDIA/Blackwell requested 120 animation
callbacks and recorded zero state uploads, readback mappings/copies, queue waits
or buffer allocations. Sort passes accounted for much of the dispatch count.
`Primitives::radix_sort()` now selects an 8 KiB shared-memory stable network for
capacities up to 1,024, while retaining the global radix path for larger pools.
Stable key/index ordering preserves payloads, partial-width keys, equal-key order
and the existing error/count ABI.

Dispatches per submitted physics interval fell from 2,067 to 1,057. Raw totals
fell from 671,775 to 165,949, but those runs submitted 325 and 157 intervals
respectively; the raw totals alone are not an equal-work speed comparison.
Those preliminary runs used the earlier, weaker pendulum impulse. Their frame
counts and percentile claims are superseded: the audit counted test polling and
application callbacks at the same timestamp separately, including zero-length
intervals. The corrected measurement below counts distinct timestamps. Maximum
total upload bytes per frame included ImGui/camera traffic; physics state uploads
were zero. Interactive physics command-budget coverage remains pending.

The expanded numerical suite passed all 2,321 native NVIDIA fixtures and 1,425
WebGPU fixtures. WebGPU recorded 2,104,306 audited dispatches with zero execution
allocations, state/uniform uploads, mappings, readbacks or waits. Small-sort
coverage now includes the 256/512/1,024 boundaries, 32 key widths, duplicates,
UINT_MAX values, borrowed outputs, upstream errors and pool overflow. All fourteen
Release CPU tests passed (2.65 s).

### Collision-board impact and elapsed-time verification

Visual inspection exposed an ineffective authored interaction: the initial kick
was too weak, and increasing it from 1.2 to 3.4 N·s with the original pivot made
the bob swing over the stack. Moving the pivot from x = -1.5 m to -1 m puts the
stack in the lower part of the swing. No solver thresholds were weakened.
The driven scene now has a matching unforced control. Tower displacement must
exceed 5 cm after impact and remain below 5 mm without the impulse. The CPU and
device fixtures check support, acceptance and those paired outcomes through
1,200 intervals (10 seconds); the CPU fixture also checks at 600 intervals.

`scheduler.hpp` now supplies the common bounded submission loop used by the CPU
world and the device-board frontend. It retains backlog after the configured
per-frame budget, preserves pending time on a throwing submission, and freezes
it during pause. The board uses an unclamped monotonic wall clock rather than
Sokol's capped/smoothed UI delta and displays queued time when behind. This host
queue is not an accepted GPU clock. Device faults and asynchronous recovery
remain separate unfinished work. Other standalone toy schedulers still require
migration into the shared world.

The residency harness now deduplicates animation callbacks by presentation
timestamp and requires zero steady-state buffer allocations. A corrected
600-frame production audit on NVIDIA/Blackwell covered 10,145 ms and submitted
1,220 physics intervals / 1,289,540 dispatches. Median/p95/p99 frame intervals were
16.7/16.8/33.3 ms. State uploads, readback mappings/copies, queue waits and buffer
allocations were zero. Resident buffer bytes were 13,915,472; this includes the
application's other retained toy resources. A separate 350 ms host stall followed
by catch-up submitted 113 intervals over 952.9 ms (114.35 expected, tolerance six
intervals). That probe is excluded from the frame-time distribution and observes
submissions, not device acceptance. The deliberate scratch readback was detected.
These short single-material measurements do not meet the mixed-world or
ten-minute performance gates.

The final 45 world checks passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe
software OpenGL and WebGPU. WebGPU recorded 3,498,139 audited dispatches with no
execution-time allocation, state/uniform upload, mapping, readback or queue wait.
All fourteen Release CPU tests passed (2.76 s), including the new paired board
and submission-budget checks. Real WASM transaction and collectible fixtures
also passed after extracting the common submission loop. Native, WebGL2 and
WebGPU builds completed, the three world/display/primitive shader headers
reproduced exactly with the pinned four-language compiler, and formatting,
JavaScript syntax and whitespace checks passed. Native Metal/D3D11 runtime parity
remains unverified.

Current reports and screenshots are retained in
`build/validation/rigid-world-2026-09-12/` (ignored build artifacts). The earlier
full primitive/component suite results above remain baseline evidence; the
final numerical reruns here target the changed world cases and shared CPU loop.
P0–P9 remains open. No commit or push was made for this increment.

Both final browser builds passed all eighteen scene interaction, rebuild and
rendering checks. The board additionally passed pixel-identical screenshots
while paused on both backends. Resuming excludes time that elapsed before the
resume click, including a suspended frame. WebGL2 was tested through the LAN
address and WebGPU through localhost. The development server remains bound to
`0.0.0.0:8095`; the LAN HTML and WASM bundle are available for user testing.

### Elastic lattice shape catalogue

The lattice now offers Cube, Tower, Wide mat, Arch, Ring and Twist. These are
different tetrahedral geometries and support layouts, with 27, 45, 30, 36, 48
and 27 nodes respectively. The ring shares vertices across its closed seam;
the arch fixes both ends, and the mat fixes its end supports. Shape selection
releases the previous grab and rebuilds the selected geometry on both backends.
It remains available while paused, and Rebuild preserves the selected shape.
Browser `?scene=0&shape=0..5` and native `--lattice-shape 0..5` select a preset.

The existing GPU toy now uses the actual node count for picking, integration and
instanced rendering. Constraint loops stride across worker lanes, retaining one
multiplier per constraint, so shapes with more than 128 edges are fully solved.
Its explicit workspace limits are 128 nodes, 1,024 edges and 512 tetrahedra.
Colors still guarantee disjoint writes inside one workgroup; this is not the
planned general multi-workgroup/world XPBD solver or cross-material coupling.

All fourteen Release CPU tests and the real WASM collectible tests passed.
New shape checks cover nondegenerate tetrahedra, stretching/release, fixed
supports and rebuild. The six-shape WebGPU browser test passed numerical parity,
projected-node dragging, support preservation, paused selection and preset URLs;
the largest sampled CPU/GPU position error was 0.256 mm (5 mm acceptance limit).
Native OpenGL ran the ring with more than one lane's constraint count, zero
steady-state state uploads or allocations, and at most 192 compute-uniform bytes
per frame in a 60-frame API audit. The generated shader header reproduced exactly
for GLSL, HLSL, Metal and WGSL. The wider unified-engine plan remains active.

The final six-shape runs also passed on LAN WebGL2 and WebGPU, including paused
shape changes, rebuild, a Ring preset URL and portrait rendering. The retained
Cube parity/grab test passed with 0.432 m deformation and fixed anchors. A
120-frame production WebGPU Ring audit recorded 240 compute dispatches and zero
state uploads, allocations, readbacks or queue waits; its injected readback was
detected. Shape resets are declared scene-upload boundaries outside that audit.
Reports and screenshots are retained under `build/validation/lattice-shapes/`.
The test server stayed running throughout the builds and still serves port 8095.

### Live impulses into the resident rigid world

The rigid device adapter now accepts bounded live impulse batches. Commands carry
an immutable world/generation body handle, a world-space impulse and a local or
world-space application point. The device evaluates torque using the current
pose and inertia, after any authored impulse for the same accepted interval.
There is no host pose/velocity or accepted-time mirror. Scene 17 exposes Swing
left/right on both backends without rebuilding the running board.

The host validates each request and batches up to 256 commands. Its only runtime
upload is a 1,552-byte uniform packet per 32 commands. A complete batch occupies
12,416 logical bytes, at most 14,336 bytes with current WebGPU uniform alignment.
The 12,304-byte device queue retains commands until the physics acceptance gate
commits them. Whole-batch capacity checks precede packet writes; overflow sets a
sticky error and preserves the previous queue. Reset clears both host and device
pending input. Rejected intervals preserve pending commands and accepted time.

The numerical suite now has 25 cases / 75 checks. Added coverage includes current
local/world application points on a rotating asymmetric body, authored/live
ordering, 33-command packet boundaries, 256 commands across 130 bodies, invalid
requests, both reset boundaries, command retention on failure and queue overflow.
An independent queue oracle compares retained payload bytes/order, with distinct
payloads on each side of the overflowing batch. A running collision board accepts
repeated alternating impulses through 1,200 intervals and must still displace its
towers and keep blocks above the tray.

A final 600-frame production WebGPU audit on NVIDIA/Blackwell measured 10,212.1 ms,
1,298,170 dispatches and four live command packets. The maximum command upload
upper bound was 1,792 bytes per presentation frame. State uploads, allocations,
readbacks and queue waits were zero. Resident application buffers occupied
13,927,776 bytes; median/p95/p99 frame intervals were 16.7/16.8/33.3 ms. The separate
350 ms host-stall probe submitted 112 intervals over 952.9 ms (114.35 expected,
tolerance six), and the deliberate scratch readback was detected.

This establishes bounded impulse input for the authored rigid adapter. A shared
multi-world command budget, reproducible live command log, asynchronous fault
reporting/recovery, other command types, dynamic object lifecycle and picking
remain open. The common GPU facade, general multi-workgroup XPBD and the shared
material/coupling domains are also unfinished. P0–P9 remains active.

The final 75 numerical checks passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe
software OpenGL and WebGPU, including bit-exact retained payloads. The live
kernel reads its shared error flag atomically on every shader backend. WebGPU
audited 5,396,271 dispatches with zero runtime allocation, state upload, readback
or queue wait. Per-fixture command uniforms matched the packet bounds; a fixture
with several time-separated batches totals 17,920 aligned bytes in one commit,
which is intentionally separate from production frame-budget accounting.
The four-language shader header reproduced exactly; C++ formatting, JavaScript
syntax and whitespace checks passed. Native Metal/D3D11 runtime remains untested.

The final board browser checks passed live Swing input, pause, rebuild, rendering
and portrait layout on WebGPU and LAN WebGL2. Reports and screenshots are retained
under `build/validation/live-rigid-commands/`. Both browser bundles are refreshed
and the HTTP server remains bound to `0.0.0.0:8095` for user testing.

### Global colored GPU XPBD domain stage

`compute/elastic_solve.*` now consumes the common deformable topology and
externally owned device node state. Static edge and signed-volume constraints
run in compact color batches with global dispatch boundaries. Topology supports
131,072 nodes, 262,144 constraints and 256 total colors; allocation and color
validation occur at construction, not during simulation. Color metadata is
immutable; no mutable CPU node-state mirror is kept.

Prediction, repeated proximal solves, velocity preparation and final commit are
separate phases. Repeated solves start from the same inertial prediction and
reset multipliers. The owner can merge cross-domain failures before committing
positions, velocities and accepted multiplier history. This is a coupling-ready
transaction boundary, not a completed interface solver. Contact-enabled domains
are still rejected explicitly, and the existing lattice toy is not migrated yet.

The new fixture has 25 cases / 75 checks on each backend. It compares with the
actual CPU deformable solver in the same color order, independently verifies
color coverage/disjoint writes, checks edge momentum, and covers a 1,025-node
connected chain, a 129-tetrahedron color spanning workgroups, a 405-node solid
with 2,196 edges / 1,536 tetrahedra, and 16,385 free nodes. Fault cases preserve
positions, velocities and nonzero accepted history bit for bit after two accepted
steps, including errors introduced after velocity preparation. Invalid capacities,
topology, aliases, submission phases, node data and timestep/settings are checked.

A stiff 102.4 m chain exposed roundoff from GPU division/square root estimates.
Fused-residual corrections brought it within the original checks without changing
the geometry or tolerances. Final checks passed on NVIDIA RTX 5080/OpenGL,
Mesa llvmpipe software OpenGL and WebGPU. The largest sampled WebGPU position
error was 0.473 mm in that stiff chain; its velocity error was 0.00367 m/s.
WebGPU audited 94,837 dispatches with zero runtime allocations, state/uniform
uploads, mappings, readbacks or queue waits. All fourteen Release CPU tests passed
(2.85 s). These are stage-level numerical/residency checks, not a production
mixed-world performance result or a bitwise determinism claim.

The API/data contract is documented in `docs/gpu-elastic-solve.md`; artifacts are
retained in `build/validation/global-xpbd/`. GPU targets/contact operators, two-way
AVBD–XPBD coupling, self-collision, picking and general world integration remain
open. The complete P0–P9 goal remains active. Native, WebGL2 and WebGPU builds are
refreshed and the LAN testing server remains on `0.0.0.0:8095`.

### Resident rigid–elastic attachment driver

`compute/attachment_coupling.*` now assembles rigid six-DOF penalty forces, writes
resident XPBD target constraints and updates the scaled interface dual on the
GPU. Immutable body adjacency and node target colors support shared endpoints
without competing writers. `ElasticSolve` accepts these target slots in addition
to its edge/tetrahedral constraints. Both domains use one inertial prediction per
interval and exchange forces through repeated proximal solves.

`compute/rigid_elastic_step.*` orchestrates that interval and merges failures
before publishing either domain. A late rigid velocity-reconstruction failure
also prevents the elastic state and both histories from committing. Residual
rejection is device-side, and failed diagnostics remain available while held.
The attachment API rejects incomplete submission phases and mutations after
finish, while permitting a second finish to merge a late failure.

The 18-case / 54-check fixture passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe
software OpenGL and WebGPU. It includes independent momentum/shared-velocity
checks, rotated off-center forces, fixed/kinematic supports, a suspended load,
a connected 129-node chain, 129 rigid–node pairs, shared-node attachments and a
separate CPU penalty Hessian/gradient comparison. Invalid inputs, residual
failure and late faults preserve both domains and their nonzero accepted
histories bit-exactly. WebGPU audited 1,393,621 dispatches with zero runtime
allocations, state/uniform uploads, maps, readbacks or queue waits. All fourteen
Release CPU tests passed in 2.79 seconds.

The contract and limitations are in
`docs/gpu-rigid-elastic-attachments.md`. This is a domain driver, not the P3 exit:
it still needs joint/contact assembly in the same interval, elastic surface
contact/self-collision, common-world ownership/clock/render integration, picking,
sleeping and retries. It executes its full outer iteration budget; convergence
masks and production mixed-world performance remain open. The existing lattice
continues to use its own specialization. The full P0–P9 goal remains active.

The 75 elastic regression checks also passed on NVIDIA OpenGL and WebGPU after
the target-slot/prediction changes; the latter again audited 94,837 dispatches
with zero runtime transfers or allocations. All four affected shader headers
reproduced byte-for-byte for their four language targets. C++ formatting,
JavaScript syntax and whitespace checks passed. Logs, summaries and source
fingerprints are retained under `build/validation/gpu-rigid-elastic-attachments/`.
Native, WebGL2 and WebGPU builds are refreshed; both browser URLs return HTTP 200
and the server remains bound to `0.0.0.0:8095`.

### Shared joint/contact/attachment interval

`RigidSolve` now exposes begin, per-sweep iteration, velocity preparation and
commit phases. `RigidIntegration` similarly separates velocity validation from
publication while retaining the existing complete `finish()` call. Both stages
check submission phase and input allocation identity. The attachment driver uses
these phases to predict once and include joint, contact and elastic attachment
forces in each selected rigid body's six-DOF block. Joint/contact dual and penalty
state persists across the outer coupling iterations.

The rigid union graph controls all rigid writes. Attachment contributions are
unary while elastic endpoints are frozen, so they require no extra rigid graph
edges. Their blocks are evaluated before each color sweep and added only for the
selected bodies, with a device error gate for invalid sums. Elastic state,
attachment history, rigid state, joint history and staged contact forces share
the final acceptance gate. The owner must still generate contacts and commit the
persistent contact cache through that same gate.

The CPU comparison initially stopped after five iterations while the GPU ran 32,
which changed the AVBD penalty history. The common CPU API now allows an explicit
zero stopping tolerance to execute the full coupling budget; its default stopping
policy is unchanged. The fixture compares the same fixed schedule on both
backends, including joint and manifold history, without relaxing those checks.
CPU tests cover fixed-budget execution, configured early exit and invalid edits.

The expanded fixture has 25 cases / 75 checks, including joints plus elastic
supports, contact plus supports, all three constraint families, late rollback of
joint/contact history, and 65 assemblies totaling 195 bodies, 130 nodes, 65 joints
and 65 contacts. All checks passed on NVIDIA RTX 5080/OpenGL, Mesa llvmpipe and
WebGPU. The coupled WebGPU audit recorded 7,083,637 dispatches and zero runtime
allocations, state/uniform uploads, maps, readbacks or waits. NVIDIA and WebGPU
also passed 63 rigid-solve, 90 integration and 75 authored-world regressions. All
fourteen Release CPU tests passed. Native, WebGL2 and WebGPU builds are refreshed.

Reports and source fingerprints are retained under
`build/validation/gpu-coupled-constraints/`. Shader reproduction, C++ formatting,
JavaScript syntax and whitespace checks passed. Native Metal/D3D11 runtime remains
untested. The LAN server remains available on `0.0.0.0:8095`.

This still does not satisfy the P3 exit. The mixed fixtures supply contact
witnesses explicitly; coupled collision generation/cache lifecycle, the common
world's ownership/clock/commands, deformable surface contact/self-collision and
scene/render integration remain open. GPU convergence masking, retries, picking,
sleeping and production performance also remain required. The full P0–P9 goal
remains active.

### Authored GPU world owns rigid and elastic state

The authored device adapter now owns multiple elastic meshes alongside rigid
bodies. It flattens mesh-local topology during scene upload, retains typed mesh
handles and node ranges, and uses the coupled solver with generated rigid
contacts and persistent cache history. Current/previous node positions, node
velocities, rigid state, AVBD/XPBD/attachment history, queued impulses and the
accepted clock use one device acceptance gate. Damping is applied once per
interval. A fault preserves all authoritative state and pending command payloads;
there is no per-frame CPU simulation mirror.

Scene format 4 adds elastic topology, per-edge/per-tetrahedron compliance,
collision policy/filtering, attachments and coupling iteration policy. Versions
1–3 remain readable with their original defaults. Material overrides stay with
their constraints when meshes are flattened or colored. CPU tests compare
stiff/soft behavior, validate bad material values/counts, round-trip mixed scenes,
replay across different frame partitions and reject malformed references and
capacity counts. The headless runner now reports node positions; the new
`assets/scenes/elastic-loads.fscene` example runs 600 intervals in CTest.

The world fixture grew from 75 to 99 checks. The 24 new checks include pure
elastic worlds, different mesh materials, loads supported by elastic attachments,
generated floor contacts, combined joints/contacts/attachments, live commands,
late elastic failure and contact overflow. The largest has 131 rigid slots,
258 nodes, 129 meshes/attachments and 129 generated sphere/floor contacts. All
99 checks passed on NVIDIA OpenGL and WebGPU; the 24 new checks also passed on
Mesa llvmpipe. WebGPU audited 6,845,929 dispatches with zero runtime allocations,
state uploads, maps, readbacks or queue waits. Command uniforms remain bounded
per packet; the maximum 17,920 bytes is across several batches in one test,
not a per-frame production claim.

The elastic suite adds material overrides across multiple colors in a 33-node
chain and a 405-node solid with 2,196 edges and 1,536 tetrahedra. All 81 checks
passed on NVIDIA OpenGL and WebGPU. The 75 coupled-driver regressions also passed
on both backends after changing disconnected domains to one outer pass. WebGPU
audited 136,891 elastic and 6,937,813 coupled dispatches, again with zero runtime
transfers/allocations/waits. All 15 Release CPU tests passed. Shader headers for
the world and its new rollback fixture reproduce for all four language targets.
Reports and source fingerprints are in `build/validation/gpu-world-elastic/`.

Native, WebGL2 and WebGPU builds are refreshed and the LAN server remains bound
to `0.0.0.0:8095`. This completes generated rigid contact/cache integration in
the authored rigid/elastic adapter, not the P3 exit or the full plan. The common
`PhysicsWorld` GPU facade, elastic rendering, elastic surface contact/self-collision,
device convergence masking, retries, picking, sleeping, lifecycle and production
performance remain open. DEM/MPM integration and all later P4–P9 gates also remain
required. Native Metal/D3D11 runtime remains unverified.

### Visible shared rigid/elastic mechanism

Scene 18, **Elastic mechanism board**, now runs one authored rigid/elastic world
on compute backends and the same scene on CPU/WebGL2. Four strands support a
platform; two falling rigid balls load it through generated contacts. A fifth
elastic link transfers motion between the platform and an articulated pendulum.
Swing left/right uses resident impulse commands; pause, orbit, Replay and Rebuild
remain available. The portable initial conditions are also stored in
`assets/scenes/elastic-mechanism-board.fscene` and replayed headlessly in CTest.

The renderer uploads visual topology at scene creation, then reads current and
previous GPU node positions directly in the vertex stage. It uses the existing
textured sphere/rod component models and stable mesh colors. The verified path
draws nodes and edges with two instanced calls; an additional opaque triangle
path is implemented but still needs separate surface rendering validation.
No CPU transform or vertex reconstruction is used by the GPU board.

The pendulum joint references the actual fixed pivot body so its overlapping
arm/pivot colliders are excluded by the ordinary joint filter. A separate world
anchor would leave that collider pair active and create contradictory demands.
The engine's AVBD/XPBD equations and history semantics are unchanged. Four local
and four coupling iterations satisfy the scene's geometry checks; its loaded
peak sag differs from an eight-by-eight reference by less than 2 mm. CPU paired
tests demonstrate extra sag under the falling loads and motion transmitted from
a driven pendulum into the platform, while checking five seconds of support,
joint/interface gaps and containment.

The additional three world checks passed on NVIDIA OpenGL, Mesa llvmpipe and
WebGPU at 1, 120 and 600 intervals. They check accepted time, gaps below 1 cm,
bounded velocities, fixed supports, platform support and persistent load contacts.
The browser test uses four-interval batches across frames to bound command-buffer
bookkeeping, retaining one audit across the whole run. It audited 1,288,433
dispatches with zero runtime allocations, state/uniform uploads, maps, readbacks
or queue waits. The world suite now contains 102 checks. All 16 Release CPU tests
passed, including the portable mechanism scene.

The visible WebGPU/WebGL2 tests passed live interactions, pause/frozen rendering,
rebuild and portrait layout. A separate paused WebGPU readback confirms that live
commands leave both domains accepting intervals without fault. The 600-frame
production browser audit recorded 2,896,731 dispatches, 1,200 elastic draw calls,
zero runtime buffer allocations/state uploads/maps/readbacks/waits and 1,792
bytes maximum command upload per frame. It submitted 1,621 intervals in 13.439 s
(120.6/s). Median/p95/p99 frame times were 16.7/66.7/100 ms on the RTX 5080 browser
run; these spikes remain performance work, and this is not a mobile or ten-minute
acceptance result. Resident buffers totaled 13,978,496 bytes. A 120-frame native
OpenGL API trace also recorded zero runtime allocation/state upload, with 427,093
dispatches and 960 draws; it does not measure driver-internal waits.
The scene 17 browser regression also passed resident live input and retained
elapsed time after a 350 ms host stall with its tighter coloring-round bound.

Reports and source fingerprints are retained under
`build/validation/gpu-mixed-rendering/`. Both browser builds and the native build
are refreshed; the LAN server remains running on `0.0.0.0:8095`. The common GPU
facade, picking, convergence masking, retries, lifecycle/checkpoints, elastic
surface contact/self-collision, complete surface/transparency rendering and the
DEM/MPM and later fluid/field milestones remain open. This is progress toward
the full P0–P9 goal, not its completion.

### Resident elastic surface projection

The general GPU XPBD stage now accepts barycentric surface targets alongside
edges, tetrahedra and point attachments. Each immutable triangle slot has a
device-owned normal plane, stiffness, tangent target, friction-disk bound and
activation flag. Normal multipliers are unilateral; corrections distribute
through all three node weights and inverse masses. Surface colors protect
shared vertices, including fixed nodes, and reuse the existing eight-binding
projection pipeline. No live contact data is copied through the CPU.

Inactive slots ignore stale payloads and apply no force. Invalid active weights,
normals, stiffness, friction values, plane limits or activation words reject the
whole interval through the existing gate. Normal and tangent multipliers share
the same accepted-history semantics as elastic constraints. Repeated proximal
solves restart from the original prediction without advancing time again.

The suite now has 126 checks. All passed on NVIDIA OpenGL and WebGPU; the 45 new
surface checks also passed on Mesa llvmpipe. The new cases cover unequal/fixed
masses, vertex/face weights, tilted normals, separation, sticking/sliding,
shared vertices, 129 simultaneous contacts with point targets and edges,
inactive poisoned payloads, GPU activation changes and exact late rollback.
CPU reference comparisons include all four surface multiplier components, and
independent checks enforce unilateral normals, the sliding disk boundary and
zero force in inactive/separating slots. The WebGPU suite audited 168,987
dispatches with zero runtime allocations, state/uniform uploads, maps, readbacks
or waits. The 75 existing rigid/elastic coupling checks passed again on WebGPU
(6,937,813 dispatches, zero audited traffic), and the native scene 18 world
regression passed at 1, 120 and 600 intervals. All 16 Release CPU tests passed.

The slot node indices and their union coloring are fixed at construction; GPU
activation changes do not establish general dynamic contact scheduling. This
stage supplies the elastic side of the planned interface. GPU triangle contact
generation, persistent surface-contact identity, rigid reaction assembly and
the coupled surface acceptance scene remain next. Surface self-contact and the
other outstanding P0–P9 milestones are still open. Native Metal/D3D11 runtime
has not been validated; the shader headers reproduce for all four targets.

Evidence is retained in `build/validation/gpu-elastic-surface-targets/`, with the
data contract in `docs/gpu-elastic-solve.md`. Native, WebGPU and WebGL2 builds are
refreshed, and the server remains available on `0.0.0.0:8095` for user testing.

### Two-way resident rigid–elastic surface patches

`SurfaceCoupling` now supplies the rigid reaction side of the elastic surface
projection stage. Each configured body/triangle slot accepts a resident patch
buffer containing barycentric weights, normal, friction, radius/material point
and activation. The stage snapshots initial material points and patch values
on GPU, calibrates its penalty from effective masses, gathers rigid Hessians/
gradients, generates elastic targets and updates unilateral/friction multipliers.
Analytic sphere normal contact has no normal torque; material-point normal
contact and both forms of friction use the appropriate rotational lever arms.

`RigidElasticStep` accepts these patches alongside attachments, rigid joints and
rigid contacts. It sums interface force blocks on GPU before each rigid primal
iteration. Elastic projection and both interface updates refine the same inertial
predictions. All accepted states and histories share the final merged gate,
including failures found during velocity reconstruction. Surface history is
cold-started each interval and retained on acceptance; feature-matched warmstarting
is not implemented yet. Held intervals preserve their rejection diagnostics.

The coupled suite now contains 120 checks. All passed on native NVIDIA OpenGL
and WebGPU; the 45 new surface checks also passed on Mesa llvmpipe. They use
the actual CPU surface force and staged
AVBD/XPBD solvers with explicitly matching witnesses. They cover fixed/dynamic
participants, sphere/material-point patches, friction, off-centre torque,
separation, inactive poisoned payloads, 129 patches across workgroups, attachments
on a contacted surface, two bodies sharing one triangle and multiple patches
gathered by one body. Independent checks enforce momentum transfer, nonzero
off-centre torque, unilateral/Coulomb bounds, retained residual rejection and
exact rollback of surface history together with the other domain histories.

WebGPU audited 20,267,265 dispatches with zero runtime allocations, state/uniform
uploads, maps, readbacks or queue waits. These fixed-budget numerical fixtures
do not establish production throughput or convergence budgets. All 16 Release
CPU tests passed. The three changed shader headers reproduce for GLSL, HLSL,
Metal and WGSL; native Metal/D3D11 execution remains unverified.
The existing native scene 18 regression also passed at 1, 120 and 600 intervals
after the driver change.

The owner still supplies contact witnesses and immutable slot indices. Automatic
GPU triangle contact generation, feature matching, dynamic contact scheduling,
surface CCD/self-contact and integration into authored GPU collision scenes are
the next steps. The common GPU facade/lifecycle, retries/convergence masks,
production/device gates and the DEM/MPM/fluid/field milestones remain open.
The full P0–P9 objective is still active. Evidence and source fingerprints are
retained in `build/validation/gpu-rigid-elastic-surfaces/`; the API contract is
`docs/gpu-rigid-elastic-surfaces.md`. Both browser builds and the native build
are refreshed, and the LAN test server continues to run on port 8095.

### Resident rigid–triangle contact generation

`SurfaceNarrowphase` now compacts sphere/box–triangle witnesses directly from
device candidate pairs. Its sample layout follows `ColliderBounds`; a device
bounds → broadphase → geometry chain needs no CPU count or geometry observation.
Each contact retains its rigid/triangle proxy identities, sample indices,
barycentric weights, signed gap, normal, local material point and feature hints.
The stage emits one sphere contact or up to four box contacts per pair. Near
separated boxes use true feature distances, and unresolved geometry or output
overflow invalidates the whole contact prefix before a consumer may solve it.

All 144 checks passed on native NVIDIA OpenGL, NVIDIA WebGPU and Mesa llvmpipe.
They include 129 boxes, 16,385 spheres, thin/collapsed triangles, rotations and
translations, a 1e-4-scale box, device motion/deformation and regenerated
broadphase pairs, poisoned inactive storage, malformed inputs and pool overflow.
Tests compare exact feature/sample identities with the CPU geometry routines and
independently reconstruct both witnesses and signed gaps from actual device state.
Dimensioned tolerances shrink with toy size. A tied farthest-point selection
failure exposed by the tiny box was fixed in both CPU and GPU feature selection;
the CPU box/surface fixture now checks this choice under six uniform scales.

WebGPU audited 4,350 dispatches with zero runtime allocation, state/uniform upload,
mapping, readback or queue wait. All 120 existing native rigid–elastic coupling
checks and all 16 Release CPU tests passed. The two new shader headers reproduce
for GLSL, HLSL, Metal and WGSL; native Metal/D3D11 execution is still unverified.
Evidence is retained in `build/validation/gpu-surface-narrowphase/`, with the
data contract and numerical limits in `docs/gpu-surface-narrowphase.md`.

The compact geometry is not yet connected to authored GPU surface scenes.
`SurfaceCoupling` and `ElasticSolve` still use immutable slot indices/colors.
Next is a resident owner adapter and dynamic adjacency/coloring for changing
body–triangle contacts, followed by integration with the shared rollback gate
and an authored contact scene. This must use contact capacity and incidence
workspaces, not a dense body-by-face table. Persistent feature matching,
surface CCD/self-contact, the common GPU facade/lifecycle and the outstanding
DEM/MPM/fluid/field and device/performance milestones remain open. P0–P9 remains
active. Native, WebGPU and WebGL2 builds are refreshed; the server remains on
`0.0.0.0:8095`, with both local WebGPU and LAN WebGL2 routes returning HTTP 200.

### Dynamic surface scheduling and elastic projection

`IncidenceSchedule` now colors resident constraints with one to four writable
nodes. It sorts node incidences and uses bounded parallel greedy coloring,
without materializing a quadratic graph of pairwise conflicts. Fixed nodes
create no write conflicts. Explicit color, round and incidence-visit budgets
reject the entire schedule when exhausted. Device edits may rewire constraints,
grow/shrink their active count or change writable flags before the next build.

All 120 standalone checks passed on NVIDIA OpenGL, WebGPU and Mesa llvmpipe.
Coverage includes 16,385 overlapping constraints, 32,768 tetrahedra over 131,072
nodes, dense 256-color sharing, random topology, fixed hubs, inactive capacity,
malformed indices/flags and all three budget failures. An exact sequential
priority oracle checks colors, assignment rounds, sorted incidence and ranges.
Independent checks of actual GPU topology prove that each writable incidence
has one range owner and that no color contains a shared writable node.

`ElasticSolve` now accepts a dynamic surface capacity alongside its static
internal topology and target slots. Its first proximal solve snapshots current
surface node indices/counts and builds the conflict schedule on GPU. Subsequent
proximal solves reuse that topology and coloring while consuming live target
values. Static constraints and surface colors execute before dynamic surface
colors. A device color-count mask skips unused color passes before contact-data
reads. All new resources are retained and included in the storage-byte accounting.
Schedule errors join the existing state/history commit gate.

The elastic suite now has 204 checks. All passed on native NVIDIA and WebGPU;
the 78 new dynamic-surface checks also passed on Mesa llvmpipe. They compare
actual CPU projection equations, positions, velocities and normal/friction
multipliers, including GPU rewiring/count edits, fixed-node sharing, live target
refinement, static/dynamic surface coexistence and exact late rollback. Source
topology corruption within an interval proves snapshot reuse and rejection at
the next interval. WebGPU additionally asserts exactly one snapshot/schedule
per interval, even with repeated proximal solves.

The standalone scheduler audit recorded 24,730 dispatches; the full elastic
audit recorded 2,298,495. Both had zero runtime allocation, state/uniform upload,
mapping, readback or wait. The 120 native coupled regressions and all 16 Release
CPU tests passed. Four shader headers reproduce for GLSL/HLSL/Metal/WGSL; native
Metal/D3D11 and production throughput remain unverified. Contracts are recorded
in `docs/gpu-incidence-schedule.md` and `docs/gpu-elastic-solve.md`; reports and
source fingerprints are in `build/validation/gpu-dynamic-elastic-surfaces/`.

The rigid surface interface still has immutable body/triangle slots. The next
step is its dynamic adjacency/slot adapter, mapping compact generated contacts
to both solvers and the common rollback gate, then enabling authored GPU surface
contact scenes. Current history uses cold-started pool slots, not persistent
feature-matched warmstarts. Surface CCD/self-contact, common GPU facade/lifecycle,
picking/sleep/retries/convergence, DEM/MPM and the remaining P0–P9 requirements
remain open. The full goal stays active, and the test server remains running
on `0.0.0.0:8095` with refreshed native and browser builds.

### Dynamic rigid surface slots and GPU owner mapping

`SurfaceCoupling` now accepts a device-owned pool of body/triangle slot indices,
patch values and an active prefix. It snapshots them once per interval, sorts
body/slot keys and builds complete per-body adjacency with linear storage.
Changing counts, body ownership and triangle node indices needs no host query or
upload. The shared `RigidElasticStep` feeds generated elastic triples into the
resident incidence scheduler and reuses both schedules through the outer solve.
Invalid active slots and body/color/round/visit budget failures join the common
rigid/elastic state and history gate. New allocation alias guards reject inputs
before the driver starts an interval.

`SurfaceContactSlots` also maps the six-record raw geometry layout to these
solver slots on GPU. A sample-owner table decouples collision sample indices
from body/node indices, and proxy material friction uses the same geometric mean
as the CPU surface law. The stage retains its output/control buffers, freezes
input counts and propagates whole-output errors. Its kernels fit eight storage
bindings without floating-point atomics or runtime CPU state observation.

All 261 unique native coupled checks passed across the existing suite, refined
mixed fixtures and 33 new owner checks. All 141 dynamic/owner checks passed on
WebGPU and Mesa llvmpipe. Coverage includes 129-slot pools, shared triangles,
friction/torque, GPU prefix growth/shrinking and body/node remapping, reversed raw
sample ownership, poisoned inactive storage, malformed geometry/materials and
exact rollback after accepted intervals. Mixed joints, rigid contacts, elastic
attachments and surface contact share one driver; the refined fixture explicitly
requires a nonzero first-contact surface reaction and permits later separation.
CPU comparisons use real staged AVBD/deformable equations and independently
computed priority colors. Device adjacency ownership and snapshot topology are
checked separately from final positions.

WebGPU unique coverage audited 44,086,036 dispatches with zero runtime allocation,
state/uniform upload, mapping, readback or queue wait. A targeted refined mixed
rerun additionally audited 980,096 dispatches. The audit asserts one rigid slot
snapshot/build and one elastic snapshot/schedule per interval, plus one owner
mapping in the adapter cases. All 16 Release CPU checks passed; three shader
headers reproduce for GLSL/HLSL/Metal/WGSL. These fixed numerical iteration budgets
do not establish production throughput. Native Metal/D3D11 remain unverified.
Evidence and source fingerprints are in
`build/validation/gpu-dynamic-rigid-elastic-surfaces/`; contracts are
`docs/gpu-rigid-elastic-surfaces.md` and `docs/gpu-surface-contact-slots.md`.

The owner tests currently supply explicit raw geometry. Next is a single
validated GPU bounds/broadphase → `SurfaceNarrowphase` → owner adapter → shared
solver chain, then its integration with `RigidWorld`'s accepted clock/render
state and an authored surface-contact scene. That world still explicitly rejects
colliding elastic meshes. Persistent feature matching, surface CCD/self-contact,
common GPU facade/lifecycle, picking/sleep/retries/convergence and the remaining
DEM/MPM/fluid/field and production/device requirements are still open. The full
P0–P9 goal remains active. Native and both browser app builds are refreshed; the
server remains on `0.0.0.0:8095`, serving LAN WebGL2 and local WebGPU successfully.

### Automatic rigid/elastic world surface contacts — initial integration

`RigidWorld` now gathers rigid and elastic collision samples on device, includes
colliding triangles in its shared bounds/broadphase, routes rigid and surface
pairs separately, and feeds generated surface geometry through the owner adapter
and coupled solver. Surface errors join the world commit gate. Sphere-only and
sphere/box mesh policies, friction and collision filters retain explicit scope.
New capacity settings bound surface contacts and scheduling work. Current/previous
state, surface history, accepted time and live commands share rollback.

All 27 new world checks passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU: sphere/box contact,
fixed/dynamic triangles, friction, 129 independent pairs, exhausted contact/pair/
color pools and a late elastic fault. They exposed and fixed a GPU setup mismatch
in initial previous linear velocity. WebGPU audited 4,253,144 dispatches with no
runtime allocation, state upload, readback or queue wait; live command packets
used at most 1,792 uniform bytes. Browser rollback checks include bit-exact surface
history. Evidence is in `build/validation/gpu-world-rigid-elastic-surfaces/`.
All 16 Release CPU tests passed, and both changed shader headers reproduced for
GLSL/HLSL/Metal/WGSL. Native and both browser app builds passed and the LAN server
returned HTTP 200. Native Metal/D3D runtime and production throughput remain unverified.

This is initial integration, not the completed surface milestone. Coincident
contacts across adjacent triangles still need deduplication, and geometry is
sampled before inertial prediction. Multi-face physical invariants, a playable
surface-contact scene, persistent feature matching and surface CCD/self collision
remain open, alongside the remaining common-engine and P4–P9 work. CPU comparison
fixtures explicitly disable surface warmstarting to match the GPU cold-slot policy.

### Shared-feature reduction and playable elastic contact tray

The world now reduces coincident rigid/surface contacts before owner mapping.
A stable GPU hash sort groups rigid/mesh pairs; each bucket retains contacts in
original order using the CPU point/normal coincidence rule. Full identity checks
resolve hash collisions. A configured visit budget bounds the per-bucket search;
exhaustion rejects the entire interval, preserving state/history/clock and live
commands. Storage remains linear in contact capacity. See
`docs/gpu-surface-contact-reduction.md` for the bounded quadratic comparison cost
and raw-pool requirements.

Scene 19, **Elastic contact tray**, is playable on compute backends and WebGL2.
Two weighted balls contact an eight-triangle bowl attached to two movable rigid
supports. Roll left/right queues impulses on the heavier ball. The sheet, nodes
and edges render from GPU state; the CPU fallback now draws the two-sided textured
sheet as well. The portable recipe is `assets/scenes/elastic-contact-tray.fscene`.
Loaded/empty 600-interval comparisons require the mesh and both supports to move
at least 5 mm farther down under the ball load. CPU recipe round-trip and causal
load-transfer checks are included in the regular world suite.

All 57 surface/world checks passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU,
including the
original 27 world-surface checks, 24 shared-feature cases and six loaded/empty
tray checks. Coverage includes shared edges/vertices, disjoint coincident node
sets, distinct meshes/nearby points, box contacts, reversed winding, budget
failure and exact rollback. The WebGPU numerical audit recorded 11,066,958
dispatches with no runtime allocation, state upload, readback or queue wait;
command packets used at most 1,792 uniform bytes. All 16 Release CPU tests passed.
Three shader headers reproduced for GLSL/HLSL/Metal/WGSL. Native Metal/D3D runtime
remains unverified.

A separate live 120-frame WebGPU audit exercised roll input and direct elastic
rendering without changing production buffer usage. It found zero runtime buffer
allocation, state upload, read mapping, staging readback or queue wait, and detected
the deliberate readback probe. The final scene uses four local iterations, four
outer iterations, 32 raw surface slots and eight surface colors/rounds. Compared
with the initial six-outer/16-color budget, submitted dispatches fell from 3,031
to 1,963 per interval (about 35%). The final audit submitted 682 intervals in
5.51 seconds (123.7/s), with median/p95 presentation times of 33.4/100 ms under
instrumentation. This short catch-up sample is not a kernel timing, general GPU
speedup claim, 10,000-frame audit or platform performance gate. Iteration budgets
change effective compliance; calibrated operating ranges and convergence remain
unfinished. Evidence is in `build/validation/gpu-surface-reduction-tray/`.

The complete P0–P9 objective remains open. Persistent surface features, predictive
collision/CCD, general mesh/self contact, GPU picking/sleep/lifecycle/retries and
the common public backend facade still need work, followed by shared DEM/MPM,
the full coupling matrix, release/device gates and the fluid/field milestones.

Final scene-19 smoke checks passed on WebGPU and LAN WebGL2 after budget tuning: both roll buttons, orbit, pause, rebuild and portrait layout. Paused WebGPU queries confirmed an accepting shared clock and finite supported node state. Captures were inspected. Native and both browser bundles are refreshed; the server remains on `0.0.0.0:8095`, and the LAN scene URL returns HTTP 200.

### Resident pointer queries and physical grabs

Scenes 17–19 now accept direct dragging of rigid bodies and coloured elastic node
markers. Ray queries, selected IDs, local grips, drag planes and bounded targets
stay on GPU. Stable distance sorting includes oriented boxes, spheres, node
markers and two-sided triangle occluders. Fixed objects block selection behind
them; triangle interiors are not yet draggable. A rigid grab adds a temporary
AVBD world joint; an elastic grab enters the coupled XPBD solve as an optional
point target. Existing attachments and surface contacts share the response.

Press/move commands coalesce into a six-record uniform packet while preserving
the initial press ray. Release supersedes queued input. The shared acceptance gate
commits the pointer selection and command serial only with accepted physical state;
failed intervals retain their previous target and selection. CPU reference picking
and a single-pointer controller expose the same controls for WebGL2. Repeated
advance calls before the same accepted CPU interval do not advance the target
twice. See `docs/gpu-world-pointer.md` for input bounds, CPU target-list ownership,
fixed-topology limits and the query/sort work cost.

All 51 pointer/world checks passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU.
Coverage includes rigid/node trajectories, fixed and triangle occlusion, ties,
misses, inside/long/surface-origin rays, a second workgroup, rapid input ordering,
release and exact rollback after a late coupled failure. All 222 native elastic
checks and 261 native coupling regressions passed. The 18 new optional-target
checks also passed on WebGPU and Mesa; disabled poisoned payloads are ignored,
invalid active targets reject, and required attachment targets still reject zero
stiffness. All 17 Release CPU tests passed. Three generated shader headers
reproduced for GLSL/HLSL/Metal/WGSL; native Metal/D3D runtime remains unverified.

The numerical WebGPU runs recorded 1,339,496 dispatches with zero runtime
allocation, state upload, readback or queue wait. A separate live 120-frame audit
recorded 1,456,180 dispatches, four impulse packets and 24 pointer packets, with
no runtime buffer allocation/state upload/readback/wait and a successful negative
readback probe. Aligned command uniforms peaked at 1,792 bytes/frame. The live
instrumented sample submitted 731 intervals over 5.897 seconds, with median/p95
presentation times of 41.3/100 ms. It does not establish 60 FPS, kernel timings,
10,000-frame residency or the platform performance gate.

Live scene-19 browser checks verified selected GPU IDs and physical motion for
both a ball and node, plus release, pause and rebuild. LAN WebGL2 exercised the
same controls, pause and rebuild; CPU numerical behavior is covered separately.
Captures were inspected. Integration testing found graphics pipeline pool
exhaustion; the app now reserves 512 shader/pipeline slots at startup. Evidence
is in `build/validation/gpu-world-pointer/`.

The complete P0–P9 goal remains open. Remaining work includes the common GPU
facade, sleeping, lifecycle/checkpoints, fault diagnostics/retries, convergence
and operating-range calibration, persistent surface features, predictive contact,
CCD/self/general-mesh collision, shared DEM and MPM, all material coupling pairs,
combined scenes, release/device/performance gates, fluids and fields. The P3 and full
engine milestones remain unfinished.

Scenes 17 and 18 also passed startup, orbit, impulse, pause and rebuild smoke
checks on WebGPU and LAN WebGL2 after the pool increase. The server remains
on `0.0.0.0:8095`; the LAN scene URL returns HTTP 200.

### Shared CPU grains and resident GPU contact law

The shared CPU world now owns generation-checked spherical grains, contact
history and bounded neighbour searches. Grain pairs, rigid boxes/spheres and
deforming triangle boundaries exchange equal/opposite impulses and contact-point
torque. Elastic reactions use barycentric nodal weights. The DEM spring/dashpot
law includes transported tangential history, contact-frame twist and Coulomb
return mapping. Common interval rollback restores grain state/history alongside
rigid and elastic state; stiffness, overlap, travel and capacity failures reject
the interval and can trigger the existing smaller-step retry policy.

All 18 Release CPU tests pass. Granular checks cover analytic laws, undamped
collision energy, momentum exchange, spin/history, lifecycle/filter changes,
rollback, deterministic retries, serialization and an actual box-bar sieve.
The grain-loaded elastic tray produces additional average sag of approximately
0.070 m at the centre and 0.057/0.064 m at its two movable rigid supports versus
the unloaded control. The sieve retains radius-0.11 grains while radius-0.045
grains pass through. These are bounded fixtures, not dense-pile calibration.

The standalone GPU contact stage passed 60 checks each on NVIDIA OpenGL,
Mesa llvmpipe and browser WebGPU, including repeated accepted history and late
parent failure without history publication. WebGPU recorded 610 dispatches and
zero execution-time allocations, state uploads, readbacks, waits or uniform
uploads. The shader header reproduced for GLSL/HLSL/Metal/WGSL; native Metal/D3D
execution remains unverified. Evidence is in `build/validation/shared-granular/`.

Scene serialization now writes version 5 with grains and granular capacity/
stability policy, retaining versions 1–4 readers. This is initial-condition
serialization, not live checkpointing. The authored GPU adapter explicitly
rejects scenes containing grains until resident world integration is available.

P4 is in progress. GPU neighbour generation, persistent key matching, force
reduction, integration and shared-world hookup remain. CPU DEM currently applies
one gathered kick per common substep; it does not yet refine forces with final
AVBD/XPBD outer iterates. Boundary search is bounded brute force, and operating
ranges, piles, moving sieves and larger coupled workloads need further validation.
The new granular recipe is not yet exposed in the scene picker. Native and both
browser app bundles have rebuilt successfully. See
[granular implementation and limits](granular-physics.md). The full P0–P9 goal
remains open, including P3 gaps, shared MPM, all material pairs, release/device/
performance gates, fluids and fields.

After rebuilding, scene 19 passed interaction, pause, rebuild and rendering smoke
checks on WebGPU and LAN WebGL2. Captures were inspected; both served app URLs
returned HTTP 200. The server remains running on `0.0.0.0:8095`.

### Resident granular neighbours and persistent friction history

The GPU granular pipeline now includes maximum-live-radius reduction, cell-key
construction, stable sorting, bounded neighbour traversal and compact contact
output. Power-of-two cell widths avoid division-rounding gaps; full signed cell
coordinates resolve hash collisions without clamping positions or merging cells.
Mixed sizes remain conservative, including the 10,000:1 test case. Each pair emits
once with canonical grain slots and generations. Capacity or visit overflow sets
an error, suppresses the output count and preserves previous pair storage.

A resident history cache hashes and compares the complete nine-word CPU contact
identity, including owner generations, boundary kind, features and triangle side.
It gathers accepted tangential history into current contact order, rejects duplicate
identities, bounds collision-bucket work, and retires history after accepted
separation. Reordering and slot reuse cannot redirect friction to another pair.
History validation is separate from publication: all domains must merge failures
before any commit. Late parent rejection preserves keys, history and accepted
count bit-for-bit. Re-preparing after rejection or an abandoned outer evaluation
uses accepted history again, preventing extra tangential-time accumulation.

All 270 combined checks passed on NVIDIA OpenGL, Mesa llvmpipe and browser
WebGPU: 120 neighbour checks against an independent all-pairs oracle, 90 history
checks running the GPU contact law against an exact-key CPU map, and 60 standalone
law checks. Cases cover multiple workgroups, 16,385 slots, mixed radii, deliberate
hash collisions, inactive poison, filters, generation/feature changes, device-side
graph edits, malformed input, overflow, empty intervals and retry. The WebGPU audit
recorded 9,179 dispatches and zero execution-time allocations, state/uniform uploads,
readbacks or waits. Two shader headers reproduced for GLSL/HLSL/Metal/WGSL; native
D3D/Metal runtime and production performance remain unverified. Evidence is in
`build/validation/gpu-dem-neighbors-history/`.

This advances P4 without completing it. GPU contact-kinematics gathering,
per-participant force/torque reduction, stability checks and grain integration,
rigid/elastic boundary generation and shared-world hookup remain. The GPU adapter
still rejects grain-containing scenes explicitly. P3 gaps, shared MPM and the
remaining P5–P9 coupling, release, fluid and field requirements remain open.
The new stages do not change the playable scene catalogue. Native and both
browser apps rebuilt successfully. See [the GPU DEM contracts](gpu-dem-neighbors-history.md).

After rebuilding, scene 19 passed rendering, interaction, pause and rebuild smoke
checks on WebGPU and LAN WebGL2. Captures were inspected. Both served URLs returned
HTTP 200, and the server remains running on `0.0.0.0:8095`.

### Connected resident grain dynamics

`compute::DemGrainStep` now assembles grain contact geometry and mixed materials,
looks up accepted friction history, evaluates the DEM law, and reduces equal/
opposite forces and contact-point torques onto grains. A stable sort groups two
contributions per pair; three segmented reductions accumulate force/energy,
torque and conservative stiffness/damping bounds without floating-point atomics.
Integration applies the force/torque kick, gravity, centre drift, spherical Cayley
rotation and global damping once per interval. It validates initial/final travel,
overlap, stiffness/damping, angular motion and finite bounded state.

Preparation keeps all authoritative sphere, velocity, spin, orientation and
history buffers unchanged. After every domain has validated against the common
acceptance gate, commit publishes state and history together. Late rejection
preserves every stored bit, and an explicit retry or abandoned preparation begins
from accepted state/history again. This component has no independent clock;
common scheduler hookup and automatic device retries remain open.

The combined suite passed 384 checks on NVIDIA OpenGL, Mesa llvmpipe and WebGPU:
111 connected grain-dynamics checks, 123 neighbour checks, 90 history checks and
60 law checks. Grain trajectories use the shared CPU world as reference; an
independent free-flight case covers arbitrary gravity. Coverage includes multiple
workgroups, a central grain with many contacts, mixed radii, a 1,000:1 density
ratio, friction/spin/damping, filters and inactive poison, common rollback/retry,
and 600-step undamped collisions with less than 0.5% final kinetic-energy drift.
The multi-contact fixture required a smaller common step to satisfy the existing
damping bound; no acceptance guard was relaxed.

Integration exposed a near-tangency issue: squared-distance neighbour testing
could emit a pair whose computed overlap rounded to zero. Neighbours now use the
same rounded distance as contact geometry, with regression cases around tangency.
The WebGPU audit recorded 1,010,530 dispatches and zero execution-time buffer
allocations, state/uniform uploads, readbacks or waits. Long fixtures submit eight
intervals per frame without intermediate state observation. The 257-slot / 2,056-
contact fixture owns 1,961,520 workspace bytes, excluding caller state and pipeline
resources. This does not establish real-time pile throughput or production/device
performance. Two shader headers reproduced for GLSL/HLSL/Metal/WGSL; native
D3D/Metal execution remains unverified. Evidence is in
`build/validation/gpu-dem-grain-step/`.

P4 remains incomplete. Rigid/elastic boundary generation and reaction, shared GPU
world hookup, grain rendering, coupled platform/basket/sieve scenes, pile settling
and operating-range validation remain. The authored GPU adapter still rejects
grain-containing descriptions instead of omitting their physics. P3 gaps, shared
MPM and the remaining P5–P9 coupling, release, fluid and field requirements are
also open. The native app and both browser bundles rebuilt successfully; no new
scene has been added to the picker. See [resident grain dynamics](gpu-dem-grain-step.md).

Scene 19 passed rendering, interaction, pause and rebuild smoke checks after the
refresh on WebGPU and LAN WebGL2. Captures were inspected. Both served app URLs
returned HTTP 200; the server remains running on `0.0.0.0:8095`.


### External loads in the resident grain interval

`DemGrainStep::prepare` now accepts an optional resident accumulator containing
force/assigned elastic energy, torque, and stiffness/damping response sums for
each grain. One extra kernel validates the external records and adds them to the
internal contact reductions before the existing combined stability, travel and
integration checks. No scratch buffer, CPU state exchange or floating-point
atomic was added; the absent-input path has no extra dispatch.

Replacing an external iterate and preparing again starts from accepted state and
history, so it cannot apply a second impulse or advance friction history twice.
Commit consumes the prepared result without rereading the external buffer.
Inactive and past-prefix payload is ignored, including poison; invalid live loads
reject the whole interval through the common gate. Boundary producers still need
to supply matching reactions and merge their own errors before publication.

The grain suite now has 165 checks, with 54 added external-load checks. All passed
on NVIDIA OpenGL, Mesa llvmpipe and WebGPU. Native coverage ran cases 0–52 and then
the added isolation controls 53–54; WebGPU ran all cases together. Independent
free-flight force/torque/damping trajectories and uniformly accelerated contacting
CPU grains verify one kick/drift per interval. Stiffness and damping controls
pass with the external contribution alone and reject when internal contact
response pushes the sum beyond the same unchanged limit. Tests cover invalid
loads, inactive poison, linear/angular travel, abandoned changed iterates,
recovery after rejection, a late common failure after accepted history, and
GPU-overwriting external values after preparation.

The WebGPU grain audit recorded 1,148,307 dispatches with zero execution-time
buffer allocations, state/uniform uploads, readbacks or waits. Workspace byte
counts are unchanged. The shader header reproduced for GLSL/HLSL/Metal/WGSL;
native D3D/Metal execution remains unverified. Evidence is in
`build/validation/gpu-dem-external/`. The full `dem_pipeline` now contains 438
checks; unchanged neighbour/history/law stages retain their previous coverage.

This is the grain-side load input for P4, not completed boundary coupling. GPU
rigid/elastic contact generation and opposite reactions, the authored-world
adapter, direct grain rendering and the loaded platform/basket/sieve acceptance
scenes remain open. Other incomplete P0–P9 requirements remain as listed above.
See [resident grain dynamics](gpu-dem-grain-step.md) for the buffer and lifetime
contract. Native and both browser apps rebuilt successfully; the existing scene
catalogue remains available for testing.

After the rebuild, scene 19 passed rendering, interaction, pause and rebuild checks
on WebGPU and LAN WebGL2. Both captures were inspected. The LAN app returned HTTP
200 and the testing server remains running on `0.0.0.0:8095`.


### Resident grain–rigid boundary contact loads

`compute::DemRigidContacts` now validates/compacts live grain and rigid proxies,
generates conservative bounds and broadphase candidates, computes sphere/rotated
box contacts, matches full generation/feature history and reduces opposite forces
and contact-point torques onto grains and bodies. It reuses the shared bounds,
broadphase, compact/sort/reduce, DEM law and history stages. Fixed, dynamic and
prescribed bodies have distinct semantics; prescribed contact poses advance
privately before contact generation, matching the CPU ordering. Inactive holes
and hidden anchors do not enter the broadphase.

The grain accumulator has the existing external-load ABI; the body accumulator
retains the matching reaction plus stiffness/damping response for responsive
bodies. Fixed/prescribed reactions are available for diagnostics without an
integration kick. Preparation does not change any kinetic state or accepted
history. Late errors merge in both directions before history publication.
Identity/filter changes from GPU producers reset or retire history without CPU
matching. Candidate and traversal exhaustion reject the whole interval.

The new stress fixture exposed an OpenGL read-before-reuse race: the next
segmented reduction could clear its count while the preceding accumulation
kernel still read it. The fix follows the existing primitive convention:
conservatively mark recycled data bindings read/write for Sokol's GL hazard
tracker. Both grain reduction consumers now honor that convention. No extra
buffer, snapshot, dispatch, readback or host wait was added. Repeated/generation-
changed preparations and the complete granular suites passed after the fix.

All 558 combined checks passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU:
120 rigid-boundary, 165 grain, 123 neighbour, 90 history and 60 law checks.
Boundary coverage includes rotated faces/edges/corners, translating/rotating
prescribed bodies, dynamic reactions, many grains loading one body, thin sieve
bars, masks/groups, inactive poison, ignored fixed payload, full generations,
filter retirement, late failures, invalid input, oversized prefixes and capacity/
visit/travel rejection. Native and browser comparisons check per-contact forces,
load reductions, force/world-origin torque balance, history and exact preservation
of kinetic state. The long rotated sieve uses force-derived bounds for cancelling
reductions; per-contact force tolerances and remaining operating-range work are
recorded in [GPU rigid boundary contacts](gpu-dem-rigid-contacts.md).

The combined WebGPU audit recorded 1,322,743 dispatches with zero execution-time
buffer allocations, state/uniform uploads, readbacks or waits. A 257-grain/
257-body/1,028-candidate fixture owns 1,529,424 workspace bytes, excluding caller
allocations and pipelines. Both changed shader headers reproduced for GLSL/HLSL/
Metal/WGSL; native D3D/Metal execution remains unverified. Evidence is in
`build/validation/gpu-dem-rigid-contacts/`. Native, WebGPU and WebGL2 apps rebuilt.

P4 remains open: the contact fixture freezes kinetic state to isolate load/history
assembly. Applying the body reaction through AVBD, integrating the grain and body
in one accepted interval, XPBD boundaries, the authored-world adapter, direct
grain rendering and integrated platform/basket/sieve acceptance still remain.
Earlier incomplete phases, MPM, the full coupling matrix, release/device gates,
fluids and fields remain as listed above. No new playable scene is claimed.

After the refresh, scene 19 passed rendering, interaction, pause and rebuild
checks on WebGPU and LAN WebGL2. Both captures were inspected and both served URLs
returned HTTP 200. The server remains running on `0.0.0.0:8095`.

### Shared GPU rigid and grain motion

`compute::RigidGrainStep` now connects the resident boundary-load producer to
DEM grain integration and six-DOF AVBD rigid solving. It applies grain/body
contact impulses once, advances prescribed bodies before constraint initialization,
solves rigid joints and supplied contact constraints on private state, and gates
both domains' motion and all four solver histories before publication. Body
stability uses the sum of boundary contact responses; post-solve body travel
includes corrections from AVBD constraints. Dynamic rigid damping is applied once.

Repeated preparation exposed incomplete abandonment in the provisional wrapper:
the top-level rigid phase reset while child integrators/constraint solvers retained
their prepared guards. Explicit abandonment now clears all child submission
bookkeeping without publishing private state or clearing caller errors. Hidden
prescribed anchors also receive motion validation before their privately advanced
pose can publish; collision exclusion no longer bypasses those checks.

The new 33-case, three-size/budget family contains 99 executable checks. Full
trajectories are compared with the CPU `PhysicsWorld`, with matching AVBD
coefficients. It checks dynamic sphere/rotated-box interaction, grain-only and
rigid-only operation, simultaneous grain/grain and grain/rigid contacts, gravity
and damping, prescribed translation/rotation, inactive poison, spring-platform
load transfer, rejected inputs, repeated trials and device-reset retries. Thirteen
snapshot buffers verify exact prepare/rejection preservation across five kinetic
buffers and eight history/cache buffers. Populated grain, boundary, joint and
rigid-contact histories are exercised together. The rigid contact in that rollback
fixture is separated; load-bearing rigid-contact/DEM trajectories still need
authored-world coverage.

Additional checks distinguish summed body instability from individually stable
grains, reject excessive post-AVBD travel, and validate hidden prescribed anchors.
Isolated sphere/box pairs conserve linear momentum; the rotating-box test also
checks world-origin angular momentum. Prescribed motion uses tight tolerances
and exact velocity preservation. Loaded platforms must sag more than their
unloaded counterparts. These are bounded trajectory tests, not the full P4
long-duration platform, basket, sieve and settling acceptance.

All **657 granular-pipeline checks** passed on NVIDIA RTX 5080 OpenGL, Mesa
llvmpipe OpenGL and WebGPU: 99 new shared intervals plus the existing 558 checks.
The combined WebGPU audit recorded **2,303,589 dispatches**, with zero execution-time
buffer allocation, state/uniform upload, readback or wait. Retained fixture
workspaces are released when switching families outside the audit; this avoids
exhausting shader pools when running the full pipeline. The new shader header
reproduced for GLSL, HLSL, Metal and WGSL. Native D3D/Metal execution and real-time
performance acceptance remain unverified. See
[the shared interval contract](gpu-rigid-grain-step.md) and evidence under
`build/validation/gpu-rigid-grain-step/`.

Native, WebGPU and WebGL2 applications rebuilt. Scene 19 passed rendering,
interaction, pause and rebuild checks on WebGPU and LAN WebGL2; both captures
were inspected. The test server remains bound to `0.0.0.0:8095`.

The full plan remains open. P4 still needs the authored GPU world adapter and
clock/cache lifecycle, direct grain rendering, XPBD grain boundaries, load-bearing
rigid-contact integration coverage and the complete platform/basket/sieve/pile
acceptance. Earlier P3/common-world gaps, shared MPM, the remaining material pairs,
release/device/performance gates, fluids and fields remain unfinished. No new
playable granular scene or completion of P0–P9 is claimed.

### Authored GPU rigid/grain worlds

`compute::RigidWorld` now accepts authored rigid/grain scenes and pure grain
scenes. Creation uses the shared CPU constructor for validation, physical
mass/inertia and unique handles, then discards that unstepped CPU instance.
Grain motion, orientation, identity/filter/material data, previous spheres,
contact histories and the accepted clock remain resident. Reset invalidates old
grain handles. Grain device views are exposed for downstream rendering and
interaction work; no mutable CPU state mirror was added.

The adapter integrates the shared AVBD–DEM interval with generated rigid bounds,
broadphase/narrowphase, exclusions and persistent contact-cache matching. Private
collision poses preadvance prescribed bodies to agree with the pose used inside
the shared solver, while original trial poses remain available to avoid double
advancement. The world applies no second damping factor. A device check enforces
the combined scene granular contact budget before any solver publication, even
when each contact family fits its separate allocation.

Motion, previous positions, rigid joint/contact histories, both granular history
families, clock advancement and command consumption share acceptance. Invalid
commands or capacity failures hold the world and retain queued payloads, including
after earlier successful intervals. Granular scenes containing elastic meshes
still return false for whole-world CPU fallback; no grain–elastic interaction is
silently omitted in an accepted GPU world.

World fixture cases 70–81 add **36 checks**, all passing on NVIDIA RTX 5080
OpenGL, Mesa llvmpipe and WebGPU. They compare complete CPU/GPU trajectories for
pure grains with gravity/damping, many sphere pairs, rotated boxes, prescribed
boundaries, a spring platform, generated rigid floor contacts under grain load,
a moving floor, accepted/live rejected commands, combined contact-budget overflow
and boundary allocation overflow. Seventeen uniquely labelled snapshots verify
exact kinetic/history rollback and accepted-clock preservation. One rejection
case first populates rigid contact, internal grain and grain–rigid histories.

The granular-world WebGPU audit recorded **414,092 dispatches**, with zero
execution-time buffer allocations, physics-state uploads, readbacks or waits.
Only the expected bounded command packets uploaded uniforms (maximum 3,584 bytes
per fixture). The full native world suite passed **246 checks**; WebGPU cases
51–81 passed **93 checks**, covering the existing elastic tray/pointer paths and
the transition to granular worlds. The latter audit recorded 4,572,280 dispatches.
Those suffix results are not a claim of full-world coverage on Mesa/WebGPU.
All sixteen world shader programs regenerated for GLSL/HLSL/Metal/WGSL and the
header byte-matched reproduction. Native D3D/Metal execution remains unverified.
See [the granular world contract](gpu-granular-world.md) and evidence in
`build/validation/gpu-granular-world/`.

The native, WebGPU and WebGL2 apps rebuilt. This does not yet expose a new
granular collectible: GPU grain rendering and picking are the next integration
work, followed by elastic grain boundaries and the complete P4
platform/basket/sieve/pile acceptance. The common public GPU facade, mutable
lifecycle/checkpoint/retry handling, earlier collision/elastic gaps, shared MPM,
remaining material pairs, release/performance/device gates, fluids and fields
remain unfinished. The complete P0–P9 goal remains open.

After the app refresh, scene 19 passed rendering, interaction, pause and rebuild
checks on WebGPU and LAN WebGL2. Both screenshots were inspected and both URLs
returned HTTP 200. The server remains running on `0.0.0.0:8095`.

## Direct GPU grain rendering and interactive granular spring tray

Added `grain_world_display` and a single instanced renderer call consuming the
resident current/previous sphere, orientation, identity and metadata buffers.
Each grain retains its physical radius and a colourful textured appearance.
Inactive slots are clipped; a rejected interval still displays accepted state.
The app now exposes scene 20, a 24-grain spring-supported tray with lateral
shake commands and rigid pointer interaction, with the shared CPU recipe on
WebGL2. Individual grain picking remains open.

The recipe's world case 82 passed CPU trajectory comparisons at 1, 240 and
2,400 intervals on NVIDIA OpenGL, Mesa llvmpipe and WebGPU. The browser fixture
recorded 1,735,239 dispatches with no execution-time allocations, state uploads,
readbacks or waits. These three checks extend the world suite to 249; the full
249 were not rerun in this increment.

WebGPU and LAN WebGL2 scene checks passed interaction, pause, rebuild and clear
runtime status; both screenshots were inspected. Paused debug checks verified
24 finite contained grains, supported tray, preserved radii, accepted geometry
remaining visible under rejected metadata, disappearance of inactive slots and
exact image restoration. Debug read/write permissions exist only in that test
harness. The production residency audit leaves buffer usage unchanged.

The final live WebGPU audit observed 120 frames and 494,800 compute dispatches,
with no physics-state uploads, readbacks, queue waits or buffer allocations.
It additionally verified one grain draw per frame and 24 instances per draw.
Evidence and screenshots are retained in `build/validation/gpu-grain-rendering/`.
The new shader regenerated for GLSL/HLSL/Metal/WGSL and matched the checked-in
header byte-for-byte; native Metal/D3D execution remains unverified. Native,
WebGPU and WebGL2 builds succeeded. Both app URLs returned HTTP 200, and the
server remains bound to `0.0.0.0:8095` for testing.

This advances P4 rendering and integration, not the full acceptance gate.
Grain picking, resident elastic/grain boundaries, all three domains in one GPU
world, long-duration pile/sieve/platform/basket gates, the common public GPU
facade and mutable lifecycle/retry/checkpoint work remain. Shared MPM, remaining
material pairs, release/performance/device gates, fluids and fields also remain
unfinished. The complete P0–P9 objective stays open.

## CPU grain picking and transactional prescribed grips

Added physical-radius grain queries to the shared nearest-hit pointer API, with
stable grain IDs and local surface grips. Added validated transient
`WorldGrainTarget` inputs to `PhysicsWorld`. Their spring/damper impulses and
off-centre torques enter the DEM accumulators before the common stability gate;
reaction momentum and spring energy enter diagnostics. Active targets anchor
interaction groups, and removal/clear/release prune them safely.

The CPU pointer preserves the original grip and bounds target motion, including
repeated submissions before acceptance. Tests verify physical-radius hits,
rigid occlusion, no initial snap, off-centre translation/rotation, repeated update
parity, world-origin angular and linear reaction balance, invalid/stale inputs,
whole-step stiffness rejection with unchanged kinetic state and clock, and
release after slot recycling. The pointer executable passes Debug and Release;
all 18 CPU suites pass. Native/WebGPU/WebGL2 apps rebuilt, and the LAN WebGL2
scene 20 interaction/pause/rebuild smoke passed after the update. Evidence is in
`build/validation/cpu-grain-pointer/` and the API contract in `grain-pointer.md`.

This is the CPU reference for the upcoming resident GPU implementation. GPU
picking still selects rigid and elastic objects; it does not read back grain
state or substitute CPU selection. GPU grain candidate generation, target loads,
combined stability accounting and transactional selection remain to implement.
All previously recorded incomplete P0–P9 work remains open. The testing server
continues running on `0.0.0.0:8095`.

## Resident prescribed grain grip forces

Extended `DemGrainStep::prepare` with optional resident 3N prescribed-target
records, matching CPU `WorldGrainTarget` point/grip/stiffness/damping semantics
and carrying generation/enable metadata. The new eight-binding kernel validates
active targets, rotates grips, computes point velocity, force, torque, spring
energy and conservative stability response, then adds these to existing
contact/external accumulators before the common integration/commit gate. No
additional state allocation, upload or readback was introduced. Recycled target
inputs use read/write storage bindings to preserve GL resource ordering.

Added 33 checks (cases 55–65, capacities 2/129/257), including CPU trajectory
parity for rotated off-centre grips and grips with contacts, stale generation,
invalid input, stiffness/damping rejection, late-error rollback, repeated prepare,
inactive slots, disabled poisoned payloads and invalid enable/reserved fields.
Allocation mismatch and aliases with workspace/external loads are rejected.
All 198 grain-stage checks passed on NVIDIA OpenGL and WebGPU; the 33 new checks
also passed on Mesa llvmpipe. The full WebGPU stage recorded 1,267,214 dispatches
and no execution-time allocations, state/uniform uploads, readbacks or waits.
The larger DEM pipeline now contains 690 checks, but that combined run was not
repeated in this increment. Evidence is in `build/validation/gpu-grain-targets/`.

The shader regenerated for GLSL/HLSL/Metal/WGSL and matched the checked-in header.
Native, WebGPU and WebGL2 apps rebuilt. This implements the force-generation
component for GPU picking; resident ray candidates, selection/target publication
and authored rigid/grain-world wiring remain unfinished. The interactive GPU
scene still supports rigid grabs only. No CPU query fallback was added. All
other recorded incomplete P0–P9 requirements remain open.

The rebuilt WebGPU scene 20 passed interaction, paused state/radius/containment,
rejected-state rendering, inactive-slot rendering, restoration and rebuild checks.
The browser harness now moves off the toolbar before comparing full paused
images, avoiding delayed hover UI changes. Both WebGPU and LAN WebGL2 app URLs
returned HTTP 200; the server remains on `0.0.0.0:8095`.

## Resident grain ray selection and interactive grips

Connected the GPU pointer to authored granular worlds. Setup reserves packed
position/orientation/identity query records, targets and sort entries per grain.
Ray candidates use the physical radius and live identity and participate in the
same stable nearest-hit ordering as rigid bodies, nodes and surfaces. The
selection stores the local grip and generation; stale/inactive grain identities
release the trial selection. The device generates speed-limited prescribed grip
targets and damping from mass/inertia, and `RigidGrainStep` forwards them to the
DEM force kernel alongside boundary loads. Selection, bounded target, motion and
histories publish through the same world acceptance gate. CPU input remains a
bounded ray command packet; no selected-ID readback or CPU grain query was added.

Added world cases 83–90: 24 checks at 2/129/257 grains, covering rotated grips,
fixed occlusion, miss, coalesced press/move, release, floor contact, coalesced
press/release, and another body's rejection while dragging. Rejection checks
compare all six accepted pointer records bit-for-bit along with kinetic state,
clock and histories. All 24 passed on NVIDIA OpenGL, Mesa llvmpipe and WebGPU.
The world suite now has 273 checks; the complete suite was not rerun here. The
new WebGPU fixture audit recorded 1,347,580 dispatches with no runtime buffer
allocation, physics-state upload, readback or wait, and at most 2,304 bytes of
uniform command upload per submission.

The real WebGPU mouse test selected grain 14 in scene 20, moved it approximately
0.373 m with a clear common gate, released and rebuilt. Its screenshot was
inspected. Existing rigid and elastic node drags also passed after the pointer
shader changes. The separate production residency audit recorded 120 frames,
505,212 dispatches, one 24-instance grain draw per frame, and zero physics-state
uploads/readbacks, runtime buffer allocations or queue waits. Bounded command
uploads peaked at 1,792 bytes/frame. Median frame time was about 16.7 ms on this
machine for this small scene; this does not prove the broader P7 performance gate.
Evidence is in `build/validation/gpu-grain-pointer/`.

Native, WebGPU and WebGL2 apps rebuilt. The pointer shader regenerated for all
four source targets and matched the checked-in header. Scene 20's instructions
now advertise grain grabbing. The testing server remains bound to
`0.0.0.0:8095`, and the LAN app URL returns HTTP 200.

GPU grain picking is now connected, but P4 still needs resident elastic/grain
boundaries, the combined rigid/elastic/grain world and complete long-duration
pile/sieve/platform/basket acceptance. The common public GPU facade, mutable
lifecycle/retry/checkpoint gaps, shared MPM, remaining material pairs, release
and device gates, fluid and field phases all remain open. The full P0–P9
objective is not complete.

The LAN WebGL2 grain drag, pause and rebuild check also passed. The paused-image
comparison now covers the scene viewport: a failed full-window comparison was
localized to the ImGui diagnostics bar (pixels y=206–235), while the physics
viewport was unchanged. Runtime status and console errors are still checked
separately. The WebGL2 drag screenshot was inspected.

## Corrected pointer fixtures and rigid-only WebGPU bindings

Inspection found that cases 53–69 unconditionally replaced their intended drag
commands with press/release in the same interval. Restricted this override to
case 64, its intended owner, and removed an unreachable duplicate surface setup.
Added an independent expected selection-kind assertion for each fixture, so
matching CPU/GPU results alone cannot hide that command override again. Earlier
fixture passes in this range did not establish their named drag coverage; the
separate live browser tests remain valid evidence of those interactions.

Restored dragging exposed two distinct problems. The small equal-radius tie
sphere had insufficient inertia for the 350 N/m grab at a 10 ms step; the fixture
now uses density 1000, preserving identical hit geometry and tie ordering.
WebGPU then rejected the rigid-only pointer's repeated writable dummy buffer:
empty node and grain bindings shared one allocation. The pointer now allocates
one distinct grain record even with zero grains. This costs 16 setup-time bytes
in that case and avoids writable aliasing without changing runtime transfers.

Corrected cases 53–90 passed all 114 checks on NVIDIA OpenGL, Mesa llvmpipe and
WebGPU, including live rigid/node/grain drags and rollback. The WebGPU audit
recorded 4,825,927 dispatches with no execution-time physics-state uploads,
buffer allocations, readbacks or waits; command uniforms peaked at 3,584 bytes
per submission. This is a suffix regression, not a rerun of all 273 world checks.
Evidence is in `build/validation/pointer-coverage/`, including the initial
fixture rejection and final passing logs.

Native, WebGPU and WebGL2 apps rebuilt. This repairs coverage and a real GPU
binding defect; it does not complete the pending elastic/grain coupling, mixed
three-domain world, MPM, lifecycle/retry/checkpoint/public-facade gaps or the
remaining P0–P9 acceptance and later fluid/field milestones. The complete goal
remains active and the testing server remains on `0.0.0.0:8095`.

The rebuilt WebGPU app passed scene 17 (rigid-only) and scene 20 interaction,
pause, rebuild and rendering checks with clear browser/runtime errors. The
collectible pause comparison now covers the physics viewport, matching the
pointer harness; it saves before/after images and excludes changing ImGui hover
highlights. Console/runtime checks and the granular paused-state and visibility
assertions remain in place. The LAN WebGL2 URL returned HTTP 200.

## External nodal-force input for GPU elasticity

Added optional nodal forces to CPU `DeformableDomain::predict` and GPU
`ElasticSolve::begin`. The GPU's eight-binding predictor consumes one resident
force.xyz/zero record per node, applies the mass-scaled velocity kick before the
inertial prediction, and writes private prediction/working buffers. Repeated
proximal solves reuse that prediction, applying force and gravity only once.
Fixed supports do not move; the future contact owner must account for their
reaction. Count/alias/finite/reserved-word checks reject invalid inputs, and
existing speed/displacement and late shared-error gates control publication.
The normal no-force path retains its previous equations and call sites.

Cases 74–83 add 30 checks covering mixed-mass free nodes, anchored chains,
tetrahedra, repeated solves, invalid and excessive forces, late rejection with
nonzero constraint history, fixed nodes, simultaneous point targets and zero
forces. These pass on NVIDIA OpenGL, Mesa llvmpipe and WebGPU. All 252 elastic
checks pass on NVIDIA and WebGPU; all 18 CPU suites pass, including an independent
mass/impulse/repeated-solve/fixed-support and invalid-input check.

The new-case WebGPU audit recorded 23,237 dispatches; the full elastic regression
recorded 2,332,262. Both had zero runtime allocations, state/uniform uploads,
readbacks and waits. The shader regenerated for GLSL/HLSL/Metal/WGSL and matched
the checked-in header; native Metal/D3D execution remains unverified. Native,
WebGPU and WebGL2 apps rebuilt. Evidence is retained in
`build/validation/gpu-elastic-loads/`, with the contract in `gpu-elastic-loads.md`.

This supplies the elastic receiving side for DEM coupling. Resident grain/triangle
contacts, barycentric reaction reduction and combined contact stability bounds
still need connecting into the shared rigid/elastic/grain transaction. The common
public GPU facade, lifecycle/retry/checkpoint gaps, complete P4 gates, shared MPM,
remaining material pairs, release/device/performance gates and fluid/field phases
remain open. The full P0–P9 goal is not complete.

The rebuilt WebGPU elastic contact tray (scene 19) and granular tray (scene 20)
passed interaction, pause, rebuild, rendering and runtime-error checks. The LAN
WebGL2 URL returned HTTP 200, and the testing server remains available on port
8095.

## Order-independent moving-triangle angular reference

While preparing grain/triangle GPU contacts, found that the CPU face-spin fit
used only edges incident on its first vertex. Under non-rigid deformation,
permuting face vertices therefore changed the angular component used for
friction-history transport. Extracted `triangle_angular_velocity` into a shared
coupling header and changed the normal system to use all three edge differences,
equivalent to the centered least-squares rigid fit. Assembly and back substitution
stay in double precision; the existing singular/collinear fallback is retained.
The CPU granular contact path now uses this corrected reference.

Added rigid rotation/translation recovery, all six non-rigid face permutations,
scale/translation invariance and degenerate fallback tests. Strengthened the
granular comparison helper to reject nonfinite errors. All 18 CPU suites pass,
and the native Debug granular suite passes, including existing two-way momentum,
history, lifecycle, rollback/retry and sieve coverage. Native, WebGPU and WebGL2
apps rebuilt. Contract details are in `triangle-kinematics.md`; evidence is in
`build/validation/triangle-kinematics/`.

This corrects a coupling reference before its GPU port. Resident grain/triangle
collision generation, reaction reduction and combined DEM/XPBD/AVBD integration
remain pending, as do the other recorded P0–P9 requirements. The goal remains
active; no claim of completed elastic/grain GPU coupling is made.

## Resident moving-triangle contact kinematics

Added `compute/SurfaceKinematics` and three portable compute kernels. The stage
consumes resident narrowphase contacts plus sample positions, velocities and
inverse masses, and returns barycentric point velocity, inverse-mass response
and fitted angular velocity. Trial output shares the contact error gate; invalid
active samples invalidate the entire prefix. It allocates only at setup, uses
at most six storage views per pass and needs no uniform updates or readback.

An initial FP32 Cartesian normal solve lost the small rotational component on a
thin triangle. Replaced it with a local-plane fit whose covariance determinant
comes from squared triangle area. The CPU reference now shares the geometric
conditioning cutoff and retains its double-precision pivot safeguard. Added CPU
thin-face recovery and degenerate fallback checks across all six permutations.

All 18 CPU suites pass. All 159 surface checks pass on native NVIDIA, Mesa llvmpipe and WebGPU,
including resident geometry changes, rigid/deforming/prescribed motion and
invalid velocity/inverse-mass rejection. WebGPU recorded 5,762 dispatches with
zero execution-time allocations, state/uniform uploads, readbacks or waits.
The shader regenerated for GLSL/HLSL/Metal/WGSL and matched the checked-in header;
native Metal and D3D remain unverified. Native, WebGPU and WebGL2 apps rebuilt,
and both testing URLs returned HTTP 200. The server remains on port 8095.

Contract: `gpu-surface-kinematics.md`. Evidence is retained under
`build/validation/gpu-surface-kinematics/`. This adds the moving-boundary input
for DEM coupling; grain/triangle friction history, forces, barycentric reaction
reduction, combined stability bounds and the common rigid/elastic/grain
transaction still need implementation. All other open P0–P9 requirements remain
in scope; the full goal is active.

## Resident surface reactions and per-owner load reduction

Added `compute/SurfaceReactions` with five portable kernels, retained radix-sort
and segmented-reduction workspaces. At the triangle witness it assigns the
contact force and moment to the grain/body and the barycentric opposite force
to the three vertices. Fixed nodes retain their reactions for the future owner
routing/diagnostics. Four contributions per contact reduce into force and torque
records per combined sample owner; empty owners are reset on every evaluation.
No floating atomics or host counts are required. Shared errors invalidate both
contact and contribution prefixes; loads remain private trial data.

The surface suite now has 56 cases / 168 checks. Added independent force/torque,
linear and world-angular momentum, shared-owner sum and empty-owner assertions,
plus later-workgroup NaN/Inf force rejection and zero-force cases. All 168 checks
pass on NVIDIA OpenGL, Mesa llvmpipe and WebGPU. Limiting radix sorting to the configured owner
index width reduced WebGPU fixture dispatches from 25,796 to 17,552 without
changing results. The audit reports zero allocations, state/uniform uploads,
readbacks and waits during execution. This is a dispatch reduction, not a
production frame-time claim.

All four shader targets regenerated and matched the checked-in header. Native,
WebGPU and WebGL2 apps rebuilt; both testing URLs returned HTTP 200 and the server
remains running on port 8095. Contract: `gpu-surface-reactions.md`. Evidence is
retained in `build/validation/gpu-surface-reactions/`.

The next integration work remains the DEM contact material/kinematic adapter,
stable friction-history identity and adjacent-face deduplication, combined
stiffness/damping bounds, load routing into both solvers and shared acceptance.
This stage does not yet make the combined rigid/elastic/grain world playable.
The full P0–P9 objective and remaining lifecycle, MPM, cross-material, performance,
fluid and field requirements remain active.

## Resident sphere/surface DEM law and reaction path

Added `compute/SurfaceDem` and four portable kernels to pack moving-surface
contact geometry into the shared DEM law. The adapter computes sphere point
velocity, relative motion, history twist rate, geometric-mean friction and
conservative per-contact stiffness/damping response. The surface fixture now
passes the resulting DEM force buffer directly into conservative reaction
transfer and owner reduction. Shared error merging also catches late law
failures before reaction output can be accepted.

Surface cases 56–65 add 30 checks with CPU law comparisons: mixed moving faces,
frictionless material, stationary contacts, nonpenetrating touch, second-workgroup
invalid angular velocity/inertia/material, response overflow, excessive twist,
and a triangle changed on the GPU before law evaluation. All 198 surface checks
pass on native NVIDIA, Mesa llvmpipe and WebGPU; the 60 standalone DEM-law
checks also pass on all three. WebGPU surface execution recorded 23,913 dispatches and standalone DEM
610; both audits have zero runtime allocations, state/uniform uploads, readbacks
and waits.

The overflow fixture exposed WebGPU arithmetic that did not yield an infinity
for an overflowing K/D product. Added a pre-multiplication bound check so rejection
does not depend on the backend's overflow result. Recycled DEM-law storage views
now use read/write declarations for backend dependency tracking; immutable
settings remain readonly. Both changed shaders regenerated for GLSL/HLSL/Metal/
WGSL and matched the checked-in headers. Native Metal/D3D execution is still
unverified. Native, WebGPU and WebGL2 apps rebuilt and both testing URLs returned
HTTP 200. The testing server remains running on port 8095.

Contract: `gpu-surface-dem.md`; evidence:
`build/validation/gpu-surface-dem/`. The tested path uses initially empty contact
histories. Production sample packing, persistent surface keys and adjacent-face
deduplication, combined K/D reduction, solver load routing and common
rigid/elastic/grain publication remain open. The full P4 basket/platform/sieve
gates and all other remaining P0–P9 requirements remain in scope; the goal is
active.

## Resident surface contact identity and persistent friction history

Added `compute/SurfaceContactKeys`: three portable kernels generate the existing
nine-word DEM cache identity from grain/domain generations and canonical local
node support. Node ownership and liveness are validated, face side uses sorted
local-node geometry, and edge/vertex keys omit face side. The stage is independent
of transient contact-buffer order and authored winding, with all keys and counts
kept on the GPU.

Connected the surface fixture to `DemHistoryCache`. Accepted iterations now
prepare history, evaluate the DEM law, transfer/reduce reactions, merge failures,
validate private history and publish it. Tests compare canonical keys, one/two/
three-step friction history and force outputs with the CPU reference. Added edge,
vertex, opposite-side and reversed-winding cases; invalid owner/generation/node
identity cases; GPU grain/domain replacement generations that reset history and
then retain it; and a late dead-grain edit that preserves accepted history
bitwise against a GPU snapshot. The latter snapshot is test-only and does not
require any CPU readback inside the audited interval.

All 231 surface checks pass on native NVIDIA, Mesa llvmpipe and WebGPU. The WebGPU audit reports
37,283 dispatches with zero runtime allocations, state/uniform uploads, readbacks
and waits. The production and fixture shaders regenerated for GLSL/HLSL/Metal/
WGSL and matched the checked-in headers; native Metal/D3D remain unverified.
Native, WebGPU and WebGL2 apps rebuilt, and the LAN WebGL2 URL returned HTTP 200.
The testing server remains running on port 8095. Contract:
`gpu-surface-contact-keys.md`; evidence: `build/validation/gpu-surface-contact-keys/`.

Adjacent-face duplicate elimination remains necessary: the current history cache
fails safely on duplicate physical keys instead of applying duplicate forces.
Production sample packing, combined stiffness/damping reduction, solver load
routing and common rigid/elastic/grain acceptance remain open. The complete P4
basket/platform/moving-sieve gates and all other unfinished P0–P9 requirements
remain in scope. The full goal remains active.

## Authored-face duplicate reduction in the DEM surface path

Reused `SurfaceContactReduction` ahead of DEM surface motion, contact keys,
history and forces. The path now removes coincident adjacent-face contacts before
they can create duplicate history keys or forces. The new fixture cases include
129 coincident faces, a shared edge across adjacent faces, overlapping distinct
domains, opposite normals and explicit visit-budget exhaustion.

The shared-edge broadphase test exposed a production ordering issue: the previous
reducer kept the first narrowphase input, which could be a later authored face.
Added a stable face-proxy sort before the rigid/domain hash sort. Deduplication
now follows authored face priority independently of broadphase order, matching
the CPU's chosen barycentric node map. Full-identity comparisons still resolve
hash collisions, and accepted-predecessor comparisons preserve the greedy rule
for non-transitive approximate coincidence. The existing sort workspace is reused;
no additional state buffers are needed. Recycled shader views now use read/write
declarations for backend dependency tracking.

All 246 surface checks pass on native NVIDIA, Mesa llvmpipe and WebGPU. The surface WebGPU audit
recorded 44,416 dispatches with zero runtime allocations, state/uniform uploads,
readbacks and waits. Native and WebGPU RigidWorld cases 43–90 also pass all 144 checks,
including shared edges/vertices, separate overlapping meshes, box contacts,
reversed winding, budget rejection and state/history/command rollback.
The world WebGPU audit recorded 11,643,474 dispatches, zero runtime allocations,
state uploads, readbacks and waits, and at most 3,584 command-uniform bytes per
audited interval. These are correctness/residency results, not a real-time
performance claim.

The shader regenerated for GLSL/HLSL/Metal/WGSL and matched the checked-in header.
Native, WebGPU and WebGL2 apps rebuilt; both testing URLs returned HTTP 200 and
the server remains running on port 8095. Contract details are in
`gpu-surface-contact-reduction.md`; evidence is retained under
`build/validation/gpu-surface-dem-dedup/`.

Production grain/sample packing, per-owner combined stiffness/damping bounds,
solver load routing and common rigid/elastic/grain publication remain open.
The complete P4 basket/platform/moving-sieve gates and all other unfinished
P0–P9 requirements remain in scope; the full goal is active.

The rebuilt WebGPU elastic contact tray (scene 19) also passed its live browser
interaction, pause, rebuild, rendering and runtime-error smoke checks. Screenshots
and the smoke log are retained with the deduplication evidence.

## Per-owner GPU surface stability contributions

Extended `SurfaceReactions` with optional paired contact K/D and sample-motion
inputs. A sixth kernel assigns each conservative contact bound to its affected
movable owners; the existing sorted keys and reduction workspace sum a third
channel into per-sample stiffness/damping records. Fixed supports keep force
reactions but receive no dynamic K/D. Zero-weight vertices receive no bound, and
weights are not applied twice to the conservative response. Disabling the channel
clears its old owner values. Additional storage is allocated only during setup.

The surface suite now has 86 cases / 258 checks. Owner sums are compared with the
CPU mapping across shared contacts, fixed supports, zero-weight vertices and
repeated accepted steps. Cases 82–85 add later-workgroup negative bounds, invalid
inverse mass, reserved-word rejection and clearing an enabled channel. Invalid
inputs propagate to the common contact/history gate before publication.

All 258 checks pass on native NVIDIA, Mesa llvmpipe and WebGPU. The WebGPU audit recorded 50,807
dispatches with zero runtime allocations, state/uniform uploads, readbacks and
waits. The updated shader regenerated for GLSL/HLSL/Metal/WGSL and matched the
checked-in header; native Metal/D3D remain unverified. Native, WebGPU and WebGL2
apps rebuilt, both testing URLs returned HTTP 200 and the server remains running
on port 8095. Contract: `gpu-surface-reactions.md`; evidence:
`build/validation/gpu-surface-stability/`.

This provides summed surface-contact K/D per owner. The common driver must still
combine other contact/target contributions and apply its timestep criterion;
these sums alone do not guarantee stability. Production sample packing, solver
load routing, combined rigid/elastic/grain publication, complete P4 acceptance
scenes and all other unfinished P0–P9 requirements remain in scope. The full goal
remains active.

## External loads join the shared rigid/grain interval

Extended `RigidGrainStep::prepare` with optional resident grain loads in the 3N
force/energy, torque and stiffness/damping ABI. A six-binding kernel combines
external and rigid-boundary loads before `DemGrainStep` adds grain/grain and
pointer-target contributions and applies its existing timestep gate. Preparation
applies the proposed kick once without publishing state/history. Invalid live
payloads and overflow reject the shared grain/body gate; dead or inactive slots
ignore poisoned external payloads. The merge buffer is allocated at setup and
uses 48 bytes per configured grain.

Cases 33–41 add 27 checks. Free 2/129/257-grain force/torque trajectories match
an independent constant-acceleration reference with analytic Cayley angles.
Repeated preparation does not double-kick. Stiffness and damping cases explicitly
prove each input bound is safe individually while their sum rejects the interval.
Other cases check nonfinite payloads, excessive bounds, dead-slot poison and
bitwise rollback with nonzero saved friction history.

All 126 rigid/grain checks pass on native NVIDIA and WebGPU; the 27 new checks
also pass on Mesa llvmpipe. The full-stage WebGPU audit recorded 1,168,922
dispatches with zero runtime allocations, state/uniform uploads, readbacks or
waits. Shader generation reproduced the GLSL/HLSL/Metal/WGSL header; native
Metal/D3D execution remains unverified. Native, WebGPU and WebGL2 apps rebuilt.
The live WebGPU grain-pointer test passed selection, motion, dragging, pause
and rebuild, and both testing URLs returned HTTP 200. The server remains running
on port 8095. Evidence: `build/validation/gpu-external-grain-loads/`; contract:
`gpu-rigid-grain-step.md`.

This supplies the receiving side for external grain contacts. Surface/sample
routing, the opposite elastic loads and full shared rigid/elastic/grain validation
and publication still need connecting. Complete P4 scenes and all other remaining
P0–P9 requirements stay in scope; the full goal remains active.

## Surface reactions gather into solver load layouts

Added `SurfaceLoads`, a resident gather from combined sample force/torque/K/D
outputs into interleaved grain loads and separate elastic force/bound buffers.
Immutable solver-slot maps support arbitrary sample order and unused slots;
setup rejects duplicate or out-of-range ownership. No weighting, inverse-mass
scaling or integration is repeated. Fixed elastic reactions remain available.
Four kernels use at most eight bindings, no floating atomics, and setup-owned
storage. Invalid payloads and unsupported nodal torque join the shared error gate
before any history publication. Contact-energy accounting and the common elastic
stability criterion remain the mixed driver’s responsibility.

Connected the gather to the DEM surface fixture before contact-history commit.
All routed words are checked against the independently verified owner reductions,
with reversed destination ordering and unmapped slots. Cases 86–89 add 12 checks
for invalid grain force padding, nonfinite node force, nonzero node torque and
negative grain stiffness in later workgroups. The surface suite now has 90 cases /
270 checks. All 270 pass on WebGPU; the 102 DEM/routing checks pass on NVIDIA
OpenGL and Mesa llvmpipe. The full WebGPU audit recorded 56,607 dispatches with
zero runtime allocations, state/uniform uploads, readbacks and waits.

An initial browser timeout was traced to exceeding the EM_ASM argument limit in
the new test metadata export; splitting the export fixed it. Browser page errors
now print immediately, with timeout diagnostics and optional console tracing.
A headless retry also reported a device-instance readback failure; the normal
headed WebGPU focused and full runs both completed without device errors. The
passing validation does not establish headless reliability.

The shader regenerated for GLSL/HLSL/Metal/WGSL with an identical checked-in
header. Native, WebGPU and WebGL2 apps rebuilt; the server remains running on
port 8095 and both URLs returned HTTP 200. Native Metal/D3D remain unverified.
Contract: `gpu-surface-loads.md`; evidence: `build/validation/gpu-surface-loads/`.

The adapter is connected in the contact fixture, not yet in the authored mixed
world. Production grain/elastic sample packing, elastic summed-load stability,
three-domain validation/publication, contact energy accounting and complete P4
acceptance scenes remain unfinished, as do the other remaining P0–P9 requirements.
The full implementation goal remains active.

## Elastic receiving-side explicit stability gate

Extended `ElasticSolve::begin` with optional summed per-node K/D records alongside
external forces. With bounds present, the existing settings record carries a
finite limit in (0,1]. A new five-binding kernel validates payloads, excludes
fixed nodes from dynamic timestep restrictions, and applies both conservative
DEM criteria before prediction. The owner supplies response-weighted sums;
inverse mass and barycentric factors are not applied again. Implicit XPBD
constraints retain their existing solve. Invalid bounds, excessive K/D and
invalid limits have distinct shared error bits. Repeated proximal solves reuse
the same prediction and do not repeat the load check or kick. No additional
workspace buffers are allocated; bounds add two dispatches to begin.

Cases 84–95 add 36 checks, extending the elastic suite to 96 cases / 288 checks.
Coverage includes safe loads, excessive K/D, summed stiffness with individually
safe halves, invalid payloads/reserved words/limits, fixed supports, repeated
solves, and large finite bounds. A GPU fixture kernel poisons bounds after two
accepted steps; the rejected interval preserves positions, velocities and
populated constraint history bitwise. Allocation/alias tests cover the new input.
The tiny-timestep fixture uses a normal representable timestep-squared value;
subnormal timestep-squared values can flush to zero and are outside the existing
portable gate's admitted range.

All 288 checks pass on NVIDIA OpenGL and WebGPU. The 36 new checks also pass on
Mesa llvmpipe. The full WebGPU audit recorded 2,346,379 dispatches with zero runtime
allocations, state/uniform uploads, readbacks or waits. Both modified shaders
regenerated for GLSL/HLSL/Metal/WGSL and matched their headers. Native Metal/D3D
execution remains unverified. Native, WebGPU and WebGL2 apps rebuilt; the live
WebGPU elastic contact tray passed frames, interaction, rebuild and rendering.
Both testing URLs returned HTTP 200; the server remains running on port 8095.
Evidence: `build/validation/gpu-elastic-stability/`; contract: `gpu-elastic-loads.md`.

This completes a receiving-side gate, not the mixed-world integration. The next
connection is to supply routed surface forces/bounds to the receivers under one
shared rigid/elastic/grain transaction. Production sample packing, contact-energy
accounting, complete P4 acceptance scenes and the remaining P0–P9 requirements
are still unfinished. The full implementation goal remains active.

## Deferred rigid/elastic transaction and external node loads

Split `RigidElasticStep` into prepare and commit while retaining `step` as the
consecutive convenience path. Preparation performs the complete internal and
interface solves without publishing state/history, and forwards optional external
node forces and summed K/D into the elastic predictor/gate. Commit validates the
same allocation identities, merges late rigid/elastic/joint/contact errors, then
runs attachment/surface finish gates before any publication. Dynamic surface
producer errors therefore also join the common gate. Lifecycle checks reject
prepare/commit misuse without consuming the valid prepared interval. No GPU
workspace buffers were added; only allocation references/identities are retained
on the CPU. Recycled stage and fixture snapshot bindings now use writable views
for correct OpenGL hazard tracking.

Cases 87–97 add 33 checks, extending the coupled suite to 98 cases / 294 checks.
GPU snapshots prove that prepare holds every authoritative motion/history buffer
bitwise, while CPU interface references include the external force exactly once.
Valid/invalid loads and bounds, actual loaded joint/contact/attachment/surface
assemblies, and late faults in each metadata source exercise acceptance and
rollback. Late faults follow two accepted steps and retain nonzero numerical
history in the affected family. An inherited fault from one source fixture was
cleared so the new contact test isolates the intended post-prepare failure.

The full 294-check native NVIDIA regression passed. The final 33 checks, with the
stronger history assertions, pass on NVIDIA, Mesa llvmpipe and WebGPU. Their
WebGPU audit recorded 9,379,357 dispatches with zero runtime buffer allocations,
state/uniform uploads, readbacks or waits. The first WebGPU full attempt passed
legacy cases 0–86 and the new cases through 93, then found a fixture assumption:
a jointed assembly had already separated from its surface. The assertion now
checks nonzero joint/contact history for those tests; exact rollback checks still
cover all histories. The corrected 33-case suffix passed. The complete 294 WebGPU
combination has not been rerun in one invocation.

Shaders regenerated identically for GLSL/HLSL/Metal/WGSL. Native, WebGPU and
WebGL2 apps rebuilt. Live WebGPU scenes 18 and 19 passed frames, interaction,
rebuild and rendering, and both testing URLs returned HTTP 200. The server remains
running on port 8095. Evidence: `build/validation/gpu-rigid-elastic-transaction/`;
contract: `gpu-rigid-elastic-transaction.md`. Native Metal/D3D and real-time
performance gates remain unverified.

The next composition is DEM boundary kicks and grain proposals with this deferred
rigid/elastic owner, under the same final gate as surface generation/history and
routed loads. Authored three-domain GPU worlds, energy accounting, complete P4
acceptance scenes and all other remaining P0–P9 requirements remain unfinished.
The full implementation goal stays active.

## Mixed GPU rigid/grain/elastic solver composition — 2026-09-13

`RigidGrainStep` now optionally owns the deferred rigid/elastic solver, replacing
its standalone rigid solver. DEM boundary kicks feed the shared AVBD prediction;
XPBD attachments feed back into the same rigid body proposal. A resident bridge
requires matching grain/elastic timestep and damping, propagates elastic errors
and prevents applying body damping twice. The initial mixed mode explicitly
rejects missing body slots rather than creating accidental fixed anchors.

`RigidElasticStep::validate_finish` exposes final validation without publication.
The parent refreshes both child gates before committing any grain motion, then
publishes rigid, grain and elastic motion/history together. Mixed fixtures compare
seven physical state buffers against an independently stepped CPU world and
snapshot seventeen motion/history buffers for exact prepare/rejection checks.
They cover off-center attachments, damping, unsafe loads, ownership failures,
late errors, repeated prepare and repeated commit rejection.

The complete 162-check rigid/grain family passed on native NVIDIA OpenGL and
WebGPU after the lifecycle checks were added. The WebGPU audit counted 3,124,864
dispatches, zero runtime allocations, zero state/uniform uploads, zero readbacks
and zero waits. Native, WebGPU and WebGL2 apps rebuilt successfully; both modified
shader sources reproduced their checked-in GLSL/HLSL/Metal/WGSL headers exactly.
Evidence is in `build/validation/gpu-mixed-step/`; the contract is
`gpu-mixed-step.md`. These checks do not establish real-time performance.

Mesa llvmpipe exposed an unresolved off-center trajectory discrepancy in case 44,
operation 2 after 16 steps: elastic node 51 x velocity was -0.0724792 versus
-0.0801086 in the CPU reference. The tolerance remains unchanged. The preceding
eight checks passed, and a separate suffix run passed all 27 error/rollback
checks in cases 45–53. Both logs are archived; this is an open backend validation
failure, not a completed portability gate.

The existing 33-check rigid/elastic transaction suffix also passed on native
NVIDIA after the `validate_finish` refactor. Live WebGPU scenes 18, 19 and 20
passed frame, interaction, rebuild and rendering checks. Their logs/screenshots
are archived with the mixed-step evidence. The LAN WebGL2 URL returned HTTP 200;
the server remains running on port 8095.

## Mixed solver precision investigation — 2026-09-13

The previous goal turn completed mixed-solver validation and lifecycle guards.
This turn reproduced and narrowed the remaining Mesa failure without relaxing
the comparison: seven odd-numbered nodes 51–63 differed in x velocity by
0.00762938708 after 16 steps, with maximum node position error 0.0000553131104.
The native checker now reports the complete failing-component count and maximum
error per elastic channel instead of stopping at the first component.

Explicit arithmetic ordering in attachment assembly/targets/duals moved the
failures to another translated row. Ordering the XPBD target projection left the
original result unchanged. Both shader experiments were reverted exactly.
A CPU-only diagnostic of the unchanged fixture found appreciable translation
sensitivity in the CPU reference too: identical translated assemblies produced
x velocities near -0.06199 and -0.08011. This changes the next investigation from
a presumed Mesa-only shader fault to coordinate precision in the shared stiff
coupling and velocity reconstruction. It does not establish the final cause or
close the failed backend gate.

Reproducible CPU diagnostic source, baseline and both experiment logs are in
`build/validation/gpu-mixed-step/precision-diagnostic/`. The original test,
tolerances and authored-world CPU fallback remain intact. P4 production surface
integration and the full P0–P9 objective remain outstanding; the goal stays active.

The authored GPU world still rejects combined grain/deformable scenes, preserving
whole-world CPU fallback until generated grain–elastic contacts are connected.
Next integration must pack those surface samples and stable ownership, route
loads into both participants, include contact history in the common transaction,
and account for energy. The P4 basket/platform/sieve acceptance gates, MPM and
later P0–P9 requirements remain incomplete. The full goal remains active.

After reverting the experiments, all 36 new mixed checks passed again on native
NVIDIA with the expanded diagnostics. Native, WebGPU and WebGL2 builds succeeded.
The LAN page returned HTTP 200 and the existing server remains running.

## Elastic and attachment recycled-buffer dependencies — 2026-09-13

Inspection of the pinned Sokol GL backend confirmed that its storage-buffer dirty
tracking marks only writable shader bindings. A read-only consumer can clear the
pending-write marker without leaving a marker for a subsequent overwrite. The
elastic solver and attachment passes still declared many recycled buffers as
read-only, unlike the newer mixed-step and surface-load modules.

Updated 29 elastic and 19 attachment bindings to read/write declarations. This
includes accepted/trial motion, predictions, multipliers, dynamic topology,
targets, settings and control metadata. Immutable batch parameters and attachment
definitions/adjacency remain read-only. Solver equations, dispatch counts, buffer
sizes and host/device transfer behavior are unchanged. Generated headers reproduce
for GLSL, HLSL, Metal and WGSL; all three application builds succeed.

The complete 288-check native NVIDIA elastic regression passed. The Mesa mixed
suffix still reproduces the identical seven-component case-44 velocity failure,
so this corrects a separately identified dependency gap without claiming to fix
the coordinate-precision issue. Broader coupled and browser validation follows.

The full 294-check native coupled regression passed. All 288 elastic checks also
passed on WebGPU: 2,346,379 dispatches, zero runtime allocations, state/uniform
uploads, readbacks or waits. Evidence is in `build/validation/gpu-elastic-ordering/`.

All 294 coupled checks passed in one WebGPU invocation, including the previously
corrected late-history assertions. The full audit recorded 73,738,779 dispatches
with zero runtime allocations, state/uniform uploads, readbacks or waits. This
closes the previously unrun full WebGPU combination, but not the separate mixed
Mesa precision failure, authored three-domain integration or P4/P5+ acceptance.

The full 288-check standalone elastic family also passed on Mesa llvmpipe after
the binding correction. The original mixed case 44 remains the known failing
Mesa trajectory; its unchanged reproduction is archived separately.

Live WebGPU scenes 18, 19 and 20 passed interaction, rebuild, frame and rendering
checks. Logs/screenshots are archived with the ordering evidence. The LAN WebGL2
URL returned HTTP 200 and the server remains running on port 8095. The complete
unified-engine objective remains active.

## Deferred GPU grain–surface contact owner — 2026-09-13

Added `compute::SurfaceDemStep`, composing contact reduction, triangle kinematics,
stable contact keys, persistent DEM history, contact law, reaction reduction and
solver-local load gathering. Prepare computes forces and proposed history;
validate_finish refreshes the shared error gate without publication; commit
publishes accepted friction history only after the containing world has gated
all participants. Input counts, allocation identity, aliases and phase transitions
are validated. The owner adds no buffers or shaders beyond its component stages.

Nine existing contact fixtures now additionally exercise this owner at three
history lengths (27 checks). Routed grain/node loads, accepted history, keys and
counts match the original CPU-backed component chain bit-for-bit. Frozen GPU
snapshots check all history buffers through prepare and an externally injected
late failure. The baseline requires nonzero tangential history. Wrong gate
allocation, aliased inputs/workspace, repeated prepare and repeated commit are
also rejected. Setup ordering keeps duplicate child diagnostic labels from
replacing the original fixture buffers in browser captures.

The 102-check surface/DEM suffix passed on native NVIDIA and WebGPU. The WebGPU
run includes the explicit nonzero-history assertion and recorded 49,819 dispatches
with zero runtime allocations, state/uniform uploads, readbacks or waits.
Native, WebGPU and WebGL2 applications built successfully. Contract:
`gpu-surface-dem-step.md`; evidence: `build/validation/gpu-surface-dem-step/`.

This completes the deferred contact-stage owner, not authored three-domain GPU
integration. Combined sample/identity packing, generated contact geometry,
propagation of all domain gates, and application of these loads to the mixed
solver remain the next production steps. Energy/work accounting, P4 acceptance,
the mixed Mesa precision discrepancy and the remaining P0–P9 scope are still open.
The complete goal remains active.

Mesa llvmpipe also passed all 102 surface/DEM checks, including the 27 new owner
checks and nonzero-history rollback assertion. This contact-stage result is
separate from the still-open mixed integration trajectory precision test.

The final native rerun passed all 102 checks with the explicit nonzero-friction
assertion. Live WebGPU scenes 19 and 20 passed frame, interaction, rebuild and
render checks. Evidence is archived; the LAN page returned HTTP 200 and the
existing server remains running on port 8095.

## GPU grain/elastic collision sample packing — 2026-09-13

Added `compute::GrainSurfacePacking`, converting separate authoritative grain and
node buffers into shared collision sample/proxy records. Four packing passes
produce positions/orientations, motion/inverse response coefficients, grain
geometry/materials/filters and stable ownership. A fifth pass merges errors back
into both domains and can repeat after downstream contact validation. Immutable
triangle topology and domain-local node identities upload only at setup. All
recycled bindings are read/write for backend dependency tracking.

The initial adapter explicitly requires complete prefixes and live grain slots;
unsupported lifecycle states fail through the common gate. It validates dynamic
mass/inertia, motion, rotation, node inverse mass and prefix consistency without
reading counts on the CPU. Physical input records remain untouched; only metadata
errors/valid counts may change. Output sample order is grains followed by nodes,
ready for bounds/broadphase/narrowphase and the deferred `SurfaceDemStep`.

Nine packing scenarios at 1, 129 and 257 grains add 27 checks within the surface
DEM suffix. CPU-constructed output records verify every word for valid cases,
including prescribed motion of fixed nodes. Eight GPU snapshots verify unchanged
authoritative inputs. Repeated packing reuses allocations. Invalid mass, identity,
prefix, node inverse mass and rotation, sticky domain errors and a late contact
error exercise the common gate. The full 102-check suffix passed on NVIDIA and
WebGPU; the latter recorded 50,335 dispatches with zero runtime allocations,
state/uniform uploads, readbacks or waits. All three application builds succeeded,
and GLSL/HLSL/Metal/WGSL headers regenerated identically.

Contract: `gpu-grain-surface-packing.md`; evidence:
`build/validation/gpu-grain-surface-packing/`. The authored world still needs to
instantiate this packing, generate/route sphere–triangle pairs, prepare the contact
transaction, apply both load arrays to the mixed solver, and propagate all final
errors before any state/history publication. Contact-count policy, energy/work,
P4 acceptance and later milestones remain open. The known mixed Mesa precision
failure is separate from this conversion stage. The full goal remains active.

Mesa llvmpipe passed all 102 checks, including all 27 packing scenarios. Live
WebGPU scenes 19 and 20 passed frame, interaction, rebuild and rendering checks.
The LAN WebGL2 page returned HTTP 200 and the existing server remains running.
Logs and screenshots are archived with the packing evidence.

## Authored GPU rigid/elastic/granular integration — 2026-09-13

Added `GrainSurfaceCollision` and connected authored mixed scenes to the existing
`RigidGrainStep` elastic participant. The world now generates grain–triangle
contacts, preserves their friction history, routes grain and node reactions, and
propagates failure through every participating state/history gate. The total DEM
contact budget includes internal, rigid-boundary and mesh contacts. The new
**Grain membrane tray** is scene 21; the catalogue contains 22 scenes.

World cases 91–96 passed all 18 native and all 18 WebGPU checks: loaded/unloaded
reaction reaches a rigid support through its elastic attachment, damping agrees
with the CPU reference, capacity and summed-budget failures roll back, and an
injected late elastic error preserves nonzero grain–mesh friction history.
The WebGPU checks enforce zero runtime allocations, state uploads, readbacks and
waits; they do not establish real-time performance.

The first authored tray used softened grains and a 1 ms step. Capturing the first
rejected interval (rather than later no-op intervals) showed centre-node summed
stiffness at 0.204163 against the 0.2 stability limit. CPU validation then exposed
a missing GPU maximum-overlap check. Generated grain–triangle contacts now enforce
the authored overlap fraction before evaluating DEM forces. New world case 98
passes at all three sizes on NVIDIA, Mesa llvmpipe and WebGPU, including unchanged
state/history on failure. Its WebGPU audit recorded 371,111 dispatches and zero
runtime allocations, state/uniform uploads, readbacks or waits. Generated
GLSL/HLSL/Metal/WGSL headers reproduce exactly.

The tray now retains the original firmer grain material and uses a 0.125 ms fixed
step. Native case 97 passes 4- and 512-step CPU trajectory comparisons. CPU and GPU
both accept all 4,096 steps (0.512 seconds), but the strict long-run comparison
fails: support 1 x is -0.00263222 on GPU versus 0.00401243 on CPU. The test remains
failing with its original tolerance; neither the cause nor long-run parity is
claimed resolved. A 0.25 ms trial was rejected by the CPU stiffness/damping guard.
General resident retry and practical frame-rate validation remain open.

Contract: `gpu-grain-surface-collision.md`. Diagnostic and rejection-test evidence:
`build/validation/gpu-grain-surface-collision/`. These results do not complete P4
or the full P0–P9 plan. The older Mesa mixed-step precision discrepancy, broader
regression runs, sieve/pile/basket acceptance, energy/work accounting, MPM and all
later milestones remain open. The existing LAN server remains on port 8095.

WebGPU reproduces the long case 97 mismatch (support x -0.0018654149 versus CPU
0.0040124282); its 18 focused mixed-world checks pass. Live scene 21 passed frame,
interaction, pause, rebuild and rendering checks on both WebGPU and WebGL2.
Paused WebGPU state had 3,712 accepted intervals, four valid grains, nine valid
nodes and no error. The screenshot also records approximately 28 seconds of
simulation backlog: the current fixed-step path is not real-time. This is a
measured limitation, separate from the successful residency audit.

The complete 162-check native rigid/grain suite passed after the deferred final
validation refactor. Final native, WebGPU and WebGL2 builds succeeded. The tray
fixture now uses the live scene's two-body coloring bound to avoid scheduling
empty colors/rounds; its long trajectory tolerance is unchanged.
The final two-color native tray rerun retains the same long-run position mismatch;
all 4,096 intervals still accept. Reducing empty scheduling rounds changed neither
the compared trajectory nor the unresolved result.
The complete 162-check WebGPU rigid/grain regression suite also passed after the
refactor: 3,124,864 dispatches, zero runtime allocations, state/uniform uploads,
readbacks or waits. Final evidence is archived with the integration diagnostics.

## WebGL2 granular tray overlap recovery — 2026-09-13

User testing reported `Granular overlap exceeds` in the grain membrane tray and
spring tray. The CPU path validated overlap before integration but could publish
an interval that created excessive penetration. The following interval then
started from invalid geometry, so subdivision could not undo the earlier step.

CPU granular integration now validates the proposed geometry before committing.
It reuses the same filtered grain/grain, grain/rigid and grain/triangle search in
a validation-only mode. This mode preserves velocities, force/history state and
the original interval diagnostics. Excessive overlap rejects the interval that
created it, including any earlier subdivisions, through the existing transaction.
No overlap, stiffness, damping or travel threshold was relaxed.

Live CPU fallback worlds now permit six bounded timestep halvings. Exhausted
`StepRejected` exceptions are caught at the application frame boundary: the
pointer is released, the last accepted scene remains visible, and Retry physics
and Rebuild remain available. Reset clears the fault. The GPU path and its retry
policy are unchanged; equivalent GPU validation of proposed overlap is still open.

Three new granular regressions cover proposal rejection and exact rollback for
all CPU boundary types, including late failure after earlier subdivisions. Each
world remains usable after removing the offending collision interaction. Both
reported tray recipes pass 20 seconds of simulation with five-times-normal nudge
impulses every quarter second (160,000 membrane steps and 9,600 spring-tray steps).
All 18 CPU suites pass, including momentum, histories, sieve, retry and transaction
checks. Native GPU world overlap case 98 also passes its three checks.

Native, WebGPU and WebGL2 builds succeeded. WebGL2 scenes 19/20/21 passed normal
interaction/pause/rebuild/render checks. `world_stress_browser.cjs` additionally
checks the page survives 60 repeated pushes per reported tray and can rebuild;
this UI test permits a safe pause, while the CPU stress fixtures require every
interval to accept. The LAN server remains running on port 8095 and returned HTTP
200. Evidence: `build/validation/granular-overlap-recovery/`.

This fixes the reported CPU abort path and prevents publication of excessive CPU
overlap. It does not close the outstanding long GPU/CPU tray trajectory mismatch,
GPU retry/overlap recovery, real-time performance or the remaining engine plan.

## Non-disruptive test windows — 2026-09-13

Added a test-only Linux launcher and shared browser launch policy following the
user's request. Native runs use `tools/run_test.py`; all seven visible browser
scripts now use `tests/browser_launch.cjs`. XRandR selects the leftmost display.
An X11/XCB interposer applies placement and rejects focus/activation requests,
including Chromium's directly serialized X11 protocol path. No desktop settings
or user-owned windows are changed. `AGENTS.md` preserves the required launch policy.

Monitored native and browser tests kept the active window unchanged and appeared
on the leftmost HDMI-4 screen. Automated clicks/typing still work. Three native
and three WebGPU overlap checks passed; the browser used NVIDIA Blackwell, with
371,111 dispatches and zero runtime allocations, state/uniform uploads, readbacks
or waits. WebGPU launchers select Vulkan with X11; Chrome rendering subprocesses
do not inherit the test guard. Evidence: `build/validation/test-window-policy/`.
The development server remains running. Engine implementation milestones remain
open as recorded above.


## Stability priority and GPU proposed grain overlap — 2026-09-13

The user made stability the primary target over accurate physics. The plan now
prioritises predictable interaction, bounded deformation and recovery, while
retaining the full coupling scope and residency contract. Short parity remains
an implementation diagnostic; long-run acceptance must measure stability and
interaction rather than require matching trajectories. Existing long-tray
failures remain recorded until executable stability checks establish the relevant
behaviour; they have not been hidden by changing tolerances.

Added a resident proposal-position neighbour rebuild and overlap check to the GPU
grain solver. Newly formed mixed-radius contacts are included. Excessive overlap
or proposal search exhaustion rejects before state and friction-history commit;
force-stage contacts and histories are not regenerated or applied a second time.
All 210 grain checks pass on native NVIDIA and NVIDIA WebGPU. The WebGPU suite
recorded 1,331,030 dispatches, zero runtime allocations, state/uniform uploads,
readbacks and waits. Four new fixtures cover excessive existing/new contact,
filtering and accepted near-limit motion at 2, 129 and 257 slots with CPU oracles.
Native, WebGPU and WebGL2 builds succeeded; the LAN server remains available.

This closes proposed grain/grain overlap validation only. Proposed rigid and
elastic boundary validation, automatic resident retries and performance remain
open. The extra neighbour search increases work; its scratch is included in the
reported resident allocation. Evidence: `build/validation/gpu-proposed-grain-overlap/`.

The complete 162-check rigid/grain suite also passes on native NVIDIA and
WebGPU after this change. WebGPU records 3,140,948 dispatches with zero runtime
allocations, state/uniform uploads, readbacks or waits. Generated shader headers
reproduce exactly for GLSL, HLSL, Metal and WGSL.


## GPU proposed grain/rigid overlap — 2026-09-13

Extended the proposal check to solved rigid spheres and boxes. After both domains
prepare, the boundary module refreshes packed samples and reruns bounds,
broadphase and narrowphase using existing scratch. Original compact contacts,
forces and histories remain intact. The normal common gate holds grain, rigid
and any connected elastic state on excessive penetration or search overflow.
Already integrated kinematic poses are not advanced again.

All 180 shared rigid/grain checks pass on native NVIDIA and WebGPU, including
18 new checks with CPU reference acceptance/rejection and exact rollback.
The WebGPU run recorded 3,201,670 dispatches and zero runtime allocation,
state/uniform upload, readback or wait. Generated GLSL/HLSL/Metal/WGSL headers
reproduce exactly. Native, WebGPU and WebGL2 builds succeeded.

This implements discrete proposed grain/rigid overlap validation, adding a
collision search but no persistent scratch buffers. Proposed grain/elastic
validation, automatic device retry, CCD and broader scene stability/performance
remain unfinished. Stability continues to take priority over trajectory accuracy;
none of the existing tolerances was relaxed for these checks.
Evidence: `build/validation/gpu-proposed-rigid-grain-overlap/`.

Live WebGPU scenes 20 and 21 passed frame, interaction, pause, rebuild and
render checks after the boundary proposal change. The LAN WebGL2 endpoint
returned HTTP 200; the server remains running for user testing. These short
checks do not establish the outstanding long-run or real-time acceptance gates.


## GPU proposed grain/deformable overlap — 2026-09-13

Added a resident proposed-geometry check to generated grain/triangle collision.
After the rigid/grain/elastic solve prepares, proposed grains and nodes feed a
second collision search. Its errors join the common gate before any state or
history publishes. Saved force-stage contacts and samples preserve the prepared
friction transaction; no second force or history integration occurs. Contact
counts used by the original interval budget remain intact. Extra persistent
storage is six records per surface-contact capacity plus one metadata record;
existing collision scratch and sample snapshot storage are reused.

Native and NVIDIA WebGPU cases 98–104 pass 21 checks: initial/excessive proposed
overlap, separating motion, filtering, a moving membrane, proposal-only capacity
exhaustion and late failure after accepted nonzero friction history. CPU oracles
confirm the numerical decisions; the GPU pool test deliberately has a valid CPU
step and rejects only the insufficient device pool. The test harness now captures
elastic state immediately before any expected rejected interval, rather than only
before injected elastic errors, making the seeded natural-failure comparison use
the correct accepted state. WebGPU audits record 796,860 and 169,950 dispatches,
with zero runtime allocations, state/uniform uploads, readbacks or waits.

Existing native mixed-world cases 91–96 and the short/medium tray comparisons
remain passing. The long 4096-step diagnostic still accepts every interval and
retains the exact prior trajectory discrepancy (support x -0.00263222 versus
CPU 0.00401243); it is not reported as passing. Per the stability-first policy,
long-run boundedness/recovery gates remain to be implemented and verified.

Native, WebGPU and WebGL2 builds succeeded, generated headers reproduce, and live
WebGPU scene 21 passed frame/interaction/pause/rebuild/render checks. The LAN
server remains running. Proposal overlap validation now covers all three current
grain boundary families, but discrete endpoint checks do not establish CCD,
resident timestep retry or full long-run stability/performance. P4 and later
material/fluid/field milestones remain open.
Evidence: `build/validation/gpu-proposed-surface-overlap/`.


## Per-interval tray stability baseline — 2026-09-13

Replaced only the long case-97 trajectory gate with independent CPU/GPU stability
checks, following the user's stability-over-accuracy priority. The 4- and 512-step
CPU/GPU comparison tolerances are unchanged. CPU still advances every interval in
the 4096-step run. GPU checks every interval on device, recording an error mask,
sample count, peak linear speed and peak edge-length ratio in one 16-byte record.
Bounds cover suspended support/mesh/grain positions and speeds, support spin,
mesh edge distortion and uninterrupted accepted-clock progression. Existing
contact-quality and finite/capacity guards remain active. Prior trajectory
mismatches remain archived as diagnostics; no physics-fidelity fix is claimed.

All 24 focused native and WebGPU checks (97–104) pass. Native peak linear speed is
2.35645 m/s and peak edge ratio is 1.01225; WebGPU reports 2.29379 m/s and 1.01215.
Both accept all 4096 intervals. The WebGPU audit reports 9,918,351 dispatches and
zero runtime allocations, state/uniform uploads, readbacks or waits. The first
audit detected a misplaced metrics-buffer allocation; moving it into setup fixed
the issue without weakening the gate. Generated shader headers reproduce exactly.

This is a 0.512-second unforced baseline at the authored step, not the ten-minute
stress gate or proof of heavy-input recovery. Automatic resident retry, longer
perturbed runs, energy/work and practical frame-rate gates remain open. The
production app is unchanged by this test-only work and the LAN server remains
running. Evidence: `build/validation/gpu-tray-stability/`.


## Repeated-push tray stability and native rejection — 2026-09-13

Added world case 105 with alternating live support impulses every 0.25 seconds.
Normal-strength variants cover 4096/8192 intervals (0.512/1.024 s); the heavy
variant uses five-times-normal impulses for 16384 intervals (2.048 s). CPU and GPU
must accept every interval within the existing per-step stability envelope.
Added first-operation selection on native/browser runners for isolated replay.

Native NVIDIA accepts both normal-strength variants. Its heavy variant fails:
the isolated replay confirms 5962 accepted intervals (0.74525 s), then common error
8388608 holds the world. Peak speed remains 2.97523 m/s and peak edge ratio 1.01441;
the clock requirement fails, not the bounded-motion checks. CPU independently
accepts all heavy intervals. Error 8388608 combines several granular safeguards,
so the specific originating check is not yet identified. The failure occurs before
the fourth scheduled push, at interval 6000.

NVIDIA WebGPU accepts the full heavy variant, with peak speed 3.41514 m/s and peak
edge ratio 1.01449. Its 31,801,396-dispatch audit records 16,128 bytes of command
uniforms over nine pushes and zero runtime allocations, state uploads, readbacks
or waits. This is a backend-dependent native failure; the WebGPU pass does not
close it. The native heavy regression remains failing, with no relaxed limits or
expected-failure conversion. Both test builds succeeded and the existing LAN
server remains available. Production physics was not changed by this fixture.

Next: capture the originating safeguard and proposed state at the first native
rejection, then implement/validate recovery. This remains far short of the planned
ten-minute stress/performance gate. All broader implementation milestones stay
open. Evidence: `build/validation/gpu-tray-push-stability/`.


## Resident first-failure tracing — 2026-09-13

Added optional `trace_faults` creation capability with a resident first-error
record: observed stage, accepted 64-bit clock, error flags and raw source metadata.
Mixed worlds have eight detailed observation points and all worlds have a final
shared-gate fallback. The first failure survives subsequent stopped intervals.
Setup-only stage constants/views avoid per-step uniform uploads; disabled worlds
have no trace buffers or dispatches. Enabled mixed worlds use 2336 buffer bytes
and up to nine small dispatches per interval. No host physics query is added.

The native heavy replay still stops at 5962 accepted intervals and now identifies
stage 4 (coupled rigid/elastic preparation), error 8388608. In that path the flag
comes from the elastic load stability kernel's summed stiffness/damping criterion.
The guard requires a smaller common timestep. Tracing reproduced the same failure
clock and peak motion, and does not turn the heavy acceptance test into a pass.
The next recovery work can target this concrete pre-integration load rejection.

All 24 trace regression assertions pass on native NVIDIA and WebGPU: initial and
proposal overlap, proposal capacity, accepted empty controls, retained clock after
accepted friction history, and pure-rigid fallback. The mixed WebGPU audit records
967,152 dispatches; the fallback records 52,633. Both have zero runtime allocations,
state/uniform uploads, readbacks or waits. Builds and generated-header reproduction
pass. The case-range selectors now support an inclusive last case.

Tracing exposed an overly close initial position in the case-103 capacity test:
it was already inside the 5 mm surface margin. The fixture now starts with a 6 mm
gap and moves 7 mm within the existing travel bound, so the asserted failure is
specifically in proposed geometry (stage 8). The CPU step is valid. This corrects
the earlier evidence's attribution without changing physical tolerances.

The server remains running. Resident recovery, full long-run/performance gates,
MPM and all remaining engine milestones stay open.
Contract: `gpu-first-fault.md`. Evidence: `build/validation/gpu-first-fault/`.

Checkpoint regression completion: all 130 native GPU and WebGPU MPM fixtures
passed. The full browser suite recorded 12,744,264 dispatches with zero audited
runtime allocations, uploads, copies, maps or waits. Native, WebGPU and WebGL2
application builds passed; the development server continues on port 8095.

Shared material/grain retry regression completion: all 137 native GPU and WebGPU
MPM fixtures passed. The complete browser suite recorded 12,779,968 dispatches
with zero audited runtime allocations, uploads, copies, maps or waits. The retry
shader header reproduced byte for byte. The full engine objective remains open.

Final mixed-world regression: native GPU and WebGPU recovery cases 116–120 passed
all 15 operations after the CPU swept-boundary change. Final direct-ray browser
checks passed all 13 stations on both rendering backends, and the WebGPU canvas
was captured and visually reviewed without grab overlays. Porting local grain
travel reachability to the GPU path, full-speed shared GPU playground physics and
the remaining plan milestones remain open.

## GPU distance springs for the combined playground — 2026-09-16

Removed the authored GPU world's rejection of `SceneSpring`. Distance springs
now use the existing colored constraint graph, six-DOF force assembly and common
commit gate. The shader follows the retained CPU spring force/Hessian, including
rotated anchors, compression, zero rest length and the coincident-anchor rule.
Creation resolves automatic rest lengths from the initial world-space anchors;
connected-pair collision exclusions match the CPU. Springs add no per-constraint
dispatches or new buffers. They do not use joint multiplier/penalty history.

Native GPU and NVIDIA Blackwell WebGPU passed all 123 joint/spring operations
(45 new) and 24 new authored-world operations. Coverage includes mixed joint and
spring chains, malformed input, late integration rejection with exact pose/
velocity/history preservation, rotated automatic rest length, floor contacts
and a spring body receiving a grain load. WebGPU audits recorded 291,966 and
4,474,845 dispatches respectively, with zero runtime allocations, uploads, maps,
readbacks or waits. Native, WebGPU and WebGL2 applications built.
Evidence: `build/validation/gpu-springs/`; contract: `gpu-rigid-joints.md`.

The combined playground has not switched to GPU physics. Remaining blockers
include its custom mounted-spring and gear forces, the shared rigid/DEM/MPM
composition (the resident world still rejects grains with MPM), material pointer
input and conversion of the playground's complete recipe/render path to the
device world. The dispatch counts also show why a GPU port alone is not a
real-time performance claim. End-to-end profiling and submission optimization
remain required before the combined sandbox can be advertised as fast GPU physics.
