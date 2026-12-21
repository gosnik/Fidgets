# GPU rigid engine versus Box3D

This comparison measures the actual `compute::RigidWorld` GPU solver against
Box3D on shared rigid workloads. The GPU is the primary engine under evaluation.
The earlier [AVBD comparison](box3d-comparison.md) and
[CPU optimizations](cpu-optimizations.md) concern a separate CPU implementation.

## Reproduce

From the repository root, on Linux with hardware OpenGL compute support:

```sh
cmake -S fidgets -B fidgets/build/box3d-native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DFIDGETS_BOX3D=ON -DFIDGETS_BUILD_TESTS=ON
cmake --build fidgets/build/box3d-native --target fidgets_gpu_box3d_benchmark
python3 fidgets/tools/run_test.py -- \
  fidgets/build/box3d-native/fidgets_gpu_box3d_benchmark \
  --steps 600 --warmup 120 --repeats 3 --retry-halvings 0 \
  --report-file "$PWD/fidgets/build/box3d-native/gpu-box3d.json"
```

The launcher enforces the desktop window policy. The benchmark opens a small
OpenGL context but performs no rendering in timed intervals. Software renderers
are rejected by default. A failed backend remains in the JSON report, the other
backends continue, and the process returns nonzero after writing the report.

## Protocol and timing definitions

`tests/rigid_benchmark_fixture.hpp` supplies the same body geometry, material
inputs, gravity, joints and scheduled commands to both engines. Each interval
represents 1/120 s. GPU AVBD uses 12 iterations; Box3D uses four substeps with its
normal SIMD path on one CPU thread. GPU retry halvings are explicitly zero in the
primary run, matching the rigid collision board's policy. Retry-enabled results
are separate diagnostics. These are comparable authored inputs, not identical
numerical algorithms or an error-matched accuracy comparison.

Each repeat creates fresh worlds for serial latency and batched throughput,
warms them for 120 intervals, then measures 600 intervals. Commands begin at the
selected warmup boundary. Backend order rotates across the three repeats.
Construction, conversion, rendering and state readback are outside timing.
Stepping includes scheduled commands and the engine's internal validation and
retry graph. Box3D sleeping is disabled for the primary comparison because the
GPU implementation at that baseline had no body sleeping; sleeping-enabled results are also saved.

- `batched_ms_per_step`: wall time for 600 submissions and GPU completion at the
  end, divided by 600. Box3D uses the equivalent stepping loop. Reported p50 is
  the median of three batch averages; its p95 is not a per-step tail percentile.
- `completed_ms`: wall time from GPU step submission to its completion fence,
  with one interval in flight. It includes host submission and waiting.
- `host_submit_ms`: host time around submission, including timer query brackets.
  Driver backpressure can be included; this is not guaranteed to be CPU-only work.
- `post_submit_wait_ms`: time after submission until completion.
- `gpu_timeline_ms`: hardware elapsed-query time around the submitted graph.
  It can include barriers, GPU idle time and gaps while the host feeds commands;
  it is not the sum of active shader execution times.

Serial timing p50/p95 summarize 1,800 individual intervals. The GPU clock must
accept every interval, with no sticky error. State checks require finite poses
and velocities and coarse floor containment. A successful fixture has 3,600
measured accepted intervals across serial and batch runs. Failed fixtures do not
publish partial timing statistics.

## Scope

These measurements use the native OpenGL compute backend. They establish neither
WebGPU/browser performance nor rendered frame rate. Mixed rigid, deformable,
grain and MPM scenes are outside Box3D's supported scope. Joint stiffness mappings
and contact trajectories differ between the engines, as described in the
[adapter documentation](box3d-comparison.md#supported-toys-and-mappings).

## Results on 2026-10-04

NVIDIA GeForce RTX 5080, driver 595.91.07, OpenGL 4.3 compute; Intel Core Ultra
7 270K Plus, Linux x86_64, GCC 15.2.0, Release build. Box3D completed all eight
workloads with both sleeping policies. GPU completed six and failed two.
[Raw primary results](benchmarks/gpu-box3d-2026-10-04.json) contain all timing
percentiles, capacity settings, acceptance counts and failure records.
[Environment and run arguments](benchmarks/gpu-box3d-environment-2026-10-04.json)
are recorded separately. CPU affinity and GPU clocks were not locked; these are
desktop measurements, not an isolated clock-controlled laboratory run.

Milliseconds per interval, lower is faster. The ratio is GPU batch time divided
by Box3D batch time with sleeping disabled; larger means the GPU is slower.

| Workload (total bodies) | GPU batch | Box3D batch | GPU / Box3D | GPU completed p50 | GPU timeline p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| tower_21 (21) | 1.916715 | 0.016068 | 119.29× | 1.406315 | 1.374912 |
| tower_81 (81) | 2.235435 | 0.062745 | 35.63× | 1.618741 | 1.587584 |
| tower_321 (321) | 11.050482 | 0.251105 | 44.01× | 9.390166 | 8.821344 |
| tower-stress-active (321) | 11.340986 | 0.195678 | 57.96× | 9.404760 | 8.929440 |
| sphere_pile (65) | Failed: 8192 | 0.039999 | — | — | — |
| pendulum_sculpture (18) | Failed: 131072 | 0.006946 | — | — | — |
| chain_curtain (38) | 1.263869 | 0.020127 | 62.79× | 0.879146 | 0.847424 |
| shared_assemblies (15) | 1.547711 | 0.007753 | 199.63× | 1.199161 | 1.168448 |

The GPU's batched cost is 35.63–199.63× higher on successful workloads. Both
321-body fixtures exceed the 8.33 ms budget for a 120 Hz simulation interval,
while Box3D stays below 0.26 ms. These figures exclude rendering.

Retry diagnostics are saved separately: [tower](benchmarks/gpu-box3d-retry3-tower-2026-10-04.json)
uses 120 measured intervals and one repeat; [sphere pile](benchmarks/gpu-box3d-retry3-sphere-2026-10-04.json)
and [pendulums](benchmarks/gpu-box3d-retry3-pendulum-2026-10-04.json) use 600 intervals
and one repeat. Each has 120 warmup intervals. The tower's 16.11 ms batch time
illustrates the cost of submitting the retry graph, not a matched three-repeat
estimate. The two solver failures persist.

## Reduced-capacity diagnostic

A second full matrix keeps 1,024 pairs and 2,048 contacts but reduces colors from
16 to 8 and coloring rounds from 64 to 8. It uses the same warmup, intervals,
repeat rotation and validation. [Raw tuned results](benchmarks/gpu-box3d-tuned-2026-10-04.json)
include fresh Box3D measurements for the ratios below.

| Workload | Tuned GPU batch ms | GPU / Box3D | Dispatches per interval |
| --- | ---: | ---: | ---: |
| tower_21 | 2.019062 | 124.04× | 184 |
| tower_81 | 2.263562 | 35.55× | 184 |
| tower_321 | 7.087170 | 27.71× | 1,063 |
| tower-stress-active | 7.211857 | 35.64× | 1,063 |
| sphere_pile | Failed: 8192 | — | — |
| pendulum_sculpture | Failed: 131072 | — | — |
| chain_curtain | 1.298594 | 63.18× | 184 |
| shared_assemblies | 1.642676 | 210.81× | 184 |

Both 321-body fixtures improve by approximately 36%, with dispatches dropping
from 1,983 to 1,063 per interval. Small worlds remain at 184 dispatches and show
no improvement. Reduced scheduling capacity therefore helps the large-world
fallback but does not close the gap: Box3D remains 27.71× faster for the settled
321-body towers and 35.64× faster for the disturbed towers. Both GPU failures
persist. This profile passed the coarse benchmark checks for six fixtures; it
is not a general guarantee that every app contact graph fits eight colors and
eight coloring rounds, or that constraint errors match the original profile.

## Scheduling and stability findings

The primary capacity profile is 1,024 pairs, 2,048 contacts, 16 colors and 64
coloring rounds, with compute batching enabled. This is a recorded benchmark
profile, not a claim that every app scene uses these capacities. For example,
the authored playground reserves 8,192 pairs. Lower capacities can reduce work
but must still accommodate each workload's contact graph.

`RigidSolve::iterate()` has a fused color path for small worlds. When that path
is unavailable, it loops over every configured color for each of the 12 solver
iterations, separately submitting joint assembly, contact assembly, combination
and primal work. Larger worlds also require reduction passes. The measured
dispatch count therefore jumps from 184 per interval in the small fixtures to
1,983 in the 321-body fixtures. This is strong evidence of scheduling and launch
overhead; the benchmark does not isolate how much time each shader or barrier
accounts for.

The retry-enabled tower diagnostic submits 3,482 dispatches per interval on a
fixture that also completes with retries disabled. `RigidWorld::step()` submits
all 15 bounded attempt slots for a three-halving budget; inactive attempts are
gated on the GPU but their command submissions remain. Avoiding unnecessary
attempt submissions is a separate optimization from faster solver arithmetic.

The sphere pile reports `invalid_rigid_state` (8,192), and pendulums report
`angular_prediction_failed` (131,072). Three retry halvings reproduce both
failures. Neither bit is in the default retryable mask, so increasing that budget
does not repair these failure paths. Diagnosing the invalid state and angular
prediction is required before claiming complete rigid-workload support.

The measurements motivate GPU work on fewer graph-coloring passes, larger fused
solver coverage, elimination of empty color passes, and a retry schedule that
avoids submitting inactive attempt graphs. GPU sleep and active islands could
also help settled workloads. These are implementation targets, not measured
speedups or guarantees of matching Box3D.

## Verification

The final benchmark received an independent code review. The native Box3D build
passes all 26 regression tests. Forced pair-capacity failure produces explicit
GPU failure JSON and nonzero exit status while preserving Box3D records; an
unmatched workload also returns failure JSON and nonzero status. Hardware timer
query support, GL errors, completion fences and resource cleanup are checked.
The full matrices intentionally return exit status 1 because two GPU workloads
fail validation; their JSON reports retain the successful measurements.

## GPU residency and caching research (2026-10-04)

The source audit changes the emphasis of the optimization plan: simulation data
is already resident. The principal opportunity is retaining and reusing computed
work and reducing host-driven stage submission, rather than moving body state
off the CPU for the first time. Research below is architectural evidence, not
new performance measurements or implemented speedups.

### What crosses the device boundary now

`RigidWorld::setup()` allocates state, scratch buffers and pipelines once.
`RigidWorld::step()` does not allocate buffers or upload/read back body state.
Settings and authored commands are resident; retry checkpoints and restores are
GPU operations. The app renderer consumes device views directly in
`main.cpp`, so simulation poses do not round-trip through CPU rendering mirrors.
Benchmark validation readbacks are outside timed stepping. The serial benchmark
waits after each interval to measure latency, whereas throughput waits once at
the end of each batch.

`RigidWorld::flush_commands()` uploads new live impulses and release requests
only when pending. The current uniform packet is 1,552 bytes, holding a header
and room for 32 commands, even when fewer commands are queued. Up to eight
packets handle the 256-command limit. Each command carries three 16-byte records.
`WorldPointer::flush_commands()` uploads a 96-byte packet only when a pointer
action is pending. These are modest payloads. Repeated pipeline and storage-view
binding calls are host/API work; they are not uploads of the bound buffers.

Relevant implementation: `src/physics_engine/compute/rigid_world.cpp`,
`world_pointer.cpp`, `primitives.cpp`, `compute_batch.cpp`, and
`src/main.cpp`. `tests/compute_rigid_browser.cjs` and
`tests/compute_rigid_grain_browser.cjs` assert zero allocations, uploads, maps,
readbacks and waits in their measured compute-module operations. Those fixture
assertions are not a measurement of every interactive world frame; interaction
and diagnostic paths must be counted separately.

### Lessons from other engines

| Source | Relevant technique | Implication for this engine |
| --- | --- | --- |
| [PhysX Direct GPU API](https://nvidia-omniverse.github.io/PhysX/physx/5.5.1/docs/DirectGPUAPI.html) | Batched access to device state and controls; routine CPU state copies are disabled. | Preserve device rendering, picking and command handling; avoid adding CPU mirrors or synchronous queries. |
| [MuJoCo Warp performance tuning](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html#performance-tuning) | Captures repeated stepping as CUDA graphs; tunes contact/constraint capacities; supports convergence-based early exit. | Reuse execution structure and dispatch from active work rather than reserved capacity; retain convergence checks. |
| [MuJoCo Warp large scenes](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html#large-scenes) | Sleeping islands and compact active-DOF workspaces reduce collision/solver work. | GPU-owned activity lists can reduce the working set without CPU activity readback. |
| [Newton introduction](https://newton-physics.github.io/newton/latest/tutorials/00_introduction.html#acceleration-with-graph-capture) and [model coloring](https://newton-physics.github.io/newton/latest/api/_generated/newton.ModelBuilder.html#newton.ModelBuilder.color) | Graph capture reduces repeated launches; VBD model coloring is prepared before finalization. | Cache topology-derived data for authored joints; handle dynamic contact edges separately. |
| [AVBD paper, section 4](https://graphics.cs.utah.edu/research/projects/avbd/Augmented_VBD-SIGGRAPH25.pdf) | GPU implementation persists contact force/stiffness, caches step-start constraint derivatives, and uses incremental coloring with double-buffered updates for conflicting colors. | Our contact history is already persistent, but derivative reuse and less expensive coloring deserve controlled solver experiments. |
| [NVIDIA FleX manual](https://nvidiagameworks.github.io/FleX/1.2/lib_docs/manual.html#threading) | Asynchronous stepping/transfers and graphics interop; mapping with a wait flag synchronizes. | Keep diagnostics asynchronous and render resident buffers. FleX is an older particle engine, so this is a data-flow lesson rather than a rigid-solver comparison. |

PhysX explicitly describes GPU benefits for scenes with thousands of active
actors in its [GPU simulation guidance](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/docs/GPURigidBodies.html#performance-considerations).
Neither those workloads nor AVBD's large paper scenes establish a speedup for
our 15–321-body interactive tests. Single-world latency and large/batched-world
throughput should remain separate objectives.

### Prioritized changes that retain GPU ownership

| Priority | Proposed change | What it avoids | Correctness and implementation constraints |
| --- | --- | --- | --- |
| 1 | Fuse solver work in bounded tiles or independent dynamic-body islands, retaining poses and force accumulations in workgroup memory where practical. | Repeated assembly/combine/primal launches and intermediate global-buffer traffic; targets the measured >256-body fallback. | Size tiles against shared memory/register limits. Fixed floor bodies must not join otherwise independent dynamic islands. Couplings across tiles still require ordered stages. |
| 2 | Cache authored-joint adjacency and topology-derived ranges with GPU-visible generations. Reuse contact/union adjacency and colors when indexed edge records, contact-slot mappings, relevant metadata and writable-body masks remain valid. | Repeated radix sorting, range construction and recoloring for unchanged topology. | Arcs refer to edge indices, so equal unordered endpoint sets are insufficient after compaction or reordering: remap arcs or rebuild. Invalidate on joint release, endpoint/slot changes, body activity/topology changes, and rollback where relevant. A hash alone is not a proof of unchanged topology; retain an exact check or authoritative change generations. |
| 3 | Prototype step-start contact/joint derivative caching, separately from schedule caching. | Repeated rotated-anchor, Jacobian and Hessian computation in every iteration. | Current shaders cache initial constraint state and dual history but recompute pose-dependent derivatives. Frozen derivatives change nonlinear behavior; compare convergence, angular motion, friction, joint error and failure rates before adopting. Refresh on each attempt/substep. |
| 4 | Maintain GPU active lists/counts and add indirect dispatch to the shared graphics abstraction. | Capacity-sized execution and CPU readback to discover active group counts. | Extend Sokol's GL and WebGPU implementations with indirect-buffer usage, limit validation and storage-write-to-command-read hazards. Indirect dispatch still requires host encoding of each command; it is not graph replay. |
| 5 | Add a refit path for the existing GPU BVH and a persistent static partition. | Morton sorting and tree reconstruction when existing topology remains adequate; work on unchanged static geometry. | Recompute current/predicted bounds, refit internal bounds and use quality metrics for periodic rebuilds. Cached candidate pairs require conservative bounds covering all motion and correct invalidation; do not reuse stale narrowphase geometry. |
| 6 | GPU island sleep, wake propagation and compact active solver domains. | Collision/solver work on stationary bodies while keeping activity decisions on-device. | Wake on input, contact with active bodies, topology changes and relevant field changes. Contact edges can merge/split islands; rollback must include activity/cache state. Sleeping is a separate comparison profile. |
| 7 | Move iterative/retry control into bounded fused GPU work or a native graph backend with conditional execution. | Host submission of empty colors, converged iterations and inactive retry attempts. | Preserve accepted clocks, bounded budgets, root rollback and failure reporting. Shader gating alone retains launch cost. Full device control across multiple workgroups is not supplied by ordinary workgroup barriers. |
| 8 | Coalesce interaction events and upload only dirty commands/settings; consider a staging ring for larger command streams. | Padding and multiple upload dispatches during heavy input. | Preserve ordered releases/impulses; only coalesce pointer moves when intermediate events are irrelevant. Do not overwrite in-flight ring segments. Expected benefit is lower than solver/scheduling changes for current workloads. |

These are proposed directions, not a requirement to execute all eight before
measuring. First profile stage costs, then prototype fused solving and topology
reuse; derivative caching should have its own numerical comparison.
The existing sphere and pendulum failures remain separate correctness work and
must not be hidden by new caches, activity masks or relaxed validation.

### Backend choices and GPU caching limits

Our pinned Sokol exposes explicit `sg_dispatch()` only. Both native
[OpenGL indirect dispatch](https://wikis.khronos.org/opengl/GLAPI/glDispatchComputeIndirect)
and [WebGPU indirect dispatch](https://www.w3.org/TR/2023/WD-webgpu-20230302/#dom-gpucomputepassencoder-dispatchworkgroupsindirect)
can take dimensions from device memory, so extending both backends is feasible.
The producer's writes must be visible to command consumption. Device-side
compaction can therefore drive work without a CPU count readback, but does not
remove the remaining host dispatch sequence.
The extension must add indirect-buffer usage and command-read hazard handling;
the current Sokol API does not expose them for indirect compute dispatch.

MuJoCo Warp and Newton's CUDA graph strategy cannot simply be enabled in our
OpenGL/WebGPU implementation. An optional CUDA backend would require kernel
porting, resource lifetime management and rendering interop. CUDA graph replay
can amortize host launch setup; [conditional graph nodes](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-graph-nodes)
can control device-dependent loops. Treat that as a separate native prototype,
with the same fixtures and correctness checks, rather than a promised free
optimization of the browser path. An application-side list of cached OpenGL
calls only reduces our bookkeeping; it is not equivalent to CUDA graph capture.
Graph replay also retains required data dependencies and does not make expensive
shader arithmetic or memory traffic disappear.

Semantic caches (topology, contact history, derivatives, BVH structure) and
hardware caches are different. GL/WebGPU give limited direct control over L1/L2
residency. Compact active buffers, coalesced accesses and workgroup reuse can
improve locality, but cached data still needs explicit versions and dependencies.
A single persistent kernel with a homemade global barrier can deadlock when
some workgroups are not resident; use bounded local fusion or supported native
cooperative/graph mechanisms instead.

### Measurements needed before accepting optimizations

Add asynchronous stage timings for bounds/broadphase, narrowphase, contact
history, schedule construction, primal/dual solving, validation and retry work.
Track dispatches, binding changes, memory barriers, command bytes, cache hits,
BVH refits/rebuilds, active bodies/contacts/colors and retry attempts. Consume
timing results later through a query/readback ring rather than stalling each
stage in the app. Retain a separately synchronized benchmark for completed work.

Each candidate must retain acceptance/failure checks and add meaningful quality
comparisons where it changes the solver: joint/contact error, friction behavior,
energy behavior and long-run stability. Re-run the eight shared fixtures, include
scenes on both sides of the fused-path threshold, and measure larger single
worlds and batches separately. Report upload reductions, dispatch reductions and
completed simulation time independently; fewer CPU calls alone do not prove a
faster GPU solver.


## Implemented GPU optimizations (priorities 1–6)

The implementation is shared by native GL and WebGPU. Ordinary stepping keeps
physics state, topology checks, activity counts, indirect arguments and BVH
classification on the device. It adds no body-state uploads or count readbacks.
The existing small command packets remain the interaction boundary.

| Priority | Implementation | Scope and policy |
| --- | --- | --- |
| 1 | A 256-lane fused solver processes up to 512 rigid bodies, with two bodies per lane, 16 KiB of shared pose storage and private proposals retained through the common error gate. | Enabled by default. With compact activity, independent awake islands can use separate workgroups; shared fixed/kinematic supports remain read-only. Larger worlds and external force coupling retain the existing ordered solver. World setup includes a synthetic fixed anchor, so the tier covers up to 511 scene bodies. |
| 2 | GPU exact comparisons cache joint, contact and union topology, sorted indexed adjacency, ranges and colors. Keys include all indexed records, writable masks, active counts, generations and colored/adjacency build mode. | Enabled by default. Failed/inactive builds invalidate retained outputs before a subsequent hit; successful retries cannot reuse overwritten colors. Contact-slot reorder and body sleep/wake invalidate topology safely. |
| 3 | Optional step-start rotated anchors and Jacobians are refreshed by every solver begin/attempt and reused during iterations. Constraints and dual updates continue to use current poses. | Experimental and off by default. This changes nonlinear convergence. A rotating off-center joint comparison checks accepted progress, pose/angular differences and anchor residuals. |
| 4 | GPU activity compaction writes an active-index stream and indirect dispatch arguments. The Sokol overlay supplies GL and WebGPU indirect dispatch, indirect buffer usage and storage-write/command-read barriers. | Opt-in. Active restoration uses the compact domain, and fused primal loops visit its indices; an all-sleeping fused domain dispatches zero groups. The direct policy uses the same list with a direct workgroup launch. Commands still require host encoding. |
| 5 | GPU BVH refits reuse a persistent static/dynamic Morton partition and indexed permutation. Exact unchanged leaves skip writes. Classification, count and identity changes force rebuilding, with a periodic full rebuild. | Opt-in. Static and dynamic leaves share one balanced tree; this is not two independent BVHs. Current bounds and filters remain authoritative, internal bounds are reduced every step, and candidates/narrowphase geometry are regenerated. |
| 6 | Bounded GPU dynamic-island union, quiet-time sleeping, input/contact/kinematic/topology/field wake propagation and private solver masking. Sleeping constraint multipliers/penalties are preserved. | Opt-in, rigid-only, at most 512 allocated bodies. Fixed supports do not merge islands. Activity and cached field state participate in retry checkpoints; authoritative modes/masses are restored before acceptance. Configured pointers allow idle worlds to sleep; a held pointer conservatively wakes every island, and release restarts quiet time. |

Activity still runs after current collision generation, and collision and solver
preparation are capacity-sized. This first implementation reduces active primal
work; it does not eliminate every sleeping-body collision or history-preparation
launch. Persistent topology caching avoids active sort/color arithmetic but still
encodes the bounded command sequence. These are the remaining sources of overhead
when a CPU engine has almost no awake work.

The app exposes `GPU policy` choices for device worlds. Native startup accepts
`--gpu-policy validated|resident|derivatives`; browser startup accepts
`?gpu-policy=resident` or `?gpu-policy=derivatives`. The validated policy uses
fused solving and exact topology caching. The resident policy adds BVH refit and
eligible rigid activity; derivatives additionally enable the numerical experiment.
Mixed material worlds retain their existing activity handling.

The standalone comparison exposes `--fused-limit`, `--cache-topology`,
`--cached-derivatives`, `--compact-active`, `--gpu-sleep`, `--indirect` and `--refit`.
Sleeping is reported as a separate profile, alongside both Box3D sleep policies.

Validation includes 27 native CTest targets and an explicit GPU optimization
fixture: actual 257/511 allocated-body fused worlds with opaque position lanes,
dense fused/fallback trajectory and retry agreement, exact cache hit/mutation and
failed-build recovery, current-bound refits and classification changes, island
wake and rollback, idle/held/released pointer transitions, zero-count indirect work, field wake, and preserved joint and
contact histories through sleeping intervals. The rotating-joint experiment at
20 accepted steps measured a 0.000764 position difference, 0.001196 radians of
rotation difference and 0.000177/0.000186 baseline/cached anchor residuals. These
bounded checks do not establish equivalent convergence across all scenes.

Fresh hardware WebGPU world fixtures exercise both resident indirect and direct
policies. The execution audit records no allocations, body-state uploads,
readbacks or waits during stepping; indirect dispatch is counted explicitly.


## Results after priorities 1–6

The same RTX 5080/native GL machine, fixtures and primary protocol were used:
120 warmup intervals, 600 measured intervals, three repeats, 12 GPU iterations,
zero retry halvings, four Box3D substeps, and rotated backend order. Values below
are median batched milliseconds per step; rendering is excluded. Default GPU
keeps sleeping, refit and cached derivatives disabled. Resident adds refit,
compaction and sleeping; derivatives changes only the default derivative flag.

| Workload | Previous GPU | Default GPU | Resident GPU | Cached derivatives GPU | Box3D sleep off | Default GPU / Box3D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tower_21 | 1.917 | 1.879 | 1.134 | 2.238 | 0.01610 | 116.7× |
| tower_81 | 2.235 | 2.243 | 1.721 | 2.683 | 0.06256 | 35.9× |
| tower_321 | 11.050 | 4.961 | 4.523 | 5.864 | 0.25091 | 19.8× |
| tower-stress-active | 11.341 | 5.011 | 6.970 | 5.669 | 0.19600 | 25.6× |
| sphere_pile | failed (8192) | failed (8192) | failed (8192) | failed (8192) | 0.04022 | — |
| pendulum_sculpture | failed (131072) | failed (131072) | failed (131072) | failed (131072) | 0.00699 | — |
| chain_curtain | 1.264 | 1.218 | 1.443 | 1.356 | 0.02023 | 60.2× |
| shared_assemblies | 1.548 | 1.557 | 1.537 | 1.893 | 0.00766 | 203.4× |

The default 321-body workloads improved by 2.23× and 2.26× versus the earlier GPU
baseline. Their remaining gap to Box3D with sleeping disabled is 19.8× and 25.6×.
The small-scene default results stayed close to the earlier baseline.

Resident activity helps the settling towers, but the continuously disturbed tower
is 39% slower than the new default. Curtain also regresses, while shared
assemblies stay close to default performance. Thus it remains opt-in.
The resident fixture's final serial active counts were 0 for towers/shared
assemblies and 6 for the curtain; these are endpoint counts, not awake-time
averages. Box3D with sleeping enabled is still substantially faster: its tower
batch times were about 0.000155 ms when fully asleep, and its active tower was
about 0.093 ms. Keeping all GPU state resident does not remove launch, collision
preparation or host command-encoding costs.

Cached derivatives were 11–22% slower than the new default on the six successful
workloads. They remain available as an experiment, not a recommended performance
policy. The local rotational-joint comparison passed its numerical bounds, but
does not establish broad convergence equivalence.

All three profiles retained six successful GPU workloads and the same two failing
fixtures: sphere pile (`8192`, invalid rigid state) and pendulum sculpture
(`131072`, angular prediction). Box3D completed all eight with both sleep policies.
Failed GPU timings are deliberately excluded from speed comparisons. The full
comparison executable returns a nonzero exit status because it retains these
failures while writing every fixture's result.

Raw reports:

- [Default optimized GPU and Box3D](benchmarks/gpu-box3d-optimized-2026-10-04.json)
- [Resident activity/refit/sleep and Box3D](benchmarks/gpu-box3d-resident-final-2026-10-04.json)
- [Cached derivatives and Box3D](benchmarks/gpu-box3d-derivatives-2026-10-04.json)

Reproduce from the repository root, changing the report path for each policy:

```sh
python3 fidgets/tools/run_test.py -- \
  fidgets/build/box3d-native/fidgets_gpu_box3d_benchmark \
  --steps 600 --warmup 120 --repeats 3 \
  --report-file /tmp/gpu-box3d-default.json
```

Add `--refit 1 --compact-active 1 --gpu-sleep 1` for resident activity, or
`--cached-derivatives 1` for the separate derivative experiment. Run profiles
serially with other GPU tests closed. The app's validated policy uses the new
fused/topology path; faster resident behavior remains scene-dependent.


## Parallel GPU execution

The portable parallel path adds three forms of concurrency within dispatches:

- Joint and contact dual updates occupy separate workgroup ranges in one kernel.
  The generator extracts the equations from their canonical shaders. Each kind
  keeps its own working state and error storage; preparation and error publication
  remain ordered around the combined dispatch.
- Fused solves dispatch one workgroup per independent awake island when compact
  activity supplies multiple islands. A GPU check verifies that dynamic adjacency
  does not cross island labels; inconsistent labels retain the single-group path.
  Groups read their own dynamic poses and shared fixed/kinematic poses, and write
  only their own dynamic poses. A separate resident error workspace and publication
  dispatch join all groups before histories or world motion can be accepted.
- Activity preparation uses four parallel component-hooking rounds with buffered
  pointer compression, followed by exact sequential completion when needed.
  Wake/quiet aggregation has one owner per root, body updates run in parallel,
  and a parallel prefix scan preserves ascending active indices. Shared flags
  carry intermediate results across workgroup barriers without racing on storage
  buffers. This remains bounded to 512 allocated bodies.

`RigidWorldCapacity.parallel_constraints` and `.parallel_islands` are opt-in
and allow A/B comparisons; the benchmark exposes `--parallel-constraints 0|1` and
`--parallel-islands 0|1`. Combined dual updates are independent of compact activity;
multiple island workgroups require that feature. Connected stacks can still be a
single island, so their color dependencies remain ordered.

These changes do not introduce independent compute queues. Collision stages still
follow bounds → broadphase → filtering → narrowphase → contact cache. Joint/contact
initialization and assembly have too many independent inputs to combine within
our portable eight-storage-binding limit without additional packing. The existing
fused primal solver already evaluates both kinds at each body. Separate graph
builds, surface branches and final domain copies retain their existing ordering.

Validation adds interleaved/permuted long-chain component tests and accepted-step
A/B comparisons using real contacts, different joint-chain sizes and a shared
moving kinematic support. The comparisons check poses, exact joint/contact
histories, and direct versus indirect dispatch. The final native suite passes
27/27 targets. Hardware WebGPU cases 0–3, 6 (joints), 8 (contacts), and 12
(130 independent dynamic bodies) pass with both `parallel` and `parallel-direct`,
including the runtime audit for no allocations, state uploads, readbacks or waits.


### Parallel-path measurements

On the same native GPU, 120 warmup steps, 600 measured steps and three repeats,
with sleeping/compaction disabled, enabling combined dual updates produced mixed
results. The table reports median batched milliseconds per step. Negative change
means faster. Separate profiles ran sequentially; the few-percent differences
should not be interpreted as robust isolated kernel speedups.

| Workload | Parallel switches off | Combined dual on | Change |
| --- | ---: | ---: | ---: |
| tower_21 | 1.840 | 1.823 | -0.9% |
| tower_81 | 2.213 | 2.149 | -2.9% |
| tower_321 | 5.039 | 4.948 | -1.8% |
| tower-stress-active | 4.875 | 5.003 | +2.6% |
| chain_curtain | 1.142 | 1.209 | +5.9% |
| shared_assemblies | 1.613 | 1.540 | -4.5% |

With compact activity enabled but sleeping disabled, `shared_assemblies` took
1.714 ms with both switches off and 1.808 ms with both on (5.5% slower). Both
profiles use the new activity implementation, so this comparison does not isolate
component detection or island solving alone. There is no consistent full-pipeline
speedup in these runs. Both switches therefore remain off by default. The app
exposes `Experimental parallel`, native `--gpu-policy parallel`, and browser
`?gpu-policy=parallel`; that policy adds both switches to resident activity/refit.
Activity's bounded parallel preparation is part of compact activity independently
of those switches.

The eight-fixture runs retain six successful GPU workloads and the same sphere
pile (`8192`) and pendulum (`131072`) failures. Box3D still completes every fixture.

Raw reports: [switches off](benchmarks/gpu-parallel-off-2026-10-04.json),
[combined dual on](benchmarks/gpu-parallel-on-2026-10-04.json),
[compact shared assemblies off](benchmarks/gpu-islands-off-2026-10-04.json), and
[compact shared assemblies on](benchmarks/gpu-islands-on-2026-10-04.json).

Reproduce the full on profile with the earlier benchmark command plus
`--parallel-constraints 1 --parallel-islands 1`; omit those options for off.
For the compact comparison also add `--workload shared_assemblies
--compact-active 1 --gpu-sleep 0`. Rendering is excluded from all these timings.

## Reusing the fused solver pack across iterations

The rigid-only world calls `RigidSolve::step` with a fixed graph and active-body list for the duration of an attempt. Previously each iteration copied the full allocated working states, both graphs, both adjacency arrays and activity data into the fused solver's input buffer. The pack kernel also repeated color and island checks. With 12 iterations per step, the same topology was processed 12 times even when every body was awake.

The first iteration now builds the complete pack. Each subsequent iteration refreshes the constraint headers, five records per active joint and three per active contact. This includes the joint fracture flag and contact sticking flag. Dispatch size follows the larger constraint capacity, and each invocation checks the GPU's active count before copying records. The number of dispatches per iteration stays the same. The reduction is in GPU memory traffic, workgroups launched and repeated graph processing.

Each new attempt builds its own pack. The public staged solver continues to pack on each call because callers can interleave other GPU work between iterations. The benchmark accepts `--reuse-pack 0` to force full repacking and `--reuse-pack 1` to enable reuse.

Native RTX 5080 results on November 19 used 60 warmup steps, 300 measured steps, three repeats and 12 solver iterations. Both runs used the same executable. Values are median batched milliseconds per physics step with rendering excluded. Box3D times come from the refresh run with sleeping disabled.

| Scene | Full pack | Refresh | Time saved | Box3D | GPU / Box3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| tower_21 | 1.532 | 1.425 | 7.0% | 0.0151 | 94.6× |
| tower_81 | 1.775 | 1.541 | 13.2% | 0.0581 | 26.5× |
| tower_321 | 3.951 | 3.031 | 23.3% | 0.2342 | 12.9× |
| tower-stress-active | 4.052 | 3.035 | 25.1% | 0.1867 | 16.3× |
| sphere_pile | 1.916 | 1.254 | 34.6% | 0.0455 | 27.6× |
| pendulum_sculpture | failed | failed | — | 0.0071 | — |
| chain_curtain | 1.356 | 0.880 | 35.1% | 0.0201 | 43.7× |
| shared_assemblies | 1.288 | 1.261 | 2.1% | 0.0074 | 169.9× |

Seven GPU scenes accepted all 1,800 measured serial and batched steps in both runs. Pendulum sculpture rejected steps with angular-prediction error 131072 under both policies. Sphere pile passed this shorter protocol. Its earlier 600-step failure remains an open issue. Differences of a few percent warrant repeat measurements because the two policy runs were sequential.

[Full pack measurements](benchmarks/gpu-pack-full-2026-11-19.json) and [refresh measurements](benchmarks/gpu-pack-refresh-2026-11-19.json).

## Constraint coloring on the 321-body tower

A 256-lane workgroup now colors graphs with up to 512 allocated vertices. A lane computes up to two vertex colors from the previous round before the workgroup publishes either proposal. This preserves the greedy coloring order and moves the configured rounds into one dispatch.

A paired native RTX 5080 run used 40 warmup steps, 200 measured steps, three repeats, 64 coloring rounds, and GPU pack reuse. Both versions accepted all 1,200 measured steps. Submitted dispatches fell from 295 to 232 per serial step. Median host submission time fell from 0.263 to 0.226 ms, and median batched step time fell from 3.090 to 2.918 ms (5.6%). Box3D with sleeping disabled took 0.215 ms in the second run, leaving a 13.6× gap on this workload. This comparison measures the coloring change with a shorter window than the pack-reuse comparison above.

[Before coloring change](benchmarks/gpu-color-before-2026-11-19.json) and [after coloring change](benchmarks/gpu-color-after-2026-11-19.json).

For native GL, `--gpu-kernel-profile` adds an isolated run of up to 64 instrumented steps after ordinary timing. Timestamps mark the intervals between dispatch hooks, including dependency waits and command overhead. In the coloring-only build, the interval ending at joint preparation accounted for 1.81 ms per profiled tower step, although the tower has zero active joints.

For worlds reserving one joint slot and at most 4,096 joint diagnostics, one workgroup now performs dual preparation, the optional joint update and sticky-error publication. This cut another 24 dispatches per step, bringing the total to 208. Median host submission fell from 0.226 to 0.203 ms. Batched GPU time was effectively flat against coloring alone (2.918 vs 2.925 ms). Box3D took 0.219 ms in the final run, a 13.4× gap. All 1,200 measured steps were accepted. In the final instrumented run the long interval moved to the new dispatch immediately following the fused color solve (1.83 ms per step). This points to a dependency on preceding GPU work. It does not establish that the joint arithmetic takes 1.83 ms.

[Coloring-only timestamp profile](benchmarks/gpu-color-profile-2026-11-19.json) and [single-slot measurements and profile](benchmarks/gpu-joint-single-2026-11-19.json).

## Grouping solver lanes by color

The fused solver assigns each body to a lane using a GPU-resident index list. In the original body order, lanes executing together often encountered different colors. During each color round only some lanes performed constraint assembly and the 6×6 solve. For fused worlds with 257–512 allocated bodies, the pack shader now uses a stable counting sort on the validated list to place bodies of the same color together. This changes the lane assignment while preserving the sequence of colors, per-body constraint accumulation order and common error check before pose updates. The list fits the existing packed buffer. Subsequent iterations reuse it.

On November 26, the 321-body tower took 2.924 ms per step in the control and 2.352 ms with grouping, a 19.6% reduction. Box3D with sleeping disabled took 0.218 ms in the grouped run. All 1,200 measured serial and batched steps were accepted on both GPU builds. The RTX 5080 benchmark used 40 warmup steps, 200 measured steps and three repeats. A second variant stored color ranges and restricted intermediate rounds to their range (2.336 ms). A third also replaced the workgroup error reduction (2.690 ms). The implementation retains grouping alone because the range variant's incremental difference was small relative to the variation across runs.

[Control](benchmarks/gpu-color-order-control-2026-11-26.json), [stable grouping](benchmarks/gpu-color-order-bucket-2026-11-26.json), [color ranges](benchmarks/gpu-color-order-span-2026-11-26.json), and [alternative reduction](benchmarks/gpu-color-order-red-2026-11-26.json).

Applying grouping to small worlds increased step time on several fixtures. The final implementation keeps the original parallel index copy for up to 256 allocated bodies. The following native run used 40 warmup steps, 120 measured steps and three repeats per fixture. Times are median batched milliseconds per step. Each GPU fixture accepted all 720 measured serial and batched steps.

| Fixture | GPU before | GPU final | GPU time change | Box3D sleep disabled | Final GPU / Box3D |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.466 | 1.447 | -1.3% | 0.013 | 112.3× |
| tower_81 | 1.589 | 1.582 | -0.4% | 0.049 | 32.6× |
| tower_321 | 2.931 | 2.385 | -18.6% | 0.198 | 12.1× |
| tower-stress-active | 3.012 | 2.365 | -21.5% | 0.186 | 12.7× |
| sphere_pile | 1.200 | 1.213 | +1.1% | 0.052 | 23.4× |
| pendulum_sculpture | 0.873 | 0.934 | +7.0% | 0.007 | 131.7× |
| chain_curtain | 0.906 | 0.894 | -1.3% | 0.020 | 45.0× |
| shared_assemblies | 1.228 | 1.250 | +1.8% | 0.007 | 178.0× |

[Control](benchmarks/gpu-color-order-scenes-base-2026-11-26.json), [Grouping at all sizes](benchmarks/gpu-color-order-scenes-final-2026-11-26.json), [Final size selection](benchmarks/gpu-color-order-scenes-tier-2026-11-26.json).

## Parallel contact ranges on the two towers

The 321-body fixtures each have 64 stacks sharing one fixed floor. At the start of each interval the GPU computes the lowest and highest dynamic neighbour index for each body. It can end a contiguous range after all dynamic edges seen so far end within that range. Each workgroup solves one proven-independent range in the original color order. Groups can read the same fixed support. Only the owning group writes a dynamic pose. An interval that cannot be split uses one workgroup. A rejected interval goes through the existing world acceptance and retry logic.

The world enables this path for 257–512 allocated bodies in full-domain, contact-only rigid scenes with no pointer joints. It binds live contact state directly to the solver, reuses the graph and settings through all iterations, and omits the empty joint update. No CPU readback or per-step upload is needed to discover ranges. The minimum range is 16 bodies, except for the final range. In a tower sweep, minima of 8, 16, 32 and 64 all measured within 0.04 ms of each other. Eight offered no consistent advantage across both towers.

The November 26 native RTX 5080 comparison used the same release binary, timestep of 1/120 s, 40 warmup steps, 120 measured steps and three repeats. The GPU ran 12 AVBD iterations, Box3D ran four substeps, and sleeping was disabled for the comparison. Each GPU fixture accepted all 720 serial and batched steps in both runs. The table reports median batched milliseconds per outer step.

| Scene | Single-group GPU | Final GPU | GPU time change | Box3D sleep disabled | Final GPU / Box3D |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.458 | 1.444 | -1.0% | 0.013 | 112.5× |
| tower_81 | 1.562 | 1.585 | +1.4% | 0.053 | 29.9× |
| tower_321 | 2.324 | 1.928 | -17.0% | 0.197 | 9.8× |
| tower-stress-active | 2.330 | 1.972 | -15.4% | 0.189 | 10.4× |
| sphere_pile | 1.188 | 1.190 | +0.2% | 0.052 | 23.1× |
| pendulum_sculpture | 0.929 | 0.916 | -1.4% | 0.007 | 129.3× |
| chain_curtain | 0.936 | 0.927 | -1.0% | 0.020 | 46.1× |
| shared_assemblies | 1.223 | 1.266 | +3.5% | 0.007 | 181.9× |

Only the two large towers select this path. The other six scenes run the same GPU algorithm in both configurations.

### Where the step time goes

The profiler runs a fresh 64-step window after ordinary timing. GPU times below are GL timestamp intervals ending at the dispatch immediately after the fused solve, averaged over the 64 steps and summed across the 12 iterations. The interval includes pending GPU work and synchronization. A kernel label alone cannot assign that entire time to the kernel's arithmetic. Box3D times are internal mean stage times from the separate sleep-disabled profile. Constraints are included in solve.

| Scene | GPU timeline p50, before → after | Interval following fused solve, before → after | Box3D total | Box3D collide | Box3D solve | Of solve, constraints |
|---|---:|---:|---:|---:|---:|---:|
| tower_321 | 2.125 → 1.783 | 1.109 → 0.805 | 0.190 | 0.014 | 0.176 | 0.162 |
| tower-stress-active | 2.128 → 1.785 | 1.078 → 0.780 | 0.173 | 0.013 | 0.160 | 0.146 |

Dispatches fell from 208 to 198 per outer step on both towers. The remaining time includes twelve color-ordered solves, error publication and dual updates, plus collision detection, contact caching and scheduling. The GPU and Box3D implement different solvers, so the timing ratio measures the cost of advancing the same authored scene with these settings.

To reproduce both reports, run the native benchmark above with `--steps 120 --warmup 40 --repeats 3 --retry-halvings 0 --gpu-kernel-profile`, once with `--partition-contacts 0` and once with `--partition-contacts 1`.

[Single-group measurements and profiles](benchmarks/gpu-contact-ranges-single-group-2026-11-26.json) and [partitioned measurements and profiles](benchmarks/gpu-contact-ranges-partitioned-2026-11-26.json).

## Reusing endpoint motion in the contact solver

A contact point needs the current quaternion and the linear and angular displacement from the start of the interval for both bodies. A face contact can have several points with the same endpoints. The solver now normalizes each reference quaternion once during interval preparation. During assembly it caches the current body's motion in invocation-private registers, and the tiled solver also caches the last neighbour. The cache resets before each body's contact list so later colors see updated poses. Invalid reference rotations still raise the original error when a contact uses them.

Full-domain tile packing now takes the color count from the union schedule and uses the identity ordering guaranteed by world setup. It still checks contact adjacency before declaring ranges independent. In the contact-only tile shader, each contact workgroup combines the range errors before it updates multipliers. The existing contact publication then propagates a common error and valid count. This removes two dispatches per iteration on both large towers.

The comparison uses two release binaries on the same RTX 5080. Both ran all eight fixtures with the previous default policy, including contact partitioning. A step is 1/120 s, with 12 AVBD iterations or four Box3D substeps. The table uses median batched time over three repeats of 40 warmup and 120 measured steps. Box3D sleeping is disabled. Every GPU fixture accepted all 720 measured serial and batched steps in each build.

| Scene | Prior GPU (ms) | Final GPU (ms) | GPU time change | Box3D (ms) | Final GPU / Box3D |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.420 | 1.320 | -7.0% | 0.013 | 104.8× |
| tower_81 | 1.524 | 1.527 | +0.2% | 0.049 | 31.1× |
| tower_321 | 1.930 | 1.642 | -14.9% | 0.197 | 8.3× |
| tower-stress-active | 1.884 | 1.637 | -13.1% | 0.187 | 8.7× |
| sphere_pile | 1.139 | 1.206 | +5.8% | 0.052 | 23.4× |
| pendulum_sculpture | 0.885 | 0.925 | +4.4% | 0.007 | 135.8× |
| chain_curtain | 0.933 | 0.945 | +1.3% | 0.020 | 46.5× |
| shared_assemblies | 1.197 | 1.231 | +2.8% | 0.007 | 179.4× |

A back-to-back recheck of the two largest measured slowdowns used the same timing window. The sphere pile went from 1.245 to 1.226 ms (1.5% faster), reversing the 5.8% slowdown in the eight-scene run. The pendulum went from 0.916 to 0.943 ms (2.9% slower), repeating the direction of its 4.4% slowdown. The pendulum's serial GPU timeline moved from 0.821 to 0.826 ms. [Focused rechecks](benchmarks/gpu-contact-motion-rechecks-2026-11-26.json).

### Profile of the remaining tower gap

The GPU timeline and host submission columns are medians from ordinary serial timing. The last three columns use separate 64-step profile windows. The interval immediately following the fused solve includes command overhead and waits for prior GPU work. The old interval ends at color publication and the new one ends at the tiled dual update. Box3D's constraint time is included in its internal total.

| Scene | Host submit, before → after (ms) | GPU timeline, before → after (ms) | Interval after fused solve, before → after (ms/step) | Box3D internal total (ms/step) | Box3D constraints (ms/step) |
|---|---:|---:|---:|---:|---:|
| tower_321 | 0.191 → 0.171 | 1.773 → 1.480 | 0.786 → 0.651 | 0.179 | 0.152 |
| tower-stress-active | 0.191 → 0.170 | 1.775 → 1.481 | 0.787 → 0.621 | 0.174 | 0.147 |

Both towers went from 198 to 174 GPU dispatches per outer step. The GPU still performs 12 color-ordered primal solves and 12 contact multiplier updates, as well as collision detection and contact caching. A separate trial cached the target inertia tensor for the interval. Its 321-body serial GPU timeline was 1.497 ms versus 1.496 ms without that cache, so the final build avoids the extra per-body allocation.

Run the native benchmark with `--steps 120 --warmup 40 --repeats 3 --retry-halvings 0 --gpu-kernel-profile` on each implementation to reproduce the comparison.

[Baseline measurements and profiles](benchmarks/gpu-contact-motion-before-2026-11-26.json) and [final measurements and profiles](benchmarks/gpu-contact-motion-after-2026-11-26.json).

## GPU iteration grouping, idle pointer partitioning and input traffic

Measured on an NVIDIA GeForce RTX 5080 using native OpenGL. Each world ran at 1/120 s with 12 AVBD iterations or four Box3D substeps. The throughput comparison used 40 warmup steps, 120 timed steps and three rotated repeats. The table gives median batched milliseconds per step with rendering excluded. The ratio uses the GPU default and Box3D with sleep disabled.

| Scene | GPU width 1 | GPU width 2 | GPU width 4 | Box3D awake | Box3D sleep enabled | Default / awake |
|---|---:|---:|---:|---:|---:|---:|
| tower_21 | 4.0783 | 3.9268 | 3.9420 | 0.0129 | 0.0021 | 316.2× |
| tower_81 | 1.3716 | 1.3689 | 1.3717 | 0.0495 | 0.0076 | 27.7× |
| tower_321 | 1.4872 | 1.8372 | 1.8444 | 0.2073 | 0.0428 | 7.2× |
| tower-stress-active | 3.0335 | 3.5889 | 3.4420 | 0.1939 | 0.0912 | 15.6× |
| sphere_pile | 1.9869 | 2.2021 | 2.0406 | 0.0519 | 0.0397 | 38.2× |
| pendulum_sculpture | 1.6871 | 1.5744 | 1.6697 | 0.0068 | 0.0032 | 247.3× |
| chain_curtain | 1.6917 | 1.7214 | 1.7448 | 0.0210 | 0.0078 | 80.7× |
| shared_assemblies | 1.1059 | 1.0989 | 1.0971 | 0.0070 | 0.0030 | 158.3× |

Only the 321-body contact-only towers used the grouped solver. Smaller or jointed scenes ran the same kernel at all three settings. A second comparison rotated widths within each ten-step block and collected 36 paired samples per scene. Relative to width 1, widths 2 and 4 took 21.8% and 23.1% longer on the settling tower and 24.4% and 21.9% longer on the active tower. The six fallback scenes were within 1% of parity in that check. Absolute desktop timings varied across runs, including runs of the unchanged baseline.

Grouping reduced dispatches per step from 174 to 150 and 144. On the settling tower, the serial GPU timeline rose from 1.484 to 1.811 and 1.787 ms, with median host submission of 0.171, 0.406 and 0.217 ms. On the active tower the GPU timeline was 2.706, 3.039 and 2.855 ms, and host submission was 0.175, 0.141 and 0.140 ms. Grouping keeps the workgroup resident across primal and dual updates and requires memory synchronization between iterations. The measured timeline gives no basis to enable grouping by default on this device.

All eight scenes matched the width-1 GPU reference bit for bit over 160 steps at each width, including body poses, velocities, clocks and active contact history (multipliers, penalties and sticking state). All timed GPU configurations accepted 720/720 steps across the serial and batched passes. Separate rejection checks covered capacity and trust-radius failures. Box3D uses a different solver and serves as the timing reference.

On the pointer-enabled 321-body tower, allowing the GPU to partition contacts while the pointer was idle reduced median throughput cost from 2.060 to 1.586 ms/step (23.0%) and dispatches from 215 to 204. Pointer-capable worlds keep one iteration per dispatch. A live grab selects the joint-capable path on the GPU, and the idle/grab/move/release check compared pointer selection, contacts and body motion.

Run the native benchmark with `--steps 120 --warmup 40 --repeats 3 --retry-halvings 0 --sweep-iterations --verify-trajectory`. For the paired comparison use `--sweep-iterations --interleave-block 10` with the same timing flags. Select an individual width with `--iterations-per-dispatch 1|2|4`.

[Full scene sweep](benchmarks/gpu-iteration-sweep-2026-11-27.json) · [Paired ten-step blocks](benchmarks/gpu-iteration-blocks-2026-11-27.json) · [Unchanged baseline](benchmarks/gpu-multi-baseline-2026-11-27.json) · [Idle-pointer comparison](benchmarks/gpu-pointer-idle-2026-11-27.json) · [Interaction upload measurements](gpu-input-upload-traffic.md).

## Active tower at one solver iteration per dispatch

The prior run measured 15.6× against awake Box3D. On the same RTX 5080, the unchanged executable measured 1.548 ms/step against 0.188 ms/step (8.2×) in the fresh baseline. The optimized build measured 1.263 against 0.185 ms/step (6.8×). The same-session GPU time fell 18.4%.

### Active-tower profile

The largest baseline GPU timestamp interval was 0.603 ms/step, ending at the tiled contact dual dispatch. This boundary includes preceding color-solve work and synchronization. The corresponding interval after the change was 0.483 ms/step. Each profile covered 64 steps outside the timed windows. These intervals cannot distinguish arithmetic time from pipeline stalls.

| Active tower | Before | After |
|---|---:|---:|
| Serial host submission (ms) | 0.169 | 0.164 |
| Serial GPU timeline (ms) | 1.476 | 1.250 |
| Serial completed step (ms) | 1.500 | 1.271 |
| GPU dispatches/step | 174 | 172 |
| Box3D internal total (ms) | 0.174 | 0.178 |
| Box3D constraints (ms) | 0.146 | 0.150 |

The fused color solver now ORs failures into one workgroup flag. Successful colors no longer run an eight-stage shared-memory reduction. Each contact still validates its six gradient entries and 21 lower-triangle matrix entries. A single integer-magnitude comparison preserves the original rejection threshold, including NaN and infinity. The fused primal update reuses the checks already performed by assembly. The solver retains color order, arithmetic order, acceptance gates and all 12 iterations.

The contact cache now sorts both proxy IDs together when each fits in 16 bits. The stable order of contacts within each pair is preserved, and committed history keys retain their layout. Larger proxy capacities use the existing two-sort path. On the active tower this removes one key-generation dispatch and one sort per step.

In separate active-tower runs, the solver changes alone measured 1.432 ms/step (1.349 ms serial GPU timeline). The cache change alone measured 1.491 ms/step (1.380 ms serial GPU timeline). The solver changes produced the larger reduction relative to the 1.548 ms baseline. Absolute times varied between runs, so these savings should not be added. [Isolated optimization profiles](benchmarks/gpu-active-isolation-2026-11-27.json).

The remaining largest GPU interval, 0.483 ms/step, exceeds Box3D’s entire profiled step of 0.178 ms. The next two intervals end at contact-cache matching (0.106 ms/step) and contact error publication (0.100 ms/step). The GPU submitted 172 dispatches per step, and median CPU submission alone took 0.164 ms. Submission and GPU execution overlap.

### Eight-scene comparison

Native OpenGL, no rendering, 1/120 s timestep, 40 warmup steps, 120 timed steps, three rotated repeats. All GPU runs used 12 AVBD iterations, one per dispatch, with retries disabled. Both Box3D columns used four substeps. Values are median batched milliseconds per step.

| Scene | GPU before | GPU after | GPU time saved | Box3D awake | Box3D sleep enabled | GPU after / awake |
|---|---:|---:|---:|---:|---:|---:|
| tower_21 | 1.3002 | 1.1806 | 9.2% | 0.0128 | 0.0021 | 92.0× |
| tower_81 | 1.4281 | 1.2787 | 10.5% | 0.0491 | 0.0076 | 26.0× |
| tower_321 | 1.5676 | 1.2549 | 19.9% | 0.1963 | 0.0301 | 6.4× |
| tower-stress-active | 1.5479 | 1.2630 | 18.4% | 0.1850 | 0.0910 | 6.8× |
| sphere_pile | 1.1428 | 1.0255 | 10.3% | 0.0518 | 0.0390 | 19.8× |
| pendulum_sculpture | 0.8837 | 0.8065 | 8.7% | 0.0069 | 0.0030 | 117.3× |
| chain_curtain | 0.8966 | 0.8284 | 7.6% | 0.0202 | 0.0078 | 40.9× |
| shared_assemblies | 1.1906 | 1.0683 | 10.3% | 0.0069 | 0.0030 | 153.9× |

Three additional active-tower comparisons alternated old and new build order. Batched time fell in every pair (6.8–15.6%, median 12.3%). Serial GPU timeline savings were more consistent at 15.0–15.7%. The final batched GPU/awake Box3D ratios in those rechecks were 7.4×, 7.4×, 7.1×.

### Trajectory verification

The saved before/after trajectories matched byte for byte across all eight scenes for every one of the 160 warmup and timed steps. The comparison covers clock, poses, velocities, contact metadata and all 11 history records per active contact. The two 96,761,631-byte files had SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. All timed GPU runs accepted 720/720 steps per scene, and both 321-body fixtures passed two additional forced rejection checks.

The native GPU optimization suite passed. Hardware WebGPU passed all 114 contact-cache fixture operations, all 105 contact-solver operations and the tower fixture at widths 1, 2 and 4. The cache cases include shuffled, repeated contacts on mixed high/low proxy pairs at capacities 65,536 and 65,537.

Reproduce the native comparison with `--steps 120 --warmup 40 --repeats 3 --retry-halvings 0 --iterations-per-dispatch 1 --gpu-kernel-profile --verify-trajectory`. To compare two builds independently, supply distinct `--trajectory-file` paths and compare the resulting binary files. The readbacks run outside timing windows.

[Baseline profiles](benchmarks/gpu-active-before-2026-11-27.json) · [Optimized profiles and verification](benchmarks/gpu-active-after-2026-11-27.json) · [Alternating active-tower rechecks](benchmarks/gpu-active-recheck-2026-11-27.json).

## Active tower color solve and contact update, 27 November 2026

The earlier 0.483 ms interval ends immediately before the contact update dispatch. Five GPU timestamps split that interval and measure the update that follows it. Three alternating baseline/optimized pairs used identical instrumentation. Each run captured 768 adjacent dispatch pairs over 64 steps. The entries are median GPU queue intervals, summed over all 12 solver iterations per step. They include intervening driver commands and queue stalls. Profiling took place outside throughput timing. [Paired GPU timestamps](benchmarks/gpu-color-dual-split-rechecks-2026-11-27.json).

| GPU queue interval (ms/step) | Before | After |
|---|---:|---:|
| Color dispatch to contact pipeline application | 0.4523 | 0.4377 |
| Apply contact pipeline | 0.0021 | 0.0021 |
| Apply contact bindings to contact dispatch | 0.0078 | 0.0078 |
| Contact dispatch to next pipeline application | 0.0808 | 0.0812 |

The comparable pre-update interval totaled approximately 0.4622 ms before and 0.4476 ms after in these rechecks. About 98% elapsed on the color side. Its 0.0146 ms reduction accounts for the repeatable whole-step GPU saving. Earlier single captures measured 0.5112 and 0.4460 ms respectively, illustrating the run-to-run variation. [Initial baseline capture](benchmarks/gpu-color-dual-split-before-2026-11-27.json) · [Final standalone capture](benchmarks/gpu-color-dual-split-after-2026-11-27.json).

For contact-only tiles at one iteration per dispatch, the GPU can cut a tile after four bodies once all dynamic contact edges stay inside it. The previous minimum was 16. This lets independent five-block stacks run in separate workgroups. Matrix equilibration also reuses 12 exactly mirrored entries per 6×6 solve, retaining the separate floating-point evaluations for the rotated inertia block. A faster experimental kernel that staged contact forces across lanes first changed the active-tower trajectory on step 3 and was discarded.

In four alternating active-tower trials, serial GPU timeline p50 fell in every pair. The median of the four p50s moved from 1.2481 to 1.2336 ms (1.16%). Batched time also fell in all four pairs, with medians of 1.3896 and 1.3612 ms (2.0%). [Paired timing data](benchmarks/gpu-color-dual-rechecks-2026-11-27.json).

### Eight-scene throughput

Native OpenGL on an RTX 5080, rendering excluded, 1/120 s timestep, 40 warmup steps and 120 timed steps across three rotated repeats. GPU sleeping and retries were disabled. AVBD used 12 iterations at one per dispatch. Box3D used four substeps. Entries are median batched milliseconds per step.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.2424 | 1.1211 | 0.0128 | 0.0021 | 87.3× |
| tower_81 | 1.3258 | 1.3105 | 0.0495 | 0.0076 | 26.5× |
| tower_321 | 1.3306 | 1.3143 | 0.1970 | 0.0302 | 6.7× |
| tower-stress-active | 1.4058 | 1.3294 | 0.1885 | 0.0913 | 7.1× |
| sphere_pile | 1.0890 | 1.0402 | 0.0518 | 0.0388 | 20.1× |
| pendulum_sculpture | 0.8538 | 0.8290 | 0.0069 | 0.0030 | 121.0× |
| chain_curtain | 0.8945 | 0.8257 | 0.0202 | 0.0078 | 40.9× |
| shared_assemblies | 1.0972 | 1.0048 | 0.0070 | 0.0029 | 144.0× |

The independent before/after trajectory files matched across all 1,280 scene-steps, covering the clock, poses, velocities, contact metadata and all committed contact-history records. Both files were 96,761,631 bytes with SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. Both 321-body scenes also passed the forced-rejection checks. [Baseline benchmark](benchmarks/gpu-color-dual-before-2026-11-27.json) · [Optimized benchmark and checks](benchmarks/gpu-color-dual-after-2026-11-27.json).

The native GPU optimization suite passed. Hardware WebGPU passed the tower case at widths 1, 2 and 4 and all 129 standalone primal checks. The CPU reference fixture now prepares its body inertia and force list after installing each test case's predicted pose, so the CPU comparison exercises the actual primal solve.

Reproduce the split with `--workload tower-stress-active --warmup 40 --steps 64 --repeats 1 --iterations-per-dispatch 1 --retry-halvings 0 --profile-color-dual`. The eight-scene run uses the trajectory and timing options in the preceding section.

## Inside the active-tower color solve, 27 November 2026

Across four alternating before/after pairs the GPU interval from the color dispatch to application of the contact-update pipeline fell from **0.4367 to 0.3365 ms per step** (22.9%). The full GPU timeline fell from 1.2321 to 1.1231 ms (8.8%), and batched wall time from 1.2684 to 1.1439 ms (9.8%). The following contact dispatch took 0.0814 and 0.0813 ms respectively. All figures are medians of four run medians, with 12 solver iterations per step. [Paired measurements](benchmarks/gpu-color-arcs-pairs-2026-11-27.json).

### Where the color shader spent its time

| Work on the sampled lane | Share of instrumented ticks |
|---|---:|
| Evaluate contact geometry, residuals and forces | 37.4% |
| Remaining contact contribution, including validation and gradient/Hessian accumulation | 25.7% |
| Other body assembly | 8.4% |
| Primal body update, including the 6×6 solve | 15.3% |
| Load initial poses | 7.8% |
| Other color-loop work and synchronization | 4.2% |
| Publish final results | 1.3% |

GPU shader-clock probes sampled all twelve iterations on three active-tower steps after warmup. For each tile and color, the analysis partitioned nested timings on the lane with the longest sampled assembly plus primal update. Instrumentation increased the queue interval from 0.438 to 0.683 ms. The percentages rank work inside the shader. Exact milliseconds for each operation cannot be inferred by multiplying them by the production interval. [Method and dispatch-level measurements](benchmarks/gpu-color-internal-profile-2026-11-27.json).

### Parallel contact evaluation

The native OpenGL contact-tile shader at one iteration per dispatch assigns up to eight lanes per body to evaluate incident contact arcs concurrently. A body lane reads the intermediate results from shared memory and adds each contribution in its original adjacency and axis order. Tiles of up to seven bodies use the spare slots in the existing pose cache. Larger tiles and bodies with more than eight incident arcs use ordinary contact assembly. The optimization adds no dispatch, buffer, host upload or readback. WebGPU, pointer tiles and the multi-iteration shaders retain their existing paths.

An early staged kernel diverged at step three even when the assembled matrix and gradient matched. On the measured NVIDIA OpenGL driver the original shader scaled by a direct reciprocal square root. After staging, the compiler instead took the reciprocal of an already rounded square root. The staged shader explicitly computes and reuses the reciprocal square root at the six diagonal scales and Cholesky pivots to match this driver's original rounding. Byte equivalence was verified on the hardware and trajectories reported below. The runtime selects this specialization only for the verified native renderer and driver version. Other OpenGL configurations use the ordinary contact-tile shader. A run with a nonmatching renderer string selected that fallback and reproduced all 160 active-tower states byte-for-byte on the test machine.

### Eight-scene comparison

RTX 5080, native OpenGL 4.3, NVIDIA 595.99.02. Each scene ran 40 warmup steps, then 120 timed steps across three rotated repeats. Timestep was 1/120 s, with 12 AVBD iterations at width one, GPU sleeping and retries disabled, Box3D at four substeps and rendering excluded. Entries are median batched milliseconds per step. The paired active-tower measurements above isolate the optimization more reliably than the independently timed suite runs.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.3026 | 1.1635 | 0.0127 | 0.0021 | 91.6× |
| tower_81 | 1.3796 | 1.2386 | 0.0492 | 0.0076 | 25.2× |
| tower_321 | 1.3906 | 1.1680 | 0.1973 | 0.0301 | 5.9× |
| tower-stress-active | 1.4287 | 1.1485 | 0.1862 | 0.0916 | 6.2× |
| sphere_pile | 1.1232 | 1.0141 | 0.0516 | 0.0388 | 19.6× |
| pendulum_sculpture | 0.8780 | 0.8023 | 0.0068 | 0.0030 | 117.6× |
| chain_curtain | 0.9019 | 0.8624 | 0.0201 | 0.0078 | 43.0× |
| shared_assemblies | 1.1253 | 1.0346 | 0.0070 | 0.0030 | 148.3× |

The before/after trajectory files matched byte-for-byte on all 1,280 scene-steps, including committed poses, velocities, clock, contact metadata and contact history. Both files were 96,761,631 bytes with SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. Both 321-body scenes passed their forced-rejection checks. The native GPU optimization suite passed. Hardware WebGPU passed the world fixture at widths 1, 2 and 4, all 105 contact operations and all 129 primal operations. [Baseline suite](benchmarks/gpu-color-arcs-before-2026-11-27.json) · [Optimized suite and verification](benchmarks/gpu-color-arcs-after-2026-11-27.json).

A separate one-step `tower_321` check swept the linear-displacement rejection limit in the width-one shader. A 22-probe binary search located adjacent float32 limits. At `0x3991881e` both builds rejected with error 32768. At `0x3991881f` both accepted and their 206,065-byte committed trajectory files matched exactly.

## Full active-tower step and broadphase, 27 November 2026

The fresh eight-scene run measured the active tower at 1.1835 ms versus 0.1864 ms for awake Box3D before the change. The final run measured 1.0706 versus 0.1860 ms (5.8×). AVBD ran twelve solver iterations, one per dispatch. Box3D ran four substeps. The GPU timeline fell from 1.1299 to 0.9826 ms. The original 0.337 ms color interval accounted for about 30% of the baseline GPU step.

### Full-step GPU profile

Ten queue timestamps per step measured the following consecutive phases. Each entry is the median of three captures of 63 complete steps. The probe totals were 1.211 and 1.046 ms per step. Timestamp commands add overhead, so use the uninstrumented runs above for throughput. [Raw captures, phase definitions and isolated sort experiment](benchmarks/gpu-fullstep-attribution-2026-11-27.json).

| GPU phase (ms/step) | Before | After |
|---|---:|---:|
| World setup and collider bounds | 0.023 | 0.022 |
| Collision candidate generation (broadphase) | 0.223 | 0.072 |
| Filter and compact candidates | 0.015 | 0.016 |
| Narrowphase | 0.059 | 0.062 |
| Prepare and match contact history, apply live commands | 0.151 | 0.148 |
| Prepare constraints, build schedules and predict poses | 0.165 | 0.168 |
| Pack color tiles and settings | 0.050 | 0.048 |
| 12 color solves, contact updates, error publication and final gate | 0.492 | 0.471 |
| Finish integration and constraint history | 0.028 | 0.024 |
| Commit contact history, world state and clock | 0.011 | 0.012 |

A separate capture inside the iteration loop measured the color interval at 0.345 ms before and 0.327 ms after. The corresponding contact update dispatch intervals were 0.084 and 0.081 ms. Those intervals are nested within the iteration-loop row and use independent instrumentation. In Box3D's own awake profile after the change, the mean total was 0.173 ms, collision 0.013 ms and solve 0.159 ms, including 0.145 ms on constraints.

### Collision candidate generation

Broadphase was the largest phase outside the solver loop. At 257–512 configured proxy slots with refitting disabled and a full traversal budget, the GPU now validates and expands each AABB, computes the global bounds, and uses the existing stable Morton sort including its static partition. Eight lanes per sorted row test up to 511 later partners and record the results in 16 ordered 32-bit masks. The existing prefix scan assigns each row an output range. After checking total pair capacity, the scatter pass emits set bits in ascending order. This replaces two BVH constructions and both traversals while preserving the pair stream consumed by narrowphase. The masks use 64 resident bytes per configured proxy (20,544 bytes on the tower). No per-step host transfer was added.

The active tower dropped from 172 to 146 dispatches per step. Across four pairs with alternating run order, median batched time fell from 1.2012 to 1.0660 ms, serial GPU time from 1.1231 to 0.9779 ms, and host submission from 0.1592 to 0.1399 ms. CPU submission overlaps GPU execution. A separate parallel contact-key sort prototype saved 0.068 ms on the GPU timeline in three paired trials. The broadphase change delivered the larger whole-step saving. [Paired active-tower results](benchmarks/gpu-fullstep-pairs-2026-11-27.json).

### Eight scenes and physics verification

Native RTX 5080, OpenGL 4.3, driver 595.99.02, 1/120 s timestep, 40 warmup steps, 120 timed steps and three rotated repeats. Rendering, GPU sleeping and retries were disabled. Values are batched median milliseconds per step.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.1695 | 1.2090 | 0.0128 | 0.0021 | 94.7× |
| tower_81 | 1.2732 | 1.3602 | 0.0487 | 0.0075 | 27.9× |
| tower_321 | 1.1865 | 1.1001 | 0.1947 | 0.0298 | 5.7× |
| tower-stress-active | 1.1835 | 1.0706 | 0.1860 | 0.0903 | 5.8× |
| sphere_pile | 1.0416 | 1.0833 | 0.0511 | 0.0387 | 21.2× |
| pendulum_sculpture | 0.8147 | 0.8482 | 0.0068 | 0.0030 | 125.1× |
| chain_curtain | 0.8215 | 0.8641 | 0.0198 | 0.0076 | 43.7× |
| shared_assemblies | 1.0591 | 1.0962 | 0.0068 | 0.0029 | 160.4× |

Only the two 321-body fixtures selected the new path. In the other six, GPU timeline medians changed by at most 0.0031 ms and dispatch counts were identical, although independently measured batched wall times varied. Each scene accepted all 720 timed GPU steps. The two independent trajectory files matched at all 1,280 scene-steps, covering poses, velocities, clock, contact metadata and committed history. Each file was 96,761,631 bytes with SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. Both 321-body scenes passed their forced-rejection checks. Native and hardware WebGPU passed all 93 broadphase fixture operations, including filtered overlaps and static Morton ties at capacities 257 and 512, direct order comparison with the generic BVH, and invalid-bound and capacity failures. WebGPU recorded zero runtime allocations, uploads, readbacks and waits in the audited broadphase. The native GPU optimization suite passed. [Before](benchmarks/gpu-fullstep-before-2026-11-27.json) · [After](benchmarks/gpu-fullstep-after-2026-11-27.json).

To reproduce the phase capture on Linux, build [the GL interposer](../tools/profile_active_tower_stages.c) with `cc -O2 -shared -fPIC fidgets/tools/profile_active_tower_stages.c -o /tmp/fidgets-stages.so -lGL -ldl`. Set `LD_PRELOAD=/tmp/fidgets-stages.so` for the active-tower benchmark with `--workload tower-stress-active --warmup 40 --steps 64 --repeats 1 --iterations-per-dispatch 1 --retry-halvings 0`. The expected summary starts with `STAGES complete=63 valid=1 marks=640`. Use a separate process without the interposer for throughput or the ordinary `--profile-color-dual` capture.


## Active-tower contact evaluation within the color solve

On an RTX 5080 with NVIDIA 595.99.02 and native OpenGL 4.3, the optimized tower took **1.000 ms per step against 0.187 ms for awake Box3D**, a 5.35× latency gap. The GPU used one solver iteration per dispatch, twelve iterations per step. Box3D used four substeps. Both ran at 1/120 s with rendering disabled.

### Where the 0.327 ms went

Shader clock samples cover all 256 lanes of the staged kernel, 65 active tiles, three colors and 36 dispatches. The shares describe the sampled tile critical paths. The last column scales those shares to the prior 0.327 ms uninstrumented queue interval and is approximate. Instrumentation raised the measured interval to 0.368 ms. Parallel workgroups overlap, so individual rows are estimates.

| Work | Sampled share | Estimated ms |
|---|---:|---:|
| Validate, evaluate and stage contacts and Jacobians | 36.27% | 0.119 |
| Accumulate contact terms in adjacency order | 16.32% | 0.053 |
| Primal body update | 20.65% | 0.067 |
| Exposed workgroup barrier time | 0.03% | <0.001 |
| Initialization and final publication | 11.93% | 0.039 |
| Remaining color control and bookkeeping | 14.80% | 0.048 |

Exposed synchronization spans the last lane arriving to the first lane leaving each barrier. Lanes that arrive early can wait while other lanes evaluate contacts or solve bodies. Those costs already appear in the compute phases. [Clock measurements and attribution method](benchmarks/gpu-staged-color-profile-2026-11-27.json).

### Optimization and paired measurements

Each incident contact lane validates its arc and prepares the owning body's basis, angular Jacobian and motion projections before the first color. Each body updates in just one color per dispatch, so these values stay valid until consumption. The lane reads the neighbour's current pose when its owner color runs and combines the four projections in the original endpoint order. Ordered assembly, primal updates and error publication retain their existing order. The change uses invocation-private values in the existing native staged path for short tiles. It adds zero dispatches, GPU buffer allocations or transfers.

| Four alternating before/after pairs, median | Before | After | Reduction |
|---|---:|---:|---:|
| GPU color interval (ms/step) | 0.3306 | 0.2798 | 15.4% |
| Full GPU timeline (ms/step) | 0.9795 | 0.9243 | 5.6% |
| Batched wall time (ms/step) | 1.0549 | 0.9978 | 5.4% |

The optimized color interval and full GPU timeline were faster in every pair. [Individual paired results and iteration-width sweep](benchmarks/gpu-staged-color-pairs-2026-11-27.json).

### Eight-scene comparison

Batched median milliseconds per step, 40 warmup steps, 120 measured steps and three rotated repeats per scene. GPU sleep and retries were disabled.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.2166 | 1.2067 | 0.0127 | 0.0021 | 94.95× |
| tower_81 | 1.2765 | 1.2721 | 0.0489 | 0.0075 | 26.03× |
| tower_321 | 1.0188 | 0.9831 | 0.1969 | 0.0301 | 4.99× |
| tower-stress-active | 1.0616 | 0.9998 | 0.1870 | 0.0913 | 5.35× |
| sphere_pile | 1.0433 | 1.0312 | 0.0510 | 0.0383 | 20.21× |
| pendulum_sculpture | 0.8441 | 0.8496 | 0.0068 | 0.0030 | 124.93× |
| chain_curtain | 0.8628 | 0.8275 | 0.0200 | 0.0077 | 41.37× |
| shared_assemblies | 1.0731 | 1.0826 | 0.0070 | 0.0030 | 155.56× |

All eight GPU trajectories matched the baseline byte for byte over 160 steps each, including poses, velocities, clock, contact metadata and committed history. Both 96,761,631-byte files had SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. Each scene accepted all 720 timed GPU steps across timing modes. Both 321-body fixtures passed forced-rejection checks. On tower_321, both builds rejected the displacement limit with float bits `0x3991881e` (error 32768) and accepted the adjacent limit `0x3991881f`. Box3D served as the timing reference. Small differences in unmodified paths are run-to-run variation. [Before](benchmarks/gpu-staged-before-2026-11-27.json) · [After](benchmarks/gpu-staged-after-2026-11-27.json).

The rebuilt native contacts, primal, GPU optimization and world case 12 fixtures passed. Hardware WebGPU passed all three operations of world case 12 on its existing path, with zero audited runtime allocations, state uploads, readbacks or waits. The measured optimization is enabled by the existing RTX 5080 / NVIDIA 595.99.02 OpenGL shader selection.

### System strategy

Target whole-step latency by reusing stable island topology on the GPU. Roughly 0.64 ms of the optimized 0.924 ms GPU timeline lies outside the color interval. The preceding whole-step profile measured 0.168 ms for constraint preparation, scheduling and prediction, and 0.148 ms for contact-history preparation and commands. The schedule already caches topology, but its build path still submits the probe, setup, radix sort and adjacency passes. First count per-island cache hits and time this dispatch chain on hits versus misses. A GPU-produced list of changed islands could drive rebuilds while stable islands reuse their verified colors and arc order. Refresh contact geometry and warm-start values every step. Invalidate connectivity on additions, removals, splits, merges and pointer edits, and publish cached changes only on an accepted step. The achievable saving depends on hit rate and indirect dispatch overhead.

Keep width one for this single-world workload. The baseline sweep measured 0.980, 1.397 and 1.379 ms on the GPU timeline at widths one, two and four. For deployments with many independent worlds, batch their islands into a shared dispatch and measure worlds per second separately from interactive single-world latency. MuJoCo Warp makes the same distinction for its GPU workload. [MuJoCo Warp performance guidance](https://mujoco.readthedocs.io/en/latest/mjwarp/).


## Active-tower island topology cache, 28 November 2026

All 64 writable islands retained their exact topology on all 120 measured steps after 40 warmup steps (7,680 of 7,680 comparisons). Identity required identical members, vertex records, ordered incident edge records and global edge slots, plus the union generation. Two stacks touching the same fixed support remain separate islands. The baseline union, joint and contact schedule caches each hit 120 times out of 120. During warmup the union cache missed four times, including the initial build. At the other three union misses, all 320 writable bodies belonged to changed islands.

### GPU time on a hit

Each timestamp interval starts immediately before the first dispatch of a schedule and ends immediately after its final dispatch, including the baseline radix sort. A separate replay captured cache decisions and graph records. Values are per-step GPU medians on the native RTX 5080, driver 595.99.02, OpenGL 4.3.

| Schedule | Before (µs) | After (µs) |
|---|---:|---:|
| Union coloring | 56.7 | 13.7 |
| Joint adjacency | 19.7 | 12.3 |
| Contact adjacency | 34.1 | 18.9 |
| Three schedules combined | 110.5 | 42.8 |

The combined row is the median of per-step sums. A full cache hit saved 67.7 µs (61.3%). The four warmup misses are a small sample. Their median union build was 195.5 µs in both builds, while contact adjacency increased from 138.3 to 182.6 µs. The timed active tower demonstrates the whole-hit saving. A separate mixed-island fixture exercises partial rebuilds. [Step-level decisions, clock samples and warmup misses](benchmarks/gpu-island-hit-profile-2026-11-28.json).

### Incremental rebuild and verification

For cache-enabled native OpenGL graphs up to 512 vertices and 4,096 edges, the GPU compares complete indexed records. On a change it finds affected writable components, regenerates the changed adjacency rows in the original edge order, and relocates unchanged rows when their offsets move. It reuses colors for unchanged islands. Geometry and warm starts continue to update every step. There are no new per-step host transfers. The active tower dropped from 146 to 120 submitted dispatches per step and from 4,273,184 to 3,683,456 resident bytes. Larger graphs and other backends use the existing scheduler. [Schedule implementation](gpu-constraint-schedule.md).

Four alternating-order pairs on the active tower reduced median whole-step GPU time from 0.926 to 0.857 ms (7.5%), batched wall time from 1.032 to 0.966 ms (6.5%) and host submission from 0.143 to 0.120 ms. Each pair improved on both GPU and batched time. [Paired runs](benchmarks/gpu-island-pairs-2026-11-28.json).

### Eight-scene comparison

Batched median milliseconds per step. Both engines used 1/120 s, with 40 warmup steps, 120 measured steps and three rotated repeats. The GPU used 12 iterations at one per dispatch with sleeping and retries disabled. Box3D used four substeps. Wall times varied between runs, especially for the baseline sphere pile and joint scenes. The final column gives the reduction on the GPU timeline.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake | GPU time saved (ms) |
|---|---:|---:|---:|---:|---:|---:|
| tower_21 | 1.2505 | 1.1830 | 0.0129 | 0.0021 | 91.94× | 0.0660 |
| tower_81 | 1.3411 | 1.2784 | 0.0494 | 0.0087 | 25.87× | 0.0674 |
| tower_321 | 1.0243 | 0.9833 | 0.1986 | 0.0303 | 4.95× | 0.0671 |
| tower-stress-active | 1.0247 | 0.9269 | 0.1880 | 0.0913 | 4.93× | 0.0670 |
| sphere_pile | 1.5632 | 1.0425 | 0.0517 | 0.0391 | 20.16× | 0.0673 |
| pendulum_sculpture | 1.2673 | 0.7997 | 0.0069 | 0.0030 | 115.51× | 0.0716 |
| chain_curtain | 1.2430 | 0.8097 | 0.0201 | 0.0078 | 40.27× | 0.0709 |
| shared_assemblies | 1.1205 | 1.0249 | 0.0068 | 0.0030 | 149.67× | 0.0660 |

The independently collected before/after trajectories matched byte for byte over all 1,280 scene-steps. Both 96,761,631-byte files have SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. Every scene accepted all 720 timed GPU steps, and both 321-body scenes passed forced rejection and rollback. A focused native parity test checked a single affected component sharing a fixed support (3 of 8 writable vertices recolored), edge-slot moves, writable-mask changes, an island merge and split, invalid input and recovery against a full rebuild. The native GPU optimization suite passed. Hardware WebGPU passed all 111 generic schedule fixtures and all three operations of world case 12. [Before](benchmarks/gpu-island-before-2026-11-28.json) · [After](benchmarks/gpu-island-after-2026-11-28.json).

### Reproducing the island profile

Build the two benchmark executables from the baseline and optimized sources. From the repository root, set `before_exe` and `after_exe` to their absolute paths and run the following commands on Linux. The interposer records only the first continuous world (warmup plus the serial timing pass). The ordinary benchmark and the four alternating pairs run without the interposer.

```bash
cc -O2 -shared -fPIC fidgets/tools/profile_island_schedules.c -o /tmp/island-profile.so -lGL -ldl
for build in before after; do
    exe=$before_exe
    if [ "$build" = after ]; then exe=$after_exe; fi
    for capture in records time; do
        FIDGETS_SCHEDULE_CAPTURE="$capture" FIDGETS_SCHEDULE_OUTPUT="/tmp/$build.$capture" \
        LD_PRELOAD=/tmp/island-profile.so python3 fidgets/tools/run_test.py -- "$exe" \
            --workload tower-stress-active --warmup 40 --steps 120 --repeats 1 \
            --iterations-per-dispatch 1 --retry-halvings 0 --report-file "/tmp/$build-$capture.json"
    done
done
python3 fidgets/tools/analyze_island_schedules.py /tmp/before /tmp/after /tmp/island-profile.json
```

## Pair-local contact history and shared contact schedules, 2026-11-28

Webphysics stores the previous contacts for each manifold together. Fidgets now groups candidates by collider pair in a GPU-resident hash index for capacities up to 2,048 contacts. Each candidate still passes the full pair comparison and the existing reciprocal geometric match. An explicit source-index tie-break preserves the outcome when atomic insertions change traversal order. One dispatch performs matching and warm-start transport. Larger capacities retain the sorted lookup. [Webphysics manifold history](https://github.com/jure/webphysics/blob/96b043c88dc2a4af5367820caf1e1e9f458d5560/src/physics/gpu/contactGeneration.ts#L1402-L1440) · [Fidgets cache design](gpu-contact-cache.md).

Webphysics also gathers constraints per body. In a Fidgets world containing only rigid contacts, the union and contact graphs have identical edges in identical order. The solver now builds one schedule and shares its adjacency and coloring. Worlds that can introduce another constraint source keep their separate schedules. The active tower dropped from 120 to 106 submitted dispatches per step and from 3,683,456 to 3,334,512 resident bytes. [Webphysics constraint lists](https://github.com/jure/webphysics/blob/96b043c88dc2a4af5367820caf1e1e9f458d5560/src/physics/gpu/avbdState.ts#L1303-L1345).

### Active-tower attribution

Four trials per build, with build order reversed on alternating trials. The first two timing columns report medians of the uninstrumented trial medians. The last two use three separate GPU timestamp captures per build. [Trials and phase timings](benchmarks/gpu-webphysics-pairs-2026-11-28.json).

| Build | GPU timeline (ms) | Batched wall (ms) | Contact cache (µs) | Schedule and predict (µs) |
|---|---:|---:|---:|---:|
| Baseline | 0.8554 | 0.9753 | 151.8 | 105.2 |
| Pair index and compact error reduction | 0.7700 | 0.8815 | 53.5 | 93.5 |
| Also fuse warm-start transport | 0.7642 | 0.8602 | 50.1 | 90.7 |
| Also share the contact schedule | 0.7424 | 0.8240 | 49.0 | 65.8 |

### Eight-scene comparison and physics verification

Median batched milliseconds per step on an RTX 5080 (native OpenGL). Both engines used a 1/120 s timestep with 40 warmup steps and 120 measured steps per repeat, rotating backend order across three repeats. Fidgets used 12 solver iterations, one per dispatch, with sleeping and retries disabled. Box3D used four substeps. The ratio compares the optimized GPU with awake Box3D.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.1850 | 1.1186 | 0.0129 | 0.0021 | 86.73× |
| tower_81 | 1.2798 | 1.2516 | 0.0496 | 0.0076 | 25.25× |
| tower_321 | 0.9699 | 0.8000 | 0.1978 | 0.0304 | 4.04× |
| tower-stress-active | 0.9579 | 0.8295 | 0.1885 | 0.0915 | 4.40× |
| sphere_pile | 1.0460 | 1.0306 | 0.0518 | 0.0389 | 19.90× |
| pendulum_sculpture | 0.7949 | 0.8221 | 0.0068 | 0.0030 | 120.22× |
| chain_curtain | 0.8138 | 0.8510 | 0.0202 | 0.0077 | 42.14× |
| shared_assemblies | 1.0575 | 1.0733 | 0.0070 | 0.0030 | 153.59× |

The independent before/after captures matched byte for byte at all 1,280 scene-steps (96,761,631 bytes, SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`). Both 321-body scenes passed the forced-rejection checks. Three hardware WebGPU snapshots of world fixture 12 also matched across builds. The contact-cache fixtures cover colliding hash keys, ambiguous ties, reordered contacts and rollback on the larger-capacity path. [Before](benchmarks/gpu-webphysics-before-2026-11-28.json) · [After](benchmarks/gpu-webphysics-after-2026-11-28.json).

## Short contact tiles in the active-tower solver, 2026-11-28

The GPU already staged contact evaluation by arc. It now identifies tiles in which every writable body fits that staging layout (up to seven bodies per tile and eight incident arcs per writable body). Within those tiles, one lane owns a body for the full color sweep. Only its assigned color computes and publishes a pose proposal. Fixed supports can be shared across tiles. The same assembly and primal functions preserve contact order, floating-point expressions and error gates. Larger or higher-degree tiles use the previous path within the same dispatch. This specialization uses the existing staged shader on the RTX 5080 and driver 595.99.02. The contact error publication kernel also combines nonzero flags with a shared atomic OR. The active tower still uses 106 dispatches per step and 3,334,512 bytes of resident storage. Both changes run entirely on the device.

### Active-tower iteration cost

The earlier ten-phase capture measured 0.4273 ms for the loop. Sampling every dispatch boundary adds timestamp overhead. The following sparse capture sampled one of 36 intervals per step in rotation and timed the whole loop on every step. Each phase sums its 12 per-iteration medians, with six observations per slot per capture. The table gives the median across three captures. The enclosing row measures the entire loop with one start/end query pair. Timestamp overhead and separate medians mean the three phase estimates need not add to the enclosing row. Transition and synchronization costs are included in each queue interval.

| Queue interval across all 12 iterations | Before (ms/step) | After (ms/step) |
|---|---:|---:|
| Tile color solve to dual update | 0.2727 | 0.2362 |
| Dual update to contact publication | 0.0803 | 0.0800 |
| Contact publication to next color or finalization | 0.0755 | 0.0734 |
| Whole iteration loop, measured directly | 0.3971 | 0.3601 |

As a cross-check, timing every dispatch captured 756 color solves, 756 dual updates and 756 publications per run. Their queue intervals summed exactly to the loop in each capture. With those extra queries, the mean loop measured 0.4916 ms before and 0.4317 ms after. An independent dense capture also found the tile solve was the largest phase in both builds. [Additional dense captures](benchmarks/gpu-active-tower-iteration-same-capture-raw-2026-11-28.txt).

To reproduce the sparse capture on Linux, run from the repository root with `benchmark` set to the absolute path of the executable. For the dense capture, use mode `1` and `--steps 64`.

```bash
cc -O2 -shared -fPIC fidgets/tools/profile_active_tower_stages.c -o /tmp/tower-stages.so -lGL -ldl
flock /tmp/fidgets-cd-gpu.lock env LD_PRELOAD=/tmp/tower-stages.so FIDGETS_PROFILE_ITERATION_SUBPHASES=sample \
    python3 fidgets/tools/run_test.py -- "$benchmark" --workload tower-stress-active \
    --warmup 40 --steps 216 --repeats 1 --iterations-per-dispatch 1 --retry-halvings 0
```

### Uninstrumented active-tower comparison

Four trials per build, reversing build order on alternating trials. Each entry is the median of the four trial medians. The second build isolates the change to error publication.

| Build | Whole GPU timeline (ms) | Batched wall (ms) |
|---|---:|---:|
| Previous engine | 0.7422 | 0.8128 |
| Error publication only | 0.7399 | 0.8156 |
| Also specialize short tiles | 0.7058 | 0.7771 |

### Eight scenes against Box3D

Batched median milliseconds per step on the RTX 5080 using native OpenGL. Both binaries had already completed the suite before this comparison. The first optimized run measured 0.7755 ms against 0.1869 ms for awake Box3D on the active tower (4.15×). The repeat measured 0.7353 ms against 0.1873 ms (3.93×). Runs used 40 warmup steps, 120 measured steps, three rotated repeats, 1/120 s timesteps and no rendering. Fidgets used 12 iterations at one per dispatch, sleeping disabled and no retries. Box3D used four substeps.

| Scene | GPU before | GPU after | Box3D awake | Box3D sleep enabled | GPU / awake |
|---|---:|---:|---:|---:|---:|
| tower_21 | 1.0753 | 1.0394 | 0.0127 | 0.0021 | 81.71× |
| tower_81 | 1.1522 | 1.1341 | 0.0489 | 0.0076 | 23.17× |
| tower_321 | 0.7706 | 0.7287 | 0.1949 | 0.0297 | 3.74× |
| tower-stress-active | 0.7822 | 0.7353 | 0.1873 | 0.0909 | 3.93× |
| sphere_pile | 0.9179 | 0.9309 | 0.0517 | 0.0388 | 18.02× |
| pendulum_sculpture | 0.7381 | 0.7341 | 0.0068 | 0.0030 | 107.17× |
| chain_curtain | 0.7524 | 0.7590 | 0.0201 | 0.0078 | 37.84× |
| shared_assemblies | 0.9575 | 0.9968 | 0.0070 | 0.0030 | 142.76× |

The independent before/after trajectory files matched byte for byte across all 1,280 scene-steps. Each 96,761,631-byte capture had SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`. They include the acceptance clock, poses, velocities, contact metadata and active committed contact history. Both 321-body scenes passed forced rejection and rollback. [Before](benchmarks/gpu-short-tile-before-2026-11-28.json) · [After](benchmarks/gpu-short-tile-after-2026-11-28.json) · [Paired trials and sparse captures](benchmarks/gpu-short-tile-pairs-2026-11-28.json).

The mixed-tile native regression confirmed a bottom body with more than eight incident arcs and a separate eligible five-body stack. After four steps, poses, velocities, the clock, contact metadata and history matched the non-partitioned solver bit for bit. The native GPU optimization suite passed. All 105 contact-fixture operations passed on hardware WebGPU, and three world snapshots matched their pre-change hashes with no step-time uploads, readbacks, waits or allocations.

## Resident whole-interval solve for small contact-only worlds, 2026-12-09

Worlds of at most 256 bodies previously solved each of the 12 AVBD iterations with six dispatches: color refresh, the single-workgroup color sweep, the fast joint dual, contact prepare, contact dual and contact publication. Apart from the color sweep, each dispatch did a few microseconds of work, but launch and barrier latency made each one cost about 4–7 µs.

The `rigid_color_solve_resident` kernel (`RigidWorldCapacity::resident_iterations`, on by default; benchmark `--resident 0` restores the per-iteration path) runs the whole iteration loop in one workgroup and one dispatch after the usual pack. Poses stay in workgroup memory for the interval. Each iteration runs the canonical color sweep, then the contact dual over every contact in the same workgroup, so no cross-workgroup barrier exists. Contact multipliers and penalties are the only records that change during the loop. The kernel reads and writes them through a coherent alias of the contact state, and a workgroup buffer barrier publishes them to the next sweep. All other contact geometry is read through the ordinary binding. The sticky metadata words of the replaced dispatches (physics, joint and contact error and valid counts, the slot-1 parameter records, the joint error entry and the contact error entries) are tracked privately and published once with the same final values.

Selection is conservative. It requires native GL, a contact-only full-domain world with one empty joint slot and no pointer, at most 256 bodies, no activity domain, no sleeping and no combined parallel dual. The kernel flags unsupported states (islands, tiles or a live joint) as error 4 rather than diverge. It uses 13 storage bindings, above the WebGPU default of 8.

### Eight scenes, resident off versus on

Native RTX 5080 OpenGL, 1/120 s, 40 warmup and 120 measured steps, three rotated repeats per run, two alternating off/on trials. Medians of batched milliseconds per step; the GPU timeline is the serial median. Scenes outside the selection rules run the unchanged path, so their differences show run-to-run variation.

| Scene | Off batch | On batch | Change | Off GPU | On GPU | Dispatch ratio | Box3D awake | On / Box3D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tower_21 | 1.0117 | 0.7689 | −24.0% | 0.9948 | 0.7462 | 2.15× fewer | 0.0128 | 59.9× |
| tower_81 | 1.1017 | 0.9376 | −14.9% | 1.0871 | 0.8994 | 2.15× fewer | 0.0494 | 19.0× |
| tower_321 | 0.7260 | 0.7278 | not selected | 0.7054 | 0.7053 | — | 0.1975 | 3.7× |
| tower-stress-active | 0.7322 | 0.7209 | not selected | 0.7064 | 0.7062 | — | 0.1877 | 3.8× |
| sphere_pile | 0.9095 | 0.6326 | −30.4% | 0.9009 | 0.6535 | 2.15× fewer | 0.0516 | 12.3× |
| pendulum_sculpture | 0.7212 | 0.7561 | not selected | 0.6955 | 0.6944 | — | 0.0068 | 110.9× |
| chain_curtain | 0.7351 | 0.7598 | not selected | 0.7098 | 0.7095 | — | 0.0201 | 37.9× |
| shared_assemblies | 0.9503 | 0.9703 | not selected | 0.9119 | 0.9110 | — | 0.0070 | 139.0× |

Selected scenes dropped from about 131 to 61 submitted dispatches per step.

### Verification

`--verify-trajectory --resident 1` compared committed clock, poses, velocities, contact count and contact history against a per-dispatch reference world after every one of 160 steps. All eight scenes matched bit for bit. Every contact-only scene also passed the forced-rejection check (contact capacity 1), which exercises the sticky error bookkeeping. Full trajectory dumps from the unmodified build and the new build with the kernel off and on were byte-identical: 96,761,631 bytes each, SHA-256 `c4368a60c2868de01fe252434fc9a4d87a9edf467af283a6056f1ed31571b811`, the same as the earlier captures. All 27 native tests pass.

The remaining cost is the color sweep itself (one lane assembles all contacts of a body) and the roughly 0.3 ms of broadphase, contact cache and scheduling outside the loop. The resident kernel holds every contact of the world in one workgroup across all iterations. That makes per-contact lanes with a workgroup reduction of each body's 6×6 system the natural next step, but it reorders floating-point sums and needs a tolerance-based acceptance test.

Regenerate the shader with `python3 tools/generate_rigid_color_shader.py`, then `sokol-shdc -i shaders/rigid_color.glsl -o shaders/rigid_color.glsl.h -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline` using the pinned sokol-tools-bin revision listed in the README.

## Spreading each body's contacts across lanes, 2026-12-09

In the resident kernel one lane per body assembled every incident contact in sequence, so a color ran only as wide as its body count. The `rigid_color_solve_resident_spread` variant (`RigidWorldCapacity::spread_contacts`, on by default; benchmark `--spread-contacts 0` restores canonical summation) lays out each color's contact arcs contiguously once per interval. On each color pass, every lane evaluates one arc with the canonical `contribute` code and stores that arc's 21 Hessian and 6 gradient terms in workgroup memory. The owning lane then sums its arcs in adjacency order, keeps the first arc error and runs the unchanged 6×6 primal update. Colors with more arcs than lanes run in rounds of 256 arcs. The layout validates the full-domain identity body order and rejects otherwise (error 4). Running-sum bound checks now apply to each arc and to the final sum, rather than after each arc of the running total.

Summing per arc reassociates the canonical per-axis accumulation, so results are no longer bit-identical.

### Tolerance verification

For spread worlds `--verify-trajectory` now requires the same acceptance on every step. It then bounds, over all bodies and steps, the position difference (default 1 mm), the rotation angle between orientations (1 mrad, computed as 4 atan2(|a−b|, |a+b|) because acos of a near-unit dot product is not exact near zero) and the linear and angular velocity differences (0.01). Forced-rejection checks and non-spread worlds stay bit-exact. `--perturb-baseline 1` measures rounding sensitivity: it compares the canonical solver with a copy whose last dynamic body starts one float ulp (unit scale) further along x.

| 160 steps | Spread vs canonical: position / angle | One-ulp canonical baseline: position / angle |
|---|---|---|
| tower_21 | 0.72 µm / 4.8 nrad | 0.49 µm / 5.1 nrad |
| tower_81 | 0.95 µm / 4.2 nrad | 0.86 µm / 7.4 nrad |
| sphere_pile | 12.8 µm / 0.10 mrad | 5.6 µm / 0.025 mrad |

Spread deviations are the same order as one-ulp perturbations and about 80× below the default tolerances. Long runs are chaotic. At 400 steps the sphere pile's spread deviation reached 6.8 mm, while the one-ulp canonical baseline already exceeded 0.18 m and 1 rad by step 353. Absolute tolerances therefore apply to the standard 160-step verification, not to arbitrarily long trajectories.

Running past 160 steps exposed two failures that the unmodified build also showed: pendulum_sculpture rejected step 161 of a 400-step run, and sphere_pile rejected step 481 of a 720-step run. Both came from the fixture, not the solver. Each scheduled push was aimed at the body's *initial* position as a fixed world point, so a body that had moved took the push through a lever arm. The 0.07 m pendulum rod, 3 cm off axis, received about 84 rad/s about its long axis: 0.7 rad in one step, over the 0.5 rad prediction limit (error 131072). The sphere, which had rolled 4.8 m, received about 150 rad/s, over the 100 rad/s state limit (error 8192). Scene format version 9 adds a `point_space` to scheduled impulses (`local` resolves against the pose when the impulse is applied, on the CPU, GPU and Box3D backends). The fixtures now push through each body's centre of mass. Every scene accepts all 720 timed steps, and the exact 720-step verifications of both scenes pass. Over 720 steps the sphere pile's spread deviation crosses the 1 mrad tolerance at step 353, while the one-ulp baseline crosses it at step 225.

### Eight scenes, exact resident versus spread

Two alternating trials, three rotated repeats each, 40 warmup and 120 measured steps. Medians of batched milliseconds per step; GPU is the serial timeline median.

| Scene | Exact resident | Spread | Change | GPU exact | GPU spread | Box3D awake | Spread / Box3D |
|---|---:|---:|---:|---:|---:|---:|---:|
| tower_21 | 0.8419 | 0.5551 | −34.1% | 0.7439 | 0.4861 | 0.0128 | 43.3× |
| tower_81 | 1.0441 | 0.8017 | −23.2% | 0.9004 | 0.6802 | 0.0492 | 16.3× |
| sphere_pile | 0.7080 | 0.6296 | −11.1% | 0.6525 | 0.5695 | 0.0517 | 12.2× |

The other five scenes do not use the resident kernel; their GPU timelines were unchanged within 0.001 ms. Together with the resident kernel, tower_21's GPU timeline fell from about 0.99 to 0.49 ms per step. All 27 native tests pass with both defaults enabled.
