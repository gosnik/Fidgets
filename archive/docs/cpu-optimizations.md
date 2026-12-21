# CPU AVBD performance work

The CPU `PhysicsWorld` implements the eight improvements from the Box3D
comparison. Cached arithmetic, reusable checkpoints, indexed adjacency, direct
built-in dispatch and incremental broadphase maintenance are always used.
Preflight subdivision is enabled by default. Sleeping and adaptive iterations
are opt-in because they change execution policy and need workload-specific
quality checks. These changes do not alter the GPU solvers.

## Implementation

| # | Improvement | Implementation and safety boundary |
| --- | --- | --- |
| 1 | Phase and churn profiling | `CpuProfile` reports checkpoint, commands, broadphase, preparation, primal, dual, finish, domain/overhead and validation times; contacts, iterations, retries, moved proxies, BVH rebuilds, manifold allocations, logical checkpoint bytes and tracked buffer growths. Clocks are disabled unless requested. Buffer growth counts are not a global heap-allocation count. Total time includes recovery; phase attribution can be incomplete for a stage that throws. |
| 2 | Invariant caching | Prepared bodies cache mass/dt² and world inertia/dt² once per substep. Inertia uses the fixed inertial orientation, preserving the original primal equation and gyroscopic prediction. |
| 3 | Reusable transactional storage | Typed body and built-in force images reuse vector capacity. A retirement journal preserves force topology. Boundary command snapshots contain only the due prefix, rather than copying future queues. Unknown force histories retain registered callbacks. Deformable/MPM history capture remains intact. |
| 4 | Compact solver traversal | Reused arrays store prepared bodies, exact force kinds and flattened force indices per body. A reusable open-address index replaces per-step hash-node allocations. Exact `Joint`, `Spring`, `Manifold` and `IgnoreCollision` calls bypass virtual dispatch; subclasses retain their overrides. This is indexed scratch storage, not a full SIMD/SoA rewrite of the engine. |
| 5 | Island sleeping and waking | Mechanical dynamic islands sleep together after a quiet interval. Static anchors do not join separate islands; collision-ignore edges do not join islands. Commands, input edits, new contacts, moving boundaries, filter edits, topology and solver-parameter changes wake affected bodies conservatively. Unknown forces and mixed deformable/grain/MPM worlds stay awake. Activity state participates in transaction rollback. |
| 6 | Incremental broadphase | Proxy bounds and input buffers persist. Changed leaves update ancestors; when more than one quarter moves, a full refit avoids repeated ancestor work. Topology changes and periodic 64-generation rebuilds refresh spatial ordering. Inactive pairs skip narrow work; an entirely inactive world skips pair queries. Geometry is checked before allocating a new manifold, avoiding false-positive allocation/retirement churn. Collision wakeups target dynamic bodies rather than traversing a fixed anchor’s other islands. Existing contact manifolds retain warm-start history. |
| 7 | Predictable failure preflight | Pending impulses are inspected without consumption. Known angular travel and grain speed/gravity travel guards select an initial bounded subdivision before checkpointing/retrying. The regular rejection/rollback path still handles midpoint failures, newly generated forces, contacts and material instability. |
| 8 | Bounded adaptive solving and exact specialization | Adaptive solving requires consecutive small primal corrections plus hard-joint and contact penetration checks. Unknown force types and mixed worlds retain the fixed budget. Uncoupled translation/rotation systems use two exact 3×3 LDL solves; coupled six-DOF blocks retain the reference solve. |

Surface contacts may be created or retired after rigid prediction in a coupled
step. The prepared constraint/adjacency cache is explicitly refreshed after that
topology change. Reusing the initial cache there would omit new reactions and
apply retired ones.

## Controls and reproducibility

In the app, choose the existing CPU solver and expand **Physics & camera** for
**CPU sleep**, **Adaptive iterations**, **CPU preflight**, and **CPU profiling**.
Policy survives toy rebuilds. It is separate from portable physical scene
parameters and is available through `PhysicsWorld::set_cpu_policy`.

Default sleep thresholds are 0.01 m/s linear velocity, 0.01 rad/s angular
velocity and 0.5 seconds quiet time. They are configurable through `CpuPolicy`.
Motion below these thresholds may be suspended when sleeping is enabled. The
fixed, awake path remains the default. Adaptive defaults are at least four
iterations, two consecutive converged iterations, and 1e-5 m/rad tolerances,
bounded by the configured fixed iteration count.

With a Release Box3D build, run:

```sh
./build/box3d-native/fidgets_box3d_benchmark 600 3 fixed
./build/box3d-native/fidgets_box3d_benchmark 600 3 adaptive
./build/box3d-native/fidgets_box3d_benchmark 600 3 sleep
./build/box3d-native/fidgets_box3d_benchmark 600 3 optimized
./build/box3d-native/fidgets_box3d_benchmark 600 1 profile
```

`fixed` uses the new caches and preflight with sleeping/adaptive disabled.
`optimized` enables both. `profile` measures the fixed path with clocks enabled;
use unprofiled runs for performance comparisons. JSON includes the execution
policy and retains explicit backend failure records. Settings, fixture geometry,
120-step warmup, 1/120 s outer interval, 12 fixed AVBD iterations, three retries
and four Box3D substeps follow the [original comparison](box3d-comparison.md).
Timed sections exclude rendering, construction, readback and containment checks.

## Validation

The optimization fixtures check retained custom overrides, stable buffer
capacity, opaque first-step scratch rollback, typed/custom force restoration,
due/future command replay, activity rollback and quiet time, island wakeups,
released/deleted topology, gravity and boundary changes, incremental BVH
coverage, specialized/general algebra equivalence, preflight/retry equivalence,
free-top momentum/trajectory, and adaptive pendulum quality against the fixed
reference. A body above the configured sleep velocity remains in motion.
Existing coupled contact, friction, momentum, material and transaction suites
remain required.

The hard-joint pendulum quality fixture uses the full 12 iterations under the
conservative residual gate. Its peak anchor error is approximately 2.63 mm for
both fixed and adaptive paths. Enabling adaptive iterations does not promise
that every constrained workload will stop early.

Benchmark validation checks finite states and floor containment. It does not
establish equal contact trajectories, quality-matched Box3D costs, rendered FPS
or browser/mobile throughput.

## Measured results (2026-10-04)

Intel Core Ultra 7 270K Plus, Linux x86_64, GCC 15.2.0, Release, one solver
thread. The original baseline and new runs use 600 measured intervals × three
repeats per fixture. The profiled run uses one repeat and is separate from the
unprofiled timings. The baseline is an earlier run on the same machine, so small
single-digit differences should be treated cautiously.

Median step milliseconds; lower is faster:

| Fixture | Original CPU | New fixed/awake CPU | Sleep + adaptive CPU | Box3D sleep off | Box3D sleep on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Towers, 21 bodies | 0.100992 | 0.095258 | 0.005613 | 0.016276 | 0.000172 |
| Towers, 81 | 0.432457 | 0.399218 | 0.014841 | 0.063404 | 0.000172 |
| Towers, 321 | 1.690699 | 1.536034 | 0.063612 | 0.254567 | 0.000173 |
| Disturbed towers, 321 | 1.512722 | 1.393207 | 1.435216 | 0.185121 | 0.170368 |
| Sphere pile, 65 | 0.151786 | 0.127836 | 0.130425 | 0.038606 | 0.023687 |
| Pendulums, 18 | 0.020639 | 0.016853 | 0.006371 | 0.006839 | 0.002169 |
| Curtain, 38 | 0.066411 | 0.050280 | 0.019077 | 0.020011 | 0.005133 |
| Shared assemblies, 15 | 0.040414 | 0.037535 | 0.014837 | 0.007806 | 0.004676 |

The fixed, awake path improved median cost by **1.06–1.32×**. Sleeping brings
resting towers to **18–29×** faster than the original CPU baseline. Those are
activity reductions, not an equal-awake solver-throughput comparison: the
321-body sleeping fixture averages 2.48 awake CPU bodies versus 320 in the fixed
path. Box3D's settled towers have zero awake bodies and remain much cheaper.
The disturbed CPU tower averages 318.25 awake bodies; enabling sleep/adaptive
there is slightly slower than the new fixed path. Sleeping therefore remains
opt-in rather than being enabled globally.

The 321-body resting fixture's CPU p95 fell from 1.763 ms to 0.232 ms with
sleep/adaptive, and to 1.611 ms with fixed/awake. The sphere fixture's fixed p95
fell from 0.688 ms to 0.548 ms; its sleep/adaptive p95 is 0.691 ms. Median wins
do not imply uniform tail improvements.

Preflight removed all measured retry attempts in these runs. It still commits
3,960 sphere substeps and 1,806 pendulum substeps across 1,800 intervals, so the
required finer integration is preserved; failed preliminary attempts are avoided.
All eight fixtures pass finite-state/floor validation in every mode.

The profiled 321-body awake tower takes about 1.544 ms: primal 1.149 ms (74%),
dual 0.242 ms (16%), preparation 0.081 ms, broadphase 0.042 ms, checkpoint
0.012 ms. Its 271,592-byte logical checkpoint and solver buffers show zero
measured growth after warmup. Manifold allocations in the tower/stress fixtures
fall to zero after warmup because broadphase false positives are tested before
allocating force objects. Primal and dual work account for about 90% of the
remaining awake cost.

The engine has **not matched Box3D's active rigid throughput**. For example,
the fixed disturbed tower is 1.393 ms versus Box3D sleep-off at 0.185 ms.
The remaining target is the dense constraint/Jacobian and six-DOF block work:
indexed traversal and exact uncoupled specialization are implemented here, but
SIMD packets for the coupled rigid/contact kernels would be a separate change
with its own ordering and quality validation.

Raw results:

- [Original baseline](benchmarks/box3d-2026-10-04.json)
- [New fixed/awake](benchmarks/cpu-fixed.json)
- [Adaptive only](benchmarks/cpu-adaptive.json)
- [Sleeping + adaptive](benchmarks/cpu-optimized.json)
- [Fixed-path phase profile](benchmarks/cpu-profile.json)

Validation completed with 26/26 native tests with Box3D enabled and 25/25 with
it disabled. All four new optimization fixtures also pass as WASM/Node programs,
including checkpoint and activity rollback. The Box3D WebGL2 app builds and its
headless browser smoke passes. Independent review checked coupled-contact cache
refresh, adaptive quality, rollback, BVH maintenance and retained solver parity.
