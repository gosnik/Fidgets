# Box3D backend and comparison

For the primary GPU implementation, see the separate
[GPU rigid engine versus Box3D comparison](gpu-box3d-comparison.md). The timings
below compare the CPU AVBD implementation.

The optional Box3D build runs the existing rigid toys with Box3D owning bodies,
contacts, joints, stepping, sleeping and grabs. The existing scene recipes,
rendering, camera and ray picking are reused. AVBD bodies in this mode are
render/picking mirrors; their solver is not stepped. Switching backend rebuilds
initial conditions rather than converting live solver histories.

## Build and run

From `fidgets`:

```sh
cmake -S . -B build/box3d-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DFIDGETS_BOX3D=ON
cmake --build build/box3d-native
ctest --test-dir build/box3d-native --output-on-failure
./build/box3d-native/fidgets --physics box3d --scene 14
./build/box3d-native/fidgets_box3d_benchmark 600 3 > build/box3d-native/comparison.json
```

Agent-launched visible native checks use `python3 tools/run_test.py --` before the
executable. The UI's **Physics backend** selector switches between the existing
solvers and **Box3D rigid toys**. Native `--physics box3d` without a scene opens
shared assemblies (14); `--physics avbd` selects the existing implementations.

Box3D is pinned to
[`954cf879e717334eb96da9a5c255788fdc9f5f87`](https://github.com/erincatto/box3d/tree/954cf879e717334eb96da9a5c255788fdc9f5f87)
with archive SHA-256 verification. Its MIT license ships in the downloaded
source. `FIDGETS_BOX3D=OFF` is the default and retains the dependency-free physics
build. Both backends use one CPU thread in this comparison; Box3D retains its
normal SIMD path.

For WebGL2, configure a separate `build/box3d-webgl2` with Emscripten,
`-DFIDGETS_BOX3D=ON -DFIDGETS_BUILD_TESTS=OFF -DFIDGETS_WEB_BACKEND=WEBGL2`.
Serve `build` over HTTP and open
`box3d-webgl2/fidgets.html?physics=box3d&scene=14`.
WASM SIMD is enabled when linking this version.

## Supported toys and mappings

| Toy | Scene | Box3D behavior |
| --- | --- | --- |
| Chain curtain | 1 | Spherical joints and collision filters |
| Collapsing tower | 3 | Box contacts |
| Folding panels | 4 | Paired spherical anchors form hinges |
| Suspension bridge | 5 | Joints, axial springs, dropped spheres |
| Ball bowl | 6 | Box boundaries and spheres; tilt updates fixed bodies |
| Pendulums | 7 | Spherical joints and welds |
| Chain reaction | 9 | Hinges, contacts and releasable trigger |
| Shared assemblies | 14 | Towers and pendulum in one Box3D world |

Hard positional/free rotational joints map to spherical joints. Joints with
angular control map to welds. Axial springs use distance joints, converting
stiffness to frequency using reduced translational mass. Finite angular
stiffness uses scalar frequency and a trace-inertia approximation. Grabs use a
hard spherical joint recreated at the pointer target, rather than the AVBD
compliant grab. Gravity, authored geometry, density, friction, collision filters,
initial velocities and scheduled commands are carried across. Damping uses
Box3D's body damping; AVBD applies exponential decay after a step. These are
similar inputs, not identical numerical trajectories or stiffness calibration.

Gear ratios, mounted shear springs and partially soft joints without a suitable
Box3D representation are rejected with a visible explanation. Mixed rigid/
deformable/grain/MPM scenes are also rejected by the adapter. The combined
playground, XPBD lattice, soft press, cord, sand and slime continue to use their
existing solvers, labelled explicitly when selected. This is a rigid backend
comparison, not a replacement of the complete mixed-material GPU playground.

## Measurement method

The benchmark creates identical `SceneDescription` inputs for the CPU AVBD world
and Box3D with sleeping disabled/enabled. It uses 1/120 s outer intervals,
12 AVBD iterations with its normal bounded retry policy, and four Box3D substeps.
It warms each fresh world for 120 intervals and times 600 more intervals, repeated
three times while rotating backend order. Construction, scene conversion,
rendering, mirror copies and validation/readback are outside timed sections.
Command processing and AVBD retry/validation work inside `step()` are included.

Settling towers demonstrate sleep-friendly workloads. The active tower fixture
regularly disturbs every dynamic tower body; other active fixtures receive
scheduled impulses. Finite state and floor containment are checked, but there
is no claim of identical contact outcomes or an error-matched solver comparison.
Failures remain explicit result records. Awake counts describe Box3D's solver
set; the AVBD count reports all dynamic bodies processed because sleeping was unavailable in that baseline. The subsequent
[CPU optimization work](cpu-optimizations.md) adds an opt-in sleep system and
records actual awake counts separately. Near-empty sleeping steps should not be interpreted
as the speed of active simulation.

The native results are CPU solver measurements. They do not establish rendered
FPS, GPU speedup, browser/mobile performance, or comparable cost for sand/slime.

## Measured results (2026-10-04)

Intel Core Ultra 7 270K Plus (24 cores), Linux x86_64, GCC 15.2.0,
Release builds, one thread per solver. All eight workloads completed in all three
backend configurations. [Raw results and environment](benchmarks/box3d-2026-10-04.json)
include p95, total time, awake counts and substep/retry counts.

Median physics step milliseconds (lower is faster):

| Workload | AVBD CPU | Box3D, sleep off | Speedup, sleep off | Box3D, sleep on |
| --- | ---: | ---: | ---: | ---: |
| Settling towers (21 bodies) | 0.100992 | 0.016277 | 6.20× | 0.000172 |
| Settling towers (81) | 0.432457 | 0.063398 | 6.82× | 0.000172 |
| Settling towers (321) | 1.690699 | 0.255048 | 6.63× | 0.000172 |
| Disturbed towers (321) | 1.512722 | 0.184842 | 8.18× | 0.169895 |
| Sphere pile (65) | 0.151786 | 0.038547 | 3.94× | 0.023617 |
| Pendulums (18) | 0.020639 | 0.006816 | 3.03× | 0.002165 |
| Curtain (38) | 0.066411 | 0.020012 | 3.32× | 0.005118 |
| Shared assemblies (15) | 0.040414 | 0.007693 | 5.25× | 0.004670 |

With sleeping disabled, Box3D's median step cost was 3.03–8.18× lower across these
workloads. The 321-body disturbed fixture fell from 1.513 ms to 0.185 ms per step;
with sleeping enabled its median was 0.170 ms. Mean awake count in the latter was
167.5 of 320 dynamic bodies, because disturbances occur every second and some
bodies sleep between them. Settled towers had zero awake bodies after warmup;
their approximately 0.000172 ms sleeping steps represent an almost empty solver
and are not an active-simulation speedup.

AVBD needed 1,440 retry attempts for the sphere pile and six for the pendulums
across the 1,800 measured intervals in each fixture. The sphere pile's p95 was
0.688 ms for AVBD versus 0.050 ms for Box3D with sleep off; its larger tail includes
this recovery work. All other AVBD fixtures recorded zero measured retries.
The initial harness with recovery disabled failed the sphere fixture; retaining
the normal three-halving retry budget allowed it to complete. This is a stability
and scheduling difference as well as a speed difference.

## Validation

The normal physics suite passes with the option off (21 tests) and on (22 tests).
The new adapter tests cover scheduled commands, invalid inputs, damping for
added bodies, grabs, dynamic pause state, backend switching, reset, dropped bodies
and trigger release. The native app completed its 60-frame OpenGL audit with no
compute dispatches in Box3D scene 14. The WebGL2 smoke test checks nudge movement,
paused positions, rebuilding and explicit unsupported-scene faults:

```sh
FIDGETS_HEADLESS=1 node tests/box3d_browser.cjs \
  'http://localhost:8095/box3d-webgl2/fidgets.html?physics=box3d&scene=14' \
  /usr/bin/google-chrome build/box3d-webgl2/smoke
```

Install Playwright or set `FIDGETS_PLAYWRIGHT_MODULE` to its module path. Visible
runs use the existing `browser_launch.cjs` placement/focus policy.
