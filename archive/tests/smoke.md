# Runtime checks

Run each available backend with browser console/native stderr visible.

The same surface DEM suffix now includes 27
[grain/elastic packing checks](../docs/gpu-grain-surface-packing.md) at 1, 129
and 257 grains. It checks exact output records, unchanged authoritative inputs,
repeated use and error propagation. The 102-check suffix passed on NVIDIA and
WebGPU with 50,335 dispatches and zero runtime allocations, uploads, readbacks
or waits. Evidence: `build/validation/gpu-grain-surface-packing/`.

The surface DEM suffix (`FIDGETS_COMPUTE_ONLY=surface`,
`FIDGETS_SURFACE_FIRST_CASE=56`) includes 27 checks of the
[deferred grain–surface transaction](../docs/gpu-surface-dem-step.md) within its
102 existing cases/operations. It verifies routed loads against the original
CPU-backed component chain, exact accepted-history preservation through prepare
and late rejection, and input/allocation/lifecycle guards. The WebGPU suffix
passed with 49,819 dispatches and zero runtime allocations or simulation transfers.

After correcting recycled-buffer access declarations in the elastic/attachment
shaders, the complete elastic (288) and coupled (294) families passed on native
NVIDIA and WebGPU. The respective WebGPU audits recorded 2,346,379 and 73,738,779
dispatches, with zero execution-time allocations, state/uniform uploads,
readbacks or waits. Evidence: `build/validation/gpu-elastic-ordering/`.
The separate [mixed-step Mesa precision failure](../docs/gpu-mixed-step.md)
remains open; these passes do not establish real-time performance or full P4
acceptance.

`FIDGETS_COMPUTE_ONLY=dem_pipeline` runs 753 granular checks: 123 mixed-radius
neighbour cases, 90 persistent-history cases, 60 standalone law cases, 198
connected grain-dynamics checks, 120 rigid-boundary contact/load checks and
162 shared rigid/grain interval checks. The earlier 657 passed on NVIDIA OpenGL, Mesa
llvmpipe and WebGPU. The browser audit recorded 2,303,589 dispatches without
execution-time buffer allocation, state/uniform upload, readback or wait.
The 33 prescribed-grip checks added since then extend the grain stage to 198.
All 198 passed on NVIDIA and WebGPU; the new 33 also passed on Mesa. Their
WebGPU full-stage audit recorded 1,267,214 dispatches without runtime allocations,
state/uniform uploads, readbacks or waits. The 27 external-load checks extend the shared rigid/grain stage to 126, covering
force/torque, summed stiffness/damping rejection and nonzero-history rollback.
The new 36 [mixed rigid/grain/elastic checks](../docs/gpu-mixed-step.md) extend
the shared interval stage to 162. The complete 753-stage combination has not
been run as one invocation.
Use `dem_grains`, `dem_rigid` or `rigid_grains` to select
one stage. Native GL supports `FIDGETS_DEM_GRAIN_FIRST_CASE` and
`FIDGETS_DEM_RIGID_FIRST_CASE`, plus `FIDGETS_RIGID_GRAIN_FIRST_CASE`, for focused
suffixes; omit them for full coverage.
See [resident grain dynamics](../docs/gpu-dem-grain-step.md) and
[rigid boundary loads](../docs/gpu-dem-rigid-contacts.md) for contracts and evidence.
The [shared interval checks](../docs/gpu-rigid-grain-step.md) cover trajectories,
two-way momentum, platform load, prescribed motion, retries and exact rollback
across kinetic state and all four solver histories. The authored rigid/grain
adapter and direct grain rendering are now connected; elastic grain boundaries and the full P4
acceptance gate remain unfinished.

The authored world fixture (`FIDGETS_COMPUTE_ONLY=world`) now contains 273 checks.
The earlier 246 passed on native NVIDIA OpenGL. Cases 70–81 add 36
[granular-world checks](../docs/gpu-granular-world.md), all passing on NVIDIA,
Mesa and WebGPU. Use `FIDGETS_WORLD_FIRST_CASE=70` to select that suffix in either
the native or browser harness. It covers generated rigid contacts under grain
load, prescribed boundaries, commands, contact-budget overflow and exact
motion/history/clock rollback. Its WebGPU audit recorded 414,092 dispatches,
zero physics-state transfers/allocations/waits and only bounded command uploads.
WebGPU cases 51–81 also passed (93 checks), covering the existing elastic tray
and pointer paths before switching to granular worlds.

The corrected cases 53–69 now execute their intended drag sequences; case 64
alone exercises immediate release. Each case independently asserts the intended
selection kind, preventing CPU/GPU parity from hiding another fixture override.
Cases 53–90 passed 114 checks on NVIDIA, Mesa and WebGPU after fixing rigid-only empty-buffer
aliasing, with no runtime state transfers, allocations or waits. See
[coverage correction](../docs/gpu-world-pointer.md#corrected-rigid-and-elastic-fixture-coverage).

World cases 83–90 add 24 resident grain-pointer checks, passing on NVIDIA,
Mesa and WebGPU. Select them with `FIDGETS_WORLD_FIRST_CASE=83`. The
`world_pointer_browser.cjs` check now includes grain dragging in scene 20;
`FIDGETS_POINTER_KINDS=grain` selects just that interaction. The full 273-check
world run was not repeated for this addition.

Scene 20 adds a granular spring tray, with CPU/WebGPU interaction, pause and
rebuild checks in `collectible_browser.cjs`. World case 82 adds three trajectory
checks up to 2,400 steps, passing on NVIDIA, Mesa and WebGPU. Select it with
`FIDGETS_WORLD_FIRST_CASE=82`. Use `FIDGETS_RESIDENCY_SCENES=20` for the live
grain rendering audit.

`FIDGETS_COMPUTE_ONLY=elastic` now runs 288 checks. The original 126 included material
overrides and resident barycentric surface targets. Those 126 passed on NVIDIA
OpenGL and WebGPU; the 45 new surface checks also passed on Mesa llvmpipe.
Earlier coupled coverage included 120 checks with supplied surface patches,
passing on native NVIDIA OpenGL and WebGPU. Interface reports are retained in
`build/validation/gpu-rigid-elastic-surfaces/`. Elastic projection reports are
in `build/validation/gpu-elastic-surface-targets/`; earlier world
reports are in `build/validation/gpu-world-elastic/`.
Scene 18 now connects the adapter to playable node/strand rendering; its three
additional checks advance up to 600 intervals and verify support, contact load,
joint/attachment geometry and bounded state. The browser submits bounded batches
across frames while retaining one residency audit, then reads the paused result.

External elastic forces add cases 74–83 (30 checks), passing on NVIDIA, Mesa
and WebGPU. Use `FIDGETS_ELASTIC_FIRST_CASE=74` for that suffix. The NVIDIA and WebGPU
252-check elastic suites and all 18 CPU suites pass. See
[resident nodal loads](../docs/gpu-elastic-loads.md) for ownership and remaining
coupling work.

Explicit elastic stability adds cases 84–95 (36 checks), selected with
`FIDGETS_ELASTIC_FIRST_CASE=84`. All 288 elastic checks pass on NVIDIA and WebGPU;
the new 36 also pass on Mesa. These cover summed K/D limits, invalid inputs,
fixed supports, repeated solves, extreme finite bounds and exact late rollback
with populated history. The full WebGPU run recorded 2,346,379 dispatches without
runtime allocations, state/uniform uploads, readbacks or waits. Evidence:
`build/validation/gpu-elastic-stability/`.

- Startup shows the colourful 3D elastic lattice, with GPU XPBD when compute is
  available and CPU XPBD otherwise. Grab a node, stretch and release.
- Its Lattice shape selector offers Cube, Tower, Wide mat, Arch, Ring, Twist, Pyramid, Hourglass, Dome and Helix.
  Check each shape, including while paused; Rebuild and switching back from
  another toy must retain the selected shape. Fixed supports stay in place when
  stretching. A direct link such as `?scene=0&shape=4` starts with the Ring.
- Select each of the thirteen scenes. Exercise its tool, pause and rebuild.
  Gear disconnection must stop transmission; rejoining must preserve the new phase.
  Pressed blocks should bulge and recover. Released slime should slowly relax.
- Right-drag or use camera sliders to orbit. Scroll to zoom. Picking remains
  aligned with visible bodies after camera moves and viewport resizing.
- Select the collapsing tower. Nudge disturbs the boxes; rebuild restores them.
- Enable the sand sieve and pour grains above it. Verify individual contacts,
  smaller grains falling through, and larger grains being retained.
- The chain-reaction ball should wait until released, then trigger the lever,
  hanging weight and all six dominoes. Rebuild must restore its waiting state.
- Select AVBD cord. The status identifies GPU on a compute backend and CPU on
  WebGL2 or with `FIDGETS_GPU_AVBD=OFF`. Dragging pulls its midpoint in 3D.
  The cord has distance constraints only, without contact/self-collision.
- Select Shared physics world (`?scene=14`). Swing the pendulum into either
  tower, then rebuild. All three assemblies use the same CPU world and clock.
- Select Coupled elastic supports (`?scene=15`). Pull the platform and drop heavy
  balls through the open frame. The four strands stretch and support the load.
  Physics & camera reports the interface residual and convergence status. This
  scene is CPU AVBD + XPBD; the strands do not yet have surface contact.
- Select Elastic sling (`?scene=16`). The initial ball should land in the sheet;
  its load should pull the two swinging rails inward. Add light/heavy balls, grab
  a rail, orbit below the translucent sheet, and rebuild. The solver label must
  remain CPU even with the WebGPU renderer. Frictional surface contact should
  allow sliding/rolling; the friction slider changes the rigid material coefficient.
- Select Rigid collision board (`?scene=17`). The pendulum must strike and
  displace the tower blocks; Swing left/right adds momentum to the running
  pendulum, and Replay restores the authored sequence. Pause and
  orbit remain available. The label identifies GPU with compute and CPU on
  WebGL2; body grabbing is not yet connected. A slow frame retains queued time
  and the UI reports when simulation is catching up.
- Select Elastic mechanism board (`?scene=18`). Balls load the suspended platform;
  Swing left/right moves the pendulum and transmits motion through its colored
  elastic link. Nodes and strands render from device state on WebGPU and native
  compute backends; WebGL2 runs the same authored CPU world. Check pause, orbit,
  Replay, Rebuild and portrait layout. This scene adds rigid contacts and joints
  to the GPU elastic world.
- Select Elastic contact tray (`?scene=19`). Both weighted balls land on the
  textured triangulated bowl; the mesh sags and moves its two rigid supports.
  Roll left/right acts on the heavier ball. Verify pause, orbit, Replay, Rebuild
  and portrait layout on WebGPU and WebGL2. The CPU fallback also draws the sheet.
- Pause freezes motion, Rebuild clears motion/grabs, and switching focus pauses.
- Resize to portrait, open the scene picker and camera controls, and verify that
  the scene remains below ImGui overlays. Test touch drag on a real device.
- Unsupported WebGPU startup/device failure displays an error. Open the separate
  WebGL2 bundle; there is no automatic graphics-backend swap between bundles.

## GPU residency and reference measurements

Resident sphere/box–triangle contact generation has a separate fixture:

The [surface-load gather](../docs/gpu-surface-loads.md) routes DEM surface reactions
into grain and elastic solver layouts before history publication. Select cases
56–89 with `FIDGETS_SURFACE_FIRST_CASE=56` for 102 focused checks, including
shuffled slots, fixed reactions, unmapped slots and malformed-load rejection.
`FIDGETS_COMPUTE_TRACE=1` prints browser console messages for diagnosis.

```sh
FIDGETS_COMPUTE_ONLY=surface build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=surface \
  FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright \
  node tests/compute_browser.cjs \
  http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

This runs 270 checks, including GPU movement through bounds/broadphase, exact
feature/sample identities, physical witness reconstruction, scale-aware CPU
comparisons, invalid inputs and contact-pool overflow. It also checks moving-face
point velocity, inverse-mass response and fitted spin against the CPU reference,
prescribed zero-inverse-mass motion, and rejection of invalid sample velocities
and inverse masses. The same fixture checks barycentric force transfer, grain/body
torque, linear and angular momentum balance, per-owner GPU reduction and invalid
force rejection; see the [reaction contract](../docs/gpu-surface-reactions.md).
Cases 56–85 feed moving-surface kinematics through the DEM law and reaction
reduction, compare against the CPU law and check material/motion/overflow/twist
rejection. They also verify canonical keys, friction retention across accepted
steps, GPU generation changes and bitwise history preservation after a late
invalid identity. See the [DEM adapter](../docs/gpu-surface-dem.md) and
[history-key](../docs/gpu-surface-contact-keys.md) contracts. Cases 77–81 also
exercise duplicate-face/shared-edge reduction, preserved distinct domains/normals,
authored-face priority under broadphase reordering and bounded-search rejection.
Per-owner stiffness/damping checks cover shared contacts, fixed/zero-weight
nodes, malformed bounds/inverse masses and clearing a previously enabled channel.
See the [kinematics contract](../docs/gpu-surface-kinematics.md).
Debug readbacks occur
after the audited interval. See the [geometry contract](../docs/gpu-surface-narrowphase.md)
for layout and remaining integration into dynamic surface solving.

The independent residency audit measures production GPU calls without enabling
state readback. It checks the current lattice, cord and authored rigid board,
includes pointer dragging for the elastic toys and orbiting/live Swing commands
for the board, and
deliberately injects a scratch-buffer readback afterward to verify the
detector. It records adapter/device limits, dispatch counts, buffer upload bytes,
memory allocation and browser frame intervals. Steady-state state uploads,
readbacks, queue waits and buffer allocations must be zero. Select a subset with
`FIDGETS_RESIDENCY_SCENES=17` or a comma-separated list of `0,13,17`.
The intervals include presentation
pacing and are not GPU kernel timings.
Animation callbacks with the same presentation timestamp count once, so browser
test polling cannot inflate the frame count. After the rigid board measurement,
a separate 350 ms host stall checks that the 120 Hz submission schedule catches
up without losing time. This counts submitted intervals, not GPU acceptance, and
is excluded from the reported frame-time distribution.
The board must dispatch at least four live command packets. Its command traffic
must fit 16 KiB per presentation frame; the harness conservatively accounts each
1,552-byte command packet as 1,792 bytes including uniform-arena alignment. This
is distinct from total camera/ImGui/render uploads. Numerical world fixtures may
submit multiple time-separated batches within one audited commit, so their total
command bytes are not a production per-frame budget measurement.

```sh
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/webgpu_residency.cjs \
  http://localhost:8095/webgpu/fidgets.html /opt/google/chrome/chrome \
  build/webgpu-residency.json 600
```

For a native API-level trace, use the optional Sokol hooks (compiled by default):

```sh
build/native/fidgets --scene 0 --gpu-audit-frames 120
build/native/fidgets --scene 13 --gpu-audit-frames 120
build/native/fidgets --scene 17 --gpu-audit-frames 120
```

The app warms up for thirty frames, prints one JSON report and exits. This reports
buffer uploads, compute/render uniforms, allocations, dispatches and device
storage limits. Logical buffer sizes exclude backend renaming and driver memory.
The Sokol hooks do not see driver-internal waits, lower-level native copies or GPU
execution time. Disable compilation with `FIDGETS_ENABLE_GPU_TRACE=OFF` when
measuring an uninstrumented build; hooks are installed only for an explicit audit.

Neither audit covers the future mixed GPU world yet. For CPU reference timing,
run `build/physics-tests/fidgets_world_benchmark`
from a Release build; its JSON reports 21-, 81- and 321-body tower fixtures. It is
not a CPU/GPU comparison.

## Optional WebGPU numerical comparison

The general GPU elastic stage has a focused numerical/residency fixture:

```sh
FIDGETS_COMPUTE_ONLY=elastic build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=elastic \
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/compute_browser.cjs \
  http://localhost:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

Its 204 checks cover multi-workgroup edge/tetrahedron solving, material overrides,
surface normal/friction projections, shared vertices, resident activation changes,
CPU reference equations, repeated proximal solves and exact rejection of late failures.
Set `FIDGETS_ELASTIC_FIRST_CASE=42` to focus on the 78 dynamic-surface checks in either
native or browser runs. They cover GPU node-index/count changes, fixed-node sharing,
target refinement, static/dynamic surface coexistence, schedule-budget rejection
and exact late rollback. WebGPU asserts one topology snapshot/schedule per interval,
including repeated proximal solves. This
stage is not yet the solver behind the playable lattice; see
[the device-stage contract](../docs/gpu-elastic-solve.md) for remaining integration.

Use `FIDGETS_COMPUTE_ONLY=incidence` for the 120 standalone dynamic scheduler
checks. `FIDGETS_INCIDENCE_FIRST_CASE` selects a suffix. These verify exact CPU
priority coloring and independently inspect GPU node conflicts, range ownership,
topology growth/shrink, fixed flags and traversal/color/round exhaustion. See
[the incidence contract](../docs/gpu-incidence-schedule.md).

Use `FIDGETS_COMPUTE_ONLY=coupled` with the same commands for the 294 rigid–elastic
attachment/surface checks. These cover two-way momentum/torque transfer, fixed/kinematic
supports, shared nodes, multiple workgroups, CPU penalty Hessians, residual
rejection and bit-exact preservation of both domains and their histories after
late failures. Mixed cases include joints and rigid contacts in the same primal
solve, a 195-body/130-node assembly, and rollback of joint/contact history.
The [deferred publication API](../docs/gpu-rigid-elastic-transaction.md) adds
cases 87–97 (33 checks). Select them with `FIDGETS_COUPLED_FIRST_CASE=87`.
These check external node loads/bounds, exact state/history preservation during
prepare, lifecycle misuse, and late elastic/rigid/joint/contact/surface errors
before a common commit. Loaded mixed assemblies exercise actual rigid joints,
contacts, elastic constraints, attachments and dynamic surface slots.

Set `FIDGETS_COUPLED_FIRST_CASE=40` to focus on the 141 dynamic-surface/owner checks.
These exercise GPU slot growth/shrinking and remapping, body adjacency ownership,
elastic scheduling budgets and shared rollback with attachments, joints and rigid
contacts. WebGPU checks one slot snapshot/build and one elastic snapshot/schedule
per interval, including repeated proximal solves. Static surface cases 25–39
remain in the full suite.
These add frictional sphere/material-point patches, shared triangles, multiple
patches per body, 129 patches across workgroups and retained rejection diagnostics.
Set `FIDGETS_COUPLED_FIRST_CASE=76` for the 33 owner-adapter checks, including
reversed sample identities, GPU count changes, invalid materials/owners and
shared rollback. See [the owner contract](../docs/gpu-surface-contact-slots.md).
The CPU comparison uses an explicit fixed outer budget on both backends.
The browser run audits all simulation dispatches for allocations,
uploads, readbacks and waits. See the
[attachment contract](../docs/gpu-rigid-elastic-attachments.md) and
[surface contract](../docs/gpu-rigid-elastic-surfaces.md) for scope and limits.

The script needs Node, Playwright, a compatible Chrome executable, the native
`fidgets_avbd_tests` executable and a served WebGPU build. Example on Linux from
`fidgets/` (the test opens a visible browser window):

```sh
npm install --prefix build/browser-tests playwright@1.55.0 --no-audit --no-fund
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/webgpu_parity.cjs \
  http://localhost:8095/webgpu/fidgets.html \
  "$PWD/build/native/fidgets_avbd_tests" /opt/google/chrome/chrome
```

The script selects the cord, counts actual GPU prediction dispatches, pauses,
then copies particle positions to a temporary readback buffer. It compares them
against the CPU cord at the same step count, requiring a maximum coordinate
error below 0.005 scene units. COPY_SRC and capture hooks exist only in the test;
production simulation/rendering performs no per-frame readback. This checks an
unforced run of the cord specialization; it is not full rigid-AVBD GPU parity.

For the 3D lattice, pass the collectible test binary and `elastic` as the final
argument to the same script. It checks the same 0.005-unit tolerance despite
different CPU serial versus GPU coloured constraint ordering:

```sh
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/webgpu_parity.cjs http://localhost:8095/webgpu/fidgets.html \
  "$PWD/build/native/fidgets_collectible_tests" /opt/google/chrome/chrome elastic
```

The lattice mode also reads back a recorded drag, requiring actual deformation
while all nine anchors stay fixed.

For all ten lattice shapes, including GPU parity, support preservation and a
projected node drag for each shape:

```sh
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/lattice_shapes_browser.cjs http://localhost:8095/webgpu/fidgets.html \
  "$PWD/build/physics-tests/fidgets_collectible_tests" /opt/google/chrome/chrome \
  build/lattice-shapes
```

Repeat with the WebGL2 URL for selection, interaction, rebuild and visual checks.
Paused numerical readbacks are confined to the WebGPU test harness. The normal
GPU toy uses its device buffers directly for both simulation and rendering.

To capture every scene while exercising interaction and rebuild:

```sh
FIDGETS_PLAYWRIGHT_MODULE="$PWD/build/browser-tests/node_modules/playwright" \
  node tests/collectible_browser.cjs http://localhost:8095/webgpu/fidgets.html \
  /opt/google/chrome/chrome /tmp/fidgets-webgpu-scenes
```

Repeat with the WebGL2 URL. This checks live frames and console errors; its
screenshots still need visual review. CPU tests make the mechanical assertions.

## Local validation — 2026-09-11

- Native debug and standalone release CPU tests passed: AVBD chain/contact,
  grabbing/reset, render-rate independence, 3D camera/ray consistency and cord
  stability/out-of-plane response, plus the retained earlier model tests.
- Linux/OpenGL, WebGL2 (Emscripten 3.1.69) and WebGPU (Emscripten 6.0.9) built.
- Hardware-accelerated Chrome 151.0.7922.71: WebGPU cord parity passed after
  48 steps with maximum position difference approximately 0.0000022 scene units;
  the 3D lattice differed by approximately 0.0000107 after 48 steps.
- WebGL2 and WebGPU scene selection, orbit/zoom, nudge, cord dragging and
  portrait resizing completed without console errors; screenshots verified 3D
  rendering and backend-specific CPU/GPU status.
- CPU tests also passed with AddressSanitizer and UndefinedBehaviorSanitizer.
- Collectible checks include all rigid recipes, gear phase, sphere rolling,
  press compression/recovery, MPM patch stretching, DEM/MPM settling, sieve size
  separation and the complete chain reaction.
- Spring-platform regression runs cover sixty seconds each of the initial ball,
  repeated heavy-ball drops, and a lateral shove. The deck must stay raised,
  recover its centre, and retain measurable bounce and tilt.
- Folding-strip regression checks all six panels are dynamic, drags the first
  panel through its hinge, and checks every hinge stays attached during dragging
  and ten seconds of simulation.
- Blender 5.2.1 generated and rendered the editable component pack successfully.
- Graphics validation is enabled even in release builds by default. Set
  `FIDGETS_VALIDATE_GRAPHICS=OFF` only when measuring validation-free performance.
- Earlier headless SwiftShader WebGPU checks lost the device even with compute
  disabled; use a working hardware WebGPU environment for this test.

Windows/macOS CI, other browsers, physical touch devices, long-run GPU stress,
device recovery and GPU speedup measurements remain unverified locally.

## Swept sphere/surface CPU reference

Run `ctest --test-dir build/physics-tests --output-on-failure` from `fidgets/`
to include the `sphere_sweep` fixture alongside existing collision, coupling,
friction and persistent-cache regressions. The sweep fixture checks analytic
impact times, degenerate/moving triangles, numerical budget exhaustion and a
fast ball crossing fixed/free sheets. It does not establish general world CCD,
rollback safety or GPU collision support.

The same suite includes `broadphase`: exhaustive BVH query comparisons, retained
AVBD solver parity and sparse rigid/surface fixtures with candidate-count checks.
Open Physics & camera in a rigid scene to inspect current candidate counts.
`build/physics-tests/fidgets_world_benchmark` emits mean candidate/node-visit
counts alongside its CPU step-time percentiles.

The `interactions` fixture covers collision filters, contact invalidation,
responsive groups and prescribed boundaries, lifecycle, and version 1/2 scene
compatibility. The headless scene runner also includes an interaction-group count
in its JSON result; these CPU diagnostics are not GPU graph scheduling.

The `transactions` fixture injects failures in every solver stage and checks
state/history restoration, contact/joint lifetimes, command replay and retained
time. It also resumes a partially completed `advance()` call. These tests cover
CPU atomic intervals and bounded timestep retries, including a real interface
residual rejection and late-substep rollback. Device drivers also test atomic
rejection/rollback; GPU timestep retries remain unimplemented.
Both Emscripten builds also produce `fidgets_transaction_tests.js` and
`fidgets_collectible_tests.js`; run each with Node 22 to exercise real WASM
unwinding and pause/recovery using the browser application's physics library.

Keep the development server on `0.0.0.0:8095` while rebuilding both browser
bundles. Use `http://192.168.78.116:8095/webgl2/fidgets.html` for current LAN
checks and localhost WebGPU for local compute checks. A different LAN address
requires updating the testing link; remote WebGPU requires trusted HTTPS.

The standalone `fidgets_compute_tests` graphics executable and
`compute_browser.cjs` exercise shared integer work-list kernels, separately from
the toy smoke checks. See [GPU primitive checks](../docs/gpu-compute-primitives.md)
for commands, exact fixture coverage and the explicit debug readback boundary.
Linux CI runs the native checks through Xvfb/Mesa; hardware WebGPU remains a
separate invocation. These tests do not imply general GPU world support.
The same executable/browser runner now includes indexed segmented FP32 reduction,
GPU sort/reduction chaining, finite-range checks and resident error/count handling.
See [reduction validation](../docs/gpu-segmented-reduction.md) for exact coverage.

The `box_surface` fixture covers box/triangle witnesses, an independent clipping
oracle, fixed/free surface contact, force/torque exchange, friction, persistent
features, rollback and block load reaching the sling supports. Both browser builds
produce `fidgets_box_surface_tests.js`; run it with Node 22. The visible browser
script clicks **Block** in scene 16 and allows time for the load to reach the sheet.
See [box/surface validation](../docs/box-surface-contact.md) for numerical limits.

The `rotation` fixture checks orientation-aware inertia, ten-second free-top
conservation, an independent RK4 trajectory reference, driven torque, world-frame
covariance, off-centre commands and angular retry/exhaustion. Both browser builds
produce `fidgets_rotation_tests.js`, run with Node 22 and in web CI. See
[rigid rotation](../docs/rigid-rotation.md) for the equations and numerical limits.


## Unified world pointer

Run `tests/world_pointer_browser.cjs URL CHROME [OUTPUT]` against WebGPU and
WebGL2. It exercises ball/node dragging in scene 19, release, pause and rebuild.
The WebGPU inspection explicitly freezes frame scheduling before staging reads
of selection, accepted clock and object motion; this is outside production
residency measurement. Numerical world cases 53–69 cover selection, fixed/body/
node/triangle occlusion, initial misses, press/move coalescing, press/release,
inside/long/surface-origin rays, a second workgroup and rejected-command rollback.
Elastic cases 68–73 cover optional target disabling, ignored inactive payloads,
active response, invalid stiffness/payloads and preserved required-target errors.

For steady-state residency with pointer commands, use
`FIDGETS_RESIDENCY_SCENES=19 node tests/webgpu_residency.cjs URL CHROME OUTPUT 120`.
The production buffer flags remain unchanged in that audit. It counts 96-byte
pointer packets (at most 256 aligned uniform bytes each) separately from rigid
impulse packets. The dedicated pointer test verifies that a selected body/node
moves; the traffic audit verifies no allocation, state upload, readback or wait.

### Generated three-domain contacts

World cases 91–96 exercise authored AVBD/XPBD/DEM load exchange and shared rollback.
Case 98 exercises excessive grain–triangle overlap at three sizes. The overlap
checks pass on NVIDIA, Mesa and WebGPU; the WebGPU audit records no runtime
allocations, transfers or waits. Case 97 is the authored grain membrane tray:
short CPU comparisons pass, but the 4,096-step strict CPU/GPU trajectory comparison
remains failing (see `docs/unified-physics-engine-progress.md`). Do not report the
complete world suite or P4 as passing. Scene 21 exposes the mixed tray for testing.

### WebGL2 tray stress and recovery

`world_tests` runs both granular trays for 20 simulated seconds with impulses five
times the live nudge every quarter second. `granular_tests` verifies that excessive
proposed overlap rolls back the creating interval for grains, rigid boundaries
and meshes, preserving state and history across exhausted subdivisions.
`world_stress_browser.cjs URL CHROME OUTPUT` sends 60 repeated pushes to WebGL2
scenes 20/21 and checks the frame loop and Rebuild remain usable. That UI test
permits a safely paused scene; the CPU physics stress requires all steps to accept.

### Visible window placement and focus

On the Linux development desktop, all visible browser launchers use
`browser_launch.cjs`: windows open on the leftmost monitor and do not accept
keyboard focus. Automated Playwright input remains available. Native graphical
runs must use `python3 fidgets/tools/run_test.py -- COMMAND [ARGS...]` from the
repository root. For example:

```sh
python3 fidgets/tools/run_test.py -- env FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=98 fidgets/build/native/fidgets_compute_tests
```

The launcher discovers monitor positions using XRandR, compiles a cached,
test-process-only X11/XCB guard, and suppresses activation/focus requests. Chrome
uses X11 explicitly so it follows the same policy under GNOME Wayland. It does not
change desktop settings. If monitor discovery or guard compilation fails, the
visible test is not launched. Linux prerequisites are `xrandr`, a C compiler, and
X11/XCB development libraries. Explicitly headless launches bypass this policy.

WebGPU launches select Vulkan/ANGLE unless an explicit backend/feature selection
was supplied, preserving hardware WebGPU with the X11 placement policy. The guard
is removed from Chrome's child environment so GPU and renderer subprocesses run
without window interposition; pre-existing preload settings are preserved.

On the three-monitor GNOME Wayland workstation, monitored native and Chrome runs
kept `_NET_ACTIVE_WINDOW` unchanged. Native client position settled at (64, 102);
Chrome opened at (64, 64), both on the leftmost HDMI-4 monitor. Automated Chrome
clicks/typing and three native/WebGPU world checks passed. WebGPU used NVIDIA
Blackwell and retained zero runtime allocations/transfers/waits. Evidence:
`build/validation/test-window-policy/`.
