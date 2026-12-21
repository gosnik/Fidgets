# Fidgets

A C++17, **3D-based** physics playground for tactile virtual toys. AVBD is the
primary mechanism/contact solver, adapted from the designated
[savant117/avbd-demo3d reference](https://github.com/savant117/avbd-demo3d).
Sokol renders lit, depth-tested meshes into a scene texture; Dear ImGui provides
the surrounding controls. The engine has a perspective orbit camera and 3D ray
picking, separate from the physics implementation.

The default **Physics playground** (`?scene=24`, native `--scene 24`) combines
all 13 toy concepts on one shared table. Use **Focus station** to move between
them, **View** for the overview, and disable orbit to grab bodies or grains.
It runs one resident GPU AVBD/DEM/MPM world on compute-capable backends, with
a CPU fallback on WebGL2. The GPU profile uses larger grains and a coarser
material grid, with a 48 × 48 × 24 cm material slab. It passes sustained drag
tests and measures 1.04× real-time simulation on the development RTX 5080
(about 36 rendered FPS in that run).
XPBD/material coupling remains outside this recipe. See the
[playground guide](docs/physics-playground.md).

The picker retains **Archived fidgets / regression scenes**, including the 13
standalone collectibles: elastic lattice, chain curtain,
spring platform, collapsing tower, folding panels, suspension bridge, ball bowl,
pendulums, soft press, chain reaction, gears, rainbow sand and slime. The AVBD cord
is a separate diagnostic scene. See the [scene guide](docs/collectibles.md).

The elastic lattice has ten shapes: **Cube, Tower, Wide mat, Arch, Ring, Twist, Pyramid, Hourglass, Dome and Helix**.
Use **Lattice shape** below the orbit control; Rebuild preserves that choice.
Both CPU and GPU support the same shapes and fixed supports. Browser links can
select one with `?scene=0&shape=4` (Ring); native runs accept `--lattice-shape 4`.
Shape indices follow the order above, from 0 to 9.

The **Shared physics world** diagnostic (`?scene=14`, or native `--scene 14`)
combines two towers and a pendulum using one CPU world and clock. The rigid toy
recipes now allocate their bodies through this world. Cross-material coupling
and a general GPU world are being implemented; see the
[implementation progress](docs/unified-physics-engine-progress.md).

Portable rigid scene files and a headless replay tool are described in the
[scene format guide](docs/scene-format.md), with a pendulum/spring example in
`assets/scenes/shared-mechanisms.fscene`.

**Elastic contact tray** (`?scene=19`, native `--scene 19`) drops two weighted
balls into a textured elastic bowl carried by movable rigid supports. **Roll
left/right** adds momentum; Replay resets the experiment. Sphere/box surface
contacts, seam reduction, coupling and rendering remain on GPU with compute;
WebGL2 runs the authored CPU world. Its portable recipe is
`assets/scenes/elastic-contact-tray.fscene`. See
[surface contact reduction](docs/gpu-surface-contact-reduction.md) for limits.

**Coupled elastic supports** (`?scene=15`, native `--scene 15`) connects XPBD
strands to an AVBD platform with two-way load transfer. This new coupling runs on
the CPU on every renderer. See the [coupling notes](docs/rigid-elastic-coupling.md)
for its tests and remaining contact/GPU work. **Elastic sling** (`?scene=16`, native
`--scene 16`) adds two-way sphere contact on a translucent elastic sheet attached
to swinging rigid supports, with Coulomb friction and sphere spin in the CPU prototype.
Its **Block** button also drops a rotating box with two-way surface contact; see
[box contact and its limits](docs/box-surface-contact.md).
Linear sphere sweeps catch fast crossings of the sheet; full-world CCD remains
in progress. CPU steps restore rejected intervals and retry with bounded smaller
substeps; exhaustion pauses the toy with a visible cause and retry control. See
[transactional stepping](docs/transactional-stepping.md) for its limits.
The shared CPU world uses [orientation-aware rigid inertia and gyroscopic
prediction](docs/rigid-rotation.md), including rectangular bodies and mechanisms.
Rigid bodies and deforming surfaces share a CPU BVH for candidate pruning;
see the [broadphase notes](docs/collision-broadphase.md) for validation and limits.
Rigid/domain collision filters and connected CPU assemblies are described in
[the interaction notes](docs/interaction-groups.md). The writer preserves initial
rigid filters, retry policy, elastic domains and grains in version 5 files; the reader also accepts versions 1–4.

Shared-world grains now exchange contact forces and torque with rigid bodies and
elastic triangles on the CPU. Resident GPU neighbour search, contact history
matching and the DEM contact law are implemented; force reduction and integration
now run on GPU through a [resident grain step](docs/gpu-dem-grain-step.md),
including a validated input for external force/torque and stability contributions.
[GPU rigid boundary contacts](docs/gpu-dem-rigid-contacts.md) now generate paired
forces and torques for grains and rigid spheres/boxes. A
[shared rigid/grain interval](docs/gpu-rigid-grain-step.md) connects those loads
to AVBD and DEM motion with common acceptance and rollback. The
[authored GPU world adapter](docs/gpu-granular-world.md) now connects rigid/grain
scenes to generated rigid contacts, shared clock/commands and previous positions.
**Granular spring tray** (`?scene=20`, native `--scene 20`) exposes this path
with 24 colourful grains and a spring-supported tray. Shake or drag the tray;
GPU grains render directly from resident state in one instanced draw. WebGL2
uses the shared CPU reference. [Individual grain grips](docs/grain-pointer.md) work on GPU and CPU/WebGL2.
Elastic grain boundaries remain in progress. See
[granular physics and validation](docs/granular-physics.md).

**Material spring plate** (`?scene=22`, native `--scene 22`) connects one shared
MPM domain to a spring-supported AVBD plate. Its glossy continuous surface is generated
and rendered from accepted GPU state directly; WebGL2 runs the same authored
scene on CPU with a textured particle view.
Grab or nudge the plate, pause or rebuild. On GPU, **Translucent** switches between
translucent and opaque surfaces, including while paused. This remains an
experimental material scene; real-time simulation throughput is unfinished.
See [continuous surface](docs/gpu-mpm-curved-display.md) and
[GPU transparency and validation](docs/gpu-mpm-transparency.md).

**Material press** (`?scene=23`, native `--scene 23`) runs the shared material
through compression, a short hold, retraction and rest. **Replay** starts a fresh
cycle; pause to inspect it and drag in orbit mode to look between the plates.
GPU rendering uses a translucent generated surface; WebGL2 uses textured particles.
See [the interactive press](docs/interactive-material-press.md).

The WebGPU page checks for an adapter before loading the engine. If none is
available, it opens the same scene in WebGL2 automatically and shows the active
fallback. This avoids the native startup abort on unsupported browser sessions.

Drag to grab, rake, poke or stretch. Scene controls add weighted balls, tilt trays,
connect gears, lower the press and select sand/slime tools. Right-drag or enable
**Orbit with touch** to move the camera; scroll to zoom. Pause and **Rebuild** are
available in every scene. Losing focus releases all grabs and pauses simulation.
Input currently supports one active pointer. Browser `?scene=0` through `?scene=12`
opens a specific collectible; `?scene=13` opens the cord lab.

## Targets and solver execution

| Target | Graphics | AVBD mechanisms / DEM / MPM / soft press | AVBD cord / XPBD lattice |
| --- | --- | --- | --- |
| Linux / X11 or XWayland | OpenGL 4.3 | CPU | GPU compute |
| Windows | D3D11 / shader model 5 | CPU | GPU compute |
| macOS | Metal | CPU | GPU compute |
| Browser / WASM | WebGPU | CPU | GPU compute |
| Browser / WASM | WebGL2 | CPU | CPU fallback |

The original GPU AVBD example is a **specialized 3D cord solver**, with translation blocks
and distance constraints. It does real solver work on the GPU and renders from
GPU-resident positions. It does not implement rigid angular blocks, contacts,
friction or self-collision. Existing mechanical collectibles use the CPU reference;
the new rigid collision board (scene 17) uses the authored GPU world described below.
This small example demonstrates execution and numerical agreement, not a measured
speedup over CPU. See [the solver design](docs/physics-roadmap.md).

The cord selects CPU execution when compute is unavailable. Configure
`-DFIDGETS_GPU_AVBD=OFF` to force the CPU reference. The 27–52-node lattice shapes use
GPU XPBD distance and tetrahedral-volume constraints, graph-colored into disjoint
batches inside one workgroup. The bounded workspace supports up to 128 nodes,
1,024 edges and 512 tetrahedra; strided constraint passes handle more constraints
than worker lanes. Picking, simulation and rendering stay on the GPU.
Its CPU fallback uses the same material equations with serial constraint ordering;
`-DFIDGETS_GPU_XPBD=OFF` or the lattice's developer checkbox selects that fallback.
Neither tiny GPU example establishes a performance advantage over CPU.
WebGL2 and WebGPU are separate
builds; switching renderers requires loading the other bundle. Mobile packaging,
native WebGPU/Dawn and consoles are not implemented.

## Desktop quick start

Install CMake 3.24+, Ninja, and a C++17 compiler. The first graphical configure
downloads immutable, SHA-256-verified Sokol and ImGui source archives.

On Debian/Ubuntu, install the native prerequisites:

```sh
sudo apt install build-essential cmake ninja-build libx11-dev libxi-dev libxcursor-dev libgl1-mesa-dev libasound2-dev
```

From this directory:

```sh
cmake --preset native
cmake --build --preset native
ctest --preset native
./build/native/fidgets
# Or open a particular scene (0..12; 13 is the cord lab):
./build/native/fidgets --scene 10
```

On Windows, run these commands in a Visual Studio developer shell with Ninja
available, then launch `build/native/fidgets.exe`. On macOS install Xcode command
line tools; CMake compiles the Sokol implementation as Objective-C++ for Metal.

Alternatively select your platform's default CMake generator:

```sh
cmake -S . -B build/desktop
cmake --build build/desktop --config Debug
ctest --test-dir build/desktop -C Debug --output-on-failure
```

## Optional Box3D version

Build the same app with the pinned Box3D rigid backend:

```sh
cmake -S . -B build/box3d-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DFIDGETS_BOX3D=ON
cmake --build build/box3d-native
ctest --test-dir build/box3d-native --output-on-failure
./build/box3d-native/fidgets --physics box3d --scene 14
./build/box3d-native/fidgets_box3d_benchmark 600 3
```

Use **Physics backend** to switch between the existing solvers and **Box3D rigid
toys**. Switching rebuilds the toy. Box3D supports the curtain, tower, folding
panels, bridge, ball bowl, pendulums, chain reaction and shared assemblies. Mounted
spring platforms, gear ratios and mixed deformable/grain/MPM scenes have explicit
limitations; see [the backend and measured comparison](docs/box3d-comparison.md).
The primary GPU engine has a separate
[GPU versus Box3D benchmark](docs/gpu-box3d-comparison.md), with completed-work
latency, batched throughput and explicit stability failures.
The [CPU optimization implementation and results](docs/cpu-optimizations.md)
cover profiling, reusable storage, island sleep, incremental broadphase,
preflight retries and bounded adaptive solving. CPU sleep/adaptive controls
are opt-in under **Physics & camera**.
The dependency is opt-in, so the normal physics-only build still needs no downloads.

For a separate browser version, use the Browser builds commands with
`-DFIDGETS_BOX3D=ON`, `-DFIDGETS_BUILD_TESTS=OFF`, and the build directory
`build/box3d-webgl2`. Open
`http://localhost:8095/box3d-webgl2/fidgets.html?physics=box3d&scene=14` after serving
`build`. Browser smoke validation uses `tests/box3d_browser.cjs`, following the
same Playwright setup and window policy as the other browser tests.

## Browser builds

Install and activate [Emscripten](https://emscripten.org/docs/getting_started/downloads.html).
SDK **6.0.9** is the tested WebGPU toolchain. The existing system SDK 3.1.69 can
build WebGL2. Use different build directories when changing toolchains.

```sh
# Run in an activated emsdk shell, from fidgets/.
emcmake cmake -S . -B build/webgl2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DFIDGETS_WEB_BACKEND=WEBGL2
cmake --build build/webgl2

emcmake cmake -S . -B build/webgpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DFIDGETS_WEB_BACKEND=WEBGPU
cmake --build build/webgpu

python3 -m http.server 8095 --directory build --bind 0.0.0.0
```

Open `http://localhost:8095/webgl2/fidgets.html` or
`http://localhost:8095/webgpu/fidgets.html`. Serve the complete HTML/JS/WASM bundle
over HTTP locally or HTTPS remotely; opening the HTML from disk will not work.
WebGPU needs a compatible browser/device and a secure context (localhost or HTTPS).

For testing from another device on the same network, bind the development server
to `0.0.0.0` and use this computer's LAN address instead of `localhost`. Use the
WebGL2 build over LAN HTTP; WebGPU requires HTTPS on a non-localhost address.
The current test machine's LAN URL is
`http://192.168.78.116:8095/webgl2/fidgets.html` (the address may change with DHCP).
Keep the server running while rebuilding the browser bundles so testers can
refresh the same URL after each update.
The [Emdawnwebgpu port](https://dawn.googlesource.com/dawn/+/refs/heads/main/src/emdawnwebgpu/pkg/README.md)
is enabled for compilation and linking; Emscripten downloads its pinned package.

## Engine and physics layout

- `src/engine/`: 3D math, perspective camera, instanced mesh renderer, textured
  materials, sorted alpha blending and a depth-buffered scene texture. The scene
  texture preserves correct UI/popup layering.
- `third_party/avbd/`: pinned CPU reference solver, rigid bodies, joints, springs,
  contact manifolds and collision detection, isolated from SDL/OpenGL.
- `src/avbd_toy.*`: mechanism/contact scenes, fixed 120 Hz stepping and ray-picked
  grab constraints. Sphere contacts generate rolling torque; paired point joints
  define hinge axes. `gear_constraint.hpp` adds an AVBD angular ratio constraint.
- `src/material_toys.*`: tetrahedral XPBD lattice/press, dry DEM with cell-linked
  neighbour search and rotational friction, and explicit 3D viscoelastic APIC/MPM.
- `src/elastic_gpu.*`, `shaders/elastic.glsl`: GPU lattice and direct mesh rendering.
- `assets/components.blend`, `tools/build_assets.py`: editable Blender components,
  UVs, texture swatches and embedded runtime mesh exports.
- `src/toy_audio.hpp`: quiet synthesized gear detents, with a sound toggle.
- `src/avbd_cord.*`: deterministic CPU reference for specialized AVBD distance
  blocks, with warmstarting, primal block updates and dual/penalty updates.
- `src/avbd_cord_gpu.*` and `shaders/avbd_cord.glsl`: matching compute passes and
  direct 3D rendering from storage buffers. Independent even/odd node batches
  are separated by dispatch boundaries, followed by constraint dual updates.
- `src/main.cpp`: application lifecycle, input and ImGui controls.
- `web/shell.html`: canvas host, loading status and startup error reporting.
- `docs/physics-roadmap.md`: AVBD direction and the broader material-solver backlog.

The earlier 2D `physics.*`, `xpbd.*`, `xpbd_gpu.*` experiments remain isolated and
tested; the playable elastic scenes use the new 3D implementation.

These are bounded toy-scale models, not calibrated material simulations. Slime
uses explicit compressible neo-Hookean stress with Maxwell-style relaxation and
a reconstructed smooth skin. Sand uses individual frictional spheres, including
size-dependent sieve contacts, without LBM. The collectible sand/slime scenes
still use CPU material solvers; the shared GPU DEM components described above
are not yet connected to those scenes. Implicit MPM, GPU MPM, full-world continuous
collision detection and general cross-solver coupling remain unfinished.
The shared world's CPU BVH prunes rigid and sphere/surface candidates; dense
overlap can still require quadratic pair work. The press is a kinematic boundary, not a coupled
rigid/deformable solve. Alpha blending is sorted, not refractive glass; lighting
does not yet include shadow maps. See [asset instructions](assets/README.md).

## Shader regeneration

Normal builds use the checked-in generated headers. After changing shader source,
use `sokol-shdc` from the immutable
[sokol-tools-bin revision](https://github.com/floooh/sokol-tools-bin/tree/11d0cf678105d614d675e6d9bd2aaf3eeff12f8c):

```sh
sokol-shdc -i shaders/scene.glsl -o shaders/scene.glsl.h \
  -l glsl430:glsl300es:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/avbd_cord.glsl -o shaders/avbd_cord.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/xpbd.glsl -o shaders/xpbd.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/elastic.glsl -o shaders/elastic.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/compute_primitives.glsl -o shaders/compute_primitives.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/segmented_reduction.glsl -o shaders/segmented_reduction.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/broadphase.glsl -o shaders/broadphase.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/broadphase_fixture.glsl -o shaders/broadphase_fixture.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/collider_bounds.glsl -o shaders/collider_bounds.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/narrowphase.glsl -o shaders/narrowphase.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/narrowphase_fixture.glsl -o shaders/narrowphase_fixture.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/rigid_primal.glsl -o shaders/rigid_primal.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/rigid_primal_fixture.glsl -o shaders/rigid_primal_fixture.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/rigid_integration.glsl -o shaders/rigid_integration.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/constraint_schedule.glsl -o shaders/constraint_schedule.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
sokol-shdc -i shaders/schedule_fixture.glsl -o shaders/schedule_fixture.glsl.h \
  -l glsl430:hlsl5:metal_macos:wgsl --ifdef --no-log-cmdline
```

Commit each generated header with its source. CPU/GPU layouts, constraint order,
timestep, warmstart policy and penalty/multiplier updates must agree.

## Validation

Dependency-free checks (no graphics libraries or downloads needed):

```sh
cmake --preset physics-tests
cmake --build --preset physics-tests
ctest --preset physics-tests
```

Tests cover AVBD joints, contact containment, ownership/reset, ray picking,
grabbing, pause, frame-rate independence, camera/ray projection consistency,
cord stability, out-of-plane deformation, every collectible, gear phase and
disconnection, sphere rolling, press recovery, DEM/MPM settling, and an entire
ball/lever/pendulum/domino reaction. The optional [WebGPU parity check](tests/smoke.md)
compares captured GPU cord and lattice positions to CPU implementations.
It does not establish equivalence
between the cord specialization and the full six-degree-of-freedom rigid solver.

The separate [GPU work-list fixtures](docs/gpu-compute-primitives.md) check shared
resident scan, compaction, stable radix sorting and device count chaining on
OpenGL/WebGPU, including execution-time transfer/allocation checks in the browser.
They also check [segmented vector accumulation](docs/gpu-segmented-reduction.md)
with indexed contributions, run ranges and device numerical-error handling.
The [GPU AABB broadphase](docs/gpu-broadphase.md) adds Morton keys, a balanced BVH,
filtered candidate pairs, resident graph changes and bounded capacity/traversal errors.
Its [collider bounds producer](docs/gpu-collider-bounds.md) consumes device poses
and vertices for spheres, boxes, triangles and segments, including swept envelopes.
The [rigid narrowphase](docs/gpu-narrowphase.md) generates compact sphere/box
contact geometry, including face/edge manifolds and device pool-error handling.
The [resident contact cache](docs/gpu-contact-cache.md) maps those contacts to
body edges, matches generation-checked history and transports friction frames.
The [authored rigid/elastic device world](docs/gpu-rigid-world.md) now connects scene
creation, multiple elastic meshes and rigid attachments, scheduled/live impulses,
collision generation, histories and an accepted GPU clock. Scene 17, the rigid collision board, renders its device poses directly
and uses the same scene on CPU when compute is unavailable. Swing left/right
adds momentum to the running pendulum without resetting its world. GPU input is
batched into small command packets; current poses and inertia stay on device.
Scene 18, **Elastic mechanism board**, adds falling loads, an elastic-supported
platform and an elastically linked pendulum on the shared GPU world (CPU on
WebGL2). Its [nodes and strands render directly from device state](docs/gpu-elastic-rendering.md).
Use Swing left/right, Pause, Replay and Rebuild to test it. Scenes 17–19 also
support [direct dragging of bodies and coloured nodes](docs/gpu-world-pointer.md),
with GPU-resident picking and targets. The general `PhysicsWorld` GPU facade
remains pending.
The [global GPU XPBD stage](docs/gpu-elastic-solve.md) solves common edge/tetrahedral
topology across multiple workgroups, with colored dispatch boundaries and separate
prediction, proximal solve, velocity preparation and commit phases. Its CPU parity
and exact rejection tests include a 1,025-node chain and a 405-node tetrahedral
solid. The [resident surface interface](docs/gpu-rigid-elastic-surfaces.md) exchanges
normal and friction reactions with rigid bodies using supplied GPU contact patches,
including shared triangle vertices, multiple patches per body and exact rollback.
The [resident rigid–triangle geometry stage](docs/gpu-surface-narrowphase.md) now
generates sphere/box contact witnesses from GPU bounds and broadphase candidates.
The elastic stage accepts changing surface-node indices/counts and builds their
[conflict schedule on GPU](docs/gpu-incidence-schedule.md), reusing it through
the interval's proximal solves. The rigid surface stage now builds device adjacency
for changing contact slots, with one shared rollback gate across both domains.
The [GPU owner adapter](docs/gpu-surface-contact-slots.md) maps raw collision
samples and proxy materials into those slots. Validating the complete generated
geometry chain, integration into authored GPU surface scenes and persistent
feature matching remain open.
The [resident attachment driver](docs/gpu-rigid-elastic-attachments.md)
now exchanges forces with rigid bodies through GPU target constraints, including
off-center torque and one shared state/history acceptance gate. It remains a
domain driver: rigid joints and contacts now share its solve and acceptance gate,
while the authored device world now owns collision generation, cache lifecycle,
commands, rigid/node state and the accepted clock. Per-constraint materials survive
mesh flattening and coloring. [Scene format 4](docs/scene-format.md) stores meshes,
attachments and coupling policy; `assets/scenes/elastic-loads.fscene` is a headless
example. The common GPU facade and automatic elastic collisions in the authored
device world remain pending.
The playable lattice still uses its existing specialization.
The [combined rigid driver](docs/gpu-rigid-solve.md) sums joint and contact forces
under one device-colored graph, advances one integration interval, and gates both
histories with accepted body state. Integration with the common `PhysicsWorld`
facade, live lifecycle commands and elastic/material domains remains pending.
The [rigid contact solver](docs/gpu-rigid-contacts.md) assembles colored six-DOF
blocks, projects normal/friction forces and updates accepted contact history.
These stages now run together in the authored rigid device adapter.

The [rigid primal stage](docs/gpu-rigid-primal.md) adds a coupled six-DOF solve,
world-space inertia and checked batch pose updates, with CPU AVBD comparisons
and a resident load-to-contact chain. [Rigid integration](docs/gpu-rigid-integration.md)
adds gyroscopic prediction, velocity reconstruction and atomic pose/velocity
commit, with multi-step CPU and momentum checks. [Constraint scheduling](docs/gpu-constraint-schedule.md)
builds resident adjacency and conflict-free vertex colors from device edges.
[Colored rigid joints](docs/gpu-rigid-joints.md) gather six-DOF force blocks,
apply colors to primal solves, and stage generation-checked dual/penalty history
until the rigid interval passes its final checks.
Full GPU world integration remains open.

The root CI builds Windows, macOS, Linux, WebGL2 and WebGPU and runs native CPU
tests, plus real compute kernels through software OpenGL on Linux.
Hardware/browser checks must be run separately; the cross-platform CI
matrix has not been executed locally.

The vendored AVBD [license and adaptation notes](third_party/avbd/README.md) retain
upstream notices. Sokol uses the zlib license and Dear ImGui uses the MIT license;
their license files remain in the downloaded source archives. Preserve dependency
notices when redistributing. No license is assigned here to original project code.
The embedded Karla font is by Jonathan Pinhorn under [SIL OFL 1.1](assets/Karla-OFL.txt).
