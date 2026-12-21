# Unified 3D physics engine implementation plan

Date: 2026-09-11
Status: proposed implementation sequence; no milestones completed by this document

## Outcome and scope

**Playground priority (user request, 2026-09-13):** after the current CPU DEM–MPM
coupling round, create one combined scene containing the fidget physics concepts
as the primary working and testing playground. Move existing standalone fidgets
into a legacy/archive catalogue while retaining their recipes and regression
fixtures. The combined scene must make incomplete interactions visible during
implementation; its final acceptance still requires the shared two-way coupling
and GPU residency specified below. Do not delete the old regression evidence or
substitute disconnected simulations for completed cross-material coupling.

**Primary target: stability over accurate physics (user priority, 2026-09-13).**
**Implementation goal:** complete this plan with stability taking precedence over
physical accuracy, while keeping coupled GPU simulation on the GPU as much as
possible. Deliver reliable, satisfying interactive fidget play.
Prefer predictable, bounded behaviour under prolonged use and heavy
pushing over close reproduction of physically exact trajectories. When these
conflict, choose stable material calibration, damping, compliance, conservative
steps and bounded recovery, and document the approximation and supported range.
Keep all planned material families, two-way interactions and GPU residency work
in scope.

Acceptance prioritises scenes that remain usable: no collapse from numerical
failure, runaway energy, invalid state publication or unrecoverable interaction.
Use short CPU/GPU comparisons to find implementation errors; evaluate long runs
with boundedness, recovery, contact quality and qualitative behaviour rather than
exact trajectory agreement. A long trajectory difference alone is not a release
blocker once those stability and interaction checks pass. Do not merely loosen a
failing tolerance: replace inappropriate accuracy gates with executable stability
evidence, preserving the original result as diagnostic evidence.

Physical invariants remain tools for detecting broken coupling and duplicated
forces. Any intentional dissipation or bounded correction must be explicit and
measured; do not silently erase contacts, corrupt histories or bypass capacity
and finite-state checks to obtain a visually stable result.

Build a reusable C++ physics engine in which rigid mechanisms, elastic meshes,
individual grains and flowing materials coexist and exchange forces in one world.
Retain AVBD as the mechanical foundation, XPBD for existing elastic models, DEM
for resolved grains, and MPM for continuum materials. Add water, air and field
modules through explicit physical coupling laws.

The first release target is a coupled scene containing an AVBD spring platform
and mechanism, XPBD supports, falling rigid balls, DEM sand and MPM slime. A load
must affect every connected component in both directions. Preserve all thirteen
existing collectibles and the cord diagnostic as regression scenes.

**GPU execution must keep authoritative simulation state, collision generation,
coupling, scheduling data and render preparation on the GPU throughout normal
simulation.** CPU command submission is expected; CPU dependence on freshly
computed GPU state is excluded from the simulation loop.

Provide a CPU reference and a bounded CPU implementation for WebGL2. Keep the
public physics API independent of Dear ImGui, Sokol and game-specific classes.
Physics descriptions must be portable across desktop and WASM; backend support
and practical scene budgets remain explicit capabilities.

Core completion means all six cross-family pairs among AVBD, XPBD, DEM and MPM
have implemented, tested two-way interactions. Later fluid and field milestones
have their own completion gates. An unsupported pair must produce a clear
configuration error instead of silently ignoring interaction.

## Existing code and migration boundaries

| Existing area | Starting point | Required change |
| --- | --- | --- |
| Application scheduling | `src/main.cpp` advances the selected toy | One world advances every active domain |
| Rigid physics | `src/avbd_toy.*`, `third_party/avbd/` | Extract scene recipes; introduce indexed state, reusable collision and six-DOF GPU blocks |
| Elasticity | `ElasticToy`, `src/elastic_gpu.*` | Separate material state from controls; generalise beyond a 27-node, one-workgroup lattice |
| Grains | `SandToy` in `src/material_toys.*` | Explicit mass/inertia, persistent contact history, shared moving boundaries and GPU neighbours |
| Continuum material | `SlimeToy` in `src/material_toys.*` | Explicit material parameters, mass/volume state, coupled boundaries, GPU transfers and surface generation |
| GPU cord | `src/avbd_cord_gpu.*` | Retain as a small reference test; it is not the general rigid GPU implementation |
| Rendering | `src/engine/scene_renderer.*` | Consume GPU transforms and generated surfaces without CPU reconstruction |
| Validation | `tests/*`, `tests/smoke.md` | Add mixed-material invariants, residency checks and performance fixtures |

Preserve the vendored AVBD implementation as an independently runnable reference.
Develop generalisation in engine-owned code and record any further vendor changes.
Keep the existing spring-platform support and first-folding-panel regressions.

## Architecture and ownership

Introduce these modules incrementally, after the first concrete coupling proves
the required interfaces:

```text
src/physics_engine/
  world.*                 object IDs, ownership, commands, lifecycle
  state.*                 rigid, deformable, grain and material state layouts
  materials.*             physical parameters and interaction policies
  scheduler.*             time, substeps, coupling groups and execution plans
  collision/              shapes, broadphase, narrowphase, contacts and CCD
  coupling/               contact, attachment and continuum exchange operators
  solvers/                AVBD, XPBD, DEM, MPM; later fluid and field modules
  compute/                buffers, kernels, pass dependencies and primitives
  diagnostics/            conservation, residuals, residency and profiling
src/scenes/               collectible recipes and mixed validation scenes
```

- `PhysicsWorld` owns stable generation-checked handles, topology, material
  assignments and one simulation clock. Avoid global singleton state.
- Each degree of freedom has one authoritative writer and representation.
  Contacts reference those degrees of freedom rather than maintaining duplicate
  rigid bodies inside sand, slime or elastic solvers.
- CPU worlds use host arrays. GPU worlds use device arrays; a CPU mirror is not
  updated each frame. Immutable scene descriptions and asset metadata may remain
  on the host.
- Use explicit-width indexed structure-of-arrays layouts with verified shader
  alignment. Avoid virtual calls or pointer-linked graphs inside GPU work.
- Separate SI physical units, visual scale and material calibration. Preserve
  existing toy behaviour through explicit parameters rather than hidden units.
- Distinguish dynamic, kinematic and static bodies. Record work and impulses
  supplied by grabs, motors and kinematic boundaries as external input.
- Store visual meshes separately from convex/compound colliders, collision
  surfaces, signed-distance representations and deformable simulation meshes.
  Preserve sieve openings and thin panels in collision geometry.
- Keep reset, object insertion/removal, attachments, filtering, scene save/load,
  ray queries and scripted interactions usable without a renderer.

## GPU residency and execution contract

| Operation | Normal GPU path | Permitted host involvement |
| --- | --- | --- |
| State and material history | Persistent device buffers | Initial upload, explicit edits and reset |
| Bounds, neighbours, contacts | GPU generation, compaction and persistent pair keys | Configure capacity and collision policies |
| Internal solves and coupling | GPU kernels and device reductions | Submit a prebuilt bounded execution schedule |
| Active counts and convergence | Device counters, masks and residual buffers | Delayed diagnostic summaries |
| Picking and grabbing | GPU ray query, selected handle and constraint target | Upload pointer rays; asynchronous selection display |
| Sleep/wake and active sets | GPU flags and work lists | Upload wake-causing commands |
| Render preparation | GPU transforms, surface extraction, culling and transparency ordering | Camera/material constants and draw submission |
| Gameplay/audio events | Bounded GPU event buffer | Asynchronous compact event packets with documented latency |
| Saving or backend migration | Explicit asynchronous checkpoint | Serialise or reinitialise only at a declared boundary |

Rules for implementation:

1. No per-frame copies of body arrays, particles, grids, contact lists, vertices
   or indices to the CPU. Never read back simulation data just to upload it for
   rendering. Retain previous/current device state for render interpolation.
2. No blocking buffer mapping, queue-idle wait, fence wait or promise awaited on
   the simulation/render critical path. Debug parity tests may explicitly pause
   and read back; production execution must not depend on those hooks.
3. Compute active counts and dispatch arguments on the GPU. Where indirect
   dispatch/draw is unavailable through the chosen backend abstraction, submit
   bounded capacity-sized work and mask inactive entries on the device. Measure
   the cost; do not read a counter on the CPU before submitting the next pass.
4. Use GPU convergence flags to mask later passes in a bounded iteration budget.
   Timestep bins and retry flags also remain on the device. A CPU-submitted
   maximum schedule is acceptable; a CPU-controlled residual loop is not.
5. Build shared scan, compaction, radix sort, segmented reduction and spatial-key
   primitives. Use gather or sort/reduce accumulation as the portable baseline.
   Do not require floating-point atomics, subgroup operations or a particular
   vendor. Add specialised kernels only behind measured capability paths.
6. Declare every pass's reads, writes and ordering. Workgroup barriers only order
   a workgroup; global dependencies require separate dispatches and appropriate
   backend resource synchronisation. Match layouts and alignment across targets.
7. Allocate reusable capacity pools for contacts, grid entries and surface output.
   GPU overflow flags must prevent partial contact solves from being committed.
   Hold the affected simulation state and request asynchronous capacity growth,
   or stop that world with a diagnostic. Never silently discard contacts.
8. Pool scratch memory by lifetime and retain buffers across frames. Include
   sorting scratch, persistent friction history, rollback state, render surfaces
   and readback rings in the memory budget.
9. Keep a connected simulation component on one execution backend. For the first
   release, choose CPU or GPU for the entire world. An unsupported GPU feature
   selects the CPU world at creation; do not introduce a hidden CPU solver island
   exchanging impulses every substep. Later island splitting must handle future
   collisions, component merges and fluid-domain connectivity before enabling it.
10. Make graphics/compute sharing part of backend selection. Audit the pinned
    Sokol API for indirect work, resource sharing, asynchronous copies, limits
    and profiling. Extend a narrow adapter or use masked fixed work where needed;
    do not assume a feature exists because the underlying native API supports it.

Initial transfer budgets, to be validated rather than claimed as measured:

- Zero synchronous readbacks and zero full-state device-to-host transfers over a
  steady-state benchmark run, including dragging and material interaction.
- Normal command traffic at most 16 KiB/frame, excluding declared scene uploads,
  spawning payloads and asset edits. Batch commands instead of patching bodies
  individually from the CPU.
- Optional UI telemetry at most 4 KiB/sample at 10 Hz, consumed from a ring without
  waiting. Normal gameplay event traffic at most 16 KiB/frame; define overflow
  and latency semantics. Exact current-state CPU queries are explicit slow paths.
- Saving, debug captures, device recovery and user-requested backend changes are
  separately labelled transfers. Recovery uses a scene reset or last completed
  asynchronous checkpoint; it cannot assume an up-to-date host mirror exists.

## Numerical coupling contract

A coupling operator describes participants, contact geometry, local motion maps
(Jacobians or interpolation weights), relative velocity, effective response,
material law and persistent history. It applies matching linear and angular
momentum changes to both sides. Each interaction has one owner so that internal
solvers cannot apply it again.

For rigid contacts, include the lever arm and inverse inertia. For mesh contacts,
distribute forces through surface barycentric weights. For MPM, map the exchange
through the active grid degrees of freedom and consistent transfer weights.
MPM quadrature particles are not automatically finite hard spheres. Generated
slime render triangles are not an authoritative contact representation.

Specify friction, restitution, compliance and adhesion separately. DEM contact
history needs persistent pair keys and tangential-history transport as normals
change. Multi-material MPM must preserve separate velocity fields where materials
should slip or separate; one shared grid velocity can otherwise glue them together.

Define the conversion between position corrections, velocity changes and impulse
for each adapter using the actual substep. AVBD multipliers and XPBD multipliers
are solver-specific quantities, not interchangeable stored impulses. Retain or
reset their history according to their own formulations, including timestep
changes. Use one restitution policy per impact; repeated coupling iterations
must not repeatedly add bounce.

Start with partitioned internal solves and an iterative shared interface solve.
Iterations refine a single time interval; gravity, integration and particle
advection happen once for that interval. DEM contact history and MPM deformation
history must likewise be committed once, or recomputed from the saved start state
when an outer iterate is replaced. Exchanges apply increments relative to the
previous interface iterate, not the full accumulated impulse repeatedly.

Track residuals and energy as well as equal-and-opposite momentum. Partitioned
coupling can remain unstable under stiffness or mass contrast despite conserving
momentum. If the intended operating range fails, reduce the timestep or implement
a joint interface/implicit solve. Prefer stable solving and bounded retries first. Explicit bounded corrections
may be used for the interactive stability target when their effect, dissipation
and operating range are documented and tested. Review existing toy clamps and
damping explicitly during migration.

## World timestep

1. Apply queued commands at a simulation boundary; retain a reproducible command log.
2. Choose an admissible timestep from configured accuracy, elastic wave-speed,
   explicit DEM stiffness, material/fluid CFL and collision travel limits.
3. Save the state required for bounded rollback, predict motion, prepare MPM/fluid
   transfers, and update moving boundary geometry.
4. Generate broadphase candidates, narrowphase contacts and attachment data.
   Refresh geometry as large coupling corrections demand; use swept bounds and
   CCD or conservative substeps for fast motion and thin features.
5. Alternate internal solves and shared coupling updates. Build conflict-free
   rigid/vertex batches or use validated gather-based updates. Reduce residuals
   on the GPU for GPU worlds.
6. Accept the substep only after finite-state, capacity and numerical checks.
   Otherwise restore and retry a smaller step within a bounded device schedule;
   exhaustion holds the last valid state and emits an asynchronous fault.
7. Finalise velocities and history, update sleeping, and generate rendering data
   on the same backend as the simulation.

Initially use a common conservative substep for the whole mixed world. Existing
AVBD/XPBD `1/120`, DEM `1/720` and MPM `1/480` defaults cannot simply run independently
and exchange once per rendered frame. Use a common quantum no larger than the
smallest applicable stability bound; recalibrate and validate the defaults.
Introduce multirate execution later, with explicit impulse accumulation and
interface synchronisation tests. Never silently drop simulated time to conceal
overload; expose slowdown or reject an excessive quality setting.

## Required coupling coverage

| Pair | Initial physical model | Acceptance scene |
| --- | --- | --- |
| AVBD ↔ AVBD | Contact/friction, joints, springs, motors and limits | Loaded gears, tower, folding strip and platform |
| XPBD ↔ XPBD | Elastic constraints, surface contact and self-collision | Two deformable objects and a self-contacting rope |
| DEM ↔ DEM | Compliant normal contact, tangential history and spin | Pile, rolling grains and sieve |
| MPM ↔ MPM | Material laws and separable frictional contact | Two blobs that collide without unintended sticking |
| AVBD ↔ XPBD | Two-way surface contact and attachments | Ball caught by an elastic sling attached to a movable support |
| AVBD ↔ DEM | Grain contact with equal/opposite body force and torque | Sand loading and tilting the spring platform |
| AVBD ↔ MPM | Contact with moving solids during the grid solve | A free plate pressed by slime and a driven platen with measurable reaction |
| XPBD ↔ DEM | Sphere-to-deforming-surface contact | Grain-loaded elastic basket and moving sieve |
| XPBD ↔ MPM | Continuum-to-deforming-surface traction/contact | Slime stretching a flexible membrane |
| DEM ↔ MPM | Resolved solid-boundary coupling for chunky grains | Slime displacing and entraining grains with reaction on the slime |

For DEM–MPM, make grain size relative to grid spacing a declared validity range.
Implement resolved grains first with adequate interface resolution. A later
unresolved model needs volume fraction/porosity, drag and stress exchange; it is
a separate physical approximation, not a switch to particle-sphere collisions.
Keep boundaries, displaced volume and material mass consistent in either model.

## Implementation milestones

Complete a small CPU fixture and its GPU counterpart in each material phase.
CPU validation is a numerical reference, not a runtime dependency of GPU worlds.

### P0 — Baselines, backend capabilities and residency instrumentation

- Capture current scene configurations, command replays, numerical regressions
  and native/browser build results. Keep generated benchmark artefacts in `build/`.
- Add transfer counters, wait detection, per-pass labels, asynchronous profiling
  where supported and device/capability reporting. Missing timestamps must not
  trigger synchronous timing substitutes.
- Record support for compute, storage limits, indirect work, shared render
  buffers, asynchronous copies and optional subgroup/atomic features.
- Define small, medium and stress fixture sizes and select named reference
  devices before setting performance acceptance numbers.

Exit: an auditable baseline distinguishes current CPU and GPU execution, and can
detect a deliberately inserted state readback. Publish the device matrix.

### P1 — Common world and reusable CPU scene construction

- Add stable handles, typed state/material descriptions, command queues, common
  time, collision filtering and explicit world-owned boundaries.
- Move toy construction out of solver classes. Replace scene-selection scheduling
  with advancing all objects in one world.
- Replace implicit grain/material mass assumptions with explicit mass, density,
  rest volume and inertia. Add physically defined attachments and tool forces.
- Implement CPU world serialisation and command replay. Keep UI/render access
  behind views that can later be asynchronous or device-backed.

Exit: several rigid scenes coexist; all existing recipes still work. Headless
construction, reset and replay pass without graphics or ImGui.

### P2 — Collision and the first coupled CPU reference

- Extract reusable broadphase/narrowphase and persistent contact data. Start with
  boxes, spheres, compounds and deforming triangle surfaces; add feature-aware
  contacts and swept tests needed by panels, ropes and sieves.
- Implement AVBD–XPBD attachments and frictional contact with two-way response.
  Prototype the adapter using explicit residuals before freezing its API.
- Add connected interaction groups, contact ownership and canonical pair keys.
- Test mass ratios and stiffness variation; select a documented supported range
  and timestep policy rather than assuming arbitrary parameters are stable.

Exit: the elastic sling transfers load to its moving support, without double
integration, duplicate collision response or persistent artificial energy gain.

### P3 — GPU infrastructure, general rigid AVBD and elastic coupling

- Implement reusable device pools, sort/scan/reduce, bounds and contact generation.
- Port rigid translation/rotation, world inertia, 6×6 block solves, joints,
  friction and AVBD dual/penalty updates. Preserve CPU reference comparisons.
- Colour static attachment graphs at construction; manage dynamic contact
  scheduling on the GPU. Fixed topology colours alone do not protect new contact
  edges. Validate convergence of any Jacobi/gather alternative separately.
- Generalise XPBD across multiple workgroups with global pass boundaries; add
  contact/self-collision and GPU AVBD–XPBD interface operators.
- Keep picking, sleeping, contact count handling and generated render transforms
  resident. Extend rendering to consume world device buffers directly.

Exit: the P2 scene and rigid recipes run fully on GPU under the residency audit.
At least one test exceeds a workgroup and another changes its contact graph.

### P4 — DEM in the shared world, CPU and GPU

- Add moving rigid/deformable boundaries, persistent friction history and
  accumulation of force/torque on every participant.
- Implement GPU cell-key generation, sorting, bounded neighbour traversal and
  contact reduction; handle mixed grain sizes without missing neighbours.
- Add AVBD–DEM and XPBD–DEM coupling. Resolve sieve geometry rather than using a
  visual mesh whose collision approximation closes or enlarges its holes.

Exit: sand depresses the platform and stretches a basket; the moving structures
push the grains back. Sieve passage, pile settling and momentum tests pass on CPU
and GPU. Neighbour and contact overflow tests fail safely.

### P5 — MPM in the shared world, CPU and GPU

- Separate constitutive updates, particle-to-grid transfer, grid update/contact,
  grid-to-particle transfer and advection. Implement device-resident APIC/MPM
  using sorted contributions and segmented reduction as the portable baseline.
- Begin with a bounded dense grid and explicit stable steps. Evaluate sparse
  tiles after correctness and memory measurements justify the extra complexity.
- Add AVBD–MPM contact, moving boundaries and reaction torques. Preserve distinct
  material velocity fields where separation is required.
- Move slime surface extraction, normals, active triangle compaction and
  transparency preparation to the GPU. Use indirect draw or masked bounded
  output without fetching triangle counts on the CPU.
- Establish constitutive, volume, boundary leakage and rigid-contact benchmarks.
  Prototype a joint implicit/interface solve if the target press/load tests fail
  with practical explicit timesteps; validate it before increasing stiffness.

Exit: a freely responding rigid object exchanges force with slime, the driven
press reports reaction, and rendering requires no particle or mesh readback.

### P6 — Complete cross-material coupling and combined scene

- Implement XPBD–MPM membrane contact and resolved DEM–MPM grain interaction on
  CPU and GPU, including volume exclusion and friction/traction feedback.
- Add the five-part platform/support/balls/sand/slime acceptance scene, including
  a gear-driven actuator that transmits the material load through its joints.
- Stress stacked contacts across three or more families. Add interface iterations
  or a joint solve where the earlier partitioned scheme fails the operating range.
- Complete the coupling matrix; validate same-family material contact too.

Exit: every matrix row has a two-way CPU test, GPU comparison and interactive
fixture. The combined scene passes conservation, stability and residency gates.

### P7 — Packaging, performance and core release

- Expose a stable C++ world API, scene/material serialisation version and optional
  WASM-facing command interface. Keep application and renderer adapters separate.
- Add lifecycle tests for spawn/remove, contact-history invalidation, reset,
  sleep/wake, pause, save/load and device loss during queued work.
- Profile kernels, dispatch overhead, scratch bandwidth and render costs before
  fusing passes or adding specialised atomics. Retain a portable baseline.
- Tune quality tiers and capacity budgets. Evaluate sparse grids, batch worlds,
  multirate steps and per-island backends only with corresponding correctness
  tests; none is required merely to advertise a GPU path.
- Validate Linux/OpenGL compute, Windows/D3D11, macOS/Metal, WASM/WebGPU and the
  reduced CPU WebGL2 path on real available devices. Record untested targets.

Exit: all core acceptance gates below pass; document device budgets and measured
performance. No general GPU speedup claim based on the tiny existing cord/lattice.

### P8 — Water and air with solid/material feedback

- Add free-surface water with a selected particle/grid transfer and pressure
  formulation, and an air solver with compatible boundary exchange.
- Couple pressure and viscosity to rigid and deformable bodies in both directions.
  Include fluid displacement and the influence of body motion in the pressure
  solve; prescribing solid velocity alone is insufficient for light floating bodies.
- Add resolved fluid–DEM coupling; evaluate LBM–DEM if suspended-grain workloads
  justify a second fluid discretisation. Reuse GPU primitives, not an assumed
  WASM-compatible port of LEDDS.
- Specify liquid–MPM interface behaviour: immiscible contact, adhesion, mixing or
  dissolution require different laws. Start with immiscible interfaces and
  separate phases; test exchanges among fluid domains if two formulations coexist.

Exit: water floats a free body, loads a flexible container, transports grains and
displaces an MPM blob; air transfers force to a movable object. Validate buoyancy,
drag, pressure residuals, phase mass and two-way momentum exchange on the GPU.

### P9 — Fields and optional learned fluid corrections

- Add field/material properties and GPU force/source exchange operators. Begin
  with a justified quasi-static model for magnets or charges in mechanical toys.
- Add FDTD only for actual wave propagation requirements, with its own CFL limit,
  boundary treatment, field subcycling and consistent force/work exchange. Moving
  material interfaces and field sources must be defined before coupling is claimed.
- Treat learned CFD correction as an optional fluid-model extension. Specify
  training data, inference backend, conservation constraints, validation regime
  and an out-of-distribution fallback. Keep inference device-resident.

Exit: electromagnetic reaction and energy accounting pass a defined benchmark;
any learned correction improves measured error without invalidating the baseline
solver's conservation and residency requirements. These features are separate
from the P7 core release and must not be reported as implemented beforehand.

## Validation and acceptance gates

Every milestone requires an executable fixture, automated relevant checks and a
short report of limits. Documentation or a shared interface alone does not count
as implemented coupling.

### Numerical checks

- Isolated pair exchange: linear and angular momentum balance; opposite contact
  reactions; no second application by another solver.
- Closed fixtures: conservation residuals measured against timestep refinement.
  Account for prescribed motion, gravity, damping and friction explicitly;
  dissipative methods are not expected to conserve total energy exactly.
- Static load: material weight reaches supports and joint reactions. Dynamic load:
  a ball, grains and slime produce distinct measured platform responses.
- Contact quality: scale penetration tolerances to collider thickness, grain
  radius and grid spacing. Include thin panels, sieve holes, fast impacts and
  deforming/self-contacting geometry. Select tolerances in P2 and freeze fixtures.
- Material behaviour: volume/mass retention, elastic recovery, granular friction,
  slime stress relaxation and separable multi-material contact.
- Coupling convergence: sweep timestep, outer iterations, stiffness and mass
  ratios; include both lighter-than-material and heavier-than-material solids.
- CPU/GPU comparisons: use short replayed trajectories with calibrated tolerances
  and long-run invariants/statistics. Do not require bitwise-identical floating
  point or identical long chaotic trajectories across backends.
- Run ten-minute combined-scene stress tests at the named quality tier, plus
  deterministic regressions for the prior platform collapse and fixed first panel.

### Residency, performance and failure checks

- Instrument every backend transfer and wait path. Audit a 10,000-frame run with
  dragging, pouring, moving colliders, changing contacts and surface generation.
  Enforce the residency/transfer budgets, with exceptions tagged and reported.
- Compare CPU and GPU at identical physical settings and quality. Report CPU
  submission time, GPU simulation and rendering time where available, end-to-end
  frame time, p50/p95/p99, memory high-water mark, dispatch counts and transfer bytes.
- Provisional interactive target: a 16.7 ms frame budget, with at most 8 ms for
  physics at the agreed reference tier on named devices. P0 records the actual
  hardware and workloads; results must include any quality reductions or slowdown.
- Test empty cells, dense piles, large contact graphs, pool exhaustion, invalid
  commands, object removal during contact, device loss and unavailable compute.
  GPU faults must not produce silent tunnelling or partial state updates.
- Keep pure CPU tests in ordinary CI. Run numerical/residency GPU tests on hardware
  that actually supports the selected backend; mark unavailable hardware coverage
  explicitly instead of treating software rendering as equivalent evidence.

## Decisions to resolve through prototypes

| Decision | Default direction | Evidence required before changing it |
| --- | --- | --- |
| Core coupling method | Iterated partitioned solves with a shared interface | Mass/stiffness sweeps showing need for a joint solve |
| GPU submission | Bounded host schedule, device active masks | Capability/performance case for indirect execution |
| Portable accumulation | Gather or sort/segmented reduction | Real-device wins and parity for optional atomics |
| MPM grid | Bounded dense grid first | Memory and active-cell profiles motivating sparse tiles |
| Grain/continuum interaction | Resolved chunky grains | Defined scale range and validation for an unresolved model |
| Backend selection | One backend per world at creation | Merge/migration tests before mixed-backend islands |
| Soft-body solver unification | Retain XPBD initially | Demonstrated benefit of putting compatible energies into AVBD |
| Non-penetration guarantee | Tested tolerances plus CCD/substeps | A complete validated barrier/feasibility method before claiming strict guarantees |

## Research references

These are design inputs, not proofs that the proposed hybrid engine inherits their
stability or performance guarantees. Record the selected equations, assumptions
and licensing when implementing each technique.

- [AVBD research](https://graphics.cs.utah.edu/research/projects/avbd/) and the
  [designated C++ reference](https://github.com/savant117/avbd-demo3d): mechanical
  blocks, constraints, friction and stiff/soft interactions.
- [XPBD](https://mmacklin.com/xpbd.pdf): compliant position constraints and
  timestep-aware multiplier interpretation.
- [MPM and articulated rigid-body frictional contact](https://arxiv.org/abs/2403.13783):
  reference for a jointly formulated material/mechanism contact solve.
- [BFEMP](https://arxiv.org/abs/2108.03349): reference for implicit MPM–FEM barrier
  contact; adopting a contact idea alone does not confer its feasibility guarantee.
- [LEDDS](https://arxiv.org/abs/2512.04997): neighbour search, collision and fluid–grain
  coupling expressed through portable parallel primitives.
- [MLS-MPM reference project](https://github.com/yuanming-hu/taichi_mpm): material
  transfer and implementation reference.

Implementation order is P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7. P8 and P9 extend the
validated core through additional interaction models. Each phase retains a
playable build; new GPU features are complete only when their coupling and render
paths meet the residency contract as well as their numerical tests.
