# Physics direction

Fidgets is a **3D-based engine and playground**, with AVBD as the primary solver
for rigid mechanisms and contacts. Accelerate AVBD on the GPU where supported
constraint families and independent block schedules make that practical. Keep
CPU implementations for portability, validation and unsupported cases. XPBD and
other specialized methods remain available for material-specific toys.

See the [unified physics engine implementation plan](unified-physics-engine-plan.md)
for the staged transition to a shared world, two-way material coupling, and a
GPU-resident simulation and rendering pipeline.

## Implemented foundation

| Area | Current implementation |
| --- | --- |
| 3D engine | Blender meshes and UVs, instancing, textured materials, transparent surfaces, perspective camera and picking |
| Rigid mechanisms/contact | CPU AVBD mechanisms, hinges, gear ratios, box/sphere contacts and rolling friction |
| AVBD cord | 3D distance blocks on GPU, matching CPU fallback, no contacts or angular blocks |
| Elastic toys | GPU/CPU 3D XPBD lattice; CPU tetrahedral soft press with volume constraints |
| Dry rainbow sand | CPU DEM with cell-linked neighbours, compliant contacts, friction and spin; optional sieve |
| Flowing slime | CPU explicit 3D APIC/MPM with compressible elastic stress, deviatoric relaxation and surface reconstruction |

Physics and rendering are separate. Bodies have 3D position and orientation;
ImGui is the control interface. The GPU cord's particle positions remain in
storage buffers and are consumed directly by its 3D vertex shader. Rigid AVBD
still runs on CPU even when its graphics backend is WebGPU.

## Research and expansion backlog

The following directions were supplied as project requirements. Their research
themes are investigation targets, not claims that a particular recent paper has
been evaluated or that these methods are already implemented here.

| Physics area | Technique | Investigation target | Possible toy application | Status |
| --- | --- | --- | --- | --- |
| Deformable toys | GPU XPBD | Constraint quality, bending/volume, contact and solver coupling | Elastic chains, squishy toys, poppers | 3D lattice and soft press implemented; general coupling remains research |
| Water and splashing liquids | Particle–grid FLIP/APIC | Larger timesteps while retaining detailed fluid motion | Liquid timers, water-filled toys | Planned research |
| Flowing slime, snow, mud and continuum materials | MPM | GPU-friendly implicit solving and coupling to rigid objects | Slime, putty, deformable fillings | Explicit viscoelastic slime implemented; implicit/GPU solving remains research |
| Chunky dry grains / suspended grains | DEM / LBM–DEM | Efficient neighbours, contacts and portable GPU algorithms; fluid coupling only when needed | Rainbow sand, sieves, granular chambers | Dry CPU DEM implemented; GPU DEM and LBM coupling remain research |
| Smoke, air and turbulence | Differentiable CFD with learned corrections | Useful fine-scale behaviour from cheaper simulations | Airflow and smoke chambers | Planned research |
| Rigid-body contact and mechanisms | AVBD (Augmented Vertex Block Descent) / IPC methods | Stiff contacts, friction and mixed rigid/deformable interactions | Gears, articulated mechanisms, contact-rich toys | CPU rigid integration and specialized GPU cord implemented; IPC remains research |
| Electromagnetic waves | GPU FDTD | Memory-traffic reduction through space–time scheduling | Wave-field experiments where gameplay calls for them | Planned research |

FDTD concerns wave propagation; magnetic detents or static magnets should receive
their own model selection before using a full wave solver. Learned CFD requires a
defined data/training and runtime-inference pipeline, neither of which exists yet.

## AVBD implementation reference

The designated reference is [savant117/avbd-demo3d](https://github.com/savant117/avbd-demo3d),
reviewed at revision `7701bd427d55ca5d03ea1fdf331912ded9169f4b`.
Its author presents it as an understandable demonstration, not a highly optimized
engine. It uses C++17, SDL2, ImGui and OpenGL, with an Emscripten build.

Relevant implementation entry points at that revision:

- [solver.cpp](https://github.com/savant117/avbd-demo3d/blob/7701bd427d55ca5d03ea1fdf331912ded9169f4b/source/solver.cpp):
  inertial prediction, warmstarting, per-body primal block solves, constraint dual
  updates, and velocity reconstruction. Its broadphase uses pairwise body checks.
- [solver.h](https://github.com/savant117/avbd-demo3d/blob/7701bd427d55ca5d03ea1fdf331912ded9169f4b/source/solver.h),
  `joint.cpp`, `spring.cpp`, and `manifold.cpp`: body/force data, mechanism
  constraints, penalty/multiplier updates and frictional contacts.

The CPU reference is now isolated in `third_party/avbd/` and used by the default
3D mechanism and contact scenes. `src/avbd_toy.*` owns the fixed-step clock and
ray-picked grab joint; render instances are passed into the independent Sokol
renderer. The original SDL/OpenGL app and scenes are not included.

Upstream's [MIT license](https://github.com/savant117/avbd-demo3d/blob/7701bd427d55ca5d03ea1fdf331912ded9169f4b/LICENSE)
and individual source notices are preserved. Local changes are listed in
`third_party/avbd/README.md`. See the linked
[research project](https://graphics.cs.utah.edu/research/projects/avbd/) for the
method's paper and demonstrations.

## GPU AVBD scope

The implemented GPU path is a specialization for a 33-node **3D cord** with
translation-only AVBD distance blocks. It is a separate implementation inspired
by the reference solver's primal/dual structure, not a GPU port of its full
six-degree-of-freedom rigid-body solver. Its matching CPU implementation is
`src/avbd_cord.cpp`; GPU kernels live in `shaders/avbd_cord.glsl`.

Each 1/120-second substep performs:

1. Constraint warmstarting: decay multipliers and penalties, cache initial errors.
2. Inertial prediction with gravity and a small velocity damping factor.
3. Twelve iterations of even-node primal blocks, odd-node primal blocks, then
   independent constraint dual/penalty updates.
4. Velocity reconstruction from the final and initial positions.

The primal solve is a 3x3 translation block. A positive diagonal bound handles
geometric curvature; a soft midpoint grab adds a target potential. Multipliers
are retained and decayed across substeps, unlike the retained XPBD prototype's
per-substep reset. This specialization uses inertial prediction as its initial
iterate rather than the rigid reference's adaptive warmstart.

Adjacent nodes belong to different colours. Each dispatch writes independent
nodes or constraints, with dispatch boundaries between passes. No float atomics
or per-frame CPU readback are needed. GPU storage feeds the lit 3D cord renderer.

WebGL2 and `FIDGETS_GPU_AVBD=OFF` use the matching CPU implementation. GPU execution
is enabled on compute-capable Sokol backends. The short WebGPU parity test has
passed locally; it checks this specialization against its CPU implementation,
not against the full rigid reference. The small cord is not a performance
benchmark, and no speedup is claimed yet.

**Current boundary:** no GPU broadphase, rigid rotations, contact manifolds,
friction, self-collision or cross-solver coupling. Those cases stay on the CPU
reference. A future GPU rigid pipeline must include collision generation and
constraint scheduling to avoid a synchronous readback bottleneck.

## Architecture constraints

1. Keep toy parameters and interactions distinct from solver implementation.
   Existing CPU model headers must remain usable without a window, GPU or ImGui.
2. Use fixed simulation substeps. Reset XPBD multipliers at each substep, retain
   them across solver iterations, and use compliance divided by `dt * dt`.
3. Keep GPU simulation state resident and render it directly. Avoid synchronous
   per-frame readback. Future diagnostics can use occasional asynchronous copies.
4. Declare resource access and synchronization between solver passes. The cord
   has even/odd blocks. The lattice preprocesses disjoint edge/tetrahedron colors
   and uses workgroup barriers; its bounded shared-memory kernel (up to 128 nodes,
   1,024 edges and 512 tetrahedra, with six authored lattice shapes) must not
   be enlarged across workgroups without a new synchronization scheme.
5. Introduce coupling deliberately: common units, contact representation,
   ownership of state, synchronization and momentum/energy exchange must be
   specified before combining solvers. A universal solver interface is deferred
   until a second coupled implementation provides concrete requirements.
6. WebGL2 has no compute-shader path. Supply a bounded CPU/reduced-resolution
   version when feasible, or explicitly mark the toy unavailable. Rendering
   backend support alone does not mean every solver runs on every target.
7. Establish CPU references and invariant/convergence tests, then GPU parity
   tolerances, performance measurements and per-device capability limits.

## Next milestones

- Extend GPU AVBD validation to longer runs, varied parameters and recorded grabs,
  and benchmark larger independent batches on real devices.
- Add data-oriented six-degree-of-freedom rigid blocks, contact generation and
  conflict-free scheduling before enabling GPU AVBD for general mechanisms.
- Keep the CPU rigid reference as a correctness baseline and fallback.
- Expand the Blender pack and add shadows and higher-quality translucent surfaces.
- Benchmark GPU DEM neighbourhood generation and contact accumulation before
  increasing the rainbow-sand grain budget.
- Add implicit/GPU MPM only after stress, volume and contact benchmarks cover
  the intended slime materials. Current parameters target playful behaviour.
- Define two-way momentum exchange before adding cross-solver interactions.

## LEDDS and dry sand

[LEDDS: Portable LBM-DEM simulations on GPUs](https://arxiv.org/abs/2512.04997v2)
(Maggio-Aprile et al., revised April 2026) expresses neighbour search, collisions
and fluid-particle coupling through map/sort/reduce-style algorithm primitives.
The [upstream implementation](https://gitlab.com/unigehpfs/ledds) uses C++ parallel
algorithms, with selective Thrust operations; its current GPU build targets NVIDIA
`nvc++`. This provides a design reference, not a drop-in WASM/WebGPU dependency.

For the rainbow tray, each grain is a finite sphere that may pass through a sieve.
The implemented dry DEM therefore handles particle contacts directly, without an
LBM lattice or fluid coupling. A cell-linked neighbour list bounds local contact
search, normal springs/damping resolve overlap, and tangential Coulomb friction
also changes sphere spin. This is an original small toy implementation, not a
port of LEDDS and not its complete tangential-history or multiphysics model.

MPM remains the shared direction for continuum-like materials. The slime scene
uses quadratic B-spline particle/grid transfers with affine velocity, a volumetric
pressure and deviatoric elastic stress that relaxes over time. It has bounded
explicit substeps and kinematic grid boundaries; it is not implicit MPM or a
calibrated rheology model. No material solver currently claims GPU execution.

The APIC/MPM transfer structure follows the approach explained in the primary
[MLS-MPM reference project](https://github.com/yuanming-hu/taichi_mpm). The local
3D material implementation is separate and does not vendor that example's code.

Implementation references: [AVBD reference](https://github.com/savant117/avbd-demo3d),
[XPBD paper](https://mmacklin.com/xpbd.pdf),
[Sokol compute and backend documentation](https://github.com/floooh/sokol/blob/5e7dd21eacac60aedc7ea6d80218280d442ce50f/sokol_gfx.h).
