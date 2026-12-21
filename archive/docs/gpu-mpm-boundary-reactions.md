# GPU material boundary reactions

`MpmContactSolve::boundary_reactions()` exposes the load applied by MPM contacts
to every participating rigid boundary. The buffer remains on the GPU and is
available through `RigidWorld::mpm_solver().contacts()` as well as standalone
contact and material-step solvers. This supplies load reporting for the planned
press and mechanical acceptance scenes; it does not yet implement those scenes.

## Records and acceptance

For B rigid participants, the output contains 2B FP32 records, interleaved by body:

| Record | xyz | w |
| --- | --- | --- |
| 2b | Linear impulse on boundary b | Contact dissipation lower bound |
| 2b+1 | Angular impulse about boundary b's centre | Work supplied by its prescribed motion |

Impulse signs describe the load on the boundary. The actuator force required to
maintain a prescribed velocity has the opposite contact contribution. Prescribed
work instead follows the energy delivered to the simulated material; it is not
the dot product of the reported boundary reaction and prescribed velocity.
Divide impulses by the accepted contact-solve duration for average force/torque.
The output covers all iterations of the last accepted solve, not an accumulated
simulation history or the sum across an outer interval's retry subdivisions.
It excludes gravity, joints, pointer forces and rigid–rigid contacts. In a world
with subdivision it reports the final accepted substep's material contact load;
outer-interval aggregation and duration metadata remain future work.

Setup explicitly initializes published reactions to zero. Each solve clears a
private 2B-record accumulator on device. After each contact iteration it adds the
stable per-owner reduced impulse, torque, dissipation and prescribed work.
A nonfinite sum marks the sticky material error. No CPU reduction, float atomic
sum, contact-count readback or runtime allocation is used. The only floating-point
addition order is the configured contact-iteration order for each body.

The existing common-gated publication dispatch copies reactions together with
accepted grid/body velocities. Any local or external rejection preserves the
previously published reaction buffer. An accepted solve with no remaining impulse
publishes zero instead of keeping a stale load. The world includes published
reactions in root and attempt checkpoints, alongside particles and rigid state.
Scratch accumulators are reset each solve and require no rollback history.

The additional storage is 64 bytes per body for trial and published values,
plus world checkpoint copies where enabled. One accumulation dispatch is added
per contact iteration. Clear and publication reuse existing passes. The commit
shader now uses eight storage bindings, within the portable WebGPU baseline.

## Checks

Existing dynamic-boundary fixtures 56–60 now verify accumulated impulse against
body mass times velocity change, finite outputs, zero symmetry components and
zero reactions when a first solve is rejected. These checks distinguish the sum
across iterations from the final iteration's small residual impulse.

New fixtures 98–100 use two prescribed boundaries moving at +0.2 m/s against one
unit-mass grid node initially moving at -1 m/s. Each boundary receives -0.6 N s;
the grid gains +1.2 N s while prescribed velocities remain bit-exact. Each boundary
supplies 0.12 J of work with a 0.36 J dissipation lower bound. Together these match
the grid kinetic-energy change, 0.02 - 0.5 = -0.48 J.

Case 98 rejects a follow-up solve and checks the nonzero accepted reaction remains.
Case 99 accepts a follow-up at equilibrium and checks the load clears. Case 100
uses box boundaries offset by 0.1 m and checks angular impulse +0.06 N m s about
the y axis on each boundary. Readback is confined to fixture validation after
simulation submission. These are bounded fixed-geometry contact checks. The
subsequent [shared press benchmark](gpu-mpm-press-benchmark.md) adds moving-platen
compression and per-step volume/leakage/load checks. Interactive controls,
GPU release/recovery and reaction reporting through a mechanism remain required
by P5.

All 101 native OpenGL and WebGPU fixtures passed. The browser recorded 6,380,335
compute dispatches with zero runtime allocations, uploads, copies, maps or waits.
The two-solve cases each used 600 dispatches; the off-centre single solve used 300.
All native/WebGPU/WebGL2 application and MPM fixture targets built. The generated
four-language shader header reproduced byte-for-byte and whitespace checks passed.
WebGL2 fixture coverage is build-only; its runtime uses CPU physics.

A native 120-frame scene-22 render audit recorded 771,120 dispatches, 960 draws,
zero runtime allocations, zero state uploads and zero compute-uniform uploads.
Resident buffer memory was 58,407,184 bytes. Camera uniforms and UI uploads remain
separate, and this trace does not measure driver waits or GPU timestamps.
The updated WebGPU scene 22 also passed rendering, interaction and rebuild checks.
Evidence is retained locally under `build/validation/gpu-mpm-boundary-reactions/`.
