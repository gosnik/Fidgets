# Box3D optimization reference

Reviewed upstream revision `954cf879e717334eb96da9a5c255788fdc9f5f87`
on 2026-09-17. Box3D is a CPU rigid-body engine with SIMD and worker tasks;
its solver is not a WebGPU replacement for our coupled AVBD/DEM/MPM engine.
No upstream code was copied into this change.

## Applicable patterns

- **Prepare once, iterate over changing values.** Box3D prepares joint and contact
  constraints before its substep loop. This matches the contact ordering and
  degree reuse now implemented here: the boundary list is fixed within one solve,
  while velocities, impulses, energy checks and acceptance remain iterative.
  [Solver preparation and substeps](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/src/solver.c#L1190).
- **Schedule occupied work.** Box3D gathers active color indices and creates
  blocks only for occupied colors. The small-world GPU solver now determines the
  occupied color range on-device and executes it in one workgroup, preserving
  color order and the common acceptance gate. Poses remain in shared memory
  across the sweep; no host count readback or blanket indirect dispatch is used.
  [Active colors and block layout](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/src/solver.c#L1450).
- **Separate awake and sleeping work.** Box3D operates on an awake solver set,
  with islands used for sleep. Fidgets would need connected-component wake-up
  propagation across joints, rigid contacts, grains, material and pointer input;
  merely suppressing quiet bodies could lose transmitted forces.
  [Constraint graph](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/src/constraint_graph.c#L13),
  [body finalization](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/src/solver.c#L663).
- **Keep persistent broad-phase state.** Box3D tracks moved proxies and uses
  persistent trees. Our repeated full work-list/tree rebuilds are a candidate for
  reuse once topology invalidation, motion bounds and retry restoration are
  covered. Reusing a contact manifold across substeps requires conservative motion
  bounds; it cannot be inferred solely from an unchanged body count.
  [Broad phase](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/src/broad_phase.c).

Box3D's documentation recommends a fixed outer step and substeps, with 1/60 s
and four substeps as a typical example. Those values are not automatically safe
for our grain/material laws. Our 2 ms trial still hit the existing DEM travel
limit; changing solver scheduling and changing the accepted physical timestep
must be validated independently.
[Simulation documentation](https://github.com/erincatto/box3d/blob/954cf879e717334eb96da9a5c255788fdc9f5f87/docs/simulation.md#L132).

## Result in this change

The fixed-support distinction was applied to MPM relaxation while retaining the
previous kinematic/dynamic weighting. Together with cached contact ownership and
degrees, the validated detail/timestep profile now reaches 1.0596× real time on
the development RTX 5080. The preparation reuse alone was a modest dispatch
reduction; the larger accepted timestep provides most of the throughput gain.
See the [production profile and validation](physics-playground.md).
