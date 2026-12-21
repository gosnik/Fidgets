# GPU rigid, grain and elastic intervals

`RigidGrainStep` can own a `RigidElasticStep` through the optional
`RigidGrainElasticConfig` supplied at setup. This composes DEM grain integration,
grain–rigid contact and AVBD/XPBD coupling in one deferred transaction. There is
one rigid solver and one rigid prediction; the standalone AVBD solver is not
allocated in this mode.

## Inputs and ordering

Supply `RigidGrainElasticInput` to `prepare` (or `step`) whenever the solver was
configured with elasticity. It contains resident elastic state, interface
settings and optional surface patches, dynamic surface slots, node targets,
forces and response bounds. Existing grain targets and grain loads remain
available through `prepare`. Input and exposed workspace allocations must not
alias. Retain all input storage through commit.

The DEM boundary stage generates loads from the accepted state. Its body kick
feeds the private body state used by the rigid/elastic solve. Grains prepare
their motion while AVBD and XPBD resolve their shared attachments and supplied
surface constraints. Rigid prediction, prescribed motion and global damping each
occur once. Grain and elastic timestep and damping settings must match exactly.
The normal rigid/grain settings and travel checks still apply.

Before any grain state publishes, `RigidElasticStep::validate_finish` refreshes
elastic, rigid, joint, contact, attachment and surface errors without publishing
state. The parent propagates them to the grain/boundary gate and refreshes the
child gate after boundary validation. A rejection preserves authoritative motion
and solver histories across all participating domains. Only sticky diagnostics
may change. A second prepare before commit and a second commit are rejected.

This initial mixed mode requires the complete configured body prefix, with all
body slots alive. A shorter prefix reports capacity error `1`; an inactive body
reports invalid-index error `4`. This prevents a removed attachment owner from
silently becoming a fixed anchor. General mixed-world lifecycle remains open.

## Verification and limits

Rigid/grain fixture cases 42–53 exercise this mode at three capacities and
iteration budgets. The CPU `PhysicsWorld` reference independently advances grains,
rigid bodies and anchored elastic meshes. Tests cover centered/off-center
attachments, damping, invalid timestep/damping, unsafe node response bounds,
late grain/rigid/elastic/joint errors and invalid body ownership. Seventeen frozen
buffers check exact preservation during prepare and rejected commit, including
elastic and attachment history. Lifecycle checks reject overwriting or publishing
a proposal twice.

The first 36-check native NVIDIA and WebGPU runs passed. WebGPU recorded
1,955,942 dispatches with zero runtime allocations, state/uniform uploads,
readbacks or waits. These are bounded correctness and residency results, not
frame-rate measurements. Subsequent regression evidence is recorded in the
implementation progress log.

The full 162-check native NVIDIA/WebGPU regression subsequently passed with the
lifecycle guards. Mesa llvmpipe passed cases 42–43 and operations 0–1 of case 44,
then failed case 44 operation 2: node 51's x velocity was `-0.0724792` versus CPU
`-0.0801086`, beyond the unchanged tolerance. A separate Mesa run passed all 27
checks in cases 45–53. The 16-step off-center trajectory discrepancy remains an
open portability issue; the mixed path is not yet validated on all GL backends.

A repeat run found seven failing x-velocity components (nodes 51–63, odd indices),
all differing by `0.00762938708`; the maximum position difference was
`0.0000553131104`. Explicit operation ordering in the attachment shader moved
the failures to nodes 19–31 but did not eliminate them. Explicit ordering in
the XPBD target projection left the baseline result unchanged. Both experiments
were reverted; neither constitutes a fix.

A CPU-only inspection of the same case found translation sensitivity in the
reference itself: equivalent copies have x velocities around `-0.06199` to
`-0.08011` after 16 steps. The small timestep reconstructs velocities from
single-precision world-position differences, while stiff projections repeatedly
round those positions. This is evidence to investigate coordinate precision in
both solvers, not justification to relax the comparison. Baseline/experiment logs
and a standalone CPU diagnostic source are retained under
`build/validation/gpu-mixed-step/precision-diagnostic/`.

This component does not yet connect generated grain–elastic surface contacts to
an authored mixed GPU world. `SurfaceLoads` provides the grain/node load ABI,
but production surface packing, contact history ownership, energy accounting
and the full P4 platform/basket/sieve acceptance scenes still need integration.
MPM and later fluid/field milestones also remain unfinished.
