# Reusable GPU MPM/AVBD interval stage

`MpmRigidStep` owns MPM transfer, refreshed contact solving and AVBD rigid solving.
It replaces the diagnostic harness's manually repeated orchestration with an
engine API. Setup binds stable rigid velocity storage, configures capacities and
iteration counts, initializes zero grid impulses and accepts optional rigid joint
history. All workspace allocation and initialization happen at setup.

`prepare(input)` checks allocation shapes and aliases, validates the shared clock
on the GPU, transfers particles to the grid, solves contacts on private velocity
state, prepares AVBD motion and reconstructs material particles. It publishes no
original simulation state. `merge_errors(input)` merges contact/material errors
into the rigid common metadata, which already carries AVBD errors. After every
other participant has merged, `commit(input)` publishes rigid poses/history,
contact-adjusted rigid velocities and material particles in the verified order.

The common metadata uses rigid active count in x. Material metadata is separate.
A GPU pass compares material dt/acceleration with rigid dt/gravity and rejects
unequal, nonfinite or nonpositive-time settings as `invalid_mpm_state`. It also
snapshots common metadata into a private body metadata record for contact
discovery. This prevents discovery from aliasing the mutable publication gate.
The caller owns common metadata initialization/reset between intervals.

The input structure contains material buffers, body shape/filter/material data
and a complete `RigidSolveInput`. It retains the existing ABI and constraint
history semantics. Host command checks enforce prepare/merge/commit ordering,
original rigid velocity allocation, unchanged input allocations between phases,
matching capacities and disjoint inputs/workspaces. A successful or rejected
commit releases the phase for the next interval. Sources must outlive the stage.
Read-only accessors expose component proposals/diagnostics and resident byte use.

## Current limits

Gravity is now applied to the MPM grid and private dynamic rigid velocities
before contact evaluation. AVBD uses a resident settings copy with gravity zeroed
to avoid a second kick; dt and integration limits are preserved. Shared-freefall,
fixed-boundary and rejection cases pass. See [gravity ordering](gpu-mpm-shared-gravity.md).
This does not establish sustained nonzero-gravity scene behavior.

The stage handles one MPM domain and a rigid participant. It does not yet plug
into the resident scene world's retry/scheduling/rendering path, couple multiple
material domains, or support XPBD–MPM/DEM–MPM interactions. Contact geometry is
fixed during velocity iterations and precedes AVBD pose corrections. Active
mechanisms, contact quality under corrected poses, travel limits, interval energy
budgets and sustained scene behavior remain unverified.

## Validation

Three fixtures invoke the reusable API: an accepted dynamic material/rigid step,
a material/rigid timestep mismatch and a late material reconstruction failure.
Accepted particle/rigid response matches the existing CPU reference, and rejected
steps preserve particles, velocities and poses. Existing manual integration and
component fixtures remain enabled. The initial API test caught the discovery
call still receiving common metadata despite allocating its private snapshot;
the call now passes the snapshot and satisfies the alias guard.

All 71 combined native GPU and WebGPU fixtures passed. The browser audit recorded
53,513 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built, and the new four-language shader header reproduced exactly. Evidence:
`build/validation/gpu-mpm-rigid-step/`.
