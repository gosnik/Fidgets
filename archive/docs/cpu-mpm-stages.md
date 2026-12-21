# CPU APIC/MPM stage reference

`physics::MpmDomain` begins P5 with a renderer-independent, bounded dense-grid
reference. It separates particle-to-grid transfer, grid acceleration/contact
impulses, grid-to-particle transfer, and publication. `PhysicsWorld` now owns
domains through world/slot/generation handles, advances them on its common clock,
and captures their committed particle state in its transaction. Scene format 6
now serializes authored grids, particle fields and material parameters. GPU
execution and actual material contact remain unimplemented. The
existing `SlimeToy` remains unchanged until those adapters and acceptance tests
are ready.

Each material point stores explicit mass, rest volume, volume ratio J, velocity,
APIC affine velocity C, a symmetric positive-definite strain tensor B, and
material parameters. The constitutive baseline follows the existing slime toy:
Kirchhoff stress `tau = mu (B-I) + lambda log(J) I`. Quadratic B-spline transfer
uses 27 complete grid samples per particle. Its affine momentum term is
`mass C - dt 4/dx² rest_volume tau`; this preserves the stress units when
particle mass is no longer implicitly one.

Contributions are sorted by grid node and original contribution index, then
reduced in that order. This provides a deterministic CPU reference for the
planned portable device sort/reduction path. The implementation currently uses
CPU vectors, not device buffers. Grid acceleration is caller-supplied; the
explicit impulse stage is the future contact-exchange entry point. No rigid
reaction or two-way material coupling is claimed by this entry point alone.

The deformation increment is `A = I + dt C`, followed by `J *= det(A)` and
`B = A B Aᵀ`. Maxwell relaxation blends B toward `J^(2/3) I` with factor
`1-exp(-rate dt)`. This is explicit material relaxation, not a hidden velocity
or position clamp. No implicit walls, UI tools or independent clock are embedded
in the domain.

Construction validates geometry, mass/density, material values, strain and full
stencil coverage. Reference allocation limits are 262,144 grid nodes, 128 nodes
per axis and 65,536 particles. The current explicit material step bound is
`dt <= .25 dx sqrt((mass/rest_volume)/(lambda+2 mu))`; zero stiffness imposes no
wave bound. Proposed steps additionally reject inverted increments, J outside
[0.2, 5], nonfinite/unrepresentable data, travel beyond a quarter cell, or a
particle leaving complete grid coverage. These are conservative initial guards,
not a validated material operating-range claim.

Particle state changes only at `commit()`. Each proposal uses separate storage;
a late failure cannot publish earlier particles. `step()` rolls back the stage
on exceptions. Callers using individual stages must call `rollback()` after a
failed transaction. Grid/contribution/proposal buffers are scratch and may retain
failed work; the next transfer overwrites them. `MpmDomain::step()` reports
numerical runtime rejection as `StepFailure::mpm_stability`; programming stage
errors and allocation failures remain outside the retry path.

`PhysicsWorld::create_mpm`, `mpm`, `mpm_domains` and `remove_mpm` provide ownership
and read-only inspection. Removal and clear invalidate generations. Creation,
removal and clear obey the existing active-transaction edit guard. Each domain
currently appears as an independent interaction component because material
contact edges have not yet been implemented.

World substeps supply common gravity and exponential damping, and numerical
MPM failures enter the existing bounded whole-interval subdivision policy.
All particle fields are restored together with rigid, elastic, granular and
command state on rejection. Snapshots restore into existing particle storage;
world edits cannot change the particle count during the transaction. An accepted
earlier material domain or earlier retry substep cannot survive a later failure.
Standalone `MpmDomain::step()` does not select retry intervals itself.

The dependency-free `mpm` CTest checks:

- Explicit mass and linear momentum across unequal-mass transfers and gravity.
- Uniform translation and affine velocity reproduction.
- Symmetric-stress net force/torque, APIC angular momentum, and the transfer's
  second moment, including stress sign and rest-volume scaling.
- The material relaxation rate and preservation of advected volume.
- Transfer of a grid impulse to material momentum.
- Stage ordering, invalid inputs, capacity/stencil rejection, failed advection,
  recovery after rollback, and preservation of earlier particles when a later
  particle leaves grid coverage.
- World ownership, stale/foreign handles, remove/clear, interaction inventory,
  common gravity/damping, whole-world subdivision, retained rigid impulses,
  exhaustion recovery and rollback after an earlier retry substep succeeded.

Run `ctest --test-dir fidgets/build/physics-tests -R '^mpm$' --output-on-failure`.
Results are stored under `build/validation/cpu-mpm-stages/`.
The MPM, world, transaction, interaction and granular CTests passed after world
integration. Scene round-trip/replay, malformed input, aggregate capacity and
version-5 compatibility checks also passed, along with the 600-step authored
translation fixture. All three builds passed; the MPM suite also ran successfully
in Node using both WASM builds. Those WASM tests exercise the CPU solver, not GPU
MPM execution. Evidence is under `build/validation/cpu-mpm-scenes/`.

Remaining P5 work includes actual moving-boundary contact with rigid reaction force/torque, portable GPU
stages, resident surface extraction/rendering, and material/load/volume/leakage
acceptance. XPBD/DEM coupling and later fluid/field milestones remain in scope.

## Unsupported cross-family configurations

Until their P6 contact adapters exist, PhysicsWorld rejects coexistence of MPM
with XPBD meshes or DEM grains at creation time, in either order. The exception
names the missing interaction, and creation does not publish a partial object.
This guard applies even when the initial objects are separated or filtered.
Removing the conflicting domain restores supported authoring. AVBD–MPM world
contacts remain available; GPU worlds continue to reject MPM entirely. These
errors expose unfinished capability rather than satisfying the missing pair gates.
