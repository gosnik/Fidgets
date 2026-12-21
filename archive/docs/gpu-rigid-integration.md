# Resident rigid prediction and velocity reconstruction

`compute/rigid_integration.*` advances rigid pose and velocity around the
[primal stage](gpu-rigid-primal.md). It predicts free translation and rotation,
provides working/inertial poses to the solver, and reconstructs velocities from
the solved state. The complete pose/velocity batch commits only after prediction,
intervening solver stages and velocity reconstruction all succeed. It is not yet
a general GPU world: contact/joint assembly and scheduling belong to
`RigidSolve`, and cross-domain acceptance belongs to the owning world or driver.

## API and storage contract

Call `setup(capacity)` at creation or an explicit capacity change. Capacity is
1–131,072, and the backend must support compute and eight storage bindings.
`begin()` and `finish()` enqueue their own passes outside an existing Sokol pass;
neither calls frame commit or performs allocation, upload, mapping or waiting.

For cross-domain transactions, `prepare_finish()` performs velocity reconstruction
and validation without publishing poses or velocities. `commit()` applies the
current common error gate afterward. `finish()` wraps these two methods for
existing rigid-only callers. Working positions and all inputs stay unchanged
after preparation; only errors may be merged before commit. Duplicate preparation,
commit without preparation and mismatched input allocations are rejected.

```cpp
integration.begin(poses, velocities, properties, settings, metadata);
// Assemble/update resident forces at the working pose, then iterate.
primal.solve(integration.working(), integration.target(), properties,
             force_blocks, primal_step, metadata);
// Further primal/dual/coupling passes go here.
integration.finish(poses, velocities, properties, settings, metadata);
```

All arguments must be distinct allocations of exactly the specified size, and
cannot alias workspace. Keep authoritative arguments unchanged between begin and
finish. The class verifies matching buffer identities and rejects duplicate
begin, finish without begin and mismatched finish. These host lifecycle checks do
not inspect device state or choose the number of solver iterations. The same
device metadata, including sticky error bits, must flow through intervening
stages. The integration and primal settings must use the same timestep; future
device retry scheduling must update both consistently.

| Buffer | Records | Layout |
| --- | --- | --- |
| Poses | 2 × capacity | Position xyz then quaternion xyzw; position w is preserved |
| Velocities | 3 × capacity | Linear xyz, angular xyz, previous linear xyz in SoA blocks |
| Properties | capacity | FP32 mass and principal inertia xyz, matching primal ABI |
| Settings | 2 | FP32 `{dt, gravity.x, gravity.y, gravity.z}`, then `{max angular travel, angular residual tolerance, max linear speed, max angular speed}` |
| Metadata | 1 | Integer active count, valid count, sticky errors, preserved word |

Linear velocity w is an **integer** motion mode: 0 fixed, 1 dynamic, 2 prescribed.
The other velocity w lanes are opaque and preserved. Dynamic bodies require
positive mass/inertia; fixed and prescribed bodies require zero mass. Fixed
poses/velocities are preserved bitwise, and their unused inertia and numerical
velocity data are not inspected. Prescribed bodies advance with their supplied
linear/angular velocities without responding to primal forces. Inactive padding
is preserved. Dynamic previous linear velocity updates only at successful commit.

## Prediction and reconstruction

Translation predicts `x_target = x + v dt + gravity dt²`. The working pose uses
an adaptive gravity warmstart based on acceleration from the two stored linear
velocities, projected onto gravity and clamped to [0, 1]. For gravity magnitude
below 2⁻²⁰ in every component the warmstart weight is zero; the inertial target
still includes that gravity. Zero-gravity motion is well-defined.

Rotation uses the CPU reference's free Euler-top midpoint model, expressed in
dimensionless body angular increments `u = dt * omega_body`:

`u_end[i] - u_initial[i] + ((I[k] - I[j]) / I[i]) * u_mid[j] * u_mid[k] = 0`

The bounded nine-evaluation Newton loop uses a **nonsymmetric, partially pivoted
3×3 solve**. Each evaluation checks the maximum absolute residual in angular
increment units against the configured tolerance. Initial and midpoint angular
travel must fit the configured limit, at most half a radian. The body midpoint
is rotated to world coordinates and applied with the matching Cayley quaternion
update. Prescribed angular velocity uses that update without the Euler solve.
Exact zero rotation preserves the input quaternion bits; nonzero rotation writes
a normalised quaternion. Scaled finite quaternion inputs use a scaled norm.

After solver iterations, linear velocity is `(x_solved - x_initial) / dt`.
Angular velocity is reconstructed from world angular momentum:

- Initial momentum: `I_world(q_initial) * omega_initial`.
- Solver impulse: `I_world(q_target) * rotation_error(q_solved, q_target) / dt`.
- Final velocity: `inverse(I_world(q_solved)) * (initial momentum + impulse)`.

The target already contains free gyroscopic motion. This formula treats only the
solved correction as a new impulse. The complete CPU reference uses the same
model with double-precision helpers; GPU FP32 parity is checked with tolerances.

## Numeric checks and atomic commit

Dynamic masses and principal inertias must each lie in [2⁻²⁰, 2²⁰]. Position
components, including predicted and solved positions, must have magnitude at
most 2³⁰. Input velocities and reconstructed speed norms must fit the settings;
permitted speed limits are [2⁻²⁰, 2²⁰]. Previous linear components also obey the
linear limit. Gravity components are bounded by 2²⁰ and dt is [2⁻²⁰, 1].

Angular travel settings are [2⁻²⁰, 0.5] and absolute angular residual tolerances
are [2⁻³⁰, 0.001]. Quaternions must be finite with at least one normal FP32
component. Newton pivots below 2⁻³⁰, elimination entries above 2⁶⁰, nonfinite
intermediates or iterates outside ±2 reject prediction. These are admission and
solver guards, not a validated arbitrary mass-ratio or world-scale guarantee.
FP32 cancellation in large-coordinate velocity reconstruction remains a world
scale/origin policy issue.

Errors use the shared sticky flags: 1 for count overflow, 8192 for invalid
state/settings, 131072 for angular prediction failure and 32768 for excessive
reconstructed speed. Primal or upstream flags also reject the step. A device
hierarchy reduces per-body flags before publication; no counter readback selects
whether to commit.

Pass dependencies are explicit:

1. Begin reads original poses/velocities and writes working and target poses plus
   per-body diagnostics. Separate global error-reduction passes gate publication.
2. Primal/coupling stages modify working poses and propagate metadata errors.
3. Finish imports that metadata into the diagnostics' global gate, proposes all
   velocity records, reduces errors and publishes the final gate.
4. A separate kernel commits both pose and velocity arrays only for a valid batch.

Any rejected step preserves all original pose and velocity bits, even when a
failure occurs after successful prediction and primal work. Scratch is disposable.
This transaction does **not** yet cover contact histories, other material state,
world time or retry bins; those must join the eventual world transaction.

Diagnostics contain capacity per-body records `{angular residual, angular
travel, reconstructed angular speed, integer error}`, plus one private metadata
record used as the global gate. Numeric diagnostics are stage-dependent; skipped
or repeated failed steps may contain zeros. Exclude the final gate record from
per-body reductions. Capacity-sized dispatches mask inactive entries on the GPU.
Conservative storage access declarations support the pinned Sokol GL barrier
tracking across passes.

At capacity 65,537, integration owns 8,397,824 bytes, including working/target
poses, proposed velocities, diagnostics, reduction scratch and immutable aligned
parameter views. Begin submits five dispatches and finish seven, excluding the
primal stage and caller-owned arrays. The fixture's two primal iterations add
another twelve dispatches at this capacity. These counts are not kernel timing
or performance claims.

## Validation and remaining work

Thirty cases run for one, two and multiple complete resident steps (90 checks).
Two asymmetric-spin cases run 512 steps; the largest batches have 65,537 moving,
rotating bodies. The retained CPU AVBD begin/primal/finish stages provide the
paused dynamic-body oracle, with a separate prescribed-motion reference. A
vector-gravity case extends the CPU z-gravity inertial target before its solve.

Independent checks cover ballistic translation, a constant off-centre load, unit
quaternions, exact rest, world angular momentum and free-rotation energy. Position
parity allows `2e-4 + 2e-4 * abs(reference)`, quaternion component parity `3e-4`
(up to sign), and velocity parity `1e-3 + 1e-4 * abs(reference)`. Unit squared
norms must be within `2e-5`. Free momentum drift is bounded by
`1e-5 + 5e-4 * initial momentum norm`; twice-energy drift by
`1e-5 + 2e-3 * initial twice-energy`. These gates apply to the fixture conditions,
not every accepted input.

Fixed/prescribed mixtures, poisoned unused fields, count/workgroup boundaries,
scaled/sign-equivalent quaternions, vector gravity and upstream errors are covered.
Failures injected during prediction, primal factorisation and final velocity
reconstruction verify bitwise preservation of both authoritative arrays. A late
velocity failure in a 129-body batch rejects all bodies. CPU oracles and paused
GPU staging reads are outside audited execution and absent from production.

The tests supply zero or constant force blocks. They do not implement device
contact/joint Jacobians, dual updates or conflict-safe contact scheduling. Those,
persistent friction history, world adapters/transactions, general XPBD coupling,
picking/sleeping and resident render preparation remain necessary for P3.
