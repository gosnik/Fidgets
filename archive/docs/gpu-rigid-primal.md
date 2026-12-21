# Resident rigid AVBD primal stage

`compute/rigid_primal.*` implements one six-degree-of-freedom AVBD primal
iteration. It combines inertial terms with supplied force Hessians/gradients,
solves translation and rotation together, and commits poses only when the entire
batch passes numeric checks. This is a building block for P3, not a complete GPU
AVBD world. Gyroscopic prediction, force assembly, joints, dual/penalty/friction
history, velocities and world scheduling remain separate work.

## Storage and ownership

`setup(capacity)` requires compute, eight storage bindings and capacity between
1 and 131,072. All inputs are distinct retained `Storage` allocations, with exact
sizes checked before submission; none may alias internal workspace.

| Input | Records | Meaning |
| --- | --- | --- |
| `current` | 2 × capacity | Positions xyz followed by quaternions xyzw; position w is opaque |
| `target` | 2 × capacity | Inertial target positions and orientations in the same layout |
| `properties` | capacity | FP32 mass and three principal moments of inertia |
| `forces` | 7 × capacity | SoA packed symmetric 6×6 Hessian and six gradient components |
| `step` | 1 | FP32 dt, maximum linear correction, maximum angular correction, residual tolerance |
| `metadata` | 1 | Integer active body count, output count, sticky errors, preserved word |

For force scalar `e`, the record is `(e / 4) * capacity + body` and the lane is
`e % 4`. Scalars 0–20 are the lower triangle in row-major order: H00, H10,
H11, H20, H21, H22, …, H55. Scalars 21–26 are the gradient, linear xyz then angular
xyz; scalar 27 is ignored. Angular Hessian/gradient coordinates are world space.
The caller supplies a fresh, consistent force linearisation for each physical
iteration. Repeating this API does not assemble forces or advance their history.

Zero mass, including negative zero, preserves the exact pose and ignores that
body's target, inertia and forces. The world adapter must distinguish fixed and
prescribed motion and update kinematic poses at its own integration stage.
Inactive padding is preserved. Dynamic quaternion inputs are normalised for
computation using a scaled norm. A zero angular correction preserves the input
quaternion bits; a nonzero correction writes a normalised quaternion.

## Solve and acceptance

For target orientation R, the stage adds `mass / dt²` to the translational
diagonal and `R diag(principal inertia) Rᵀ / dt²` to the angular block. The
inertial gradient uses current-minus-target translation and the shortest
quaternion rotation error. Identical and sign-equivalent orientations have an
explicit zero-error branch. The external force block can couple all six axes.

With `D = diag(sqrt(Hii))`, solve `N y = b`, where `N = D⁻¹ H D⁻¹` and
`b = -D⁻¹ g`, using Cholesky. Then the correction is `D⁻¹ y`. This equilibration
controls numerical scale without adding diagonal damping. Nonpositive diagonals,
inadmissible correlation entries and normalised pivots below 2⁻²⁰ reject the
block. The residual is `||N y - b||∞ / max(1, ||b||∞)`, so the tolerance bounds a
normalised residual, not a condition-number-independent pose error.

The angular correction uses the same Cayley quaternion update as the CPU AVBD
stage: normalise `q + 0.5 * quat(deltaAngle, 0) * q`. Correction norms must fit
the caller's budgets; exceeding them rejects rather than clamps the correction.

Raw-bit input checks and bounded arithmetic use these admission ranges:

| Quantity | Accepted range |
| --- | --- |
| Dynamic mass and each principal inertia | 2⁻²⁰ … 2²⁰ |
| Input position components | Absolute value ≤ 2³⁰ |
| Supplied Hessian/gradient components | Absolute value ≤ 2⁶⁰ |
| Quaternion | Finite; largest absolute component ≥ minimum normal FP32 |
| dt | 2⁻²⁰ … 1 |
| Linear correction budget | 2⁻³⁰ … 2²⁰ |
| Angular correction budget | 2⁻³⁰ … 1 |
| Relative residual tolerance | 2⁻⁴⁰ … 0.01 |
| Assembled positive diagonal | 2⁻⁵⁰ … 2⁶⁴ |
| Scaled RHS and triangular solution components | Absolute value ≤ 2⁴⁰ |

These are kernel admission limits, not validated full-world operating ranges.
Near the position bound, an accepted addition may produce an output outside the
next call's input range; the world scheduler must respect its spatial policy.
Global step/count validation also runs for empty and entirely fixed batches.

Errors are sticky OR flags: 1 for count overflow, 8192 for invalid state/ranges,
16384 for an unusable SPD factorisation, 32768 for excessive correction and
65536 for excessive residual. Existing upstream flags propagate unchanged.
`diagnostics()` supplies one record per body: FP32 residual, linear norm, angular
norm, then integer error. Numeric fields are meaningful only after the block
reaches the solve; skipped or repeated failed batches may contain zeros.

## Pass order and residency

1. **Propose:** read all inputs, write temporary poses and per-body diagnostics.
2. **Reduce:** OR diagnostic errors through separate 128-lane hierarchy passes.
3. **Publish:** OR the root error into metadata and publish active count or zero.
4. **Commit:** copy proposed poses to `current` only if the global error is zero.

Any failure preserves every authoritative pose bit across the batch, including
bodies processed before a late failure. This is a primal-batch transaction; it
does not implement whole-timestep rollback or device retry scheduling.

The pinned Sokol backend receives separate dispatches and conservative read/write
storage declarations so its GL resource barriers cover inter-pass hazards.
Dispatches mask inactive capacity on the device. Capacity comes from the exact
pose allocation size; reduction parameters are retained, 256-byte-aligned storage
views. `solve()` makes no allocations, uploads, uniform updates, readbacks, waits
or frame commit. At capacity 65,537, workspace is 3,154,848 bytes and one solve
submits six dispatches, excluding caller state and force storage.

## Fixtures and remaining integration

`rigid_primal_fixture.hpp` constructs 43 cases, each run once, twice, and with a
device producer between solves (129 checks). The retained CPU
`AvbdStages::primal()` is the paused reference; it receives the same force blocks
before GPU execution. Dense positive-definite blocks exercise translation/angular
coupling. Cases include 127/128/129, 16,385 and 65,537 bodies, inactive poisoned
padding, fixed bodies, quaternion scales/signs, range boundaries, an indefinite
block, a small pivot, tight residual rejection and late whole-batch failure.

Accepted positions match the CPU within `1e-5 + 5e-6 * abs(reference)` and
quaternion components within `3e-5`, allowing equivalent quaternion signs. Updated
unit norms are checked within `2e-5`. Fixed/inactive state and failed batches are
checked bitwise. Native tests also check exact rest orientation preservation.

A device producer applies force (0, 0, −10) at a (0.3, 0, 0) arm on a unit-mass
body, giving positive y torque. Its solved pose flows directly into bounds,
broadphase and narrowphase, producing a sphere/box contact with separation −0.1.
This demonstrates resident load → pose → contact dataflow; it does not yet solve
the generated collision reaction. Debug CPU oracles and staging reads are outside
the audited interval and absent from production code.

The generic GPU world still needs prediction/velocity stages, device force and
Jacobian assembly, persistent history, conflict-safe iteration scheduling,
global XPBD coupling, failure recovery, picking/sleeping and render integration.
