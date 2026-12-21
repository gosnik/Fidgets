# MPM device state layout

The setup/diagnostic codec in `compute/mpm_packing.*` defines a graphics-independent
16-byte storage record shared with the existing GPU primitives. It does not run
material simulation on the GPU; the shared GPU world still rejects MPM scenes.

Each particle occupies nine consecutive records (144 bytes), all containing
FP32 bit patterns:

| Record | xyz | w |
| --- | --- | --- |
| 0 | Position | Explicit mass |
| 1 | Velocity | Rest volume |
| 2–4 | APIC affine matrix rows | Zero |
| 5–7 | Strain matrix rows | Zero |
| 8 | Volume ratio, shear modulus, Lamé lambda | Relaxation rate |

The grid description occupies two records: origin.xyz/spacing as FP32, followed
by unsigned nx/ny/nz/particle count. No struct pointers, implicit matrix padding,
graphics handles or native object IDs enter this layout. Matrix rows are explicit;
GLSL/WGSL matrix constructors must transpose row data when constructing their
column-based matrix representation.

Both directions validate against MpmDomain's current grid, stencil, capacity,
finite-state, material and positive-definite strain rules. Decode additionally
checks exact record count and zero matrix padding. The maximum particle count is
65,536, so one full particle-state buffer occupies at most 9 MiB. Proposal and
rollback state require separate storage; transfer/sort/reduction scratch is extra
and must be measured before establishing a practical GPU scene budget.

Tests check exact field-bit round trips including signed zero, non-diagonal
matrix ordering, unequal masses/materials, identical CPU continuation after a
round trip, empty state, and malformed count/dimensions/padding/mass/material.
Packing and decoding are setup/readback diagnostic operations only. Future normal
simulation must use resident buffers directly, including contribution generation,
sorting, segmented reduction, grid contact, constitutive update and commit.

## Resident particle-to-grid proposal

`MpmTransfer` now generates 27 indexed contributions per active particle, radix
sorts by dense-grid node and uses the existing segmented FP32 reduction. Each
contribution and grid result is momentum.xyz/mass. Stable particle/stencil input
order provides deterministic equal-key ordering; parallel reduction need not be
bit-identical to the serial CPU sum. Matrix rows are transposed when loaded by
the shader, and the APIC term includes the same elastic stress impulse as the
CPU reference.

The stage allocates all workspace at setup. `scatter` submits gate, contribution,
grid-clear, sort/reduction and grid-gather passes without host count feedback.
It leaves authoritative particles untouched. Its metadata contains contribution
count, segment count, sticky errors and the caller's opaque word. Results are
invalid when errors are nonzero; partial grid output must not be committed.
Error bits 16777216 and 33554432 distinguish invalid material state and material
timestep rejection. Grid/contact/update/G2P and common-world commit are not yet
implemented for this module.

The current sort capacity limits a transfer workspace to 38,836 particles
(`floor(2^20 / 27)`), below the codec's 65,536-particle representational limit.
Setup explicitly rejects larger workspaces. Measured transfer scratch for 129
particles and 4096 grid nodes is 747,984 bytes, excluding caller-owned inputs.

Native GPU tests cover empty input, two and 129 unequal-mass particles with affine
motion and strain, invalid mass, excessive timestep, incomplete stencil and an
upstream error. They compare every grid component to the independent CPU domain,
check mass/momentum balance and unchanged particle bytes. Run with the window
policy helper:

```sh
python3 fidgets/tools/run_test.py -- fidgets/build/native/fidgets_mpm_compute_tests
```

The initial seven cases passed on WebGPU too. The audited double-transfer calls
submitted 570 dispatches with zero allocated buffers, uploaded bytes, copies,
maps or waits. Sokol issued one zero-byte writeBuffer call per fixture; the audit
records those separately and still rejects every nonempty upload. Readback and
CPU comparisons occur only after the audit ends. Run the browser fixture with:

```sh
FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright node fidgets/tests/mpm_compute_browser.cjs http://127.0.0.1:8095/webgpu/fidgets_mpm_compute_tests.html /opt/google/chrome/chrome
```

The suite has been expanded to 13 cases with exact error-bit expectations,
nonsymmetric/indefinite strain, nonfinite velocity, count overflow, bad grid
dimensions and non-diagonal positive-definite strain. All 13 native cases and
all three builds passed. All 13 WebGPU cases passed too, auditing 726 dispatches
with zero allocated buffers, uploaded bytes, copies, maps or waits. Evidence is
under `build/validation/gpu-mpm-transfer/`. This establishes
the transfer stage, not GPU material simulation or P5 completion.

## Grid velocity proposal

`MpmTransfer::update_grid` now computes `momentum/mass + acceleration*dt +
impulse/mass` into a separate resident velocity.xyz/mass buffer. Settings carry
dt/acceleration.xyz; an explicit dense impulse.xyz/zero array allows future contact
adapters to provide momentum exchange. Damping is deferred to particle finish to
match the CPU world. Repeated update calls recompute the proposal rather than
applying acceleration or impulses twice. The settings allocation must match the
preceding scatter call, and impulse inputs cannot alias workspace storage.

Empty nodes produce zero velocity. Nonzero impulses on empty nodes, invalid
mass/settings/impulses, nonzero reserved bits and nonfinite response set the sticky
MPM error flag. This pass only writes proposals: earlier errors remain sticky,
and any error invalidates the complete result even if some node outputs are
finite. It does not modify source grid momentum or particle state.

The native suite now has 16 passing cases, including CPU velocity comparisons
under vector acceleration, an explicit occupied-node impulse, and invalid empty
or nonfinite impulses. Each case performs two transfers and two velocity updates
without host observation between them. The extra velocity buffer adds 16 bytes
per grid node; the 129-particle/4096-node workspace is now 813,520 bytes excluding
caller inputs. All 16 WebGPU cases passed, auditing 836 dispatches with zero
allocated buffers, uploaded bytes, copies, maps or waits. Particle
reconstruction, material update, coupled contacts and common commit remain open.

## Particle reconstruction and material proposal

`reconstruct` gathers velocity and APIC affine motion from the 27-node stencil,
advects volume by `det(I + dt*C)`, updates strain by `A*B*A^T`, relaxes strain
toward isotropic volume strain, and applies finish damping to velocity and affine
motion. Positions are advected before damping, matching the CPU world. Matrix
rows are stored explicitly. A short series evaluates `1-exp(-x)` near zero to
avoid cancellation where the shader languages lack `expm1`.

All nine particle records are written to private proposal storage. The source
particle, grid and settings allocations must match the preceding transfer/update
stages. Each invocation emits its own diagnostic, and a following pass combines
errors into the shared stage metadata. No particle commit occurs here. Negative
damping, nonfinite state, inverted or invalid volume/strain, excessive cell travel
and an incomplete proposed stencil invalidate the whole proposal.

All 19 native GPU and WebGPU cases passed, including CPU comparisons of every
proposed field, non-diagonal strain, explicit impulses, late stencil/travel
failure and unchanged authoritative particle bytes. WebGPU audited 958 dispatches
with zero allocations, uploaded bytes, copies, maps or waits. All three builds
passed. Evidence is under `build/validation/gpu-mpm-transfer/reconstruct-*.log`.
These are staged, single-interval material proposals. GPU commit/retry, sustained
simulation, rigid/material contacts and shared-world integration remain open.

## Explicit gated commit

`commit(points, world_gate)` publishes active particle records only when both the
stage metadata and the externally owned common gate have zero error bits. Both
checks run on the GPU. The caller must merge all participants' errors before
issuing any domain commit; this module does not itself coordinate a mixed world.
Inactive particle records are preserved. Committing consumes the host-side stage
sequence, so duplicate commits or reconstruction without a fresh transfer/update
are rejected without querying GPU state.

The suite now has 23 passing native GPU and WebGPU cases. New cases prove exact
proposal publication for 129 particles, unchanged particles after a late failure
despite an earlier valid proposal, common-gate rejection of a locally valid
proposal, and clean-control parity after a rejected common-gate attempt is rerun.
The browser audit recorded 1,487 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits. All three builds passed. Logs are under
`build/validation/gpu-mpm-transfer/commit-*.log`.

This supplies a complete isolated MPM interval's proposal/commit stages. Sustained
simulation, accepted-clock tracking, shared retries, rigid contact and integration
into the resident mixed-material world remain required by P5/P6.

## Common error propagation

`merge_errors(world_gate)` atomically ORs MPM diagnostic bits into the external
common gate on the GPU. It preserves existing errors and the gate's count,
auxiliary count and opaque word. Call it after reconstruction, and merge every
participant's diagnostics before issuing any participant commit. Resetting the
gate or restoring a rejected interval remains the scheduler's responsibility.
The API rejects invalid stage order and gate aliases with interval/workspace
storage; it does not query device state.

All 25 native GPU and WebGPU cases passed. The new failure fixture combines an
existing common error with a late MPM travel failure, merges twice, and verifies
that the common flags accumulate, other metadata remains intact and particles
remain unchanged. A valid merge/commit control passes too. WebGPU audited 1,553
dispatches with zero runtime allocations, uploaded bytes, copies, maps or waits.
This is the propagation primitive required by shared transactions; integration
with the resident world's actual participants is still pending.

## Repeated resident intervals

Cases 25/26 advance uniform, stress-free translation through 1,000 intervals
with two unequal-mass particles and 128 intervals with 129 particles. dt is
0.001 seconds, velocity is (0.1, 0.02, -0.01), and acceleration/damping are zero.
Every interval reconstructs, merges errors into the same persistent common gate,
and commits. The common gate is never reset during either run, so the final zero
error assertion proves no interval rejection was hidden by a later stage reset.

Final checks preserve explicit mass/rest-volume bits, bound analytic position and
velocity error to 0.001, require volume ratio in (0.95, 1.05), and check total
momentum. The short fixtures retain all original field-by-field CPU comparisons.
These translation runs test resident state continuation across changing stencils;
they do not establish stressed-material endurance, contact stability or shared
world clocks/retries.

All 27 native GPU and WebGPU cases passed. WebGPU audited 46,913 dispatches with
zero runtime allocations, uploaded bytes, copies, maps or waits, including the
whole repeated-interval loops. All three builds passed. Evidence is under
`build/validation/gpu-mpm-transfer/sustained-*.log`.
