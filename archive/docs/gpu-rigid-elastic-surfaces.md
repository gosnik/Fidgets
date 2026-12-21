# Resident rigid–elastic surface interface

`compute/surface_coupling.*` connects supplied contact patches to the rigid AVBD
and general elastic XPBD solvers. `RigidElasticStep` combines this interface with
attachments, rigid joints and rigid contacts in one accepted interval. This is
the two-way surface operator; automatic contact generation, feature matching,
surface CCD and self-contact are still separate work.

## Patch and state ownership

The static topology overload of `setup` accepts a vector of `DeviceSurfaceContact` slots.
Each slot identifies one rigid body and three distinct elastic node indices.
The owner resolves handles and builds that immutable topology at a scene upload
boundary. Rigid force assembly uses a per-body CSR gather; elastic projection
colors the union of configured triangle slots, including shared fixed nodes.
Activating a subset does not change these indices or require host work.

Pass a resident patch buffer as the third `step` argument. It has three records
per configured slot:

| Record | Layout |
| --- | --- |
| 0 | FP32 barycentric weights.xyz, friction coefficient |
| 1 | FP32 unit normal.xyz, analytic sphere radius |
| 2 | FP32 local material point.xyz, UINT active (0 or 1) |

The normal points from the elastic surface toward the rigid object. Radius zero
selects a body material point, suitable for box patches; a positive radius
selects an analytic sphere normal gap. The local point still determines the
tangential lever arm for a sphere. Geometry generation must supply the matching
local material point, normal and barycentric witness.

`begin` reads initial authoritative poses/nodes and snapshots each patch on GPU.
Assembly, target construction and dual updates read trial iterates. This keeps
the material displacement reference fixed across all outer iterations. The
source buffer can change on GPU between intervals; no live payload passes
through the CPU. Inactive slots ignore stale payloads. Both-fixed patches are
inactive internally. Invalid active payloads, masses, poses or arithmetic set a
common error and prevent state/history publication.

## Dynamic GPU slots

Pass an empty static slot vector and a positive `DynamicSurfacePoolConfig` as
`RigidElasticStep::setup`'s final argument. Its fields are contact capacity,
maximum elastic colors, coloring rounds, incidence visits and contacts per rigid
body. `step` then requires a fourth argument, `DynamicSurfaceSlots`, in addition
to the same three-record patch buffer:

| Buffer | Capacity/layout |
| --- | --- |
| `definitions` | One `{body, node A, node B, node C}` record per pool slot |
| `metadata` | `{body count, active slot count, sticky error bits, node count}` |

The body/node counts must match this driver. The active contact prefix can grow,
shrink or change body/node indices entirely on device between intervals. Inactive
slots outside the prefix and slots with patch activation zero ignore poisoned
indices/payloads. Active triples require distinct in-range nodes and an in-range
body. Static and dynamic topology are separate setup modes; fixed authored slots
can be supplied as entries in the dynamic pool alongside generated contacts.

`SurfaceCoupling::begin` freezes slot indices, patch values and the active count.
It sorts `{body, original slot}` keys, then builds complete per-body adjacency
ranges with bounded binary searches. Slot order is preserved for targets and
history. The graph uses `body_count + contact_capacity` records, without a dense
body-by-face table. Excessive contacts on any body invalidate the whole batch.
`slot_diagnostics()` contains `{input slots, maximum body valence, error, capacity}`.

The stage also emits elastic node triples and metadata on GPU. The shared driver
passes them to the dynamic [elastic consumer](gpu-elastic-solve.md), which builds
its [incidence coloring](gpu-incidence-schedule.md) once per interval and reuses it
through the outer solve. Fixed nodes create no writable conflicts. The body and
elastic schedules, source validation errors and subsequent velocity failures
all feed the existing common state/history gate. No CPU count or color query is
part of submission. Source metadata errors are sampled again throughout the
interval; source index/count/payload changes take effect at the next `begin`.
Allocations must remain identical throughout an interval.

Dynamic storage adds patch/topology snapshots, keys, sorting scratch and bounded
metadata alongside the linear adjacency and incidence workspaces. All are retained
at setup and counted by `resident_bytes()`. This path keeps the same cold-started
surface multipliers; pool indices are not persistent geometric contact identities.

## Two-way solve

For weights `w`, surface inverse masses `inv_mass`, rigid mass `M` and step `dt`:

```
surface_inverse_mass = sum(inv_mass[i] * w[i]²)
surface_mass = 1 / surface_inverse_mass
rho = sqrt(surface_mass * M) / dt²
```

When only one side is dynamic, its effective mass determines `rho`. The scaled
normal and tangent duals start at zero each interval, matching the CPU operator
without warmstarting. Accepted history is retained for transaction validation;
it is not yet a persistent feature-matched warmstart cache.

During each local rigid iteration, a body gathers the surface quadratic's lower
triangular 6×6 Hessian and six-component gradient. Material-point normal contact
includes its rotational Jacobian; analytic sphere normal contact has no normal
torque. Both forms use the material-point lever arm for friction. The tangent
Hessian is the same positive-semidefinite majorizer used by the CPU force.

The driver adds surface and attachment blocks on GPU before the rigid solver
adds its own joint/contact terms. Nodes remain fixed during the rigid proximal
solve, so this interface adds no direct rigid–rigid graph edge. Once the rigid
iterate is ready, the surface stage produces the four-record barycentric targets
consumed by `ElasticSolve`. The plane includes the scaled normal dual; the
tangent target includes relative material displacement and the tangent dual.
Its XPBD friction radius is `mu * (-normal_dual) * rho * dt²`.

After elastic projection, the normal dual updates to `min(0, dual + gap)` and
the tangent dual projects onto the Coulomb disk with radius `mu * (-dual)`.
Each domain predicts once, and every outer iteration refines those same
predictions. Rigid internal joint/contact multipliers persist across outer
iterations. These surface updates do not repeat time integration.

## Transaction and limits

The common interface settings remain `{dt, maximum_residual, 0, 0}`. Surface
diagnostics contain the maximum complementarity/tangent-dual residual, maximum
interpolated-point update, completed outer count and zero. A positive residual
limit rejects the whole interval; zero disables that rejection check. Held
intervals preserve the last measured rejection residual.

Elastic and rigid velocities are prepared before either domain publishes.
Both interface stages merge errors again after rigid velocity preparation.
Positions, velocities, elastic history, attachment history, surface history and
rigid histories share the final acceptance gate. The owner still commits its
external contact cache and accepted clock through that gate.

Each surface slot uses eight working records, four elastic-target records, two
accepted-history records, one topology record and one adjacency entry. History
stores `{normal_dual, tangent_dual.xyz}` followed by `{rho, dt², UINT active, 0}`.
There are seven gathered force records per body. The driver additionally owns a
seven-record-per-body combined interface force buffer when surfaces are present.
All buffers are allocated at setup; `resident_bytes()` includes them.

Limits are 65,536 surface slots and 131,072 bodies/nodes, subject to the elastic
solver's combined constraint/color budgets. Local and outer budgets remain
1–256. Every kernel fits eight storage bindings; reductions use integer atomics
for diagnostics and one writer per body for physical force blocks. No interval
method allocates, uploads state/uniforms, maps, reads back, waits on the queue or
submits a frame. The driver executes its full outer budget when either interface
is configured. Device convergence masks and retry scheduling remain open.

## Verification scope

The coupled fixture contains 87 cases in three modes, with cases 25–39 exercising
static surface slots, cases 40–75 exercising the dynamic path and cases 76–86
adding owner mapping. They use actual CPU `SurfaceContactPenalty`, `AvbdStages` and
`DeformableDomain` operations with explicit matching contact witnesses. This
isolates the interface equations from independent broadphase witness choices.
The older 25 cases continue to compare against `PhysicsWorld`.

Coverage includes sphere/material-point contact, fixed and dynamic participants,
friction, off-centre torque, separation, inactive poisoned payloads, 129 patches
across workgroups, attachments sharing a contacted surface, two bodies sharing a
triangle, and multiple patches gathered by one body. State and all surface dual/
penalty components are compared with the CPU reference. Independent checks cover
linear momentum, nonzero off-centre torque, unilateral/Coulomb bounds, residual
rejection and bit-exact rollback of every accepted history after a late fault.

This does not yet provide automatic surface contacts in the authored GPU world
or its playable scenes. It does not establish warmstart cache behavior, kinematic friction parity, production convergence
budgets, mobile performance or native Metal/D3D11 execution.
The separate [resident geometry stage](gpu-surface-narrowphase.md) now produces
compact sphere/box–triangle witnesses and sample indices directly from GPU
broadphase pairs. Both coupling consumers now support a resident dynamic pool.
The [device owner adapter](gpu-surface-contact-slots.md) now maps raw sample
identities and proxy materials into driver slots. A complete generated-geometry
chain and authored GPU collision scene integration remain to be validated.

The 120 checks passed on native NVIDIA OpenGL and WebGPU. All 45 new surface
checks also passed on Mesa llvmpipe. WebGPU audited
20,267,265 dispatches with zero runtime allocations, state/uniform uploads,
mappings, readbacks or waits. The fixed 64-outer-iteration surface fixtures are
numerical checks, not production throughput budgets. Reports and source
fingerprints are retained in `build/validation/gpu-rigid-elastic-surfaces/`.

Run from the repository root:

```sh
FIDGETS_COMPUTE_ONLY=coupled fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=coupled \
  FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright \
  node fidgets/tests/compute_browser.cjs \
  http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

Set `FIDGETS_COUPLED_FIRST_CASE=40` to run the 141 dynamic/owner checks (108 direct-slot checks and 33 owner checks). They cover
GPU prefix growth/shrinking (including zero), remapped body/triangle indices,
shared triangles, 129 active/inactive slots, source and body-budget failures,
elastic color/round/visit exhaustion, and exact rollback after two accepted
intervals. Mixed cases include surface friction, joints, rigid contacts and an
attached elastic support in one driver. CPU projection order comes from an
independent priority-color oracle; checks inspect actual GPU adjacency ownership,
frozen elastic triples and maximum body valence. WebGPU asserts one rigid slot
snapshot/build and one elastic snapshot/schedule per interval, despite repeated
outer solves. Numerical test iteration budgets do not establish production speed.

Current evidence is retained in
`build/validation/gpu-dynamic-rigid-elastic-surfaces/`: 261 unique native coupled
checks, 141 dynamic/owner checks on WebGPU and Mesa, 16 Release CPU checks and
three reproduced shader headers. WebGPU unique coverage audited 44,086,036
dispatches with zero runtime allocation, state/uniform upload, mapping, readback
or wait. The refined six mixed checks have a separate targeted rerun. See the
artifact README for exact run coverage and remaining integration limits.
