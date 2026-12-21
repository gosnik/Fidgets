# Resident rigid–elastic attachments

`compute/attachment_coupling.*` and `compute/rigid_elastic_step.*` implement a
two-way attachment interface between six-DOF rigid bodies and the global colored
XPBD domain. Rigid joints and contacts now participate in that same interval.
The driver also accepts the [resident surface interface](gpu-rigid-elastic-surfaces.md).
This remains a P3 domain driver; automatic surface collision generation and the
common world lifecycle are not supplied by this class.

## Physical interface

Each immutable `DeviceAttachment` identifies a rigid body slot, a deformable node
slot and an anchor in the body's local coordinates. The world owner must resolve
generation-checked handles before constructing these static slots. An attachment
requires a dynamic elastic node; the rigid endpoint may be dynamic, fixed or
kinematic. Several attachments may share a body or a node.

For rigid position `p`, orientation `q`, local anchor `r`, node position `x` and
scaled dual `u`, the constraint is `p + rotate(q,r) - x = 0`. Each interval resets
the scaled dual and chooses the same penalty calibration as the CPU world:

```
rho = sqrt(rigid_mass * node_mass) / dt²   // dynamic rigid endpoint
rho = node_mass / dt²                     // fixed/kinematic endpoint
```

The rigid proximal solve holds the nodes fixed and targets `x - u`. Each body
gathers its attachment contributions through immutable CSR adjacency. This
produces the lower triangular six-by-six Hessian and six-component gradient in
the existing seven-record `RigidPrimal` layout, including the CPU penalty's
angular geometric diagonal. The subsequent XPBD proximal solve targets the
current rigid anchor plus `u`, with stiffness `rho`. Its target constraints use
vector multipliers and static colors so shared nodes have ordered writes.
After both proximal solves, `u += rigid_anchor - node_position`.

Both domains predict once per interval. Every outer iteration solves against
those same inertial predictions; gravity and time are not advanced repeatedly.
Attachment forces are reassembled at the current orientation during every local
iteration. They are added to the selected body's joint/contact blocks under the
rigid union graph colors. Elastic nodes remain frozen throughout that rigid
proximal solve, so these unary attachment terms add no rigid–rigid graph edges.
Each body is updated once per color sweep; joint/contact dual and penalty state
persists across outer iterations. There are no floating-point atomics or CPU
force accumulators.

## Inputs, ownership and limits

The driver accepts externally owned, pairwise non-aliasing device buffers.
The original `setup(body_count, ...)` form creates empty rigid constraint families.
The `setup(RigidSolveConfig, ..., outer_iterations, joint_history)` overload
configures their capacities and optional initial joint history. Pass
`RigidElasticConstraints` to `step` for device joint edges/definitions/metadata,
prepared contact cache/metadata and the two solver settings buffers. Their
layouts are the existing `RigidSolveInput` contracts. The owner generates contact
witnesses before the interval and commits `ContactCache` through the common
physics metadata afterward; this driver stages accepted contact forces into the
working cache and commits joint history itself.

Other inputs are:

| Input | Records / layout |
| --- | --- |
| Rigid poses | `2N`: positions, then quaternions |
| Rigid velocities | `3N`: linear velocity/motion tag, angular velocity, previous linear velocity |
| Rigid properties | `N`: mass and principal inertia |
| Integration settings | Existing two-record `RigidIntegration` contract |
| Primal settings | Existing one-record `RigidPrimal` contract |
| Rigid metadata | `{count, valid_count, sticky_errors, preserved_word}` |
| Elastic positions/velocities/settings/metadata | Existing `ElasticSolve` contract |
| Interface settings | One FP32 record `{dt, maximum_residual, 0, 0}` |

All four timestep values must match exactly. The driver applies the elastic
settings' exponential damping to both domains' dynamic velocities. Kinematic
velocities remain prescribed. Counts must match the constructed topology; inputs
and settings must remain stable for the whole submitted interval.

Limits are 131,072 rigid bodies, 131,072 nodes and 65,536 attachments. Elastic
edges, tetrahedra and attachment target slots share the domain's 262,144 total
constraint and 256 total color limits. Local and outer iteration budgets are
each between one and 256. Topology validation, adjacency/color construction and
all allocations occur at setup. There is no mutable CPU simulation-state mirror.

The interface stores two trial records per attachment (dual/penalty and the
previous node position), one accepted dual/penalty record per attachment, resident
target values, force blocks and diagnostics. The driver additionally owns rigid
trial state and the integration/primal/elastic workspaces. `resident_bytes()`
includes owned GPU buffers and excludes caller-owned authoritative inputs.

## Pass order and acceptance

1. Copy rigid authoritative state into device trial buffers; validate timestep
   consistency. Begin rigid and elastic prediction once.
2. Merge both domains' errors and initialize the attachment penalty/dual.
3. For each outer iteration, assemble rigid attachment forces and run the joint,
   contact and attachment contributions through one colored rigid primal solve
   for the configured local budget. Generate resident XPBD targets,
   solve elasticity from its original prediction and update interface duals.
4. Prepare elastic velocities. Merge errors and check interface residuals.
5. Prepare rigid velocities without publishing state. Merge errors again, including
   failures discovered during rigid velocity reconstruction.
6. Commit elastic state/history, attachment history, rigid state, joint history
   and staged contact forces through the same merged acceptance gate. The owner
   then commits the persistent contact cache through that gate.

Every dependency crossing workgroups is a separate dispatch. Force accumulation
uses one writer per rigid body; target projection uses one writer per node per
color. Residual maxima use integer atomics on nonnegative FP32 bit patterns.
All kernels fit eight storage bindings. Submission uses static capacity bounds;
runtime counts/errors are evaluated on the device. No method allocates GPU
buffers, uploads state/uniforms, maps/readbacks buffers, waits on the queue or
calls `sg_commit()` during the interval.

Diagnostics are `{max_anchor_gap_bits, max_node_update_bits, outer_count, 0}`.
The two distances are measured after the last completed outer iteration. A
positive maximum residual rejects an interval when either distance exceeds that
limit; zero disables residual rejection. Error bit 2,097,152 denotes this failure.
Other domain error bits are preserved and propagated to both metadata records.
Failed state and accepted multiplier histories remain bit-exact. The last computed
diagnostics remain available while subsequent steps are held; an interval rejected
before solving has no new residual measurement.

The standalone attachment API rejects duplicate begin, dual without targets,
replacement targets without a dual update, assembly during an elastic update,
finish without an outer update, and commit before finish. Repeated finish is
allowed to merge a late domain failure. After finish, force/target mutation is
rejected. After commit, another begin is required.

The world owner still controls the accepted clock, render interpolation history,
lifecycle and reset/recovery. This driver does not advance that clock itself.
Errors are sticky; GPU timestep retries and convergence masks that skip later
outer iterations are not implemented here. It currently executes the full
configured outer budget when attachments or surface slots exist. With neither it performs
one outer pass, matching the CPU world's disconnected-domain behavior without
repeating rigid dual updates. A configuration with residual rejection disabled is
not a claim that all mass/stiffness combinations converge in that budget.

## Verification

`FIDGETS_COMPUTE_ONLY=coupled` selects 40 cases in three modes (120 checks) in the
native or browser compute harness. The reference is the actual CPU `PhysicsWorld`
using the same topology color order and a fixed outer iteration budget. The CPU
API's optional `set_coupling_iterations(iterations, 0)` disables early exit for
this comparison; its normal one-micrometre stopping policy remains the default.
Comparisons use explicit numerical tolerances rather than bitwise equality. The
15 added surface cases use the CPU staged solvers with supplied witnesses, as
described in the surface-interface document; the original 25 cases retain their
CPU-world reference.

Coverage includes free evolution, unequal-mass impulse transfer, rotated/off-center
attachments, fixed and moving supports, a suspended load, a 129-node connected
elastic chain, 129 separate rigid–node pairs, and two bodies attached to one node.
Analytic checks independently require linear momentum conservation and the
shared post-impulse velocity. A separate force probe compares all Hessian and
gradient lanes with the CPU `AttachmentPenalty` at nonzero offsets/rotations.

Fault cases include mismatched timesteps, fixed attached nodes, invalid rigid
orientation, residual rejection, late rigid/elastic speed failures and injected
errors after two accepted steps. GPU snapshots verify unchanged poses, velocities
and both nonzero histories. Readbacks are explicit paused test operations outside
the audited execution. Browser auditing also requires zero allocations, uploads,
maps, readbacks and queue waits within each fixture's execution.

Additional fixtures combine elastic support with joints, rigid contact and both
families together. The largest has 195 bodies, 130 nodes, 65 joints and 65 contacts
in one interval. Histories are compared with the CPU joint/manifold equations;
a late elastic failure must preserve accepted joint/contact histories too.
These fixtures supply contact witnesses explicitly. They do not establish full
collision refresh, contact-cache lifecycle or a playable mixed-world benchmark.

Deformable contact/self-collision, picking, sleeping, retries, lifecycle and scene
integration remain required by the full plan.

Before joint/contact integration, the 54 attachment-only checks passed on NVIDIA
RTX 5080/OpenGL, Mesa llvmpipe software OpenGL
and WebGPU. The WebGPU run audited 1,393,621 dispatches with zero runtime
allocations, state/uniform uploads, maps, readbacks and queue waits. All fourteen
Release CPU tests passed. Generated shader headers reproduced for GLSL, HLSL,
Metal and WGSL; native Metal/D3D11 runtime remains unverified. Reports are retained
under `build/validation/gpu-rigid-elastic-attachments/`.

After joint/contact integration, all 75 checks passed on the same three backends.
The coupled WebGPU audit recorded 7,083,637 dispatches with zero runtime buffer
allocations, uploads, maps, readbacks or waits. An additional 228 rigid-solve,
integration and authored-world regression checks passed on NVIDIA and WebGPU.
All fourteen Release CPU tests passed. Current reports and source fingerprints
are under `build/validation/gpu-coupled-constraints/`.

The driver also supports [deferred preparation and publication](gpu-rigid-elastic-transaction.md)
and optional external node forces/stability bounds. `step` remains the immediate
prepare/commit convenience path; mixed-world owners can delay commit until all
participating solvers and contact producers have passed their shared gate.
