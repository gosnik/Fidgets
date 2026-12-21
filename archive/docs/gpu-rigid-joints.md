# Resident colored rigid AVBD joints

`compute/rigid_joints.*` gathers joint forces into coupled six-DOF blocks,
selects bodies by device graph color, updates AVBD multipliers and penalties,
and stages generation-checked joint history until rigid integration accepts the
interval. It implements the retained reference's ball-socket linear constraint
and optional zero-relative-orientation angular lock, with finite or hard channels.
It also implements finite-stiffness distance springs using the retained
`Spring::updatePrimal` equations. The [combined rigid driver](gpu-rigid-solve.md) adds contact/friction contributions
under the same graph and integration interval. Generic hinges, gear ratios,
motors and limits remain unfinished. [Authored GPU worlds](gpu-rigid-world.md)
pack both joints and distance springs into this shared constraint graph.

## Storage contract

Creation requires compute, eight storage bindings, 1–131,072 body slots,
1–65,536 joint slots and 1–64 colors. Buffers are retained across intervals.
`setup(config, history)` optionally imports a checkpoint at an explicit creation
boundary; without it, all history starts cold. `begin`, `assemble`, `dual` and
`commit` allocate/upload nothing and never read device counts on the host.

Let N and E denote allocated body and joint capacity. Records are 16-byte
four-word values; numeric fields below are FP32 bits unless marked integer.

| Input | Records | Layout |
| --- | --- | --- |
| Poses | 2N | Position xyz plus opaque w, followed by quaternion xyzw |
| Original properties | N | Mass and principal inertia xyz |
| Edges | E | Integer body A, body B, nonzero generation, opaque word |
| Joint definitions | 3E | Local anchor A xyz / linear stiffness; local anchor B xyz / angular stiffness; torque arm / fracture threshold / integer kind 0 / reserved |
| Spring definitions | 3E | Local anchor A xyz / stiffness; local anchor B xyz / rest length; reserved / reserved / integer kind 1 / reserved |
| Solver settings | 1 | Alpha, linear penalty growth, angular penalty growth, gamma |
| Graph outputs | N + 2N + 2E | Colors, ranges and directed adjacency from `ConstraintSchedule` |
| Graph diagnostics | 1 | Schedule's input edge count, writable count, rounds and error |
| Graph metadata | 1 | Active bodies, output color count, error, opaque word |
| Physics metadata | 1 | Active bodies, output body count, sticky error, opaque word |

Graph and physics metadata are separate allocations: their output counts have
different meanings. The graph must have been built from these exact edges and
writable flags. Topology, schedule, settings and borrowed buffers stay valid and
unchanged through `commit`. The API checks sizes, aliases, color bounds and the
matching physics metadata handle. Changes to endpoints, anchors or material law
require a new generation and a new schedule as appropriate. Fixed world anchors
use explicit fixed bodies; there is no null endpoint sentinel.

Committed history is five consecutive records per joint:

1. Integer generation, body A, body B, broken flag (0 or 1).
2. Linear multiplier xyz, zero padding.
3. Angular multiplier xyz, zero padding.
4. Linear penalty xyz, zero padding.
5. Angular penalty xyz, zero padding.

A generation or endpoint mismatch starts cold, including when the old slot is
broken or contains invalid old numerical data. Matched history is validated.
Broken joints retain zero force and history until explicitly replaced. Inactive
slots retain their original words.

Distance springs have no multiplier, penalty or broken state. Their accepted
history contains the generation/endpoints and zeros; old numerical history is
not consumed. Spring stiffness is finite in [0, 1e10] (scene authoring requires
strictly positive stiffness), with resolved rest length in [0, 2^20]. Scene rest
length -1 is resolved once from the rotated initial anchors during world setup.
Unknown kinds, negative/nonfinite rest lengths and infinite spring stiffness
reject with 8192. Spring anchors obey the same bounds as joint anchors.

The working buffer has 16 header records and ten records per joint: endpoint/
generation/broken data, three definition records, starting linear and angular
constraints, then four multiplier/penalty records. A compact N-record adjacency
descriptor keeps assembly within eight storage bindings. Force output uses the
[primal stage's seven-record-per-body SoA layout](gpu-rigid-primal.md).

## Interval and pass ordering

Build/cache the matching graph, then submit this bounded schedule:

```cpp
joints.begin(poses, edges, definitions, settings, graph,
             schedule.diagnostics(), graph_metadata, physics_metadata);
integration.begin(poses, velocities, properties, integration_settings, physics_metadata);
for (unsigned iteration = 0; iteration < iteration_budget; ++iteration) {
    for (unsigned color = 0; color < configured_max_colors; ++color) {
        joints.assemble(color, integration.working(), properties, physics_metadata);
        primal.solve(integration.working(), integration.target(),
                     joints.selected_properties(), joints.force_blocks(),
                     primal_settings, physics_metadata);
    }
    joints.dual(integration.working(), physics_metadata);
}
integration.finish(poses, velocities, properties, integration_settings, physics_metadata);
joints.commit(physics_metadata);
```

`begin` records the starting constraints before prediction. Every color gathers
current geometry afresh. The selected property buffer contains original properties
only for writable bodies of that color and zero mass for every other body; primal
therefore preserves all unselected poses. Always use original properties for
integration. Force records for unselected bodies may be stale and are ignored.
All colors within the configured budget are submitted; unused colors are masked
on the GPU. Dynamic contact edges will need a combined graph before using this
mechanism for contact solves.

| Pass | Reads | Writes |
| --- | --- | --- |
| Prepare | Physics/graph metadata, graph diagnostics, settings, immutable parameters | Working headers |
| Initialize | Poses, edges, definitions, committed history, headers | Per-joint working data and errors |
| Pack graph | Colors, ranges, headers | Compact per-body graph and errors |
| Assemble | Current poses, original properties, compact graph, adjacency, working joints | Force blocks, selected properties, body errors |
| Dual | Current poses, working joints | Staged multipliers, penalties, fracture flags, joint errors |
| Hierarchical reduction | E + N error records | Reduction levels |
| Publish | Reduced flags, working headers, physics metadata | Sticky global error and output count |
| Commit | Working joints and final physics metadata | Committed history if accepted |

Each row's global dependencies cross dispatch boundaries. Backend resource
tracking supplies synchronization; no workgroup barrier is treated as a global
barrier. Reduction uses 128 lanes; preparation/publication use 32. Parameters
have retained views at 256-byte offsets. There are no float atomics or host
convergence/count reads. A body's adjacency is gathered serially by its invocation;
high degree and many colors can be expensive. This is not a performance claim.

## Equations and limits

The implementation adapts the retained `third_party/avbd/joint.cpp`; vendor code
is unchanged and its permission notice is preserved in the shader. For each linear
axis, the Jacobian contains a signed translation axis and signed `r × axis` angular
term. Assembly accumulates `K J Jᵀ` and `J (K C + lambda)`, plus the reference's
diagonalized geometric stiffness. Angular locking uses the reference quaternion
relative-vector convention scaled by torque arm. It retains the reference's
quaternion branch rather than replacing the energy with a shortest-angle law.

Hard channels subtract alpha times the interval's starting constraint and update
their multipliers. Finite channels retain their warmed multipliers. Penalties grow
with absolute constraint residual times beta and are capped by material stiffness
and 1e10. Warm start scales multipliers by alpha × gamma and penalties by gamma,
with the reference's minimum penalty of one before material capping. Entirely
disabled channels contribute zero force. Angular multiplier norm above the finite
fracture threshold breaks the joint and clears both channels.

For a distance spring, C is anchor separation minus rest length. Its Jacobian
contains the signed separation unit vector and its moment about the current
rotated local anchor. Assembly adds stiffness × J Jᵀ and J × stiffness × C;
there is no geometric stiffness or dual update, matching the CPU reference.
Separation at or below 1e-6 contributes zero, preserving the reference's
coincident-anchor rule. Both endpoints use the same device coloring, contact
solve and acceptance gate as joints; no extra per-spring dispatch is submitted.

Input limits are explicit: mass/inertia in [2^-20, 2^20] for dynamic bodies,
position components at most 2^20, local anchors at most 1024, torque arm in
[2^-10, 1024], finite stiffness at most 1e10 and finite fracture at most 2^30.
Positive infinity means hard stiffness or unbreakable fracture. Alpha/gamma are
in [0, 1]; beta is in [0, 1e10]. Multiplier components are bounded by 2^40;
assembled Hessian/gradient components by 2^60. Primal and integration enforce
their additional SPD, residual, motion and velocity limits. Invalid numerical
state produces error 8192; invalid endpoint/generation/writable mapping produces
4; upstream errors are preserved.

All joint errors reach physics metadata before the next primal stage or final
integration commit. A rejected interval preserves original poses, velocities and
committed joint history, even if working history changed. This is a rigid interval
transaction, not yet a whole-world transaction covering time, contact/friction,
XPBD, DEM, MPM, commands and bounded timestep retries.

## Validation

The fixture executes 26 cases in three modes (78 checks). The independent CPU
oracle runs retained AVBD joint/primal/dual stages in the same graph color order.
Cases include finite/hard channels, off-center torque, pairs, stars, 130-body
graphs spanning workgroups, long chain motion, zero channels, fixed bodies,
generation reuse, warm start, fracture, poisoned input/history and late rejection.
The late integration rejection confirms working history changed while committed
history and body state remain byte-identical to their initial values.

A device-only probe snapshots the first color sweep of each interval and checks
that unselected poses are unchanged and selected properties are exactly correct.
After the paused run, each active dynamic body must have been selected once per
sweep. Separate checks cover pair contraction, opposite linear/angular response,
quaternion normalization, inactive preservation and persistent fracture.

Trajectory tolerances are absolute plus relative: position 3e-4 + 2e-4|reference|,
velocity 2e-3 + 5e-4|reference|; sign-adjusted quaternion components use 5e-4.
Multiplier tolerance is .002 + .003|reference|. Penalty tolerance is
.02 + .02|reference|: beta=1e6 amplifies FP32 residual differences over repeated
iterations, especially in nearly inactive chain directions. This bounds accumulated
penalty drift; it does not imply bitwise floating-point parity. Exact keys, padding,
fixed/inactive state and failure preservation remain bitwise checks.

Run the native or browser family in isolation:

```sh
FIDGETS_COMPUTE_ONLY=joints build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=joints node tests/compute_browser.cjs \
  http://localhost:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

The browser harness reads frozen buffers only after execution and requires zero
execution-time allocations, uploads, uniform bytes, mappings, readbacks and waits.
Its counts include the validation probe dispatches. Full-world residency,
long-duration mixed-material stability and native Metal/D3D11 runtime coverage
remain separate gates.

## Mounted springs and retained gears

The shared definition ABI now uses kinds 0 (joint), 1 (distance spring), 2
(fixed-base mounted spring) and 3 (retained world-Z gear). Mounted supports add
XY shear and timestep-scaled damping with full point Jacobians. Gears retain
unwrapped angles, initial residual, multiplier and penalty in joint history.
Both laws participate in the existing coloring, force accumulation and rollback.
Scene format 8 preserves their parameters. World fixtures 138/139 and the full
sandbox checks cover CPU/GPU parity; kind 4 remains an invalid definition.
