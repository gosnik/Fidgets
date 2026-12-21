# Resident rigid AVBD contact solving

`compute/rigid_contacts.*` turns prepared contact history into six-DOF AVBD force
blocks, applies unilateral normal forces and Coulomb friction, and updates contact
multipliers, penalties and stick/slip state. It executes body colors generated on
the device and connects to resident integration and contact-cache commit. This is
a contact solver component, integrated with joints by the
[combined rigid driver](gpu-rigid-solve.md). The general GPU
world adapter remains unfinished.

## Storage and sequencing

`setup({body_capacity, contact_capacity, max_colors})` requires compute and eight
storage bindings. Body capacity N is 1–131,072, contact capacity C is 1–65,536,
and colors are 1–64. The single working allocation also requires
`16 + 12*C + 2*N <= 1,048,576` records; the individual capacity maxima therefore
cannot both be selected simultaneously. Setup checks this combined pool limit.

Inputs are distinct retained allocations:

| Input | Records | Layout |
| --- | --- | --- |
| Body poses | 2N | Position xyz/opaque word, then quaternion xyzw |
| Contact cache | 11C | [Prepared cache records](gpu-contact-cache.md), including local anchors, frame, material and history |
| Solver settings | 1 | FP32 alpha, penalty growth beta, warm-start decay gamma, sticking distance threshold |
| Graph | N + 2N + 2C | Colors, adjacency ranges and directed arcs from `ConstraintSchedule` |
| Graph diagnostics | 1 | Active contact-edge count, writable count, rounds, error |
| Graph metadata | 1 | Active bodies, output color count, error, opaque word |
| Physics metadata | 1 | Active bodies, output body count, sticky error, preserved word |
| Original body properties | N | Mass and principal moments of inertia; supplied for assembly/integration |

The graph must describe exactly the contact cache's owning-body edges, with
writable flags matching nonzero body mass. This component does not accept a graph
containing unrelated joint edges. Topology, input settings, body count, cache
geometry and borrowed allocations remain stable throughout the interval. The
host checks sizes, aliases, color bounds and matching begin/finish metadata.

```cpp
// Contact generation, cache matching and graph construction all execute on GPU.
cache.prepare(geometry, owners, poses, materials, match_settings,
              collision_metadata, physics_metadata);
auto graph = schedule.build(vertices, cache.edges(), cache.graph_metadata());
contacts.begin(poses, cache.working(), contact_settings, graph,
               schedule.diagnostics(), cache.graph_metadata(), physics_metadata);
integration.begin(poses, velocities, properties, integration_settings, physics_metadata);
for (unsigned iteration = 0; iteration < iteration_budget; ++iteration) {
    for (unsigned color = 0; color < configured_max_colors; ++color) {
        contacts.assemble(color, integration.working(), properties, physics_metadata);
        primal.solve(integration.working(), integration.target(),
                     contacts.selected_properties(), contacts.force_blocks(),
                     primal_settings, physics_metadata);
    }
    contacts.dual(integration.working(), physics_metadata);
}
integration.finish(poses, velocities, properties, integration_settings, physics_metadata);
contacts.finish(physics_metadata);
cache.commit(physics_metadata);
```

Beginning before prediction is essential: the solver snapshots original poses and
computes the starting constraint C0 once. Integration happens once per interval;
iterations refine that interval. Original properties always go to integration.
Only the selected-property output goes to primal, preserving every unselected
pose within a color. The host submits the configured color/iteration budget;
unused colors, counts and failures are masked on the GPU.

The working buffer holds 16 headers, twelve records per contact (the eleven cache
records plus C0), then two N-record blocks of initial positions/quaternions. This
keeps the current and initial state available within the eight-binding limit.
Separate N-record graph descriptors hold range start/end, color and writable flag.
Force blocks use the [primal stage's seven-record SoA format](gpu-rigid-primal.md).
Unselected force records may be stale and must only be used with the matching mask.

## Contact law

Equations are adapted from retained `third_party/avbd/manifold.cpp`, which remains
unchanged; the shader retains its copyright/permission notice. The contact basis
contains the normal from B toward A, the cache's transported tangent, and their
cross product. Starting error is basis times the world-anchor difference, with
the summed material contact offset added to its normal component. The positive
offset therefore permits that much penetration at zero normal error; it is not
a nonpenetration guarantee or restitution parameter.

For each basis axis, the linear Jacobians are opposite signed axes and the angular
Jacobians are their cross products with current world lever arms. The constraint
uses the retained first-order expansion about initial poses:

`C = (1-alpha) C0 + J_A,linear delta_x_A + J_B,linear delta_x_B
     + J_A,angular delta_rotation_A + J_B,angular delta_rotation_B`.

Rotation deltas retain the reference's twice-relative-quaternion-vector convention;
they do not replace it with an exact finite-rotation contact energy. Current lever
arms are refreshed on every color/dual pass. The applied gradient is `J^T F` and
Hessian is `J^T diag(K) J`, including translation/rotation cross terms.

The raw force is `F = K*C + lambda`. Normal force is clamped to nonpositive values,
then the tangential pair is projected into the disk of radius `mu * abs(F_normal)`.
With this normal/sign convention, negative normal multipliers represent repulsion
through the negative-gradient primal correction. These force-like AVBD multipliers
are not interchangeable with generic impulses or XPBD multipliers.

Beginning warms lambda by alpha × gamma and clamps gamma-scaled penalties to
[1, 1e10]. Dual updates store projected force as lambda. Normal penalty grows by
beta × |normal error| only under compressive force; tangent penalties grow only
when the unprojected tangent force is inside the cone. The implementation retains
the reference Hessian even for projected/open channels. It does not introduce an
unvalidated Jacobi contact update or a new geometric-stiffness term.

Stick is true only for a compressive, unprojected contact whose tangential error
is below the configured threshold. It is explicitly cleared on sliding and open
contacts. The retained class can leave an old stick flag set when projection is
active; the engine defines this correction explicitly. The test reference calls
the retained primal/dual equations and overrides only initialization from supplied
cache geometry and this stick policy. It does not edit the vendor implementation.

## Passes, validation and acceptance

| Pass | Reads | Writes |
| --- | --- | --- |
| Prepare | Physics/graph metadata, graph diagnostics, settings, immutable parameters | Private headers and accumulated error |
| Initialize | Starting poses, prepared cache, headers | Working contact records, warm history, C0, contact errors |
| Pack/snapshot | Graph colors/ranges, starting poses, headers | Compact graph, initial pose blocks, body errors |
| Assemble | Current poses, original properties, compact graph, adjacency, working contacts | Six-DOF blocks, selected properties, body errors |
| Dual | Current/initial poses, contact geometry/history/settings | Updated lambda, penalty, stick and contact errors |
| Reduce/publish | All body/contact errors and upstream metadata | Hierarchical flags, sticky global error, output count |
| Finish | Working contact history and final acceptance gate | Cache working lambda/penalty/stick on success |

Global dependencies have separate dispatches with backend resource tracking.
Reduction uses 128-lane groups; metadata passes use 32. There are no float atomics,
allocations, state/uniform uploads, maps, readbacks, CPU count/residual queries,
queue waits or frame commits inside these methods. Resource pools and aligned
parameter views persist across intervals.

Numerical checks cover finite poses/quaternions, local anchors, orthonormal frames,
material parameters, multiplier/penalty bounds and body mass/inertia. Position
components are bounded by 2^20, local anchors by 1024, friction by 4, summed
offset by 2, lambda components by 2^40 and accumulated blocks by 2^60. Alpha/gamma
and stick threshold are in [0,1]; beta is in [0,1e10]. Dynamic mass/inertia ranges
are [2^-20,2^20]. Primal and integration apply their additional SPD, residual,
rotation and velocity acceptance checks. These are arithmetic limits, not proof
of stability across arbitrary mass ratios, geometry scales or stiffness.

Errors retain the shared meanings: capacity=1, invalid ownership/graph=4,
unsupported contact kind=1024, numeric=8192, plus upstream primal/integration
flags. Errors are published before the next solver stage. A rejected interval
preserves original body poses/velocities, leaves the input cache history untouched
by `finish`, and prevents committed-cache writes. A final integration failure is
tested after nonzero contact force and penalty updates have already occurred.
This transaction still excludes world time, commands, other materials and retries.

## Executable checks and remaining work

There are 35 cases in three modes (105 checks). Most compare one interval after
1, 8 or 64 iterations. Three fixtures run 1, 4 or 32 intervals with 16 iterations
per interval, regenerating bounds, candidates, contact geometry, cache matches and
the graph on the GPU. They include 130 bodies in 65 independently loaded pairs;
each accepted history feeds the next step without a host mirror. A sliding sphere
on a box floor refreshes its rotating surface anchors each interval and checks
sliding-to-spin response and the tangential kinetic-energy budget. Its CPU oracle
uses the exact sphere/plane witnesses with the retained force equations.

Cases cover two-way response, frictionless/sliding contact, off-center normal
torque, warm history, separating contacts, impact, rotating bodies, mass contrast,
130-body chains, fixed/kinematic boundaries, stale sticking, disabled growth and
invalid settings/cache/graph data. Two full-pipeline fixtures verify accepted
cache commit and late velocity rejection. A device probe independently checks
color property masks, unselected pose preservation and one selection per sweep.
Further checks enforce the force cone, penalty bounds, pair linear momentum,
frictional slowdown, off-center torque and absence of tensile contact force.

The CPU oracle uses retained force assembly and dual updates plus the independently
compiled CPU primal/integration stages, in the same graph color order. Position
tolerance is 3e-4 + 2e-6 × |reference|, velocity 2e-3 + 1e-3 × |reference|,
sign-adjusted quaternion components 5e-4. Multiplier tolerance is
.02 + .005 × |reference|; penalty tolerance .05 + .02 × |reference| accounts for
FP32 residual amplification by beta=1e6. Exact flags, fixed/inactive state, reserved
words and failure preservation remain bitwise checks. These are bounded replay
fixtures, not a ten-minute stability or complete operating-range result.

```sh
FIDGETS_COMPUTE_ONLY=contacts build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=contacts node tests/compute_browser.cjs \
  http://localhost:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

The browser audits the complete submitted pipeline with paused readback only
after execution. Results and device coverage are in
[implementation progress](unified-physics-engine-progress.md). Combined mechanical
joint/contact graphs, restitution/CCD, timestep-change history policy, GPU world
adapters, global elastic coupling, picking/sleeping, rendering and full-world
transactions remain required before declaring P3 or the full plan complete.
