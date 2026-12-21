# CPU rigid–elastic coupling prototype

The shared world now contains a general CPU XPBD domain with distance and signed
tetrahedral-volume constraints. It has explicit node masses, rest geometry and
compliances, and advances on the same clock as the rigid solver. It has no hidden
floor or press boundary. Explicit `frictionless_spheres` and `frictional_spheres`
modes support rigid sphere contact against authored collision triangles. The
frictional mode adds tangential reaction and sphere spin. The `frictional_shapes`
mode also supports [boxes with normal and frictional torque](box-surface-contact.md).
The general `surface` mode still throws: compounds and mesh/self collision remain
unimplemented.
Sphere sweeps cover linear predicted paths as described below; general world CCD
and time-of-impact substepping remain incomplete.

`PhysicsWorld::attach` links a dynamic deformable vertex to a rigid body's local
anchor and returns a managed constraint handle. Deleting the mesh, rigid body or
constraint invalidates the attachment. The new **Coupled elastic supports** scene
(`?scene=15`, native `--scene 15`) uses four elastic strands to suspend an AVBD
platform. Dropped balls contact the rigid platform and transfer load into the strands.

The **Elastic sling** scene (`?scene=16`, native `--scene 16`) catches balls directly
on a translucent elastic sheet. Four corner attachments transmit that contact load
to two rigid rails suspended from paired remote anchors. The rails can swing under
load and can be grabbed; light/heavy ball controls, nudge and rebuild are available.
The sling selects frictional contact. Its sheet friction defaults to 0.6, mixed
geometrically with the rigid coefficient; the UI friction slider changes the latter.

This is a CPU reference/prototype, including when rendered using WebGPU. A general
GPU world still rejects creation. The existing resident GPU cord and lattice are
unchanged; the new coupled world is not running partly on the GPU with hidden
per-iteration transfers.

## One prediction, repeated interface solves

`solvers/avbd_stages.*` separates the retained reference step into prediction,
primal iterations, dual iterations and velocity finalisation. Its source retains
the reference notice; `third_party/avbd/solver.cpp` remains independently runnable.
Contact and joint fixtures compare the staged and original implementations over
600 steps. Shared worlds now use the engine's CPU BVH with the staged path;
the reference inertia formulation and manifold narrowphase remain. This is not
yet the general collision/GPU backend.

The attachment uses an ADMM-style interface iteration. If `r(q)` is the rigid
anchor, `x` the elastic vertex and `u` a scaled interface multiplier, each outer
iteration approximately solves:

```text
rigid:   inertia + rigid internal terms + rho/2 * |r(q) - x + u|²
elastic: inertia + elastic internal terms + rho/2 * |x - r(q) - u|²
dual:    u <- u + r(q) - x
```

The rigid penalty is stamped into the actual AVBD body solve, including its
angular Jacobian. It is not a position correction that the next AVBD pass would
erase. The deformable side uses a compliant target with `compliance = 1/rho`.
Its XPBD solve restarts from the same inertial prediction on each outer iteration,
resetting internal/target XPBD multipliers for that proximal solve. Gravity,
advection and final velocity reconstruction each happen once per world substep.
The interface multiplier is distinct from AVBD and XPBD multipliers.

The initial penalty is the geometric mean of rigid/node mass divided by `dt²`
(node mass for a fixed rigid endpoint). The current iteration budget is bounded,
with early termination requiring both attachment separation and change in the
elastic interface position below 1e-6 m. The world exposes residual, used iteration
count and convergence flag; the diagnostic scene shows these in Physics & camera.

These are approximate nonlinear subsolves, and this hybrid implementation does
not inherit a general stability theorem. The use of ADMM for implicit elastic
simulation is motivated by [Narain, Overby and Brown's research](https://www.cse.iitd.ac.in/~narain/admm-pd/);
the specific AVBD/XPBD attachment adaptation here is independently implemented
and validated only for the stated fixtures.

## Current evidence and missing gates

`tests/coupling_tests.cpp` covers:

- Identical rigid reference/staged motion for a tower and pendulum fixture.
- Matching rigid/deformable freefall on the shared clock, plus pause behaviour.
- Free rigid/vertex attachment response at mass ratios 0.01, 0.1, 1, 10 and 100.
  Expected common velocity and total pair momentum are checked.
- An off-centre vertex load on a cube, checking linear and angular momentum and
  absence of an energy increase. This is not a test of all anisotropic inertia cases.
- Ten seconds of an elastic strand carrying a rigid load. Its measured settled
  extension is approximately 0.0168 m, consistent with the fixture's compliance
  and supported weight.
- Twenty seconds of the four-strand platform with three heavy-ball drops. Tests
  verify actual sphere/platform contact, retained support, attachment residuals
  and cleanup on reset. The measured minimum platform centre height was about
  1.609 m from an initial 1.8 m.
- A freely deforming tetrahedron's volume and momentum, and handle invalidation.
- Normal sphere/triangle impact at sphere-to-vertex mass ratios 0.01 through 100,
  checking the expected inertial response, momentum, energy and convergence.
- Separation without attraction, unchanged tangential velocity, duplicate contact
  suppression at a shared triangle edge, and ten seconds of fixed-sheet support.
- An oblique impact with unequal vertex masses, checking linear/angular momentum
  residuals and decreasing angular error under timestep refinement. Frozen contact
  geometry and the discrete integrator do not provide exact angular conservation.
- Ten seconds of a ball caught by the sling, compared with the same unloaded
  fixture. With friction enabled, the ball's minimum height is approximately
  1.773 m; maximum support position difference is 0.137 m and the largest interface
  residual is 1.45e-5 m with contact warm starting enabled.

## Unilateral surface interface

For each candidate sphere/triangle patch, the closest point supplies barycentric
weights `w`, a normal `n` pointing toward the sphere and sphere radius `R`. The
interface gap is `g = dot(n, centre - sum(w[i] * x[i])) - R`. Each outer iteration
alternates the two approximate internal solves with the augmented unilateral term
`rho/2 * min(g + u, 0)^2`, then updates `u = min(0, u + g)`. The multiplier is
distinct from each solver's internal history. Compatible persistent patches can
warm-start it on the next substep as described below.

The rigid solve stamps the normal penalty gradient/Hessian into AVBD. The XPBD
solve projects a compliant barycentric plane constraint, distributing its reaction
according to vertex weights and inverse masses. Sphere normal response has no spin
torque. There is no tangential penalty or artificial attachment when the surfaces
separate. The penalty uses the geometric mean of rigid and barycentric effective
mass divided by `dt²`, with the dynamic participant's mass used for fixed endpoints.

Contacts use near initial/predicted geometry and swept sphere candidates. Patches are frozen
within a substep; geometry is refreshed on the next one while compatible feature
identities and force history persist. Duplicate points with matching normals on
adjacent triangles are suppressed. This is an initial CPU narrowphase and sphere
contact cache, not a general manifold. The shared CPU BVH now prunes candidate
pairs as described in [the broadphase notes](collision-broadphase.md).
Large within-step deformation, repeated impacts and thin features still need the
plan's geometry refresh and full CCD/substep policies. The mode deliberately selects
spheres only; it does not request contact against box supports or other meshes.

The world reports active normal contacts and checks the projected complementarity
residual together with attachment and interface-motion residuals. Non-finite
contact/attachment iterates raise an error rather than being treated as convergence.
The current code allocates CPU scratch and retains cached contact force records. Its surface
renderer uploads a CPU mesh, as appropriate for this CPU reference world; the GPU
version must replace both paths with persistent device buffers and device passes.

## Friction and sphere spin

The frictional mode measures the relative **surface-point displacement** during
the same substep. Let `P = I - n nᵀ`, `dR` be the rigid material point's displacement,
`dY` the barycentric surface displacement and `s = P (dR - dY)`. The current normal
scaled multiplier `uN <= 0` defines a Coulomb disk radius `b = mu * (-uN)`.
The geometric mean mixes rigid and deformable friction coefficients. This initial
law uses one coefficient for both sticking and sliding, with no rolling resistance.

```text
rigid tangential gradient: rho * project_disk(s + uT, b)
elastic tangent target:   initial_surface + dR + uT
elastic multiplier bound: rho * b * dt²
interface update:         uT <- project_disk(uT + s, b)
```

AVBD receives the tangential gradient, lever-arm torque and a positive-semidefinite
linearised block stiffness. XPBD receives the opposite barycentric reaction with
a capped compliant multiplier. The circular disk avoids direction-dependent
component clamping. The normal multiplier is updated before the friction disk for
the next outer iteration; convergence also checks the projected tangential update.
The rigid material-point Jacobian includes rotation. Prescribed kinematic motion
uses the surface point's translational and angular displacement to drive the mesh.
These are solver terms, not post-solve velocity damping or a second integration.

Normal separation releases both the normal and tangential responses. Compatible
contact force history is transported between substeps; the displacement targets
are always rebuilt from the current substep's initial state. The treatment is informed
by [Macklin et al., section 6.1](https://mmacklin.com/uppfrta_preprint.pdf) and the
retained AVBD reference's friction-cone projection. This hybrid's equations and
tests are separate from either source's implementation and guarantees.

`tests/surface_friction_tests.cpp` checks:

- Fixed and free triangle impacts at friction coefficients 0, 0.1 and 1 against
  analytic sticking/sliding impulses, sphere spin and normal response. Free
  triangles receive the opposite linear momentum; impact energy does not increase.
- Diagonal sliding against the circular Coulomb bound and release without friction
  when separating. At coefficient 0.1 the unit-normal-impulse fixture produces
  a tangential impulse of approximately 0.1, independent of tangent direction.
- Two seconds of rolling with no damping: initial speed/spin 1 m/s and 2 rad/s
  end near 0.9972 m/s and 1.9944 rad/s, with retained normal support.
- Moving and rotating kinematic spheres drive an approaching mesh at approximately
  1 m/s tangentially while preserving the prescribed rigid motion.
- A non-rotating sphere on a slope of 0.3: coefficient 0.8 holds within 1.64e-4 m
  over two seconds; coefficient 0.1 allows approximately 1.54 m of travel.
  An angular joint supplies the external torque that prevents rolling in this test.
- Angular momentum refinement for free frictional impacts. Residuals near
  0.00625, 0.00312 and 0.00156 kg m²/s at `dt = 1/120, 1/240, 1/480` decrease with
  timestep. The frozen patch and implicit position update do not conserve angular
  momentum exactly during an oblique impact, even in the zero-friction case.

These fixtures establish a limited operating range, not arbitrary-mass, high-spin
or large-deformation stability. The general collision and iteration-failure gates
remain open.

## Remaining implementation

Required next work includes general rigid/deformable contact, full-world CCD,
general persistent manifold geometry, deformable self/contact, additional inertia and
parameter sweeps, and the larger mixed-material acceptance scene. The present
prototype reports an exhausted coupling budget but does not yet implement the
plan's full rollback/retry/fault policy. Its operating range is therefore limited
to validated fixtures; the P2 gate remains open.

Deformable scene-file encoding, generic deformation commands and migration of the
older elastic toys also remain open. The new world domain does not mean the older
standalone elastic/sand/slime classes have been migrated. GPU residency for this
coupling still requires the planned device data, collision and solver passes.

## Persistent sphere contact cache

The world retains one actual solver force per cached sphere/surface feature;
there is no second authoritative force array. A cache key contains generation-
checked rigid and mesh handles, sorted incident vertex IDs and a face-side bit.
Vertex/edge/face classification uses a 1e-6 barycentric membership tolerance.
Opposite triangle winding and duplicate faces share the same physical key;
opposite sides of a face do not. A world identity plus monotonic sequence gives
each contact an ID that is not reused by body/mesh slot recycling or world reset.

Geometry and barycentric weights are refreshed each substep. The same feature can
reuse 80% of the previous force estimate, rescaled by `rho_old / rho_new` to account
for changed barycentric effective mass. The minimum rotation between the old and
new normals transports the tangential estimate into the new plane, followed by
projection into the current Coulomb disk. Warm starting is discarded if the
normal turns at least 60 degrees, the contact point moves at least half a sphere
radius, or the previous patch had no compressive force. New features start cold.
`set_surface_warmstarting(false)` retains identities but disables numerical reuse
for reference comparisons.

Patches outside the initial/predicted contact margin expire before the primal
solve, unlinking their force. Body or mesh removal purges incident cache entries
before deleting participants, and reset clears the cache before the solver.
`surface_contacts()` produces explicit CPU diagnostic snapshots with feature,
ID, age, geometry and reaction estimates. Cached proximity entries can be inactive;
the snapshot's `active` flag distinguishes actual compressive response. This is
not a synchronous GPU query contract. The existing contact-count and warm-start
counters describe the most recently completed substep.

`tests/contact_cache_tests.cpp` covers persistent support, canonical shared edges
and reversed duplicate faces, slot reuse, reset, cross-world IDs, separation and
recontact, sliding between mesh features, and switching face sides. A rotating
triangle fixture checks transport into the changing tangent plane and Coulomb
bound, and compares warm/cold trajectories. It records 79 reused steps, normal
change magnitude 0.295, and maximum position difference about 4.2e-6 m. In the
resting support fixture, warm starting uses 1,314 interface iterations versus
1,971 without it over the measured interval, with the same supported position.
These are iteration counts for named CPU fixtures, not a general speedup claim.

This cache still uses a linear CPU lookup and does not carry state across different
mesh features. General manifold reduction, bounded GPU pools/sort, contact groups,
Full-world CCD and feature-crossing history rules remain open. CPU cache commits
now participate in [transactional stepping](transactional-stepping.md).

## Linear swept sphere candidates

`collision/sphere_sweep.hpp` now checks the complete linear prediction interval
for spheres that begin outside the surface contact neighbourhood. A swept AABB
rejects separated pairs before bounded conservative advancement. The closest
point on the moving triangle supplies a separating plane; each vertex's affine
support gap bounds how far time can advance while the sphere remains clear.
This handles face, edge and vertex impacts, moving/deforming triangles, and
collapsed triangle boundaries. It avoids a speed-only bound's excessive iteration
count for tangential flight. Closest-point projection predicates and candidate
distances use double precision on the CPU, then return float simulation geometry.

The search has a 64-iteration default budget and spatial tolerance
`max(1e-6 m, radius * 1e-4)`. It returns `hit`, `miss` or `unresolved`;
exhaustion, non-progress and invalid separating planes cannot silently become a
miss. This is a floating-point, tolerance-based method, not a certified interval
predicate. A future GPU implementation needs its own precision validation rather
than assuming portable double precision or inheriting the CPU tests' coverage.

A swept hit supplies its arrival-side normal and barycentric weights to the
existing unilateral interface solve. The weights map to the triangle's predicted
end positions so that its reaction still reaches the deformable degrees of
freedom. The world reports the number of swept triangle hits through
`swept_surface_hits()`; this candidate count precedes duplicate contact reduction.

This response uses an end-of-step frozen plane. It does **not** advance the world
to the impact event or refresh the patch during large corrections. Velocities
still come from whole-step BDF displacement; they are not exact post-impact
velocities. Curved trajectories, repeated impacts, initially near fast crossings,
other rigid shapes and deformable self-contact require additional work. An
unresolved search raises an error and restores the CPU step-entry state through
[transactional stepping](transactional-stepping.md). Bounded CPU retry is
implemented; complete numerical acceptance policies remain unfinished.

The `sphere_sweep` CTest checks analytic times for both triangle sides, edges,
vertices, grazing and near misses; moving, collapsed, translated and scaled
geometry; initial overlap; invalid input; and deliberate budget exhaustion.
Two hundred seeded deforming traces include 111 sampled intersections, all detected.
Fast-world fixtures drive a radius-0.5 m sphere through a zero-thickness sheet at
480 m/s in a 1/120 s prediction. Fixed and free sheets retain the arrival side
within 1e-5 m; the free sheet receives the opposing momentum. These are bounded
fixtures, not evidence of complete non-penetration for arbitrary worlds.
