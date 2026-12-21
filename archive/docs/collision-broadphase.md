# Shared CPU collision broadphase

`physics_engine/collision/bvh.hpp` provides reusable bounds construction and an
indexed bounding-volume hierarchy for the CPU reference world. Rigid contact
generation and sphere/deforming-surface queries both use this implementation.
It contains no renderer, ImGui or game-specific dependencies.

## Construction and traversal

The tree stores preorder nodes with bounds, an input primitive index for leaves,
and an escape index for skipping a subtree. Queries traverse iteratively without
a per-query stack. Leaf IDs refer to the supplied bounds array; the tree does not
own physics objects or pointer-based copies of their state.

Construction partitions primitives at the median along the longest bounds axis.
Input indices break equal-centroid ties. The balanced build costs O(n log n) and
uses `2n - 1` nodes. Bottom-up refitting costs O(n). A query can still visit O(n)
nodes when bounds overlap heavily; dense scenes can legitimately contain O(n²)
pairs. No logarithmic worst-case query or general speedup is promised.

The world retains tree, bounds and rigid candidate storage between steps. It
refits moving bounds each step, rebuilding on a changed primitive count and at
least once every 64 subsequent unchanged-count updates. This is a simple initial
quality policy; highly deforming geometry may need a measured rebuild heuristic.
Surface candidate scratch is reused across queries within one step. CPU vectors
grow as needed; bounded device pools and safe overflow handling remain P3 work.

Queries use inclusive bounds. Motion bounds contain both endpoints, expand by
the sphere radius and round outward. Non-finite or inverted bounds are rejected;
finite coordinates whose expanded bounds overflow are outside the supported
numeric range. Tree indices are 32-bit, with an explicit node-capacity check.
Refitting cannot change the primitive count. The CPU world's
[transaction layer](transactional-stepping.md) now restores failed steps and
invalidates BVH scratch for rebuilding; the bounds checks alone do not provide rollback.

## Rigid bodies

`collision/rigid_broadphase.hpp` supplies candidates in the retained solver's
body-list order. It uses bounding spheres for both boxes and spheres, preserving
the existing coverage, then applies filters and the original sphere-distance, static/static
and `constrainedTo` checks before creating an AVBD manifold. The extra bounds
margin is only a conservative pruning margin; it does not change the contact law.
Candidate sorting preserves force insertion and solve order independently of
tree topology. Large boxes can have loose bounds; tighter shape-aware bounds and
compound colliders remain future collision work.

Both rigid-only and coupled `PhysicsWorld` steps now use the engine-owned
`AvbdStages` path with this broadphase. The vendored `Solver::step()` remains
unchanged and independently executable as the all-pairs reference. The staged
parity fixture explicitly selects its retained-reference rotation model; the
shared world now uses [orientation-aware inertia](rigid-rotation.md). The staged
API also retains its unaccelerated option for comparisons. Rigid manifold
narrowphase and persistence still belong to the retained AVBD implementation;
this change does not extract or generalise that manifold representation.

Rigid bounds cover the current pose, matching the reference's discrete contact
generation. They do not make fast rigid/rigid motion continuous. Swept rigid
bounds would also require a compatible narrowphase/response policy.

## Deforming surfaces

Each collision-enabled deformable domain has a refitted tree whose leaves cover
each triangle's initial and predicted vertices. A sphere queries that tree using
its swept centre bounds, expanded by its radius and the existing contact margin.
Returned triangle IDs are sorted into authored face order before the existing
closest-point, linear sweep, persistent-feature and frictional coupling code runs.
Boxes use their circumscribed radius for the same conservative bounds and then
the [discrete box/triangle query](box-surface-contact.md). A swept broadphase bound
does not supply box CCD; its narrowphase still evaluates the predicted pose.

The tree therefore prunes distant triangles without replacing the physical
interface or dropping motion from its candidate bounds. It does not refresh
geometry inside the coupling iteration. Self-contact, other rigid shapes, general
manifold reduction remain unfinished. Filtering and the CPU group graph are
described in [the interaction notes](interaction-groups.md).
See [the coupling notes](rigid-elastic-coupling.md) for response limits.

## Diagnostics and verification

`PhysicsWorld::collision_statistics()` reports the last step's rigid proxy count,
rigid candidate count, rigid node visits, surface triangle count, surface
candidate count and surface node visits. Rigid candidate counts exclude
static/static and filter-excluded pairs but precede the exact sphere and existing-constraint checks.
Surface counts precede narrowphase and duplicate reduction. These are CPU
diagnostics, not synchronous GPU queries. The Physics & camera panel displays
candidate counts, and the CPU world benchmark includes mean counts and node visits.

The `broadphase` CTest includes:

- Exhaustive comparison for 513 random bounds through eight build/refit states,
  with hundreds of volume queries and every upper-corner boundary query.
- Empty trees, coincident bounds, invalid input and changed-count refit rejection.
- A 600-step comparison against the unchanged vendor solver with boxes, spheres,
  joints, spin, body insertion and body removal. Position, velocity, angular
  velocity and quaternion components agree within 1e-6 in this fixture.
- A 1,024-body sparse world: zero candidate pairs and 21,504 tree node visits,
  followed by reset and an empty step.
- A 1,024-triangle sparse surface: one candidate and 21 node visits per sphere
  query. An 80-step fast-impact/contact trajectory matches a single-triangle
  world within 1e-6, followed by domain removal and slot reuse.

These counts demonstrate pruning on the named fixtures, not measured GPU speedup.
No GPU path changed. The GPU implementation still needs resident construction or
refitting, capacity handling, candidate production and sorting, collision response,
and device-side count/overflow handling under the full plan's residency audit.
