# Box contact with deformable surfaces

The CPU world accepts `DeformableDesc::Collision::frictional_shapes` for boxes and
spheres against a deforming triangle mesh. The previous sphere-only modes retain
their meaning. The general `surface` request remains rejected because compounds,
mesh/mesh contact and self-collision are not implemented. No renderer or game types
are required by the collision query or the solver adapter.

The **Elastic sling** scene (`?scene=16`) now has a **Block** button. Its coloured
box can rotate, load the mesh and move its suspended supports. The sheet explicitly
filters out its own attachment rails: its edge vertices are authored inside those
colliders, and the attachment solve owns that connection. Balls still collide with
the rails normally. Frame, floor and other box contacts remain enabled.

## Contact geometry

`collision/box_triangle.hpp` transforms the triangle into box coordinates and
uses the triangle normal, three box normals and nine edge cross products to test
separation. This axis set follows the separating-axis construction described in
[Akenine-Möller's triangle–box work](https://fileadmin.cs.lth.se/cs/Personal/Tomas_Akenine-Moller/code/).
The implementation is engine-owned; no reference AVBD source is modified.

For overlap, the minimum separating translation places a temporary box at contact.
Box-vertex/triangle, triangle-vertex/box and edge/edge closest feature pairs recover
witnesses there. Mapping the rigid witness back to the original box gives a signed
penetration gap. This handles a small triangle under a large box face and crossing
edges, as well as box corners inside a triangle. For separated proximity, true
closest feature distances are used; a SAT interval gap alone is not an exact
Euclidean distance. Temporarily collapsed triangles have segment/point witnesses.

The query returns at most four spatially separated points per triangle. Each has
a box-local material point, unit normal, triangle barycentric coordinates and
signed gap. Deterministic spatial reduction bounds a larger intersection polygon;
it does not preserve every polygon vertex or guarantee an optimal pressure fit.
Double-precision local predicates reduce numerical ambiguity, while public state
and output remain floats. Non-finite inputs, invalid orientation and unresolved
witness reconstruction are explicit failures. The query requires positive half
extents, a unit quaternion and a finite nonnegative proximity margin.

A box feature key uses two bits per local axis: the negative face, positive face,
or neither. Their combinations identify a face, edge or vertex. The world combines
this key with the canonical triangle feature/side key and generation-checked
participants. Sphere keys remain zero. Coincident neighbouring-triangle contacts
are deduplicated; incompatible normal changes restart history. Removal, filtering
and rollback use the same owned surface cache as sphere contacts.

## Two-way response

For box-local point `r`, rigid centre `x`, orientation `R`, surface point `p` and
normal `n`, the normal gap is `dot(n, x + R*r - p)`. Its angular Jacobian is
`cross(R*r, n)`. The active unilateral penalty contributes translation, rotation
and cross terms to the rigid six-DOF block, and the matching barycentric reaction
to XPBD. A positive-semidefinite Gauss–Newton approximation handles the rotational
normal Hessian. Friction uses the material-point displacement and the existing
Coulomb disk, including lever-arm torque. The interface updates a shared multiplier
rather than independently applying the same contact in each solver.

Spheres retain their analytic normal offset and zero normal torque; their existing
arithmetic and tests remain intact. Both shapes share iteration, finite-state,
configured residual rejection, deferred retirement and bounded CPU retry. Changing
the box orientation moves its material contact point during the solve; the normal
and triangle barycentric patch are still frozen for that physical substep.

## Validation and current limits

`box_surface_tests.cpp` checks contact witnesses and signed gaps, four-corner
support, small contained triangles, proximity separation, collapsed triangles,
invalid orientation, common rotation/scale changes and 600 seeded comparisons
against an independent polygon-clipping overlap test (285 intersections).

The fixed-sheet box settles at centre height 0.5 m with persistent features.
Filtering and a rejected invalid-input step exercise cached ownership/history.
A separate finite residual rejection discards newly created box contacts. Free
impact tests measure both participants, off-centre angular response, Coulomb
bounds, frictionless sliding versus frictional stopping, and kinetic-energy bounds.
They cover vertex masses 0.1, 1 and 10 kg against a 1 kg cube, with and without
elastic edge constraints.

In the isolated interface fixture, maximum angular-momentum residual decreases
from approximately 0.00231 to 0.00163 to 0.000968 kg m²/s at steps of 1/120,
1/240 and 1/480 s. Linear residuals stay below 0.002 kg m/s in the tested mass
fixtures, and kinetic energy remains below 1.01 times its initial value. These are
fixture tolerances, not a general operating range. Internal elastic projection
and float precision introduce additional errors; ever-smaller timesteps are not
assumed to monotonically improve a full simulation. The original refinement fixtures use
a cube with isotropic inertia. The shared world now also uses
[orientation-aware inertia and gyroscopic prediction](rigid-rotation.md), with
additional free/elastic surface impacts for a rectangular anisotropic body.

A five-second loaded/unloaded sling comparison retains the block above 1.83 m and
measures about 0.136 m maximum support-position difference. This establishes a
box → elastic mesh → movable rigid support load path. It does not complete the
plan's ten-minute combined-material stress test.

Box detection is **discrete at the predicted pose**. Conservative bounding spheres
prune candidates, but there is no box TOI search or rotational CCD yet. Fast boxes
can cross a thin sheet completely between poses. Surface normals/patches need
refreshing under large corrections, compounds and mesh/self contact remain open,
and the existing kinematic boundary treatment is a substep approximation.
The four-point limit is per triangle, not a world-wide contact capacity policy.

This implementation runs on the CPU, including when the renderer uses WebGPU.
WASM/Node versions of the fixture test the same CPU library. GPU collision,
feature matching, counts, friction history, six-DOF solving and rendering still
need resident device implementations; this increment adds no GPU transfers.
Per-query CPU vectors and conservative bounds require profiling before a general
performance claim. The remaining P2/P3 gates stay open.
