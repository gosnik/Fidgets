# Resident rigid–triangle contact geometry

`compute/surface_narrowphase.*` produces discrete, two-sided sphere–triangle and
oriented-box–triangle contacts. It consumes resident samples and canonical pairs
from [collider bounds](gpu-collider-bounds.md) and [broadphase](gpu-broadphase.md).
Counts, validation, compaction and contact output stay on the GPU. This is the
geometry stage for the planned dynamic AVBD–XPBD contact path; it is not yet
connected to the [surface coupling driver](gpu-rigid-elastic-surfaces.md).

## Input and ownership

`SurfaceNarrowphase::setup({proxy_capacity, sample_capacity, pair_capacity,
contact_capacity})` allocates retained workspaces and eight compute pipelines.
Proxy/sample capacities are at most 524,288, pair capacity at most 1,048,576,
and contact capacity at most 174,762. Capacities must be positive. Compute and
eight storage-buffer bindings are required; setup returns false when unavailable.
`resident_bytes()` accounts for the module's storage and primitive workspaces.

`build(proxies, geometry, current, pairs, metadata)` uses the bounds-stage
layouts. Allocations must cover the configured capacities and must not alias
one another or the stage's output/workspace. Current state contains sample
positions followed by sample quaternions at offset `sample_capacity`.
Triangle quaternions are unused. Rigid quaternions must be finite and unit length
within a squared-norm tolerance of 1e-4, including for spheres: their orientation
is needed to return a local material point for friction.

Candidates contain original proxy indices `x < y` and zero z/w. They must be
unique; broadphase guarantees that property. The triangle can occur on either
side of the canonical pair. The caller must route/filter pair families before
this stage: rigid–rigid, triangle–triangle and segment pairs are rejected rather
than silently omitted. A triangle references three distinct sample indices;
their positions may temporarily coincide.

Metadata is `{active proxies, candidate count, sticky errors, active samples}`
on entry. On return, y becomes the valid contact count, and x/w are preserved.
Repeat queries require a new device-generated candidate count or an explicit
device restore of the original count. Output validity is determined by metadata,
not stale records beyond its active prefix.

## Output

Each contact occupies six 16-byte records:

| Record | Contents |
| --- | --- |
| 0, uint | Rigid proxy, triangle proxy, box feature (sphere = 0), triangle support mask |
| 1, uint | Rigid sample, triangle sample A, B, C |
| 2, FP32 | Barycentric weights xyz, signed gap |
| 3, FP32 | Normal toward the rigid body xyz, analytic sphere radius (box = 0) |
| 4, mixed | Rigid local material point xyz, uint activation = 1 |
| 5, FP32 | World-space triangle witness xyz, zero |

Negative gap means penetration. Transforming the local rigid point and
subtracting the weighted triangle point reproduces `normal * gap`, within the
floating-point geometry tolerance. The box feature uses two bits per local axis
for its negative/positive boundary planes. The triangle mask marks weights above
1e-6. These feature fields are hints for later persistent matching, not complete
contact identities; handles/generations, material lookup and friction history
still belong to the owner.

## Geometry and execution

Sphere contacts use closest-point barycentrics and the sum of geometry margins.
At centre-to-surface distances at most 1e-7, triangle winding supplies the normal.
A collapsed triangle without a usable fallback normal produces an unresolved
geometry error. Edge/point collapses with a separated centre remain supported.

Box contacts use triangle/box/edge separating axes and closest feature witnesses
at the separating pose. A near separated pair must satisfy the true feature
distance, not just SAT's lower bound. Up to four boundary contacts are retained
using feature order and farthest-point coverage. CPU and GPU selection treat
relative coverage differences within 1e-5 as a tie, preventing witness roundoff
from changing tied feature choices under uniform scaling. GPU closest-triangle
barycentrics use cross products to avoid cancellation of Gram determinants on
thin triangles.

The GPU box witness tolerance is `2e-6 * max(local geometry scale, 1e-6)`;
CPU geometry uses double intermediates and a smaller tolerance. Input positions,
dimensions and each margin are bounded by 2^20, but that validation bound is not
an accuracy guarantee for every scale ratio or world translation. Contact
identity is not promised to be bitwise identical across devices. Swept proxy
flags are accepted, but this stage only evaluates current samples: it does not
implement CCD, self-contact or general triangle meshes as rigid shapes.

Count and scatter evaluate the same geometry in separate passes. Error reduction,
exclusive scan, pool validation, scatter and final publication use global pass
boundaries. Scatter disagreement rejects the whole output. There are no float
atomics, workgroup-local assumptions about scene size, runtime allocations,
uniform/state uploads, readbacks, waits or internal frame commits.

Diagnostics contain `{required count (zero if unknown), capacity, errors,
input candidate count}`. Error bits include capacity 1, pair/sample index 4,
invalid state/geometry 32, proxy flags/topology 256, output overflow 512,
unsupported pair 1024, unresolved geometry 2048 and scatter disagreement 4096.
Any upstream or new error publishes zero valid contacts. Overflow reports the
required capacity and never permits a partial manifold solve.

## Validation and remaining integration

`FIDGETS_COMPUTE_ONLY=surface` selects 48 cases with three execution modes:
one query; GPU count restore/movement and repeat; and movement followed by
bounds → broadphase → geometry. `FIDGETS_SURFACE_FIRST_CASE` can select a suffix.
The native and WebGPU harnesses compare with the actual CPU geometry routines,
check exact sample/feature identities, and independently reconstruct witnesses
and signed gaps from the resulting device state. Dimensioned comparisons scale
with the toy size, including the 1e-4-size box. Tests include 129 boxes and
16,385 spheres, rotations/translations, thin/collapsed triangles, poisoned
inactive capacity, malformed active inputs, sticky failures and pool overflow.
The CPU box/surface test also checks tied feature selection over six scales.

The [rigid coupling stage](gpu-rigid-elastic-surfaces.md) now builds body
adjacency from resident dynamic slots. `ElasticSolve` uses
[incidence scheduling](gpu-incidence-schedule.md) for changing shared-node graphs,
and both consumers share the driver rollback gate. Connecting compact generated
contacts has a [GPU owner adapter](gpu-surface-contact-slots.md) for sample
identities and materials. The complete generated-contact chain and an authored
collision scene still need integration/validation. Persistent matching, CCD and the remaining
P0–P9 milestones remain open.
