# Resident rigid contact geometry

`compute/narrowphase.*` turns canonical device candidate pairs into discrete
sphere–sphere, sphere–box and box–box contact manifolds. It consumes the indexed
state/geometry layout from [collider bounds](gpu-collider-bounds.md), and can
follow [GPU broadphase](gpu-broadphase.md) without observing a device count on the
CPU. This stage generates geometry; it does not yet solve contacts or run a
general GPU `PhysicsWorld`.

## Ownership and layout

`Narrowphase::setup({proxy_capacity, sample_capacity, pair_capacity,
contact_capacity})` allocates reusable pools. Proxy/sample capacities are
1–524,288, pair capacity 1–1,048,576 and contact capacity 1–262,144. Eight storage
bindings and compute are required. Setup returns false on unsupported limits or
allocation failure. The caller must budget Sokol's program/view pools for all
coexisting stages, and destroy this workspace before graphics shutdown.

`build(proxies, geometry, current, pairs, metadata)` accepts distinct allocations.
Proxies, geometry and current state use the bounds-stage layout; pairs contain
canonical original proxy indices x < y, with zero z/w. Metadata contains active
proxy count x, candidate count y, sticky errors z and active sample count w.
Input pairs must also be unique; the shared broadphase guarantees this. This
stage preserves candidate ownership and does not deduplicate arbitrary external
pair lists.
On return, only y changes meaning: it becomes the valid contact count. Repeating
the call on the same candidates therefore requires restoring their count on the
device or running a new broadphase first. x/w and upstream errors are preserved.

Each contact uses four 16-byte records in the retained output buffer:

| Record | xyz | w |
| --- | --- | --- |
| 0, integer words | Proxy A, proxy B, reference feature token | 0 |
| 1, FP32 bits | World-space witness on A | 0 |
| 2, FP32 bits | World-space witness on B | 0 |
| 3, FP32 bits | Unit normal from A toward B | Signed separation `dot(B-A, normal)` |

Negative separation means penetration. Output is compacted in input candidate
order; local manifold order follows the selected face clipping or edge case.
Geometry is evaluated in a frame translated to body A to reduce cancellation,
then witnesses return to world coordinates. Local lever arms and world inertia
will be used by the later rigid solve; the witnesses alone are not impulses.

The feature token retains the CPU reference convention: a sphere token, face
selection plus clipped vertex ordinal, or the two selected edge axes. It is
**not** a complete persistent-contact identity. The separate
[contact cache](gpu-contact-cache.md) maps collider/body generations and matches
local anchors when clipping order changes, instead of relying on the token alone.
Its world adapter and contact-force solver remain unfinished.

## Contact algorithms and current limits

Sphere contacts use the centre distance or the closest point in box-local space.
A sphere inside a box selects its nearest face. Coincident/near-coincident
centres have the reference's deterministic normal fallback. Sphere contact
eligibility uses the sum of the two geometry margins; witnesses remain on the
physical sphere/box surfaces.

Box–box geometry uses fifteen separating-axis tests, with separate face/edge
selection and the reference's face preference. Face manifolds clip an incident
quad against the reference face's four side planes. Edge contacts use closest
points on selected support edges. Up to eight distinct contacts are retained.
Box–box eligibility currently uses discrete overlap, matching the retained CPU
reference; geometry margins expand broadphase coverage but do not create separated
box–box speculative contacts. This distinction must remain explicit when the
world material/contact policy is connected.

The SAT/clipping implementation is adapted from
[`third_party/avbd/collide.cpp`](../third_party/avbd/collide.cpp); its Chris Giles
copyright and permission notice are retained in the shader source. The vendor
code itself is unchanged. Engine changes include translated-frame evaluation,
scaled quaternion normalisation, scaled edge-distance products, explicit pool
faults and device count/compaction. Fixed SAT, plane, merge and normal-fallback
tolerances remain inherited from the reference and need operating-range testing
with the full rigid solve. They do not imply scale-independent accuracy.

Raw-bit validation accepts finite coordinates/dimensions within the bounds
stage's `2^60` arithmetic envelope. Radii/half extents must be positive, margins
nonnegative, and box quaternions must have a normal, nonzero maximum component.
Scaling prevents overflow in quaternion normalisation and quartic segment
products. This broad arithmetic envelope is not a validated physical operating
range for arbitrarily small shapes or widely separated scales. Shader compiler
rounding/FTZ and reference tolerances remain relevant.

Triangles, segments and all other unsupported candidate pair types produce an
explicit error, invalidating the complete result. General GPU-world creation
remains unsupported, so no scene can silently select this partial stage as a
complete GPU engine. Narrowphase evaluates current state even when broadphase
used swept bounds; time of impact, full CCD, deforming-surface contact, compounds
and self-contact are still required work.

## Execution and capacity failure

The build schedule uses persistent buffers and capacity-sized device masks:

1. Preserve the candidate count in device control/diagnostics and validate counts.
2. Generate each candidate's local manifold to count contacts and record errors.
3. Reduce all errors through 128-lane workgroups and separate global levels.
4. Scan contact counts into output offsets with the shared primitive workspace.
5. Gate on total capacity/error; combine reserved offsets with their exact counts.
6. Recompute each manifold and scatter into its unique reserved range.
7. Reduce scatter errors and publish the contact count only after all checks.

Scatter compares its manifold count against the previously counted range before
writing. A disagreement or new geometry error suppresses that pair's scatter and
invalidates the entire published result after the final reduction. Other records
may already have been written, but no partial contact set is exposed as valid.
Local polygon/contact array exhaustion is also an error, never silent truncation.

All pass data declarations conservatively expose read/write access to the pinned
OpenGL hazard tracker. Settings are immutable, retained, 256-byte-aligned storage
views. Workgroup barriers only coordinate local error reductions; every global
dependency has a dispatch boundary. There are no floating atomics, subgroups,
spin waits, allocations, state/uniform uploads, readbacks or commits in `build`.
The manifold scratch arrays are invocation-private. This also avoids a pinned
SPIR-V/WGSL translation failure for aggregate function-local manifold arguments.

| Error | Meaning |
| --- | --- |
| 1 | Proxy/sample/candidate count exceeds configured capacity |
| 4 | Invalid candidate indices/padding or inactive sample reference |
| 32 | Invalid geometry, pose, quaternion or numeric range |
| 256 | Invalid proxy kind/flag encoding |
| 512 | Complete contact count exceeds output pool |
| 1024 | Unsupported candidate shape pair |
| 2048 | Local polygon/manifold capacity exceeded |
| 4096 | Count/scatter manifold disagreement |

Upstream flags and scan overflow also remain sticky. Diagnostics contain required
contact count (zero if unknown), pool capacity, errors and original candidate
count. A pool-only failure preserves the complete required count on that build;
a repeated build with an existing fault reports unknown. Every fault publishes
zero valid contacts. World hold/retry, asynchronous pool growth and fault delivery
are not implemented by this geometry stage.

At 65,537 candidates and a 262,144-contact pool, `resident_bytes()` reports
22,056,112 storage bytes, including the owned scan workspace. It excludes caller
state, bounds, broadphase and driver allocations. Recomputing manifolds avoids a
worst-case intermediate contact array, at the cost of duplicated geometry work.
No GPU speedup or timing claim follows from this memory measurement.

## Executable checks

The 42 fixtures run raw candidates once, repeat them after device count restore,
and—for valid inputs—repeat through state → bounds → broadphase → narrowphase.
Fault inputs repeat the raw path to preserve the injected invalid candidates.
A GPU-only position edit changes a sphere pair from zero to one contact between
calls. There is no intervening host pose or contact-count query.

Checks cover sphere separation/touch/margin/containment, rotated boxes, face and
edge manifolds, a 64-pair orientation sweep, mixed pairs across 127/128/129,
16,385/65,537 candidates, poisoned padding, late invalid state, unsupported pairs,
bad counts/indices/quaternions/dimensions, translated geometry, repeated buffers
and contact-pool exhaustion. Both native and browser fixtures use the separately
compiled retained CPU collision routines as a paused parity oracle, evaluated
before the execution audit; production never runs this CPU mirror. Contact
participants and counts match exactly, with unit-normal/separation checks and
tolerance-based matching of witness/normal geometry within each pair. Feature
tokens are not required to match bit-for-bit across numerically different
clipping decisions.

Run the full suite using [GPU compute fixture commands](gpu-compute-primitives.md).
For focused browser debugging, set `FIDGETS_COMPUTE_ONLY=narrowphase`; this skips
earlier fixture families and does not constitute the full regression run.
Hardware results and untested targets are tracked in
[implementation progress](unified-physics-engine-progress.md).
