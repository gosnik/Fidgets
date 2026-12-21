# Resident GPU AABB broadphase

`src/physics_engine/compute/broadphase.*` generates conservative candidate pairs
from device AABBs and collision filters. It uses the shared radix sort and scan
workspace, with a balanced binary tree over Morton-sorted leaves. It is an engine
building block for P3, not a complete collision solver or general GPU world.

## Input, output and ownership

Call `setup({object_capacity, pair_capacity, max_visits_per_query})` at a declared
allocation boundary. Object capacity is 1–524,288, pair capacity 1–1,048,576, and
the requested visit budget 1–1,048,576. Setup clips the visit budget to the tree's
node count. Compute and eight storage bindings per stage are required. Allocation
or unsupported capability returns false; destroy the workspace before Sokol.

`build(minimum, maximum, filters, metadata)` accepts separate `Storage` buffers.
The first three contain at least object-capacity records; metadata has one record.
Inputs cannot alias each other or this workspace. Each record is 16 bytes:

| Buffer | x | y | z | w |
| --- | --- | --- | --- | --- |
| Minimum / maximum | FP32 x bits | FP32 y bits | FP32 z bits | Ignored |
| Filters | Category bits | Mask bits | Signed group, two's-complement bits | Reserved |
| Metadata | Active input count, preserved | Output pair count | Sticky errors | Preserved |
| Output pairs | Smaller original input index | Larger original input index | 0 | 0 |
| Diagnostics | Required pairs, or 0 if unknown | Pair capacity | Errors | Actual visit budget |

Both masks must allow a pair unless the two objects have the same nonzero group:
positive groups include the pair, negative groups exclude it. Touching AABBs
overlap. Each eligible pair appears exactly once. Output order follows the sorted
queries and their tree traversal; it is not a globally sorted pair-key array.
The indices refer to original input slots. Generation-checked world IDs, shape
features and persistent friction history must be supplied by later stages.

The output allocation survives repeated builds, but its contents are overwritten.
Only the first `metadata.y` records are valid, and only when `metadata.z == 0`.
Stale tail records are deliberately not cleared. All active bounds must be finite
and ordered; padding beyond the GPU active count is ignored, including poisoned
NaN padding. Signed zeros compare equally. Subnormal lower/upper endpoints are
rounded outward to zero or the nearest signed normal boundary. This avoids losing
pairs on flush-to-zero backends; conservative extra pairs near zero are allowed.
Bounds are validated by raw bits before floating-point arithmetic.

## Pass dependencies

Let P be the next power of two at least as large as object capacity. The complete
heap has `2P-1` nodes. A node stores its AABB, the last active sorted leaf position
plus one, and propagated validation flags. An empty subtree has no active position.

| Stage | Reads | Writes | Global ordering |
| --- | --- | --- | --- |
| Prepare | Metadata, immutable parameters | Output count, capacity error, reset diagnostics | Before bounds work |
| Original leaves | Input bounds, metadata | Heap leaves | Before first parent level |
| Parent levels | Child bounds and flags | Disjoint parent range | One dispatch per level |
| Root validation | Root flags | Metadata error | Before spatial keys |
| Spatial keys | Root/leaf bounds, metadata | 30-bit Morton keys and input indices | Before radix sort |
| Radix sort | Keys, metadata | Stable sorted keys, scratch, counts | Shared primitive dispatch sequence |
| Sorted tree | Input bounds, sorted indices, metadata | Leaves, then parents, then root error | Same level boundaries as above |
| Count queries | Sorted tree/keys, filters, metadata | Per-query counts, atomic integer traversal error | Before prefix scan |
| Exclusive scan | Counts, metadata | Per-query offsets and total count | Shared primitive dispatch sequence |
| Finish | Total, diagnostic flags | Valid count or error; required capacity | Before scatter |
| Scatter queries | Same immutable tree/filters, offsets, metadata | Unique candidate ranges | Before downstream consumers |

Key construction scales the finite root and leaf coordinates before subtraction
to avoid overflow across the full FP32 range. Quantisation only determines order;
overlap checks use the unquantised conservative bounds. Queries descend a heap
without a per-thread stack. Subtrees containing only the query itself or earlier
sorted leaves are pruned, so no duplicate or self-pair is emitted. Counting and
scattering repeat the same traversal, with no intervening source edits.

Workgroup barriers do not stand in for global dependencies. Sokol dispatch/pass
ordering supplies those boundaries. Data storage declarations conservatively use
read/write access for the pinned OpenGL adapter's hazard tracking; immutable
parameter views are read-only. The only atomic operation here is integer OR of a
fault flag. There are no floating atomics, subgroups or cross-workgroup spin waits.

## Residency and failure contract

`build` submits a bounded, capacity-masked schedule outside a caller-owned Sokol
pass; it does not commit. It allocates no buffers, uploads no data or uniforms,
maps no buffers and reads no device counters. Capacity-dependent constants occupy
retained storage views aligned to 256 bytes. The private primitive workspace has
distinct capture labels so it can coexist with standalone work lists.

The schedule and memory depend on configured capacity, not a freshly read active
count. Tree traversal is bounded per query. Coincident/large overlapping boxes can
still require quadratic pair work; Morton ordering provides no worst-case
logarithmic query guarantee. Choose capacities and traversal budgets for the
workload and measure them. This implementation does not claim a GPU speedup.

| Error bit | Meaning |
| --- | --- |
| 1 | Active input count exceeds capacity |
| 2 | Candidate total exceeds the unsigned 32-bit scan range |
| 32 | An active AABB contains nonfinite or reversed bounds |
| 64 | Complete candidate count exceeds the pair pool |
| 128 | At least one query exhausted its traversal budget |

Unknown/upstream error bits remain sticky. Every error sets the published pair
count to zero and prevents scattering; no truncated pair list is exposed as
valid. A complete count is retained in diagnostics when the pair pool alone is
too small. Required count is zero if counting was incomplete or already invalid.
Diagnostics describe the current build: another build with a sticky prior error
resets the required count to zero. Clear metadata only at an explicit recovery
boundary. A future world must hold its accepted state and consume a diagnostic
asynchronously before growing a pool/retrying or stopping; that integration is
not implemented by this candidate generator.

`resident_bytes()` includes the tree, keys, query counts, pairs, diagnostics,
parameters and owned primitive scratch. It excludes caller input arrays and
driver allocations. No host mirror of the generated tree or candidate list is
maintained during normal execution.
With capacity 65,537 and a 65,536-pair pool, the fixture reports 15,760,416 owned
storage bytes, including private primitive scratch. This is not GPU process memory
or a performance measurement.

## Executable checks and limits

`tests/broadphase_fixture.hpp` supplies 28 inputs, each built once, twice, and
twice with an intervening GPU producer. The independent CPU oracle uses a
double-precision x-axis sweep, not the Morton hierarchy. The browser oracle in
`tests/compute_broadphase_browser.cjs` reconstructs the prescribed inputs and
independently sweeps them; it does not use GPU pairs to form the expectation.

Cases cover empty/singleton inputs, touching/separated/unequal boxes, 127/128/129
boundaries, 513 mixed boxes, 16,385 and 65,537 objects, dense overlap, masks and
signed groups, pool/traversal faults, invalid bounds/counts, sticky upstream
errors, full-range FP32 coordinates, subnormal bounds and inactive NaN padding.
A GPU-only movement changes the 129-object graph from zero to 64 pairs between
builds. Pair counts, canonical indices, uniqueness, complete sets, error flags,
reserved metadata and retained allocations are checked.

The native `fidgets_compute_tests` executable runs these 84 cases after the
existing integer and reduction fixtures. `tests/compute_browser.cjs` runs them
with its execution-time WebGPU transfer/allocation/wait audit. Setup uploads and
explicit paused diagnostic reads are outside the audit intervals. Use the build
and invocation commands in [GPU compute primitives](gpu-compute-primitives.md).

The [collider bounds producer](gpu-collider-bounds.md) now generates these AABBs
from indexed device poses and vertices, with swept envelopes. A
[rigid narrowphase](gpu-narrowphase.md) now handles sphere/box candidates. Full
surface narrowphase, CCD, persistent contact identities/history, contact solves
and GPU `PhysicsWorld` integration remain required by P3 and the
full engine plan. Hardware results are recorded in the
[implementation progress](unified-physics-engine-progress.md).

## Fused small pools

For at most 256 allocated objects and a visit budget covering the complete tree,
one 128-lane workgroup validates/outward-rounds bounds, constructs stable Morton
order, counts eligible pairs, scans row counts, validates pair capacity, and
emits pairs. Its shared scratch fits within the portable 16 KiB limit. Pair
ordering matches the original sorted-query/depth-first-leaf ordering exactly.
The regression suite compares fused output against a padded 512-object general
path as well as the independent double-precision sweep oracle.

Restricted traversal budgets retain the BVH path and its visit-overflow gate.
Small BVH trees use one shared-memory build dispatch; larger trees retain their
level-by-level reduction. General scatter stops once its validated row count is
satisfied. Sticky errors, required-capacity diagnostics, symmetric filters,
inactive poison handling and no partial publication on overflow are unchanged.
