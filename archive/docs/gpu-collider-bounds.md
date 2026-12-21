# Bounds from resident collider state

`compute/bounds.*` converts indexed device poses and vertices into conservative
AABBs consumable by [the GPU broadphase](gpu-broadphase.md). The state → bounds →
candidate chain requires no CPU reconstruction or freshly read device counts.
The [rigid narrowphase](gpu-narrowphase.md) now consumes the resulting sphere/box
candidates. General world integration and deforming-surface narrowphase remain
required.

## Layout and supported geometry

`ColliderBounds::setup({proxy_capacity, sample_capacity})` retains output,
hierarchical error scratch, parameter buffers, views and three compute programs.
Both capacities are 1–524,288. The Sokol context must support compute and eight
storage bindings, with room for these programs/resources alongside other stages.
Setup failure returns false. Destruction must precede graphics shutdown.

Each current/previous state buffer contains two SoA ranges of 16-byte records:

- `[0, sample_capacity)`: FP32 position xyz; w ignored.
- `[sample_capacity, 2*sample_capacity)`: FP32 quaternion xyzw.

A box reads its current quaternion. Other kinds do not read quaternion records;
unused records can be uninitialised. Swept box envelopes cover every orientation
and therefore do not read either endpoint quaternion. Only swept proxies read
previous positions. Arrays remain device-owned and can be written by an upstream
solver or producer before the bounds pass. Position and orientation storage share
a buffer to fit the portable eight-binding budget.

Proxy and geometry buffers each have at least proxy-capacity 16-byte records:

| Kind | Proxy x | Proxy y/z/w | Geometry xyz | Geometry w |
| --- | --- | --- | --- | --- |
| Sphere | 0 | Centre sample / ignored / ignored | Positive radius / ignored / ignored | Nonnegative margin |
| Box | 1 | Centre/rotation sample / ignored / ignored | Positive half extents | Nonnegative margin |
| Triangle | 2 | Three position samples | Ignored | Nonnegative margin |
| Segment | 3 | Two position samples / ignored | Nonnegative capsule radius / ignored / ignored | Nonnegative margin |

Bit `0x100` of proxy x selects swept bounds. Other bits are invalid. Triangles and
segments may be degenerate; their envelope remains valid. Surface topology can
share position samples between proxies. Compound objects can eventually emit
multiple proxies, but rigid-local transforms and compound ownership/filtering are
not implemented here.

Metadata is one record: **active proxy count, output count, sticky errors, active
sample count**. Both input counts are preserved, and every referenced sample must
be below the active sample count. Capacity-sized dispatches ignore inactive
proxies; padding can contain poisoned indices and NaNs. `metadata.w` has a defined
caller-owned meaning here, and the downstream broadphase preserves it unchanged.

`build(proxies, geometry, current, previous, metadata)` requires distinct input
allocations with the described capacities. Output or scratch aliases are rejected
before submission. It returns retained minimum/maximum buffers with FP32 xyz bits.
Minimum w contains a per-proxy validation flag; maximum w is zero. The broadphase
ignores these w components and consumes the globally reduced metadata error.
Consumers must reject the entire result whenever metadata z is nonzero.

## Envelopes and numerical range

Current spheres/segments expand centre or endpoint bounds by radius and margin.
Current boxes use `abs(R) * half_extents`; the quaternion is normalised with a
maximum-component scale first, avoiding overflow from squaring large finite
quaternion components. A quaternion must have a normal, nonzero maximum component.
Triangles use the coordinate-wise vertex extrema plus margin.

Swept spheres, triangles and segments union current/previous position extrema,
covering linear centre/vertex trajectories. Swept boxes union centre endpoints
and expand by the half-diagonal radius plus margin. This contains arbitrary
intermediate box rotations; merely unioning endpoint oriented-box bounds would
miss some rotating corners. Curved centre/vertex trajectories require a different
envelope or smaller motion intervals. These are broadphase envelopes, not impact
times, narrowphase contacts or a complete CCD guarantee.

Position coordinates, radii, half extents and margins must have magnitude at most
`2^60`. Raw-bit checks reject nonfinite and out-of-range data before arithmetic;
this leaves ample finite headroom for squared radii and bounds expansion without
depending on nonfinite-result propagation. Quaternion components have the full
finite FP32 range, subject to the normal maximum component rule above.

Each envelope expands further by
`64 * FLT_EPSILON * (maximum_absolute_position + maximum_extent) + FLT_MIN`.
The extent includes margin. This covers ordinary FP32 evaluation error and
subnormal FTZ displacement conservatively in the checked fixtures. Padding grows
with coordinate magnitude and may add false-positive candidates far from the
origin. It is a numerical broadphase allowance, not physical contact compliance
or a universal accuracy claim for every backend. Narrowphase must use the actual
shape geometry. Independent double geometry checks require containment and bound
extra expansion by twice this relative allowance plus a small normal floor.

## Execution and errors

| Pass | Reads | Writes | Ordering |
| --- | --- | --- | --- |
| Generate | Proxy/geometry, active counts, needed current/previous samples, immutable settings | Minimum/maximum and per-proxy flags | After state producer |
| Error reduction, each level | Child flags, immutable level count | One OR total per 128 inputs | One dispatch per hierarchy level |
| Publish | Root error, metadata | Sticky error and valid output count | After all error levels |
| Broadphase, caller submitted | Generated bounds, filters, metadata | Candidate list and count | After publish |

The reduction uses workgroup memory and barriers, with separate dispatches for
global dependencies. No floating atomics, subgroups, spin waits or host convergence
loop are needed. Data storage declarations conservatively expose read/write
access to the pinned OpenGL hazard tracker; immutable settings are read-only.
Parameters occupy retained 256-byte-aligned views.
At proxy capacity 65,537, bounds generation owns 2,106,512 storage bytes and
submits five dispatches. This excludes caller state/geometry arrays and the
separate broadphase workspace; it is not total GPU memory or a kernel timing.

`build` runs outside an existing Sokol pass and does not commit. It allocates no
buffers, uploads no state or uniforms, performs no readback and waits on no queue.
Input uploads belong to creation/reset/explicit-edit boundaries. The returned
allocations are reused by later calls; inactive output contents are not part of
the valid result.

Errors are sticky: bit 1 means an active count exceeds capacity, bit 4 means a
referenced sample is inactive/out of range, bit 32 means invalid geometry/state
or numeric range, and bit 256 means an unsupported proxy kind/flag. Existing
upstream errors are preserved. The final output count is active proxy count on
success, zero on any error. Downstream broadphase submission preserves the error
and suppresses candidate publication. Accepted-world hold/retry and asynchronous
fault consumption remain separate, unfinished world integration.

## Checks

`tests/bounds_fixture.hpp` and `tests/compute_bounds_browser.cjs` prescribe 41
inputs and run each once, twice with retained outputs, and through a repeated
bounds → broadphase chain. Reference bounds use double geometry, including all
eight independently rotated box corners. Cases include every kind, swept motion,
rotations and quaternion scales, 127/128/129 boundaries, 16,385/65,537 proxies,
inactive poison, a late invalid vertex, invalid kinds/indices/counts/geometry,
signed zero, subnormal state and the declared coordinate limit.

A GPU-only producer moves every second sphere in a 129-proxy fixture between
complete chains. It changes the candidate graph from zero to 64 pairs; neither
the poses nor generated bounds pass through the CPU. The browser harness audits
both chains and the producer together. Explicit paused debug reads verify bounds,
counts, errors and pair sets after execution. Run with the commands in
[GPU compute primitives](gpu-compute-primitives.md). Hardware results are recorded
in [implementation progress](unified-physics-engine-progress.md).
