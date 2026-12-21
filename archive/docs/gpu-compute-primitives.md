# Resident GPU work-list primitives

`physics_engine/compute/primitives.*` is the Sokol backend adapter for reusable
integer work-list operations. It starts P3 infrastructure. It is not yet connected
to `PhysicsWorld`, whose general GPU execution mode still rejects explicitly.
[Segmented floating-point reduction](gpu-segmented-reduction.md) now uses the same
storage/count/error ABI and consumes sorted index lists. The
[GPU broadphase](gpu-broadphase.md) uses private work lists for spatial ordering
and candidate offsets. The [rigid narrowphase](gpu-narrowphase.md) compacts
sphere/box contact geometry. Surface contact and the general rigid, elastic and
material solvers remain required work.

## Device data and ownership

`Storage` owns a storage buffer and its Sokol view. It is movable, not copyable,
and must be destroyed before graphics shutdown. Setup and resize are explicit
allocation/upload boundaries. `Primitives::setup(capacity)` retains extraction
scratch, both radix/compaction output buffers, and every hierarchical scan level.
The optional setup label prefix distinguishes coexisting workspaces in captures;
each hierarchy level also receives a distinct label.
No operation allocates or uploads a record array, reads a device counter, waits
for the queue, or calls `sg_commit`. The caller submits/commits normally.

Both records and metadata have a checked 16-byte layout of four unsigned words:

| Use | x | y | z | w |
| --- | --- | --- | --- | --- |
| Input record | Unsigned sort key | Opaque payload/index | Unsigned scan value | Compaction predicate, nonzero means keep |
| Metadata | Device input count | Device output count or scan total | Sticky error bits | Reserved, preserved |
| Scan result | Exclusive prefix modulo 2³² | Prefix overflow flag | Zero | Zero |

Metadata is a separate one-record allocation. It may be written by an upstream
GPU producer. The host validates allocation sizes and aliases, not its contents.
`exclusive_scan` sums the active input's z words. `compact` preserves whole
records in input order. `radix_sort` stably sorts whole records by 1–32 low key
bits (32 by default). Duplicate keys retain payload order. Results belong to the
workspace; subsequent operations may overwrite them. Setup/shutdown invalidates
all result references. Feed the latest returned buffer into the next operation;
do not assume an older output remains unchanged.
Scan prefixes are scratch and cannot be passed back as record inputs to this
workspace: an internal scan would overwrite them before scatter. Such aliasing is
rejected. External consumers can read them before the next operation, or explicitly
copy/transform them into a separate GPU allocation.

Compaction and sorting leave input count x unchanged and publish output count y.
`use_output_count(metadata)` promotes y to x entirely on the device, allowing:

```cpp
const auto& selected = work.compact(records, metadata);
work.use_output_count(metadata);
const auto& sorted = work.radix_sort(selected, metadata);
// A subsequent kernel consumes sorted with metadata.x/y, masked by metadata.z.
```

Calling the operations requires a live compute-capable Sokol context, at least
five storage bindings and no currently open Sokol pass. WebGL2 reports unsupported;
it does not emulate these kernels under a GPU label. Capacity is explicitly
bounded to 1..1,048,576 records (at most 16 MiB per allocation), keeping dispatch
dimensions within the portable baseline. Zero **active count** is valid.

## Execution and ordering

The schedule depends only on capacity and configured key width. The pinned Sokol
API lacks general indirect dispatch, so dispatches cover capacity while kernels
mask inactive entries using device metadata. A scan tile has 128 lanes. Blelloch
upsweep/downsweep produces tile prefixes and checked totals, recursively scanned
until one total remains. Downward passes add parent offsets. This is linear work
per scan with a logarithmic hierarchy, not a single-workgroup toy limit.

| Pass | Actual reads | Actual writes | Ordered after |
| --- | --- | --- | --- |
| Prepare / count promotion | Metadata | Metadata count/result/error | Upstream producer or previous operation |
| Mark | Records, metadata | Capacity-sized scalar scan input | Prepare or previous radix scatter |
| Tile scan, each level | Level input | Level prefix and tile totals | Mark or preceding scan level |
| Offset, each descending level | Child prefix, parent prefix | Child prefix | Parent offset or final tile scan |
| Total | Final checked tile total, metadata | Metadata total/error | Tile scan hierarchy |
| Scatter | Records, prefix, metadata | Distinct output records | Completed prefix and total |
| Sorted count | Metadata input/error | Metadata output count | Final scatter |

All parameter records are created in one retained buffer during setup, at
256-byte-aligned view offsets. The host selects precreated views for each pass;
no per-dispatch uniform upload occurs. That includes capacity, scan-level sizes,
radix bit selection and count promotion. Parameters are additional reads in the
table above, with no execution-time writes.

Every row/level is a separate dispatch. Workgroup barriers synchronize only a
tile; there is no cross-workgroup spin loop. Shader storage declarations are
conservatively read/write even for logically read-only data inputs; immutable
parameter bindings stay read-only. Inspection and a
failing native fixture showed that the pinned Sokol GL hazard tracker marks prior
**writes**, not prior reads: a count update after scatter could race outstanding
count reads if its declaration remained read-only. Conservative declarations make
that read-to-write reuse visible to the existing barrier tracker. They also cover
scratch recycling between calls. There are no actual concurrent metadata writers:
metadata updates run in one lane of a separate dispatch.

The shaders require neither subgroup features nor floating-point atomics. GLSL
430, HLSL 5, macOS Metal and WGSL are generated by the project's pinned shader
compiler. Real runtime tests remain necessary: that compiler accepted a GLSL name
reserved by current WGSL, which was caught and corrected by browser validation.

## Small work lists (2026-09-17)

Capacities through 2,048 records use a single-workgroup stable bitonic sort,
with original indices breaking equal-key ties. The 1,024-record variant uses
8 KiB of shared memory; the 2,048-record variant uses 16 KiB. Full-width maximum
keys remain distinct from padding. Capacities from 2,049 through 8,192 sort
independent 2,048-record tiles, then merge adjacent runs in one or two dispatches.
Each input record finds its destination by binary search in the other run. Left
runs use lower bounds and right runs use upper bounds, preserving original order
for equal masked keys across tile boundaries. Larger allocations retain radix
sorting. The merge uses the existing alternating output buffers; all parameters
and pipelines are retained at setup.

Marking, checked exclusive scanning and total publication also share one
workgroup through capacity 2,048. Its 16 KiB tree carries overflow flags through
both scan directions. Preparation still validates the device count first;
compaction scatters only after the complete scan has published its error gate.
Larger allocations retain the hierarchical scan. Both paths preserve the same
prefix, metadata, stable ordering and residency contracts. Fixtures cover
2,047/2,048/2,049, 4,095/4,096/4,097 and 8,191/8,192/8,193 boundaries, all 32 key
widths, repeated output reuse, identical maximum keys across partially filled
tiles, empty lists, overflow and poisoned metadata. Native checks cover 1,665
operations; the WebGPU audit covers 769, with zero execution-time state uploads,
allocations, maps, readbacks or waits.

## Failure and capacity policy

Mask 0x1 (`capacity_exceeded`) means input count exceeded the
workspace capacity. Mask 0x2 (`sum_overflow`) means an unsigned
sum exceeded 2³²−1. Other producer errors, including segmented reduction's index
and numerical flags, are preserved. Scan addition carries
a separate overflow flag through all tree levels; wraparound cannot become a
plausible success count. A separate prepare pass flags excess count before any
parallel extraction/scatter. Errors publish zero result count and suppress scatter.
Count promotion also publishes zero input count on error.

**All results are invalid while metadata.z is nonzero**, including scratch and
previous output contents that may remain allocated. Downstream contact/solve/commit
kernels must test that flag. These primitives do not yet implement world rollback,
automatic pool growth or asynchronous error reporting. Those remain mandatory
integration work; observing a flag here is not a completed world overflow policy.
Error bits reset only at an explicit caller-controlled recovery boundary.

## Memory and performance limits

At capacity 65,537 the retained workspace occupies 4,220,944 bytes, excluding the
caller's 1,048,592 bytes of input plus metadata, Sokol uniform/binding resources
and driver allocations. `resident_bytes()` reports workspace storage, not total
GPU process memory. Scratch is reused across scans and radix passes; allocation
does not scale with the number of passes.

The initial radix implementation processes one bit per iteration. At capacity
65,537 a full 32-bit sort submits 258 dispatches; scan submits 8 and compact 9.
This is a correctness/residency baseline, not a demonstrated performance win.
Larger radix digits, lifetime-based scratch aliasing, cached pass schedules and
backend specialization require measurements and the same parity gates. CPU
submission still occurs. Parameter uploads were removed after the audit measured
115,200 bytes of padded WebGPU uniform traffic for a two-sort chain, exceeding
the plan's frame command budget. The final fixture requires both state and
uniform upload traffic to be zero during execution. There are
no GPU timestamps or claimed kernel timings in this fixture.

## Validation

`fidgets_compute_tests` is an explicit graphics executable, separate from the
headless CPU CTest suite. It uses real kernels and independent host sum/filter/
stable-sort comparisons. Fixtures cover capacities 1, 127, 128, 129 and 65,537;
active counts around tile and hierarchy boundaries; poisoned inactive records;
empty/all/partial compaction; repeated/reverse/high-bit keys; every key width;
maximum exact unsigned totals and overflow across tiles; producer errors; excess
capacity; output reuse; and compact → device count promotion → sort.

Native Linux GL performs 703 comparisons, including all key widths in each data
case. `glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT)` and blocking buffer reads are
confined to this test executable after submission. `tests/compute_browser.cjs`
runs 127 WebGPU comparisons, including all key widths at 65,537 records. Its
test-only buffer interception adds COPY_SRC, freezes each result between cases,
then asynchronously copies/maps it. Production buffers and the separate production
residency audit do not gain that usage or readback path.

The browser harness independently checks that each operation or operation chain
has actual compute dispatches and zero new buffers, state/uniform uploads, copies, read
mappings or queue waits **during execution**. Setup/edit uploads and later parity
readback are deliberately outside that interval. This does not substitute for the
full mixed-world 10,000-frame residency/performance gate.

Run from the repository root with the testing server still serving `fidgets/build`:

```sh
cmake --build fidgets/build/native --target fidgets_compute_tests
fidgets/build/native/fidgets_compute_tests
FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright \
  node fidgets/tests/compute_browser.cjs \
  http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

Hardware GL/WebGPU results are recorded in the implementation progress document.
HLSL/Metal source generation and application builds do not prove Windows/macOS
runtime parity; native readback adapters for those platforms remain unfinished.

## Small-pool stable sorting

The initial small-pool optimization used allocations of at most 1,024 records with a stable bitonic
network in one 128-lane workgroup instead of a global scan/scatter for every bit.
This dispatch choice depends only on configured capacity. The active count and
selected key width remain device inputs. Two shared uint arrays hold masked keys
and original indices (8 KiB total); full payload records stay in storage and are
gathered once after sorting. Original indices order equal keys stably and place
valid UINT_MAX keys before padding. The network sorts the active power-of-two
prefix with uniform barrier control. Error/count/preserved-word behavior and
borrowed-output alias rules match the existing path. The current implementation
extends this to 2,048 records, uses tiled sorting through 8,192 records, and
retains multi-workgroup radix passes beyond that.

Additional fixtures exercise 255/256/257, 511/512/513 and 1023/1024/1025 records,
all-equal full-width keys, duplicate keys, partial key widths, compact-then-sort,
repeated borrowed outputs, upstream errors and an overflowing 1,024-record pool.
The browser now tests all 32 widths on the small full/duplicate-key cases too.

## Capacity-specialized fused primitives

Small sorts select 32/128/256/512/1024/2048-record shader variants from the
immutable allocation capacity. Each variant uses the same stable masked-key,
original-index ordering, including UINT_MAX and padding. For capacities up to
2048, one workgroup also validates the active count and publishes metadata:
one dispatch replaces prepare/sort/publish. Larger tiled sorts retain separate
prepare, merge and publication stages.

Small exclusive scans and compaction scans use the corresponding capacity-sized
integer scan tree and include count validation. Their checked addition preserves
overflow flags and inactive-prefix values. No host reads select these paths.
Boundary coverage includes 31/32/33 alongside the existing larger boundaries.
