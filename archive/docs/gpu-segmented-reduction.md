# Resident segmented contribution reduction

`physics_engine/compute/segmented_reduction.*` combines indexed four-component
FP32 contributions for consecutive equal-key runs. Sorting with the existing GPU
radix primitive first groups contributions by body, node or cell. This is an
accumulation building block: force generation, solver application and physical
cross-material coupling are still separate required work.

## Data and ownership

Allocations use the existing 16-byte `Storage` record ABI. `setup(capacity)` retains
prefix, tile-total, error and output buffers plus immutable parameters.
Capacity is 1..1,048,576; compute and eight storage bindings are required. WebGL2
is explicitly unsupported. Call outside a Sokol pass, with separate capacity-sized
keys/values and one-record metadata. Inputs must not alias each other or this
workspace. Setup/shutdown invalidates result references; later sums overwrite them.

| Allocation | Meaning |
| --- | --- |
| Keys | x = group key; y = index into values; z/w ignored |
| Values | Four FP32 component bit patterns in four unsigned words |
| Metadata | x = input count; y = segment count; z = sticky error mask; w preserved |
| Output segments | x = key; y = begin in ordered input; z = length; w = zero |
| Output sums | Four FP32 component bit patterns per output segment |

Only keys `[0, metadata.x)` are active. Value indices can address **any** entry
below capacity, including entries beyond active key count. Producers must initialize
all referenced values. Unreferenced values and inactive keys are never consumed.
Zero-valued contributions still belong to segments; empty input has no segments.
Equal keys separated by another key remain separate runs unless sorted first.

```cpp
const Storage& ordered = worklists.radix_sort(keys, metadata);
SegmentResult result = reductions.sum(ordered, contributions, metadata);
// A GPU consumer reads result.segments/result.sums and metadata.y,
// masking all uses if metadata.z != 0.
```

Neither operation commits or waits; the caller submits normally. The reducer
preserves input count. `Primitives::use_output_count` separately promotes segment
count on the device when a downstream consumer needs that convention.

## Execution and ordering

For capacities through 16,384, prepare and the leaf gather/scan are followed
by one workgroup that scans tile totals, applies offsets, folds every error,
publishes the count and scatters results. It uses the same padded 128-lane tree
and gates all outputs on the complete error reduction. Larger capacities use
the hierarchical schedule below. Both paths use device active masks, no floating-point atomics,
subgroups, global spin barriers or CPU counter queries. All parameters reside in
precreated, 256-byte-aligned storage views, eliminating per-dispatch uniform uploads.

| Pass | Reads | Writes | Ordered after |
| --- | --- | --- | --- |
| Prepare | Metadata, capacity | Result count, capacity error | Producer/sort |
| Gather and inclusive leaf scan | Keys, indexed values, metadata | Prefixes and tile totals | Prepare |
| Inclusive parent scan, each level | Level vectors/controls, size | Prefixes and tile totals | Child scan |
| Offset, descending levels | Local prefix and preceding parent prefix | Global prefixes | Parent offset/top scan |
| Error fold, ascending levels | Final prefix errors and child error summaries | Tile error summaries | All offsets |
| Publish count/error | Root head count, error summary, metadata | Segment count or zero; sticky errors | Error fold |
| Scatter | Keys, leaf prefixes/controls, metadata | Compact ranges and vectors | Publish count/error |

Controls carry `has_head`, `errors`, `last_head_index`, and `head_count`. The ordered
combination of a left and right interval keeps the right vector when it contains
a head, otherwise adds the two vectors. It ORs flags, selects the most recent head
index and adds head counts. This is associative in exact arithmetic; FP32 results
depend on the specified tree. Resetting a vector at a head must not discard counts
or errors belonging to earlier runs.

The leaf scan gathers directly into shared memory, avoiding two capacity-sized
intermediate allocations and one dispatch. Leaf and parent kernels share the same
scan function to preserve summation order and overflow checks.

Each 128-lane tile uses an inclusive doubling scan with shared-memory barriers
before and after writes. Tile totals recursively cross workgroups; descending
offset passes complete prefixes. Each run tail writes once to `head_count - 1`,
using its last head index for the range. There is no separate compaction pass.
Every global dependency is a separate dispatch. Recycled storage is conservatively
declared read/write for the pinned Sokol GL hazard tracker; immutable parameters
remain read-only. See [integer primitive ordering](gpu-compute-primitives.md).

## Numerical and failure policy

| Error mask | Meaning |
| --- | --- |
| 0x1 | Active count exceeds capacity |
| 0x2 | Upstream integer-sum overflow, preserved |
| 0x4 | Contribution index outside capacity |
| 0x8 | Referenced infinity or NaN bit pattern |
| 0x10 | Intermediate sum exceeds finite FP32 range or is non-finite |

Other producer bits persist. Indices are checked before loading. NaN/infinity
exponent bits are checked as integers before converting a value to floating point.
Invalid contributions enter scratch as zero plus an error flag. Resetting at a
segment head preserves errors from earlier segments.

WGSL permits indeterminate results from runtime non-finite operations, does not
fix a rounding mode, and permits subnormal flushing. Post-hoc infinity checks alone
are insufficient for a portable failure policy. See the
[WGSL floating-point rules](https://www.w3.org/TR/WGSL/#floating-point-evaluation).

The reducer checks the exact finite-range gap before equal-sign addition. Only
an exponent-254 operand can make a finite pair exceed `FLT_MAX`; the remaining
gap is an integer of at most 23 bits times 2^104, exactly representable. Comparing
the smaller operand's magnitude bits to this gap avoids evaluating an unsafe sum.
`FLT_MAX + smallest_normal` is deliberately rejected even if a particular GPU
would round it back to `FLT_MAX`. Opposite-sign cancellation and exactly
representable sums at `FLT_MAX` remain valid.

Subnormal inputs and intermediate results explicitly become positive zero. This
does not promise to preserve arbitrarily tiny signals or match a CPU integrator's
underflow behavior. Producers still need meaningful units and calibrated ranges.
A final finite check remains defensive; general results use tolerance comparisons,
not a claim of bit-identical behavior across GPUs.

Error reduction examines **all prefix levels after offsets**. A root total alone
would miss a prefix that overflows before later cancellation. A fixture places
`3e38` in one tile and `+3e38, -3e38` in the next to verify this. Errors publish
zero count and suppress scatter; all output is invalid while metadata.z is nonzero,
including old contents that remain allocated. World solve/commit masking, rollback,
capacity recovery and asynchronous reporting are required integration work.

## Cost and validation

At capacity 65,537, reduction retains 4,236,880 bytes and submits 11 dispatches.
This excludes caller buffers, the sort workspace, Sokol resources and driver
allocations. `resident_bytes()` reports owned storage. The tile scan has seven
doubling steps; work is linear in capacity with that fixed tile factor. The fused gather saves 32 bytes per capacity entry. Whole-sandbox timings remain
6.5% of real time in the final paired comparison (6.4% for the prior code); no
significant throughput gain is claimed for this change.

Native and browser fixtures each run 306 reduction operations. The 34 original
data cases run at their original capacities and again at capacities 2,048 and
16,384. Each runs unsorted, after GPU sorting, and after GPU sorting with two
reductions reusing the workspace. Linux software OpenGL execution uses the existing CI command;
native Metal/D3D11 runtime parity remains untested.

Independent C++/JavaScript references accumulate prescribed FP32 inputs in double
precision and compare keys, ranges and counts exactly. Ordinary components use
an error bound of max(2e-6, 32 float epsilons × sum of input magnitudes). Cases cover
65,537-element runs, 128/16,384 boundaries, repeated non-adjacent keys, zero runs,
permuted indices, inactive poisoned values, cancellation, finite-range extremes,
combined errors, subnormal policy and output reuse. Representable extreme/zero
cases have exact checks. Paired equal/opposite contributions routed to 62 keys
also check the net returned vector within 0.01; this tests accumulation, not a
full physics conservation gate.

Parity readback occurs only after execution stops. The browser independently
requires zero allocations, uploads, copies, maps and queue waits during each chain.
Use the existing [GPU fixture commands](gpu-compute-primitives.md#validation);
set `FIDGETS_COMPUTE_ONLY=reductions` to run just this family on either backend.
The browser additionally checks the exact reduction dispatch count: three for
capacities through 16,384, and three per hierarchy level plus two otherwise.
Measured device results are recorded in the implementation progress document.
