# Resident MPM contact impulse accumulation

`MpmContactReduce` converts relaxed contact responses into dense grid and rigid
owner totals. Each contact emits two owner keys: grid node g, then rigid owner
G+b. Stable GPU radix sorting groups those keys; the existing segmented reduction
sums linear and angular channels separately. A GPU scatter writes dense owner
buffers. The CPU neither reads a count nor copies any simulation buffer.

Setup allocates two contributions per contact, sorting/reduction workspaces,
G+B records per output channel and setup-only control. Capacity limits are
65,536 contacts, 262,144 grid nodes and 65,536 rigid bodies. Sorting uses only
bits required by the combined owner range. This reuses the established parallel
reduction instead of introducing floating-point atomics or exhaustive per-owner
contact scans. Practical large-world frame times still need measurement.

## Reusing ownership within a solve

`prepare_order(pairs, metadata)` validates and sorts the frozen boundary owners
once. Subsequent `reduce` calls reuse that permutation while gathering the latest
impulses, clearing the dense outputs, and running both segmented reductions and
all numerical/error gates. A GPU metadata record checks the active contribution
count against the prepared ordering. Changing the pair buffer is rejected on the
host; changing its contents requires preparing again. Setup/shutdown invalidates
the cached ordering. Standalone callers that never prepare retain per-call sorting.

`MpmContactSolve` prepares after boundary discovery and repeats preparation for
every solve, including retries. Nothing is cached across changing geometry. The
stable ordering and FP32 reduction tree are unchanged. Two metadata records add
32 bytes of resident storage; preparation introduces no readback or runtime allocation.

## Output and acceptance

`linear()` and `angular()` each contain G grid records followed by B rigid
records. Grid linear xyz is summed impulse and w is summed normal impulse; grid
angular records are zero. Rigid linear xyz is opposite summed impulse and w is
the dissipation lower bound from relaxation. Rigid angular xyz is summed torque
impulse and w is prescribed-boundary work. Fixed/prescribed owners retain their
reaction totals for accounting, even though they must not receive dynamic
velocity updates.

All dense output slots are cleared each call. Input count comes from the
validated contact metadata's y field; excessive counts and invalid owner pairs
reject the operation. Sort/reduction failures are propagated into the same
contact metadata error flag, and errors clear its valid count. Outputs from a
failed operation must not be used, even if one channel finished before the other
failed. Input pairs and per-contact responses remain unchanged. Host allocation
and alias checks precede dispatch.

This stage accumulates proposals only. Applying them to trial grid and rigid
velocities, validating combined energy/travel, refreshing contacts for subsequent
iterations and joining common world acceptance/retry remain required. The
relaxation assumptions require every isolated response to use the same endpoint
state within an iteration.

## Validation

The existing boundary fixtures run reduction twice after discovery, packing,
exchange and relaxation. Native and browser diagnostics independently accumulate
the actual per-contact GPU responses and compare every dense linear/angular
record, including inactive owners and rejected intervals. The 129-body case
contains 208 contacts sharing two grid nodes; the suite also covers empty,
filtered, anchor and upstream-error cases. CPU diagnostic accumulation happens
after the browser residency audit. Existing opposite-impulse and simultaneous
kinetic-energy checks remain enabled.

All 49 combined fixtures passed on native GPU and WebGPU. The browser audit
recorded 47,949 dispatches with zero runtime allocations, uploaded bytes, copies,
maps or waits; one zero-byte Sokol write per fixture is reported separately.
Native, WebGPU and WebGL2 test targets built. The four-language shader header
reproduced exactly; execution coverage is native GL and WebGPU only. Evidence is
under `build/validation/gpu-mpm-contact-reduction/`.
