# Resident DEM neighbours and friction history

`compute::DemNeighbors` and `compute::DemHistoryCache` provide the search and
persistence stages for the shared granular solver. Both use preallocated device
buffers and the existing stable GPU radix sort. They now feed a
[resident grain step](gpu-dem-grain-step.md) with contact assembly, force/torque
reduction and integration. Rigid/elastic boundaries and shared-world hookup remain.

## Neighbour generation

Input spheres contain FP32 position and radius. Identity records contain slot
generation and an alive flag; the slot index is the buffer index. Separate filter
records contain category, mask and signed group. Metadata carries the used slot
prefix, output contact count, sticky error bits and an opaque caller word.

Validation ignores sphere/filter payload for inactive slots and outside the
prefix. Live positions must be finite and within ±1024 m, radii between 1e-5 and
100 m, and generations nonzero. Radius reduction uses integer `atomicMax` on
positive FP32 bits. A second dispatch rounds twice the maximum live radius up to
a power of two. Scaling positions by this width is exact in FP32; this avoids
division-rounding gaps between neighbouring cells. Cell coordinates use signed
integers without clamping. An empty live set uses width 1 m.

Each live cell receives a 31-bit hash and its original slot index. Inactive keys
sort after live hashes. Each grain searches all 27 adjacent cell coordinates via
binary search into the sorted hash array, checking full coordinates after hashing.
Hash collisions therefore neither merge distant cells nor introduce duplicate
contacts. Exact sphere overlap and the shared symmetric collision filters select
contacts. Only slot A < slot B emits a pair, carrying both generations.

Counting and scattering run the same bounded search. A GPU exclusive scan assigns
disjoint output ranges; scattering begins only after count, traversal and capacity
checks pass. Output order is deterministic for unchanged input, though pairs are
not globally sorted by both slots. Strict tangency is excluded, matching the CPU
DEM overlap rule. This is discrete contact generation, not swept collision.

The visit budget counts each inspected hash-bucket entry across all 27 queries,
including filtered objects, self and hash collisions. It bounds work rather than
the number of physical contacts. Overflow rejects the whole result, sets the
active output count to zero and preserves the previous pair buffer. The metadata
input prefix and opaque word are preserved. Diagnostics contain cell-width bits,
required contacts when known, error bits and configured visit budget. A sticky
previous failure makes the required count unknown on the next build.

Capacities are 1–131,072 grain slots, 1–1,048,576 pairs and 1–1,048,576 visits per
query. Largest-radius cells remain conservative for mixed sizes; extreme size
ratios can make them inefficient. Hierarchical grids and boundary queries remain
future work. Input buffers must remain stable throughout a build.

## Persistent contact identity

The history cache accepts three 16-byte records per contact, packing the CPU
nine-word key followed by three zero padding words:

```text
grain_A_slot, grain_A_generation, B_kind, B_slot
B_generation, feature_0, feature_1, feature_2
side, 0, 0, 0
```

B kind is grain (0), rigid (1) or elastic mesh (2). Grain pairs require canonical
slot order. Unused features are `UINT32_MAX`; elastic node features are strictly
sorted, with side distinguishing triangle orientation. Full key comparison,
including generations and features, resolves hash collisions. These keys are
world-local: recreate the cache when replacing its owning world. The cache does
not infer live topology from keys; upstream generation must validate owner handles.

`prepare` hashes/sorts new keys, rejects duplicate identities, matches accepted
previous keys and gathers their two-record normal/displacement history into the
new contact order. New identities receive inactive zero history. Searches through
colliding hash buckets share a bounded per-query visit budget; exhaustion rejects
instead of truncating matching. The public match-index diagnostic uses sorted
position order; working history uses original contact order.

The law evaluates using this working history. For repeated outer iterations,
prepare again from accepted history before evaluating, or preserve a separate
interval-start snapshot. Do not repeatedly advance already-updated tangential
history within one interval. Accepted empty contact sets retire all history.

Publication follows the common acceptance contract:

1. Prepare contacts and evaluate each domain into private working state.
2. Call history `validate`, which checks active normal/displacement data and
   merges failures into the common metadata without publishing.
3. Validate every other participating domain and merge their errors into the
   same gate before any domain commits.
4. Call `commit`; it refreshes late parent errors, then publishes keys, sorted
   indices, history and accepted count only if the gate is clear.

The cache requires the same metadata buffer for prepare, validate and commit.
Keys must stay allocated and unchanged until commit. Working history and active
count must remain unchanged between validation and publication; only additional
sticky error flags may arrive. A failure preserves the complete accepted cache
bit-for-bit. Re-preparing after a failed interval starts from accepted history.
Capacities are 1–262,144 contacts and up to 1,048,576 bucket visits per query.

No stage allocates, uploads state, reads counters or waits for GPU completion
during execution. Constant parameters are uploaded at setup. Kernels use at most
eight storage bindings and no floating-point atomics. `resident_bytes()` includes
owned sorting/scanning workspaces; setup failure releases partial allocations.

## Verification and reproduction

The combined fixture now has 384 checks: 123 neighbour checks, 90 history checks,
60 contact-law checks and 111 connected grain-dynamics checks. All 384 passed on
NVIDIA OpenGL, Mesa llvmpipe and browser WebGPU. The combined WebGPU audit recorded
1,010,530 dispatches and zero execution-time
buffer allocations, state uploads, uniform uploads, readbacks or waits.
The neighbour oracle enumerates all sphere pairs on the
CPU without cells or hashes; its largest case contains 16,385 slots. Cases include
workgroup boundaries, 10,000:1 radius ratios, negative/large coordinates, minimum
radii, deliberate hash collisions, poisoned inactive slots, masks/groups and safe
overflow. Device-side edits change live radii, generations, filters and membership
between searches. Failed searches preserve previous pair buffers.

History tests run the actual GPU contact law through the cache and compare with
an independent CPU map keyed by full identity. Reordering, new/removed contacts,
generation reuse, rigid/mesh feature changes, hash collisions, duplicate keys,
malformed counts, empty intervals, late failure after validation and retry are
covered. Rejected saved keys, history and metadata are compared bit-for-bit with
device snapshots, in addition to numerical reference checks.

Run from the repository root, after building `fidgets_compute_tests`:

```sh
FIDGETS_COMPUTE_ONLY=dem_pipeline fidgets/build/native/fidgets_compute_tests
LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa \
  FIDGETS_COMPUTE_ONLY=dem_pipeline fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=dem_pipeline \
  FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright \
  node fidgets/tests/compute_browser.cjs \
  http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

Individual focus values are `dem_neighbors`, `dem_history` and `dem`. Debug
readbacks occur explicitly after the audited execution interval. Evidence is
under `build/validation/gpu-dem-neighbors-history/` for the initial stages and
`build/validation/gpu-dem-grain-step/` for the current combined run. Generated headers cover
GLSL, HLSL, Metal and WGSL; generation alone does not establish runtime behavior
on native D3D/Metal. Numerical fixtures do not establish a frame-rate target,
long-run residency, dense-pile calibration or P4 completion.
