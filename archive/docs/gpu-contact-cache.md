# Resident rigid contact history

`compute/contact_cache.*` converts narrowphase geometry and generation-checked
collider ownership into persistent rigid contact records and body graph edges.
It matches contacts on the GPU, transports their friction frames and stages
history until the caller accepts the interval. This supplies identity and history
for the [AVBD contact solver](gpu-rigid-contacts.md). The cache itself does not
assemble forces, advance dual variables or enforce the friction cone; those
operations belong to the solver. The resident world uses this cache for its
rigid contacts; broader engine milestones remain unfinished.

## Known-empty contact sets

`prepare(..., known_empty=true)` uses the existing preparation/validation pass
followed by one compact kernel that writes zero keys, inactive match records,
errors and graph/sort/physics metadata. It skips both radix sorts, key conversion,
and the matching/apply/reduction passes. It still validates all allocations,
metadata and match settings and uses the ordinary transactional commit. The GPU rejects a nonzero contact count
with error 1 when this assertion is supplied. Rejection preserves committed
history; a successful empty interval sets its active count to zero without
rewriting inactive history storage. A later nonempty interval rebuilds its pair lookup.

Choose this assertion from immutable topology, not a CPU query of current GPU
contacts. `RigidWorld` enables it when there are no dynamic rigid bodies and no
colliding deformable surfaces: prescribed/prescribed rigid contacts are already
filtered out. Bounds, broadphase, pair filtering, narrowphase and their capacity
and validity checks still run. Grain boundary collisions remain independent.
This removes dispatches without adding buffers or runtime CPU/GPU transfers.

Validation of this path: all 108 cache fixtures and 84 selected world fixtures
passed on native NVIDIA OpenGL and WebGPU. The cache cases include empty sets
larger than one workgroup, disappearance/reappearance, bad settings and a wrong
empty assertion that preserves committed history. The world cases cover
prescribed motion, dynamic contact, grain boundaries, deformable surfaces and
rejected intervals. Case 122's identical 24 prescribed-body intervals decreased
from 3216 to 2880 dispatches (10.4%). This is a dispatch-count result, not a measured
frame-rate improvement. Execution audits retain zero runtime allocations, state
uploads, readbacks and waits. Evidence: `build/validation/gpu-empty-contact-cache/`.

## Inputs and ownership

Creation requires compute, eight storage bindings and capacities N bodies,
P proxies and C contacts: N/P in 1–131,072 and C in 1–65,536. Each contact manifold
is limited to eight points per collider pair, matching the current narrowphase.
Larger manifolds fail explicitly rather than being truncated. All allocations,
zero-initialization and parameter uploads occur in `setup`.

`prepare` takes seven distinct retained allocations:

| Input | Records | Fields |
| --- | --- | --- |
| Narrowphase contacts | 4C | Canonical proxy A/B, feature token, witnesses and normal/separation; see [narrowphase](gpu-narrowphase.md) |
| Owners | P | Integer body slot, body generation, proxy generation, kind (0 sphere, 1 box) |
| Body poses | 2N | Positions xyz/opaque word, then quaternions xyzw |
| Materials | P | FP32 friction coefficient, contact offset, two ignored fields |
| Match settings | 1 | FP32 maximum local-anchor distance, minimum normal cosine, two ignored fields |
| Collision metadata | 1 | Active proxies, contacts, sticky error, active collision samples |
| Physics metadata | 1 | Active bodies, output bodies, sticky error, preserved word |

Owners are the caller's authoritative collider-to-body mapping. Both generations
must be nonzero. References to inactive bodies, noncanonical proxy pairs, two
proxies on the same body, unsupported kinds and invalid numbers fail validation.
The world adapter must update ownership when slots are removed/reused; this
component does not independently own the world's handle table. Multiple proxies
may belong to a body, provided collision filtering removes self-body pairs.
Contact witnesses are transformed into the owning body's local frame.

The feature token is deliberately excluded from persistent identity because
clipping order may change between frames. The API borrows inputs only during
submission, but their device content must remain unchanged until queued reads
complete. The physics metadata allocation must be the same at `commit`.

## Matching and transported history

With up to 2,048 configured contact slots, the GPU inserts each contact into a
bucket keyed by its two proxy IDs. The previous accepted index remains resident.
The matcher compares both full proxy IDs at every link, even when distinct pairs
hash to the same bucket. Every candidate of a matching pair participates in the
same distance and index tie-breaks. Insertion order cannot select the winner.
A ninth point for either matching manifold rejects the step. The matcher also
transports history in the same dispatch. Its writes are confined to the contact's
solver anchors, tangent, multipliers and penalties; matching reads the separate
geometric anchors, identity, material and normal.

Larger capacities use stable sorting and binary searches over old and new pair
ranges. A single packed-key sort covers proxy capacities up to 65,536; larger
proxy capacities use two stable sorts to preserve the complete 32-bit IDs.

A candidate requires equal proxy generations, body slots/generations, shape kinds
and the effective friction/offset law. Its normals must meet the cosine threshold,
and both local geometric anchors must lie within the configured match distance.
Distance is the sum of the two squared local-anchor differences. Each new point
chooses its nearest old point, with old index breaking exact ties. It inherits
history only if it is also that old point's nearest eligible new point, with new
index breaking ties. Thus an old history has at most one new owner. Ambiguous
unmatched contacts start cold; this is not a maximum-cardinality assignment.

Matched frames use the minimum rotation between old and new normals to transport
the tangent, followed by orthonormalization. Multipliers and anisotropic penalty
components retain their coordinates in that transported frame. This is an
explicit change from blindly copying components into an unrelated freshly chosen
tangent basis. It preserves the vector's normal/tangential decomposition under
normal rotation. The minimum cosine lies in [0, 1], avoiding antiparallel transport.

For a sticking box–box contact, solver anchors retain the previous attachment
locations. Spheres and sliding contacts use newly generated anchors. Matching
always uses the refreshed geometric anchors, which are stored separately from
the sticking anchors. Material changes, handle reuse, incompatible normals and
distant witnesses discard history. An accepted empty contact set retires all old
entries; a later recontact starts cold.

The solver remains responsible for warming/scaling AVBD multipliers, updating
penalties, projecting friction, deciding stick/slip and validating its writes.
These multipliers are not generic stored impulses or DEM tangential displacement.

## Working record layout

Each contact uses eleven consecutive 16-byte records in both working and committed
buffers. All numeric vectors are FP32 bits.

| Record | xyz | w |
| --- | --- | --- |
| 0, integer | Proxy A, proxy B, proxy generation A | Proxy generation B |
| 1, integer | Body A, body B, body generation A | Body generation B |
| 2 | Refreshed local anchor A | Integer shape kind A |
| 3 | Refreshed local anchor B | Integer shape kind B |
| 4 | Solver local anchor A | Zero |
| 5 | Solver local anchor B | Zero |
| 6 | Unit normal from B toward A | Zero |
| 7 | Unit first tangent; second is normal × tangent | Integer stick flag (0/1) |
| 8 | AVBD multiplier in normal/tangent/bitangent coordinates | Zero |
| 9 | AVBD penalty in the same coordinates | Zero |
| 10 | Effective friction, summed contact offset, zero | Zero |

Effective friction is the geometric mean of collider coefficients. Fresh records
have zero multipliers/penalties and stick=false; the contact solver must perform
its usual minimum-penalty initialization. `matches()` gives old index or UINT_MAX,
squared distance, reserved zero and local error. `edges()` contains owning body
A/B and two zero words. `graph_metadata()` starts with active bodies, active edges,
errors and the preserved word, ready for `ConstraintSchedule`. A graph build may
change its output-count field; cache commit uses its own private count.

## Dispatches and failure behavior

Preparation validates counts and initializes the current geometric records. The
bounded path reduces errors and clears the bucket heads together, builds the
pair index, selects matches and applies history, then publishes the resulting
errors. A single 128-lane workgroup handles each bounded error reduction. The
sorted path uses separate selection and application passes with a hierarchical
error reduction. Dispatches mask work against resident counts. Both paths'
parameters use persistent 256-byte-aligned views. There are no float atomics,
host counter observations, state uploads, allocations, maps, waits or frame commits
during `prepare`/`commit`.

`commit(physics_metadata)` must follow the solver/integration acceptance checks.
Any private cache error or external physics error suppresses history, pair-index
and count writes together. Original body state is owned by integration and is not
written by this component. Inactive history words are preserved; only the committed
count defines which entries are live. The full world still needs a shared gate for
all solver histories, body/material state, time and retries.

Input numeric limits are position/witness components at most 2^20, local anchors
at most 1024, unit normals within 1e-4 squared-length tolerance, friction in [0, 4],
per-collider offset in [0, 1], match distance in [2^-20, 1024], normal cosine in
[0, 1]. Matched multiplier components must be finite and at most 2^40, penalties
nonnegative and at most 1e10; transported frames and sticking anchors are checked.
This is an arithmetic envelope, not a validated physical range for the future
contact solver. Errors are capacity=1, invalid ownership/index=4, numeric=8192,
unsupported kind=1024 and per-pair point budget=2048; upstream flags remain sticky.

## Executable fixtures

The 32 cases run in three modes (96 checks): fresh, repeated after device-seeded
history, and changed contacts/ownership/materials or injected failure. Synthetic
solver-history writes are clearly test-only. They exercise matching and commit;
they do not establish AVBD contact-force correctness.

Checks cover point reorder with changed feature tokens, ambiguous matches,
generation reuse, disappearance, normal rotation/reversal, far witnesses,
stick/slip anchor refresh, material changes, invalid owners/settings/normals,
late invalid data, a nine-point manifold rejection and failure after successful
matching. Workloads include 1,025 disjoint contact pairs and inactive poisoned
padding. A 129-pair fixture executes body poses → bounds → broadphase → narrowphase
→ cache without an intermediate host query.

The CPU oracle groups pairs with host maps and exhaustive small-manifold searches.
Paused GPU results require exact match ownership, generations and padding, one-to-one
history use, orthonormal frames, correct body edges and preserved rejected history.
Floating fields use 2e-5 + 2e-5 × |reference| tolerance. Browser instrumentation
requires zero execution-time allocations, uploads, uniform bytes, readbacks,
mappings and queue waits, including the fixture's device producer.

```sh
FIDGETS_COMPUTE_ONLY=cache build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=cache node tests/compute_browser.cjs \
  http://localhost:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

The full regression suite includes this family. Hardware results are recorded in
[implementation progress](unified-physics-engine-progress.md). Contact forces,
friction projection, a combined contact/joint graph, whole-world rollback and
resident rendering remain unfinished P3 work.
