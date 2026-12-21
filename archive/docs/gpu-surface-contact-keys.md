# Resident surface contact identity and friction history

`compute/SurfaceContactKeys` generates the existing nine-word DEM history key
from resident sphere/triangle contacts. Identity is independent of transient
proxy/sample buffer order and authored face winding. Object generations prevent
friction history from transferring to a replacement object with the same slot.

`setup(samples, proxies, contacts)` allocates three compute kernels and
`48 * contacts + 32` bytes. Capacities must be positive; samples are at most half
`Primitives::max_capacity`, proxies at most that capacity, contacts at most one
sixth. Compute support and eight storage bindings are required; each pass uses
at most seven. No state upload or uniform update occurs during evaluation.

Inputs to `evaluate` are distinct allocations:

- Six `SurfaceNarrowphase` records per contact.
- Two current-state records per sample, positions followed by orientations.
- One proxy identity record: `{slot, generation, kind, alive}`. Kinds are grain
  0 and deformable 2; generations must be nonzero and alive must be 1.
- One node identity record per sample:
  `{localNode, domainSlot, domainGeneration, alive}`. All three nodes must belong
  to the triangle's current domain and have distinct local node identities.
- Shared surface metadata `{activeProxies, contacts, stickyErrors, activeSamples}`.

The three output records pack:

1. Grain slot, grain generation, domain kind 2, domain slot.
2. Domain generation and three sorted supporting local node IDs, padded with
   `UINT_MAX` for absent entries.
3. Face side and three zero padding words.

Nodes with barycentric weight greater than `1e-6` define support, matching the CPU
granular reference. For three-node support, side is the sign of the contact
normal projected onto the cross product in sorted local-node order. Edge and
vertex support use side zero, allowing adjacent authored faces to identify their
shared feature. Invalid identities, node ownership, geometry indices or weights
set bit 4 and invalidate the complete prefix. Invalid allocation prefixes set
bit 1. The output metadata uses the history-cache capacity/count/error ABI.

The surface fixture connects these keys to `DemHistoryCache`. Each accepted
iteration prepares cached history, evaluates the DEM law, writes private working
history, transfers/reduces reactions, merges errors, validates history and only
then publishes it. Tests compare canonical keys and accepted friction history
with the CPU reference after one, two and three steps.

Cases include face, edge and vertex support, reversed winding, opposite face
side, invalid or duplicate node identities, stale domain generations and invalid
grain generations. Test-only GPU edits replace grain or domain generations
between steps: the cache misses immediately, starts fresh history and retains
that history on the next step. A late dead-grain edit rejects the step and leaves
the previously accepted history bitwise unchanged against a GPU snapshot taken
before the edit. Readbacks occur only after the residency audit.

This completes history identity/retention for the tested resident contact path.
The [surface reducer](gpu-surface-contact-reduction.md) now removes coincident
adjacent-face contacts before key generation and prefers authored face order.
Production sample packing, combined stability reduction, solver load routing and
common rigid/elastic/grain publication remain open, as do the full P4
basket/platform/moving-sieve gates and later plan phases.
