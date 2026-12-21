# Resident scheduling by shared writable nodes

`compute/incidence_schedule.*` colors dynamic constraints that touch one to four
nodes. Constraints in a color share no writable node. This supplies dynamic
surface scheduling for [global GPU XPBD](gpu-elastic-solve.md), including contacts
whose node indices change on the device between intervals.

Unlike a pairwise conflict graph, storage grows with the number of node
incidences. A node shared by S contacts does not require S² stored conflict edges.
Dense neighborhoods still cost traversal time; an explicit visit budget rejects
them before entering an excessive neighbor loop.

## Contract

`IncidenceSchedule::setup({node_capacity, constraint_capacity, max_colors,
max_rounds, max_visits})` creates persistent workspaces. Limits are 131,072 nodes,
262,144 constraints, 256 colors, 256 rounds and 4,194,304 visits per constraint.
Capacities and budgets must be positive. Defaults are 64 colors, 64 rounds and
4,096 visits. Compute and eight storage bindings are required.

`build(nodes, topology, metadata)` accepts distinct allocations with exactly
their configured capacities:

| Buffer | Record |
| --- | --- |
| nodes | x = 0/1 writable; yzw opaque |
| topology | Up to four distinct node indices; UINT_MAX marks unused slots |
| metadata | Active nodes, active constraints / output color count, sticky errors, opaque |

Unused slots may occur anywhere in a topology record. A constraint with no nodes
or only fixed nodes needs no color. Fixed nodes do not create write conflicts.
The consumer must respect that mask: it may read fixed nodes but must not write
them, even to store an unchanged value. `ElasticSolve` derives the flags from
authoritative inverse masses and guards its fixed-node writes.

The result borrows three retained buffers:

- Per-constraint `{color, writable, assignment round, local error}`. UINT_MAX
  means uncolored/not writable. The whole result is invalid if metadata.z is set.
- Sorted `{node, constraint, local slot, 0}` incidences. Unused/fixed slots contain
  UINT_MAX words and sort after valid incidences. The active sorted prefix has
  four records per input constraint, including these sentinels.
- Separate `node_capacity` blocks of start/end records, with bounds in x. Nodes
  without writable incidence have zero/zero ranges. Separate records avoid
  conflicting vector stores to adjacent words of the same record.

Diagnostics are `{input constraint count, writable constraints, assignment
rounds, errors}`. Metadata x/w and upstream errors are preserved; y becomes the
valid color count, or zero on any failure. Before another build, restore the
constraint count on GPU or supply newly generated metadata. No host observation
of that count is needed. Passing borrowed output/workspace back as input is rejected.

## Algorithm and bounds

Initialization validates flags/indices and emits four incidence slots per
constraint. Shared radix sort groups writable entries by node, then a range pass
creates node neighborhoods. Priority-ordered parallel greedy coloring uses two
color buffers and a separate dispatch per round. A constraint waits for all
higher-priority neighbors; it then takes the first unused color. Integer hashing
and index tie-breaking define the priority independently of invocation order.

Each uncolored constraint first sums its writable-node range lengths, including
itself. If the sum exceeds `max_visits`, it fails before traversing neighbors.
Colors/rounds/visits exhausted all use schedule error 262144; bad indices,
duplicate nodes or flags use 4; active-count overflow uses 1. A final reduction
publishes a global failure, so a partial coloring cannot be consumed as a valid
schedule. Host submission has a fixed round budget; assigned/inactive/failed
constraints mask subsequent device work.

Storage includes four incidence records per capacity slot, sorting workspace,
two color arrays, reduction scratch and two range records per node. It does not
allocate per potential body/face combination. `resident_bytes()` includes these
pools and static parameter buffers. Builds perform no allocation, state/uniform
upload, readback, mapping, queue wait or frame commit. Integer atomics aggregate
validation flags; floating-point atomics and subgroup support are unnecessary.

## Validation

`FIDGETS_COMPUTE_ONLY=incidence` runs 40 cases in three modes (120 checks).
`FIDGETS_INCIDENCE_FIRST_CASE` selects a suffix. A sequential priority oracle
checks exact colors, rounds, sorted incidence and ranges; a separate check of
actual GPU topology rejects every same-color shared writable node and verifies
that every writable incidence has exactly one range owner.

Cases include 127/128/129 and 16,385 overlapping constraints, 32,768 disjoint
tetrahedra over 131,072 nodes, one-to-four-node records with interspersed unused
slots, random topology, dense 256-color sharing, fixed hubs, poisoned inactive
capacity, traversal/color/round exhaustion and malformed data. Device edits
rewire constraints, grow/shrink active counts and change fixed-node flags.
Sticky rebuild failures and an explicit device reset are tested separately.

All 120 checks passed on NVIDIA OpenGL, NVIDIA WebGPU and Mesa llvmpipe. WebGPU
audited 24,730 dispatches with zero runtime allocations, state/uniform uploads,
maps, readbacks or waits. The generated headers reproduce for GLSL, HLSL, Metal
and WGSL; Metal/D3D11 execution and production/device performance gates remain
unverified. Reports and fingerprints are in
`build/validation/gpu-dynamic-elastic-surfaces/`.

This scheduler does not generate contact geometry, supply reaction forces or
make a full engine world resident by itself. Its elastic consumer is described
in `gpu-elastic-solve.md`; compact contact-owner mapping and dynamic rigid-side
surface adjacency remain necessary before authored GPU surface scenes can use
the generated rigid–triangle contacts.
