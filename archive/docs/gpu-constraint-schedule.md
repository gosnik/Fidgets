# Resident constraint adjacency and coloring

`compute/constraint_schedule.*` builds a directed adjacency list and deterministic
vertex colors from device constraint edges. Every valid color is an independent
set among writable vertices. This supplies P3's dynamic conflict schedule for
[colored joint/contact AVBD intervals](gpu-rigid-solve.md). General GPU world
creation remains unsupported.

## Inputs and results

`setup({vertex_capacity, edge_capacity, max_colors, max_rounds})` retains all
buffers, sorter scratch, pipelines and aligned parameter views. Limits are
131,072 vertices, 524,288 edges, 64 colors and 256 rounds; each setting must be
positive. Defaults are 64 colors and 64 rounds. Compute and eight storage bindings
are required. Buffers passed to `build()` must have exactly the declared sizes,
be mutually distinct and not alias borrowed workspace.

| Buffer | Records | Meaning |
| --- | --- | --- |
| Vertices | vertex capacity | x is integer writable flag 0 or 1; other lanes are opaque |
| Edges | edge capacity | xy are two distinct active vertex indices; zw are opaque |
| Metadata | 1 | Active vertex count, active edge count on entry, sticky errors, preserved word |

Either edge order is valid. Duplicate edges are retained, so multiple contacts or
constraints may connect the same bodies. A self-edge or out-of-range endpoint is
invalid. Both fixed and writable endpoints must have valid indices. Nonbinary
flags on active vertices are invalid; inactive input padding is ignored.

On success metadata y becomes the color count. Metadata x and w are preserved.
On any failure, y is zero and z contains sticky errors. A later build must receive
its new **edge count** on the GPU; the previous output color count is not an input
edge count. The fixture restores counts through a compute producer, not the host.

The borrowed `ScheduleResult` contains:

- **Colors:** one record per vertex `{color, writable, assignment round, local
  assignment error}`. Fixed/inactive vertices have color `UINT_MAX` and writable 0.
- **Adjacency:** edges expanded into two arcs, stably sorted by source vertex.
  Each arc is `{vertex, neighbor, original edge index, endpoint side}`. Side 0
  corresponds to input x, side 1 to input y. Only the first twice-input-edge-count
  records are valid.
- **Ranges:** two capacity-sized blocks of records. `ranges[v].x` is the start
  and `ranges[capacity + v].x` the end, exclusive, in sorted adjacency. Isolated
  vertices have [0, 0); unused lanes are zero.

Each original edge therefore has one arc for each participant, including fixed
participants. This allows future body gather kernels to recover the original
constraint and endpoint role. Duplicate constraints are not implicitly merged.
`diagnostics()` is `{input edge count, writable count, largest assignment round,
errors}`. The latter counts can describe partial work after failure; all schedule
outputs must be treated as invalid if metadata z is nonzero.

## Algorithm and ordering proof

Each vertex has a fixed integer-hash priority, breaking any tie by vertex index.
The hash is deterministic; this is not a promise of a particular random-graph
round bound. Colors initially are unassigned. In each round a writable vertex:

1. Reads the previous round's colors for its writable neighbors.
2. Waits if any higher-priority neighbor is still uncolored.
3. Otherwise takes the smallest available color not used by colored neighbors.

Adjacent uncolored vertices cannot both become ready in the same round: the
lower-priority endpoint waits for the other. Already assigned vertices retain
their colors. Therefore every accepted result is a proper coloring, equivalent
to sequential greedy coloring in descending priority order. For capacities through 512, one 256-lane workgroup holds the colors in shared
memory. Each lane computes up to two proposals from the previous round before
any lane publishes its new colors. Larger
graphs use global ping-pong passes. Both paths produce identical colors and
assignment rounds; no workgroup-local barrier serves as a global barrier.
Fixed endpoints do not block or consume colors because consumers must not write
them during the colored solve.

The worst case can need as many rounds as writable vertices, and a dense graph
can need more than 64 colors. A configured budget is a real admission limit.
Exhaustion sets `schedule_budget_exceeded` (262144) and invalidates the complete
schedule. It never publishes a truncated valid set or quietly puts conflicting
vertices in one color. The world scheduler must hold/reject the step and report
an asynchronous diagnostic; no CPU solver island is introduced.

## Pass dependencies and GPU residency

1. A prepare pass snapshots external counts/errors and initialises private sort
   metadata, checking capacity before doubling the edge count.
2. An initialise pass clears color/range scratch, validates flags and edges, and
   emits both directed arcs. Integer atomic OR combines validation flags into a
   scalar error field; there are no floating-point atomics. Its scalar struct ABI
   matches the other passes' 16-byte metadata record.
3. The shared radix sorter orders arcs by vertex entirely on the device.
4. A range pass writes the unique head and tail of each vertex's run. Start/end
   occupy separate complete records to avoid overlapping vector stores.
5. One workgroup colors small graphs; larger graphs use bounded global coloring
   passes that ping-pong vertex records. Assigned vertices skip adjacency reads.
6. Finalisation marks any remaining writable vertices as a budget failure, then
   hierarchical reductions compute max color, writable count, max round and OR
   errors. One publication pass gates the result.

Active counts, errors and color decisions stay resident. Submission is one coloring dispatch for small graphs, or a fixed
host loop over the configured round budget for larger graphs, with device flags masking work;
there is no counter readback, host residual loop or queue wait. `build()` makes
no allocations, state/uniform uploads, copies to host, maps or frame commit.
The pinned Sokol GL backend receives conservative storage access declarations
and distinct dispatches for global dependencies. Later calls reuse scratch and
invalidate prior borrowed results.

At 65,537 vertices and 65,536 edge capacity with the default budgets, owned
storage is 15,797,504 bytes, including the radix sort workspace. Coloring work
scales with active adjacency visits plus capacity-sized copies per round. A
high-degree vertex scans its own adjacency serially, and duplicate edges increase
that work. No broad speedup, minimum-color or worst-case constant-round claim is
made. Performance measurement and alternative high-degree kernels remain part
of the world performance work.

## Fixtures and solver integration boundary

Thirty-three cases run once, rebuild with a device-restored edge count, and
rebuild after a device producer (99 checks). Sequential CPU priority-ordered
coloring is a paused oracle. Exact color/round, sorted arc and range comparisons
are accompanied by independent checks that every writable edge crosses colors
and every directed arc has exactly one range owner.

Coverage includes empty/isolated graphs, paths, cycles, stars, a 33×33 grid,
32- and 64-vertex complete graphs, a 65-vertex palette failure, 127/128/129, 256/257 and
131,072 vertices, 65,537 duplicate edges, fixed/dynamic mixtures, inactive poison,
randomly connected vertices, late invalid data, upstream errors and separate
round/color budget failures. A device edit changes 129 isolated writable vertices
from one color into a connected path requiring three colors in five rounds.

The transaction fixture predicts and solves motion for two rigid bodies, then
builds a graph whose one-color budget cannot accommodate their edge. A GPU probe
captures the changed working pose. Scheduling failure propagates through the
same device metadata into rigid integration finish, which preserves original
poses and velocities bitwise. This tests failure propagation; it does not yet
perform a successful colored contact solve.

Future consumers must include every conflicting read/write dependency in the
input graph: static joints plus current dynamic contacts, not one or the other.
A multi-body constraint needs all conflicting participant pairs or a separate
safe scheduling method. Kinematic motion must finish before colored body solves.
Force/Jacobian gather must use the latest poses for each color, and shared dual
history needs its own ownership/pass order. Applying colors to AVBD, persistent
friction/penalty histories, global XPBD coupling, world adapters/transactions,
picking/sleeping and resident rendering remain necessary for P3.

## Domain adjacency without coloring

`build_adjacency(vertices, edges, metadata)` performs the same input checks,
arc expansion, stable sorting and range generation, but skips color assignment.
Its returned colors remain unassigned and must not drive a solver directly.
Metadata y is zero; z includes all preparation/sort errors. Diagnostics x retains
the active edge count; diagnostics y/z are zero. The combined rigid driver pairs
each domain's adjacency/ranges with independently validated union graph colors.
`setup` also accepts an optional label prefix for distinct coexisting workspaces.

## Incremental schedules for small OpenGL graphs

With topology caching enabled, native OpenGL uses four dispatches for graphs of up to 512 vertex slots and 4,096 edge slots. The union color schedule and each domain's adjacency schedule have independent caches. All decisions use resident GPU records.

1. Compare the complete indexed vertex and edge records, active counts, generation and schedule mode. On an exact hit, reuse the saved intervals, arcs and colors and republish the color count. On a miss, mark the rows touched by both the previous and current endpoints. Join current writable endpoints to identify the components affected by those changes. A fixed support can have its own adjacency row rebuilt while its other stacks keep their colors. A change in writability also marks its immediate neighbours.
2. Compute compact row offsets from degrees. Emit each changed row in input-edge order. Copy an unchanged row from its former location when an earlier row changes size.
3. Publish affected rows from scratch after all copies from the old adjacency have completed. This prevents relocation from overwriting a row that another invocation still needs.
4. Run the existing priority and round-snapshot coloring rule on the affected writable components and reduce diagnostics. Copy valid cached colors through the reduction for stable components. For adjacency-only callers, publish the column ranges and writable flags with unassigned colors.

The last cache-probe record exposes a whole-schedule miss in `z` and the number of writable vertices selected for recoloring in `w`. A budget or validation failure invalidates the cached build. This cache memoizes a function of the graph inputs. A later rejected physics step may leave its derived schedule in workspace, but the next attempt must match its full key to reuse it. Clock, poses, velocity and contact history use the existing acceptance gate.

Other backends and larger capacities use the radix-sort scheduler. The benchmark report includes the native eight-scene comparison and instructions for reproducing the cache measurements. [GPU and Box3D comparison](gpu-box3d-comparison.md).
