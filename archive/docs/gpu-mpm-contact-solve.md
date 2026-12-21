# Refreshed resident GPU MPM contact iterations

`MpmContactSolve` composes discovery, contact packing, impulse exchange,
shared-endpoint relaxation, owner reduction, trial application and energy
acceptance. Setup binds the source grid and rigid velocity allocations. Each
`solve` begins by copying them into private resident buffers with a compute
shader. These buffers are the working velocities for the whole contact interval;
the originals remain untouched until an explicit outer commit.

Geometry is fixed during this velocity solve. Boundary discovery runs once.
For each configured iteration, packing reads the current private grid and rigid
velocities, the contact law recomputes responses, and relaxation/reduction produce
owner totals. Trial application checks finite state and combined contact energy,
merges errors into a sticky local interval gate, then publishes accepted trial
velocities back to the private buffers. The next iteration therefore uses fresh
velocities and does not repeatedly apply stale impulses.

A failure disables subsequent private publication even if a later computation
would otherwise succeed. The loop remains host-scheduled from a configured count
of 1–32 iterations, without reading a GPU contact count or error. It can execute
remaining computations after failure; they cannot overwrite the sticky failure
or reach original state. Spatial capacities remain those of the composed stages,
including the exhaustive discovery limit G*B <= 1,048,576 and contact capacity
<= 65,536. Setup owns all workspaces; no runtime allocation or upload is needed.

The subsequent [boundary reaction stage](gpu-mpm-boundary-reactions.md) also
accumulates each body's contact impulse, torque, dissipation and prescribed work
across iterations, publishing them with the accepted velocity state.

Boundary owner ordering and endpoint degrees are prepared once per solve and
reused across its iterations. They are rebuilt for every new solve/retry; current
impulses, energy accounting and acceptance gates are still evaluated each time.

## Outer acceptance

After `solve`, `merge_errors(world_gate)` contributes the sticky interval error.
The caller must merge every other participant before any outer publication.
`commit(world_gate)` copies both private velocity buffers to their original
allocations only when local and common gates are clear. It uses one GPU dispatch
and no host observation. Source objects must outlive the stage and retain their
allocations. Command checks reject changed sources, invalid iteration budgets,
incompatible/aliased input buffers, gate aliases and publication without a
matching merge or after an earlier commit. A new solve starts from the current
original state and resets local iteration state explicitly.

This is a contact velocity solver, not yet the whole material interval. It does
not advance poses or particles. Discovery must be refreshed after geometry
changes. Full MPM transfer/reconstruction, AVBD pose proposals, travel/contact
quality bounds, common world timing/retries and whole-scene endurance remain to
be integrated and validated. Iteration-level energy allowances can accumulate;
long-run checks and interval-level accounting remain necessary.

## Validation

Five composed fixtures use two equal rigid bodies sharing one occupied grid
node. One- and eight-iteration results match an independent scalar recurrence
for the inelastic degree-weighted response. Eight iterations approach the shared
momentum equilibrium; the one-iteration test distinguishes refreshed iteration
from repeatedly using the original response. Additional fixtures reject an
otherwise valid solve through the external common gate, propagate an upstream
error, and reject a deeply embedded node. Failed cases preserve both original
velocity buffers bit-exactly and preserve common count/opaque fields.

The composed fixture releases the standalone component fixtures before setting
up its own component workspaces. Native execution and the browser audit continue
to cover all earlier transfer, exchange, discovery, application, energy and
publication tests in the same executable.

All 61 combined native GPU and WebGPU fixtures passed. The browser audit recorded
49,336 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built, and the four-language shader header reproduced exactly. Execution
coverage is native GL and WebGPU. Evidence:
`build/validation/gpu-mpm-contact-solve/`.
