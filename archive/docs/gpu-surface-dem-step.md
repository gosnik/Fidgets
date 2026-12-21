# Deferred GPU grain–surface contact transactions

`compute::SurfaceDemStep` composes the existing surface contact stages into one
reusable interval. It consumes resident sphere–triangle contacts and sample state,
produces force/torque/stability loads for grains and elastic nodes, and owns the
persistent DEM friction history. It does not integrate motion or generate the
initial broadphase/narrowphase geometry.

## Inputs and phases

Setup reserves sample, proxy and contact capacities, bounded reduction/history
visit budgets, and immutable sample-to-solver maps. Maps use `SurfaceLoads` rules,
including `UINT32_MAX` holes. The input buffers are:

| Buffer | Records | Layout |
| --- | --- | --- |
| contacts | 6C | `SurfaceNarrowphase` sphere–triangle contacts |
| current | 2S | Combined sample positions/orientations |
| sample_motion | S | Velocity.xyz / inverse mass |
| grain_motion | 2S | Interleaved velocity/inverse mass and spin/inverse inertia |
| proxy_identities | P | Slot, generation, kind, alive |
| node_identities | S | Local node, domain slot, domain generation, alive |
| materials | 2P | DEM material records |
| settings | 1 | DEM timestep settings |
| metadata | 1 | Active proxies, active contacts, sticky errors, active samples |

All input allocations must be distinct and remain allocated through commit.
Exposed workspace cannot substitute for input storage. Only error flags may
change between prepare and publication; geometry, counts, identities and trial
history must remain stable. Prepare may reduce the shared active contact count.

`prepare(input)` reduces duplicate contacts, computes surface motion and stable
keys, matches accepted history, evaluates the DEM law into private history,
reduces reactions and gathers loads. It validates the resulting proposal without
publishing accepted history. `loads()` provides the 3G grain-load records and N
node-force/response-bound records used by the mixed rigid/grain/elastic step.

Before publishing **any** participating solver state, a containing world must
merge all domain errors into the supplied surface metadata and call
`validate_finish(input)`. Merge any resulting surface/history errors back into
those domains. Then `commit(input)` publishes accepted contact history through
that shared gate. Validation can repeat without publishing. A pending proposal
cannot be replaced; an unprepared or repeated commit is rejected.

The composition adds no buffers or shaders beyond its owned stages. Dispatches
use configured capacities and device counts; there are no runtime allocations,
state uploads, counter readbacks or queue waits in this API. Reaction diagnostics
retain contact energy, but world-level energy/work accounting remains a separate
integration requirement.

## Validation and remaining integration

The surface fixtures additionally run this transaction in nine contact cases
(56–58, 64–65, 70–73), each at three history lengths. They compare routed loads,
accepted history, history keys and accepted counts bit-for-bit with the original
component chain, whose forces/history are checked against CPU references.
After accepted steps, GPU snapshots prove that prepare and a late-error commit
preserve all three history buffers exactly. The fixture also checks input and
workspace aliases, wrong gate allocation, repeated prepare and repeated commit.
The baseline contact case explicitly requires nonzero tangential history before
the late rejection, so zero-filled caches cannot satisfy the rollback check.

This is the production contact-stage owner needed by P4. The authored mixed GPU
world still needs to connect [resident sample packing](gpu-grain-surface-packing.md),
generated geometry, propagation of the
common error gate, and integration of the resulting loads into the mixed solver.
It must retain whole-world fallback until those interactions are connected.
Platform/basket/sieve acceptance, full energy accounting, the known mixed Mesa
precision issue and later plan milestones remain open.
