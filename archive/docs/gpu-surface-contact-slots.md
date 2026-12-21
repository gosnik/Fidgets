# GPU surface contact owner adapter

`compute/surface_contact_slots.*` maps the six-record output layout of
`SurfaceNarrowphase` into `DynamicSurfaceSlots` and the three-record patch buffer
consumed by `RigidElasticStep`. It resolves collision samples to solver indices
and combines proxy friction on GPU. It does not generate geometry or maintain
persistent contact identity/history.

## Inputs and outputs

`SurfaceContactSlotsConfig` contains body, elastic node, proxy, collision sample
and contact capacities. Body/node capacities are at most 131,072; proxies/samples
at most 524,288; contact capacity at most 65,536. Every capacity is positive.
All inputs use exact configured allocations:

| Input | Records and meaning |
| --- | --- |
| Contacts | Six records per contact capacity, matching `SurfaceNarrowphase` |
| Collision metadata | `{active proxies, contacts, sticky errors, active samples}` |
| Sample owners | One `{domain, solver index, opaque, opaque}` per sample capacity; domain 1 is rigid, 2 is elastic |
| Materials | One FP32 `{friction, opaque, opaque, opaque}` per proxy capacity |

Collision sample order is independent of solver body/node order. Multiple proxies
may reference one rigid body or share elastic nodes. The owner table must describe
the current world: generation checking and table updates at insertion/removal
boundaries remain the world's responsibility. Opaque owner words are preserved
in the source but are not interpreted as validated generations.

`build(contacts, collision_metadata, sample_owners, materials)` uses two compute
passes. The first freezes source counts/errors. The second clears capacity slots,
validates each active raw contact and maps its four sample references. Friction
is `sqrt(rigid_friction) * sqrt(surface_friction)`, matching the CPU surface law
while avoiding overflow of the product before the square root. Barycentric
weights, normal, radius and local material point retain the geometry producer's
values. `slots()` returns the definition/metadata buffers; `patches()` returns
values for the shared driver. Metadata is `{configured bodies, source contact
count, combined errors, configured elastic nodes}`.

Run the adapter once before each driver interval, then pass the same allocations
through the interval. The driver snapshots this topology and values and builds
both domain schedules on device. Keep the raw geometry alive if another consumer
needs its proxy/feature identities; the adapter does not duplicate them.

## Validation and residency

The entire output is invalid when metadata.z is nonzero. Consumers must gate on
that word; valid threads may have written partial scratch output before another
thread reports an error. `SurfaceCoupling` merges the flag before consuming any
slot, so the shared solver cannot commit a partial contact set.

Errors include capacity overflow (1), sample/proxy or mapped index errors and
aliased triangle nodes (4), unsupported sample domains (1024), an inactive record
inside the generated prefix (4096), and invalid numeric geometry/material data
(524288). Upstream error bits propagate. Inactive capacity outside the prefix is
ignored, including poisoned payloads. Inputs cannot alias each other or the
adapter's output/workspace allocations; violations throw before dispatch.

Storage is four records per contact plus four parameter/control/metadata records,
all retained and included in `resident_bytes()`. Kernels fit eight storage
bindings and use integer error atomics only. Normal execution has no allocation,
state/uniform upload, mapping, readback, CPU count query, queue wait or frame
submission. A bounded capacity dispatch masks inactive contacts on device.

## Verification and remaining integration

Coupled cases 76–86 exercise the adapter followed by the real dynamic shared
solver, using explicit raw contact fixtures and an independent CPU physics
reference. They cover reversed sample indexing, sphere/material-point friction,
shared triangles, 129 contacts, poisoned inactive capacity, GPU count changes,
invalid owners/counts/materials/geometry and upstream failure. Checks include the
shared state/history rollback and actual device adjacency/topology. WebGPU counts
one owner mapping, rigid slot snapshot/build and elastic snapshot/schedule per
interval and audits all runtime transfers and allocations.

This establishes the raw-layout-to-solver adapter. A single production chain from
GPU bounds/broadphase through `SurfaceNarrowphase`, this adapter and the world
clock/render state still needs integration and validation in an authored scene.
`RigidWorld` continues to reject colliding elastic meshes. Persistent feature
matching, CCD/self-contact, lifecycle and remaining P0–P9 milestones are open.

Current evidence is retained in
`build/validation/gpu-dynamic-rigid-elastic-surfaces/`: 261 unique native coupled
checks, 141 dynamic/owner checks on WebGPU and Mesa, 16 Release CPU checks and
three reproduced shader headers. WebGPU unique coverage audited 44,086,036
dispatches with zero runtime allocation, state/uniform upload, mapping, readback
or wait. The refined six mixed checks have a separate targeted rerun. See the
artifact README for exact run coverage and remaining integration limits.
