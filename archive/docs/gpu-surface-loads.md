# Resident surface loads for grains and elastic nodes

`compute::SurfaceLoads` gathers `SurfaceReactions` owner outputs into the existing
`RigidGrainStep::prepare` / `DemGrainStep::prepare` external-load ABI and
`ElasticSolve::begin` force ABI. The separate elastic K/D buffer can be supplied
as the third argument to `ElasticSolve::begin` for explicit stability validation.
This is a trial-load adapter; the mixed-world driver still needs to connect the
producer and receivers and merge their gates before publication.

Setup takes the combined sample capacity and two immutable arrays mapping
solver-local grain/node slots to combined sample slots. The arrays need not be
contiguous or ordered. Duplicate ownership across either array is rejected, as
are out-of-range indices. `UINT_MAX` marks an unused destination. A topology edit
must rebuild the map alongside the sample packing. Persistent contact generation
checks remain the producer's responsibility; these maps are not persistent IDs.

Evaluate takes S force/0, torque/0 and K/D/0/0 records, plus surface metadata
`{active proxies, active contacts, sticky errors, active samples}`. Four kernels
snapshot the gate, gather grain loads, gather elastic loads and merge errors.
Each destination has exactly one writer. The kernels use at most eight storage
bindings and no floating atomics. Recycled inputs use writable views for OpenGL
hazard tracking; only immutable maps use readonly bindings.

Outputs are:

- 3G interleaved grain records: force/0, torque/0, K/D/0/0.
- N elastic force/0 records, including reactions on fixed supports.
- N elastic K/D/0/0 records; the producer already excludes fixed supports from
  dynamic bounds and already applies the conservative contact response.

The gather does not multiply by inverse mass, timestep or barycentric weights.
The receiving solver applies its kick once. This adapter does not assign contact energy: the grain assigned-energy word is
zero. The owning coupling operator still needs to account for contact energy
once when integrating the complete mixed-world path.
Nodal torque must be zero because the elastic node receiver has no angular DOF.
Nonfinite values, reserved words, negative K/D or nonzero nodal torque raise
`invalid_dem_state` (4194304). An oversized active sample prefix raises
`capacity_exceeded` (1). Inactive and unmapped destinations are cleared without
examining their source payloads. Existing shared errors clear all routed slots.
A newly detected error can leave partial trial output: the shared error gate,
not the contents of these buffers, determines whether any state may commit.

Empty domains allocate one dummy record and dispatch no gather. All allocation,
mapping validation and upload happen during setup. Resident bytes are the exact
sum of allocated 16-byte records; nonempty domains use 64G + 48N + 32 bytes.

The surface fixture routes DEM cases through this adapter before validating and
committing contact history. It reverses grain/node slot order, adds unmapped
slots, and compares every routed word with the independently checked reduced
reactions. Cases 86–89 inject invalid grain force padding, nonfinite node force,
nonzero node torque and negative grain stiffness in later workgroups. They must
reject the common interval without publishing friction history.
