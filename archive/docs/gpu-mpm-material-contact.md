# GPU material reconstruction from contact-solved grid velocities

`MpmTransfer::reconstruct` now accepts an optional resident contact velocity
buffer. The default still uses its own grid-update result. The external buffer
must have exactly G velocity/mass records and cannot alias particle input,
geometry/settings, proposal or reduction workspaces. No GPU readback or upload
is needed to select it; this only changes the bound storage view.

The complete tested command sequence is:

1. Scatter particles and compute the initial grid velocities.
2. Run `MpmContactSolve` from that grid and the rigid velocities, with fixed
   geometry and refreshed private contact iterations.
3. Reconstruct particle velocity, APIC affine state, strain and volume from the
   solver's private grid through `reconstruct(..., &contacts.grid_velocity())`.
4. Merge both contact and material errors into the same common gate.
5. Commit contact grid/rigid velocities and material particles through that gate.

Neither participant publishes before both have merged. A particle proposal can
therefore reject after contact solving without leaving a rigid reaction applied
alone. External rejection similarly preserves particles and rigid velocities.
The external grid must retain valid mass and correspond to this interval's
particle transfer. Its producing solver's errors must join the common gate;
reconstruction does not infer that dependency from a storage allocation.

This connects the material transfer and rigid contact stages, but does not yet
connect AVBD pose integration or the resident scene world's scheduler. Geometry
is fixed throughout these contact iterations. Moving-pose scheduling, common
clock/retries, travel/contact-quality bounds, full material-pair support and
scene endurance remain unfinished.

## Validation

Four additional pipeline fixtures use one APIC particle above a wide box and
nine occupied boundary grid nodes. Static and dynamic body cases compare all
particle records and rigid velocities with a CPU reference that performs the
same eight refreshed, degree-weighted contact iterations between P2G and G2P.
The reference independently applies grid impulses and rigid inverse-inertia
response. It compares reconstructed affine/strain/volume state as well as
velocities, so merely leaving the original grid connected cannot pass.

An externally rejected dynamic case preserves both participants exactly. A
negative finish damping case fails particle reconstruction after valid contact
solving, and likewise preserves both particles and rigid velocities. Common
count/opaque fields and each local error are checked. Diagnostic reads occur
after the residency audit.

All 65 combined native GPU and WebGPU fixtures passed. The browser audit covered
50,576 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. Native, WebGPU and WebGL2
test targets built. This change reuses the existing reconstruction shader.
Evidence: `build/validation/gpu-mpm-material-contact/`.
