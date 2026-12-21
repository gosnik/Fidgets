# CPU resolved-grain / MPM contact

The CPU world now accepts DEM grains together with MPM domains when every grain
radius is at least the domain grid spacing. Both authoring orders validate that
resolution before committing ownership. Smaller grains remain explicitly rejected;
they require a separately validated unresolved coupling model. XPBD–MPM remains
unsupported. GPU mixed MPM/granular worlds remain unsupported and are rejected by
`RigidWorld::setup`; this CPU implementation does not silently claim GPU coverage.

## Contact and transaction

Occupied material grid nodes visit live collision-enabled grains in stable order.
Sphere distance supplies the outward normal; the contact band extends half a grid
spacing outside the sphere. Nodes more than two spacings inside reject the shared
step. The existing total visit limit (1,048,576) and contact limit (65,536) apply
across rigid and granular boundaries together. This dense exhaustive discovery is
an initial bounded CPU reference, not a scalable neighbour-search implementation.

Four sequential fixed-geometry contact sweeps reuse the conservative MPM/rigid
impulse calculation. A grain supplies its authoritative mass, spherical inertia,
velocity and spin. Equal/opposite impulses update material grid velocity, grain
velocity and grain angular velocity. Grain friction supplies the traction limit.
Both sides include the same pending gravity increment in contact velocity;
granular integration applies that gravity only once afterward. Dynamic grain
contact records dissipation and no prescribed-boundary work.

`MpmBoundaryContact::grain` selects a grain endpoint when its world identifier is
nonzero; otherwise the existing body endpoint applies. Contacts join material and
grain interaction groups. Removing a grain or changing its collision filter
prunes stale contacts. Existing world checkpoints already capture granular state,
material history, contact records and statistics, so rejection restores the shared
state. There is no duplicate grain representation or rigid proxy.

## Validation and limits

The CPU suite passed all 20 CTests. Additional final MPM checks passed for both
creation orders, frictionless and frictional two-way response, linear and angular
momentum, friction-induced grain spin, group connectivity, filter changes and
removal. Common free fall applies gravity once and produces no spurious contact
impulse. Deep embedding rejects; a rejected material step preserves grain pose,
velocity/spin, material velocity, contact publication and accepted clock.
Native, WebGPU and WebGL2 applications built successfully.

This establishes a velocity-level resolved-boundary reference. It does not prove
long-run volume exclusion, dense three-family stacking or full P6 acceptance.
The half-cell contact allowance and deep-embedding guard match the existing rigid
boundary approximation; detailed surface exclusion and penetration recovery need
further validation. GPU implementation, shared membrane coupling and the combined
interactive playground remain required. Evidence is retained locally under
`build/validation/cpu-mpm-grain-contact/`.
