# Resident sphere–triangle DEM law adapter

`compute/SurfaceDem` connects `SurfaceNarrowphase` and `SurfaceKinematics` output
to the existing `DemContacts` law. The surface fixture now runs that law and
passes its force buffer directly to `SurfaceReactions`, including per-owner
force/torque reduction. No intermediate CPU reconstruction is required.

`setup(samples, proxies, contacts)` retains four compute kernels and `80C + 32`
bytes of control/output storage. Capacities must be positive, with samples and
proxies at most half `Primitives::max_capacity`, contacts at most one sixth.
Compute support and eight storage bindings are required.

`evaluate` consumes distinct resident allocations:

- Six narrowphase records per allocated contact. The rigid-side proxy must be
  a sphere with positive physical radius. The triangle witness supplies the
  common force application point; its signed gap supplies overlap.
- Two current-state records per sample, positions followed by orientations.
- Two interleaved grain-motion records per sample: linear velocity/inverse mass
  and angular velocity/inverse isotropic inertia. Only sphere samples are read.
- Two `SurfaceKinematics` records per contact: surface point velocity/response
  and fitted surface spin/zero.
- Two material records per proxy: `kn, kt, cn, ct` and `friction, 0, 0, 0`.
  Grain spring/damping coefficients are retained; triangle friction alone is
  read. Combined friction is the geometric mean. A frictionless face uses zero.
- Shared surface metadata `{activeProxies, contacts, stickyErrors, activeSamples}`.

At the triangle point, relative velocity is grain linear velocity plus
`grainSpin cross arm`, minus the interpolated surface velocity. Contact-history
twist rate is half the normal projection of grain spin plus fitted surface spin.
The adapter produces the two-record kinematic and material ABIs of `DemContacts`.

For penetrating contacts, the conservative response is
`inverseMass + armLengthSquared * inverseInertia + surfaceResponse`.
Multiplying it by the larger normal/tangent stiffness and damping produces a
per-contact K/D record. Nonpenetrating candidates produce zero K/D. The eventual
shared driver must sum these bounds onto every affected dynamic degree of
freedom and combine them with other contacts/targets before accepting the step.
The adapter alone is not a timestep stability gate.

All output is trial storage. Invalid indices, motion, masses, coefficients or
nonfinite results propagate into the shared surface and law gates. K/D products
are checked against a finite bound before multiplication because overflowing
WebGPU intermediates need not become infinity. After evaluating the DEM law,
`merge_errors` must run with the same shared metadata allocation before reaction
transfer or publication. This propagates late law failures such as excessive
history twist. Recycled law buffers use read/write compute declarations so
backend dependency tracking can observe their reuse.

Surface cases 56–65 add 30 checks. CPU comparisons cover relative motion, twist,
materials, response bounds and resulting contact forces. The existing reaction
checks then verify force transfer, momentum balance and reduced owner loads.
Cases include frictionless faces, stationary contacts, nonpenetrating touch,
invalid grain spin/inertia and face friction in a second workgroup, response
overflow, excessive twist and a resident triangle geometry change. Histories
start empty; the [surface key/history path](gpu-surface-contact-keys.md) now
retains them over accepted iterations and rejects stale generations. Standalone
DEM fixtures continue to cover history transport and acceptance.

This is a resident geometry → motion → DEM law → reaction/reduction path.
The [surface reducer](gpu-surface-contact-reduction.md) now removes adjacent-face
duplicates before this adapter runs. Production grain/sample packing, combined
K/D reduction, solver load routing and common
rigid/elastic/grain publication remain to be connected. It does not yet provide
the complete P4 basket, platform and moving-sieve acceptance gates.
