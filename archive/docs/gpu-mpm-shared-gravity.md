# Shared gravity before GPU MPM/rigid contacts

The reusable interval previously applied material acceleration before contacts
and rigid gravity afterward. That sequencing could create relative closing
velocity between objects in shared freefall. It is now corrected in
`MpmRigidStep`:

1. Material grid update adds gravity times dt as before.
2. `MpmContactSolve` copies original rigid velocity state into private buffers,
   then a GPU kernel adds the same kick to active dynamic bodies only.
3. Refreshed contact iterations start with both domains at the same gravity time.
4. AVBD receives a private two-record integration-settings copy preserving dt
   and limits but setting gravity to zero. Its integration therefore advances
   contact-adjusted motion without applying gravity again.

The original settings and velocities are untouched until common publication.
Static and kinematic bodies are not kicked. Motion flags, angular velocity and
prior velocity records remain unchanged by the gravity kernel. Nonfinite
settings, source velocity or kicked velocity set sticky `invalid_mpm_state`.
The existing common-gate checks prevent publication even if a gravity error
occurs before otherwise valid contact stages. All operations stay resident.

The optional `gravity_settings` argument to standalone `MpmContactSolve::solve`
must be used only when the supplied grid already contains that same kick and
rigid source velocities do not. A new solve copies original velocities before
kicking; it does not accumulate previous private trial kicks. The reusable
wrapper enforces equal material/rigid dt and gravity and supplies this argument.

AVBD's gravity-based warm-start extrapolation is disabled in this partitioned
path because its effective gravity is zero after the explicit kick. This favors
simple single application and stable shared timing; it is an intentional
warm-start difference, not an assertion of trajectory equivalence to the old
uncoupled gravity path. Its velocity history follows the existing integration
contract using contact-adjusted pre-integration velocities.

## Validation

Three additional wrapper fixtures cover a dynamic body and material particle in
shared freefall, material falling toward a fixed boundary, and a late material
failure after private gravity/contact processing. They compare particle fields,
body velocities and pose displacement with the CPU reference under the same
ordering. Shared freefall starts at rest with gravity z=-4 and dt=.001: both
participants reach approximately -.004 vertical velocity and the dynamic body
moves approximately -.000004. The fixed body remains stationary. Rejection
preserves original particles, rigid velocities and poses exactly.

These are single-interval tests with fixed contact geometry and no active rigid
constraints. Long-run gravity/contact quality, constraint corrections and world
retry/scheduling integration remain unfinished.

All 74 combined native GPU and WebGPU fixtures passed. The browser audit recorded
54,989 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built, and both changed four-language shader headers reproduced exactly.
Evidence: `build/validation/gpu-mpm-shared-gravity/`.
