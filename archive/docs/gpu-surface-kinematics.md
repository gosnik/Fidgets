# Resident moving-surface contact kinematics

`compute/SurfaceKinematics` consumes the six-record contact geometry from
`SurfaceNarrowphase` and evaluates the moving triangle at each contact. Its three
compute passes validate the active prefix, evaluate contacts and publish the
shared error gate. No CPU reconstruction, uniform update or readback is required.

`setup(samples, contacts)` retains two records per contact plus two control/error
records: `32 * contacts + 32` bytes. Capacities are positive and bounded by the
existing two-record sample and six-record contact buffer limits. Setup requires
compute support and eight storage bindings; each actual pass uses at most six.

`evaluate(contacts, current, motion, metadata)` accepts distinct resident buffers:

- `contacts`: six records per allocated contact, using the narrowphase ABI.
- `current`: position records followed by orientation records, two per sample.
- `motion`: one `velocity.xyz / inverseMass` float record per sample.
- `metadata`: `{activeProxies, contactCount, stickyErrors, activeSamples}`.

The returned storage has two interleaved records per contact:

1. Barycentric contact-point velocity and `sum(weight² * inverseMass)`.
2. Least-squares triangle angular velocity and a zero reserved word.

Zero inverse mass does not imply zero prescribed velocity. Fixed or kinematic
supports can therefore contribute motion without contributing dynamic response.
Spin uses all three cyclic edge differences, matching the centered CPU fit.
The GPU solves in an orthonormal triangle plane and obtains the planar covariance
determinant from squared area, preserving thin dimensions that cancel in an FP32
Cartesian normal matrix. Numerically degenerate faces return zero spin.

Invalid prefixes set bit 1. Invalid active indices, barycentric weights, sample
positions, velocities, inverse masses or nonfinite results set bit 4194304.
Errors are sticky and invalidate the complete contact prefix. Output is trial
storage: another lane can have written valid data before an error is discovered,
so consumers must observe the shared gate. The stage never commits world state.
All recycled compute views are read/write to preserve backend dependencies.

The surface fixture compares outputs against CPU contact geometry and double
precision spin, matching contacts by identity rather than assuming GPU order.
Its 86 cases run in three modes: initial geometry, resident geometry updates, and
updates through bounds/broadphase. Coverage includes deforming and rigid face
motion, thin geometry, prescribed translation, mixed masses, repeated dispatch,
late invalid velocities/inverse masses, geometry errors and capacity errors.

This is a prerequisite for two-way grain/elastic contacts. It does not yet apply
DEM forces, transport friction history, reduce barycentric node reactions or
connect grains and elastic nodes into the common world acceptance transaction.
[SurfaceReactions](gpu-surface-reactions.md) now provides the separate force
distribution and per-owner reduction stage.
