# Portable authored physics scenes

The scene format describes rigid bodies with collision filters, point/angular
joints, springs, scheduled impulses and prescribed velocities, elastic meshes, rigid–node attachments, grains and MPM domains.
The writer emits version 9; the reader also accepts versions 1–8. Version 1
supplies default filters; versions 1 and 2 disable retries and interface rejection
to preserve their fixed-step policy. Versions 1–3 contain no elastic domains.
Versions 1–4 contain no grains; versions 1–5 contain no MPM domains. Versions 1–6
contain no scheduled prescribed velocities. Fluids and
fields remain to be added.

`physics_engine/scene.hpp` exposes `SceneDescription`, `write_scene`, `read_scene`
and `instantiate_scene`. Names and references use scene-local indices. Loading
creates a new world with fresh generation-checked handles. Invalid input is
rejected before a replacement world is returned, leaving a caller's current world
untouched. The common `instantiate_scene(..., Backend::gpu)` entry point still
rejects GPU construction. The separate `compute::RigidWorld` adapter accepts the
same description for its supported rigid/elastic/granular subset; see
[device world limits](gpu-rigid-world.md). It rejects unsupported features during
setup instead of silently omitting them.

This is an **authored initial-condition format**, not a live simulation checkpoint.
It does not contain solver multipliers, contact/friction history, accumulated time
or GPU buffers. A replay starts at step zero and applies the authored commands.
Do not use it to claim exact continuation from a running simulation.

## Example and headless runner

[shared-mechanisms.fscene](../assets/scenes/shared-mechanisms.fscene) contains a
pendulum, a spring-mounted ball and a floor, with timed impulses. Build with
`FIDGETS_BUILD_TESTS=ON` (the default):

```sh
build/physics-tests/fidgets_scene_runner assets/scenes/shared-mechanisms.fscene 600
build/physics-tests/fidgets_scene_runner assets/scenes/shared-mechanisms.fscene --canonical
```

Run these commands from `fidgets/`. The first emits final positions, simulated
time, elastic node positions and interaction-group count as JSON; the second emits a canonical version 9
scene file. The example remains version 1 to exercise compatibility. Neither command
needs a window or graphics device. An example-file replay runs in CTest.

[elastic-loads.fscene](../assets/scenes/elastic-loads.fscene) is a version 4 example
with two balls contacting a floor and attached to elastic supports with different
edge compliance. It includes timed impulses and runs 600 intervals in CTest.
The [elastic mechanism board](../assets/scenes/elastic-mechanism-board.fscene)
contains scene 18's loaded platform, five elastic meshes and articulated
pendulum. It is also replayed for 600 intervals in CTest.

## Version 7 grammar

Numbers use the classic locale and metres/kilograms/seconds. Tokens are whitespace
separated; body names use C++ quoted-string escaping. There are no comments or
optional trailing fields. Numeric enum mappings in this version are fixed:
motion `0=dynamic`, `1=fixed`, `2=kinematic`; shape `0=box`, `1=sphere`.

```text
FIDGETS_SCENE 7
world timestep max_substeps gravity_z iterations damping max_step_halvings max_interface_residual
bodies body_count
body "name" motion shape size_xyz density friction position_xyz velocity_xyz angular_velocity_xyz quaternion_xyzw category mask group
constraints constraint_count
joint a_index b_index anchor_a_xyz anchor_b_xyz linear_stiffness angular_stiffness gear_ratio
spring a_index b_index anchor_a_xyz anchor_b_xyz stiffness rest_length shear_stiffness damping
impulses impulse_count
impulse body_index step impulse_xyz application_point_xyz point_space
coupling iterations early_exit_tolerance
deformables mesh_count
deformable "name" collision edge_compliance volume_compliance friction category mask group
nodes node_count
node position_xyz velocity_xyz mass
edges edge_count
node_a node_b
tetrahedra tetrahedron_count
node_a node_b node_c node_d
surface triangle_count
node_a node_b node_c
edge_materials count compliance_values
volume_materials count compliance_values
attachments attachment_count
attachment mesh_index node_index body_index local_anchor_xyz
granular max_grains max_neighbors max_contacts max_boundary_visits stability_fraction max_overlap_fraction max_travel_fraction
grains grain_count
grain "name" position_xyz velocity_xyz angular_velocity_xyz quaternion_xyzw radius density normal_stiffness tangent_stiffness normal_damping tangent_damping friction category mask group
mpm_domains domain_count
mpm "name" grid_origin_xyz spacing nx ny nz
points point_count
point position_xyz velocity_xyz affine_row0_xyz affine_row1_xyz affine_row2_xyz strain_row0_xyz strain_row1_xyz strain_row2_xyz mass rest_volume volume_ratio shear_modulus lame_lambda relaxation_rate
kinematic_velocities command_count
velocity body_index step linear_velocity_xyz angular_velocity_xyz
end
```

`max_step_halvings` is an integer from 0 to 8. `max_interface_residual` is a
finite nonnegative tolerance in metres; zero disables that rejection criterion.
Both fields are absent in versions 1 and 2. See [retry semantics](transactional-stepping.md).

Repeat each element row according to its count. Joint and spring rows may be
interleaved; their creation order is preserved. Quaternions are normalised on
instantiation. Box sizes are full dimensions; sphere sizes are three equal
diameters. Density determines dynamic mass/inertia; fixed and kinematic objects
have zero solver mass. Fixed objects cannot have nonzero prescribed velocities.

`category` and `mask` are unsigned decimal 32-bit integers; `group` is a signed
decimal 32-bit integer. Both masks must accept the other category unless equal
nonzero groups override them (positive allows, negative excludes). See
[collision filtering](interaction-groups.md). Version 1 omits those final three
body fields and assigns `{1, UINT32_MAX, 0}`. Versions are explicit: trailing
optional filter fields in a version 1 file are rejected.

For either constraint, `a_index=-1` denotes the world and makes anchor A a world
coordinate. Other anchors are body-local. B must reference an existing body.
Joints accept `hard` for infinite linear/angular stiffness; finite stiffness is
nonnegative. A point joint has zero angular stiffness. A revolute hinge uses two
point joints along its axis. Springs require positive finite stiffness and either
a nonnegative rest length or `-1` to measure the initial length.

Impulse commands reference dynamic bodies and run before integration at their
zero-based timestep. The impulse is world-space. `point_space` is `world` for a
fixed world-space application point, or `local` for a point in the body frame
relative to the centre of mass, resolved against the pose when the impulse is
applied (`local 0 0 0` pushes through the centre wherever the body has moved).
Versions 1–8 have no `point_space` token and use `world`. Equal-step commands
retain input order. Removing a body invalidates its pending commands rather than
redirecting them to a reused slot.

The `coupling` section and everything through `attachments` are new in version 4.
Repeat each mesh header and its topology/material sections for every mesh. All
topology indices are mesh-local. Mass zero fixes a node and requires zero velocity;
positive masses are in kilograms. Edges preserve rest length and tetrahedra
preserve signed rest volume, both measured from authored positions. Scalar
compliances are finite and nonnegative. Each material vector is either empty
(use the scalar default) or has exactly one compliance per edge/tetrahedron in
authoring order. Surface triangles remain distinct from volumetric topology.

Collision policy values are `0=disabled`, `1=frictionless_spheres`,
`2=frictional_spheres`, `3=surface`, `4=frictional_shapes`. Policy 3 is reserved and
currently rejected; other enabled policies require collision triangles. CPU rigid/surface policies and their limitations are described in
[surface contact](box-surface-contact.md); the GPU adapter supports the subset
documented in [device world limits](gpu-rigid-world.md).

Attachments reference an existing mesh, dynamic node and rigid body; the anchor
is body-local. They participate in the world's shared coupling solve. Iterations
must be 1–256 and the early-exit tolerance must be finite and nonnegative. Zero
requests a fixed outer budget (the version 4 default); disconnected domains need
only one pass. Versions 1–3 retain the legacy 1e-6 early-exit tolerance. The GPU
adapter currently requires zero tolerance; device convergence masking is pending.

Version 5 appends the `granular` policy and `grains` section after attachments,
including for worlds with zero grains. Every grain is a dynamic sphere with mass
and inertia derived from its radius and density. Stiffness uses N/m, damping kg/s
and friction is dimensionless. The policy bounds candidate work and accepted
stiffness, overlap and travel; see [shared granular physics](granular-physics.md).
The shared GPU world accepts its supported granular configurations; see
[device world limits](gpu-rigid-world.md) for coupling and capacity limits.

Version 6 appends `mpm_domains`, including for an empty material catalogue. Each
named domain owns a bounded dense grid and its authored material points. Grid
coordinates specify node zero, spacing in metres and integer axis counts. Affine
and strain tensors use three rows in row-major order. Mass is in kilograms,
rest volume in cubic metres, volume ratio is dimensionless, moduli use Pa and
relaxation rate uses inverse seconds. The strain tensor must be symmetric
positive definite. See [MPM stages](cpu-mpm-stages.md) for constitutive and
stability assumptions. All particle fields are initial conditions; this does not
serialize live solver history or elapsed time. The GPU world explicitly rejects
MPM domains until its MPM implementation is available.

[mpm-translation.fscene](../assets/scenes/mpm-translation.fscene) is a two-particle,
unequal-mass version 6 example. Its 600-step headless replay is a CTest; runner
JSON reports material positions, total mass and current volume. This is free
translation, not a contact or slime-load acceptance scene.

Format bounds: 16 MiB text, 4,096 bodies, 65,536 rigid constraints, 65,536 commands,
4,096 meshes, 65,536 attachments and 256 bytes per name. Meshes collectively may
contain 131,072 nodes, 262,144 edges plus tetrahedra, and 262,144 surface triangles.
The grain authoring limit is 131,072, also constrained by the world's `max_grains`.
MPM authoring permits 4,096 domains with 3–128 nodes per axis, at most 262,144
grid nodes and 65,536 material points across all domains. Scene-wide counts are
checked before constructing grids.
These bound authoring input, not supported real-time scene
budgets. Loading/writing validates through the CPU constructors; it is an explicit
host-side authoring operation and must not enter a GPU simulation loop.

Live checkpointing, generic commands beyond impulses (including runtime filter edits), motors, gear ratios
and custom spring laws remain open work. Existing special toy constraints are not
silently converted to this narrower format.

## Scheduled prescribed motion

Version 7 appends `kinematic_velocities` before `end`. Each velocity command targets
an existing kinematic body and replaces its linear and angular velocity at the
start of the named accepted clock interval. Zero velocity stops that component;
there is no implicit position teleport. Same-body/same-step commands retain authored
order, so the last replacement wins. Impulses still require dynamic bodies.
The combined impulse and prescribed-velocity count is limited to 65,536. Invalid
references, nonfinite vectors and out-of-range unsigned steps are rejected.

CPU callers can use `enqueue_kinematic_velocity(KinematicVelocityCommand)`, which
rejects stale handles, past steps and non-kinematic targets. A transaction restores
the pending queue on rejection; reset clears it. GPU setup packs both command kinds
into its sorted resident schedule. The accepted clock selects commands and the
existing retry schedule applies them at the first substep of an outer interval.
No clock download or per-step command upload is needed for an authored sequence.
The GPU live command API still supports impulses only; interactive replacement
velocities are not implemented by this change.

See [scheduled press cycle and validation](gpu-kinematic-schedule.md).

Version 8 appends `gear_ratio` to joint records and `shear_stiffness damping` to
spring records. Their defaults are zero when reading versions 1–7. A nonzero gear
ratio selects the retained world-Z angular coupling. Nonzero shear or damping
selects the fixed-base mounted spring law; creation validates that the base is
fixed. These fields preserve the combined sandbox recipe across CPU/GPU creation
and scene serialization.

Version 9 appends `point_space` (`world` or `local`) to impulse records; older
versions read as `world`. The CPU, GPU and Box3D backends resolve a `local` point
against the body's pose at the impulse's step. The rigid benchmark fixtures use
`local 0 0 0` so a scheduled push stays a push: with the old fixed world point a
drifted body received the push through a growing lever arm (a rolled sphere got
about 150 rad/s from 0.2 N·s), which the GPU world correctly rejected.
