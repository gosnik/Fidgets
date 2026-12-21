# CPU MPM–rigid impulse exchange

`exchange_mpm_rigid` implements a supplied-contact, velocity-level exchange for
an MPM grid node and a rigid body. It is a pure operator: it does not discover
contacts, integrate time, modify a world, or claim a complete coupled scene.
`MpmDomain::apply_grid_impulse` receives its material impulse; the caller must
apply the returned opposite linear/angular rigid impulses exactly once.

Inputs specify grid mass/velocity, body mass, principal inertia/orientation,
body linear/angular velocity, a common application point, outward unit normal
and friction. Body mass zero means prescribed motion. The rigid moment arm is
the application point minus its centre. Both reactions use that same point so
angular momentum is not lost by applying them at different locations.

For impulse j applied to the grid, the relative velocity change is
`K j = (1/grid_mass + 1/body_mass) j + (I_world^-1 (r × j)) × r`.
The body's inverse mass/inertia terms vanish for prescribed motion. The bounded
inelastic solve uses three stages:

1. Cancel closing normal velocity with the directional effective mass.
2. Oppose the remaining tangential slip, limited by both its directional stopping
   impulse and the Coulomb budget based on the normal impulse.
3. Add a normal impulse if anisotropic rotational coupling made the contact close
   again. This increases the available friction budget, preserving the cone bound.

The implementation solves for `q = j / grid_mass` with the scaled response
`grid_mass * K`. This avoids forming an overflowing reciprocal for tiny positive
stencil masses. It converts q back to impulse and scales energy accounting by
grid mass at the end. Such contacts remain active; there is no small-mass cutoff.

Each stage dissipates contact-relative kinetic energy. This is an explicit split
approximation for stable interaction, not an exact coupled friction optimizer or
an IPC contact solve. Separating contacts produce no impulse; there is no
restitution, attraction or penetration-bias energy injection. Position recovery,
contact persistence and simultaneous multi-contact convergence remain outside
this operator.

The result reports grid impulse, opposite body impulse, body angular impulse,
normal impulse and contact dissipation. For a prescribed boundary it also reports
`boundary_work = j · boundary_point_velocity`. Dynamic-pair kinetic energy change
is minus dissipation; grid energy change against a prescribed boundary is its
work minus dissipation. Invalid geometry/masses/inertia are rejected; nonfinite
or unrepresentable response and an energy increase beyond floating-point
allowance request an MPM stability rejection. Reports retain signed roundoff
rather than silently clamping the accounting result.

The MPM CTest now checks exact head-on reduced mass, a Coulomb-limited sliding
case, moving prescribed-boundary work and separating-contact inactivity. A
27-case sweep combines grid/body masses {0.01, 1, 100}, rotated anisotropic
inertia and friction {0, 0.5, 2}. It checks linear/angular momentum, kinetic
energy balance, non-closing final relative normal velocity and the impulse cone.
These are isolated operator ranges, not supported whole-scene material ranges.
A composed particle-to-grid/contact/grid-to-particle test also verifies that the
reaction reaches both participants and preserves total angular momentum,
including APIC's affine spin contribution.

Native CPU and both WASM test runs passed, as did native/WebGPU/WebGL2 builds.
Evidence is under `build/validation/cpu-mpm-contact/`. These are CPU/WASM operator
tests, not GPU contact execution. Constrained-body feedback, press/slime acceptance
and GPU kernels remain pending. This work preserves all P5/P6 coupling requirements; it does not
replace them with a single-contact test.

## Shared CPU world contacts

PhysicsWorld now discovers occupied-grid contacts against oriented boxes and
spheres within half a grid spacing of the surface. Four sequential impulse
passes update grid velocities and opposite rigid linear/angular velocities before
AVBD prediction. Dynamic boundaries include the same gravity increment as the
grid, so shared free fall creates no support reaction. Material advection and
strain updates finish after the rigid solve; world damping is applied at finish.
Contacts connect material and body interaction groups and obey body collision
filters against the default material filter. Removal and filter changes prune
the corresponding contact records.

The world transaction restores contact impulses/statistics and committed particle
fields together with rigid state. Tests cover rotated box/sphere two-way momentum,
prescribed platen work, filtering/removal, co-falling bodies and late G2P rejection
after an earlier material committed. Removing the failing domain then produces
the same reaction as a clean control. A 600-step fixed-floor retention test stays
bounded, ending at z=1.49337 and volume ratio 0.982805.

This is a partitioned approximation: geometry stays fixed during the four contact
passes, and material contact does not yet iterate with the later AVBD constraint
response. Limits are 1,048,576 candidate visits and 65,536 contacts per substep;
capacity exhaustion fails atomically. Grid embedding deeper than two spacings
requests a common-world stability retry. CCD, per-material collision filters,
constrained load-scene acceptance and GPU material execution remain open.

## Multi-particle press benchmark

A 27-particle patch (3 × 3 × 3, spacing 0.12 m, density 80, shear modulus 80,
Lamé lambda 1000, relaxation rate 0.65) is pressed against a fixed floor.
The prescribed platen travels downward at 0.12 m/s for one second using
0.001 s intervals and damping rate 2. A stationary-platen control uses identical
material and geometry. Every interval checks bounded positions and speed below
3 m/s; the driven case must report positive work/reaction and at least 1% volume
compression relative to the control.

The original run rejected a tiny stencil mass with an unrepresentable reciprocal.
After the scaled solve, the native benchmark passed without changing its settings
or gates: control volume 0.046656, compressed volume 0.0450996, boundary work
0.57528, and accumulated platen reaction impulse 4.794. Removing the platen and
advancing another second passed bounded position/speed and volume-recovery gates,
ending at volume 0.0465835. This covers one compression/release cycle; repeated
cycles, larger loads, constrained actuators and GPU MPM still require validation.
