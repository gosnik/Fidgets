# Resident grain boundary bridge for MPM contact

`compute::MpmGrainBridge` adapts resident DEM grain records to the existing material
contact solver and stages the returned grain velocities for common publication.
It is a contact-stage component, not yet a complete mixed DEM/MPM world step.
The interactive playground still uses CPU physics. `RigidWorld::setup` still
rejects combined MPM/grain worlds until integration and retry ownership are wired.

## Ownership and layout

Inputs use the existing DEM ABI: N sphere positions/radii, 2N interleaved
linear-velocity/mass and angular-velocity/inertia records, N quaternions, 2N
material records, N generation/alive identities and one metadata record. Geometry
supplies the MPM grid spacing. Grain filters are passed directly to contact solving.

At setup the bridge allocates 11N+1 records (176N+16 bytes), for up to 16,384 slots.
Three pack dispatches produce temporary boundary views: 2N poses, N sphere shapes,
N mass/inertia properties, N friction records and 3N solver velocity records.
Saved identities and a 2N proposal support publication. Grain indices remain
stable; dead and out-of-prefix slots become excluded shapes. These are disposable
contact inputs, not separately integrated rigid proxies or a second grain clock.

Active slots validate generation/alive flags, finite position/velocity/rotation,
normalised quaternion, positive mass/inertia, spherical inertia consistency,
nonnegative friction and radius at least grid spacing. Radius must also remain
within the existing grain range. Invalid active state adds `invalid_dem_state`;
an oversized prefix adds `capacity_exceeded`. Inactive payload bits may be stale
or nonfinite and are preserved without participating in contacts.

## Common-step usage

1. Pack the unchanged authoritative grain buffers.
2. Solve material contact using the bridge views and original grain filters.
3. Merge contact errors into the shared world gate.
4. Prepare scatter from the contact solver's private body velocity view. This
   verifies saved identities and finite velocity/mode, stages interleaved motion
   with exact original mass/inertia bits, and merges bridge errors into the gate.
5. After every participating domain validates, commit contact state and bridge
   motion through the same gate. Any error leaves both source grid and grain
   motion unchanged.

Sources must retain the same allocations and contents from pack through commit.
The host interface rejects changed motion/identity allocations and mismatched
commit gates. Device identity changes also invalidate publication. Pack resets
any previous proposal. Scatter is separate from commit so a late invalid grain
velocity can still prevent the grid update. Accepted scatter preserves inactive
motion and scalar mass/inertia bits exactly. Poses and rotations are not advanced
by this component; DEM integration remains responsible for that.

There are five dispatches around the existing contact solve, no runtime buffer
allocation, state upload or CPU observation. Gravity is not applied by the bridge;
a future shared step must partition kicks once across DEM/material integration.
The current fixture supplies already compatible contact velocities.

## Fixtures and remaining work

Cases 108–116 exercise active two-way frictional velocity/spin transfer against
the CPU contact law, an existing common error, unresolved radius, inconsistent
inertia, invalid quaternion, oversized prefix, ignored inactive/out-of-prefix
payloads, a late nonfinite solved velocity, and a radius below the DEM minimum even
when the grid spacing is smaller. Successful samples compare grid
and grain response; rejected samples require exact source-bit preservation.
Diagnostic readback happens after submission, outside the runtime audit.

The [shared MPM/grain interval](gpu-mpm-grain-step.md) now includes DEM contact
forces, common gravity/damping, pose advection and proposed-overlap validation.
Shared retry checkpoints and rigid/material/grain world scheduling remain required. This stage does not establish long-run
volume exclusion, the full coupling matrix or GPU operation of the playground.
Evidence: `build/validation/gpu-mpm-grain-bridge/`.

## Recorded validation

The full 116-case native GPU and WebGPU suites passed before the final minimum
radius guard was added. That WebGPU run recorded 12,318,747 dispatches with zero
audited runtime allocations, uploads, copies, maps or waits. After adding the
minimum-radius case and isolating the unresolved-radius fixture from inertia
validation, all nine bridge cases (108–116) passed again on both backends. The
final WebGPU subset recorded 2,745 dispatches with the same zero-transfer audit.
At that stage the suite contained 117 cases and a single final full run was not
repeated. The subsequent shared-interval stage passed the full expanded 128-case
native/WebGPU suite, including every bridge case.

Native, WebGPU and WebGL2 application/fixture builds passed. The final shader
header reproduced byte-for-byte, browser syntax and whitespace checks passed.
WebGL2 fixtures are build coverage only. The development server remains on 8095;
no interactive runtime path changed in this component stage.
