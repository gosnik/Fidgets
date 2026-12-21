# Shared GPU MPM and AVBD integration interval

The material/contact diagnostic pipeline now composes the full `RigidSolve`
implementation with MPM transfer and contact iterations. This verifies the
existing staged interfaces can share one publication decision without an early
rigid velocity write.

The command order is:

1. Scatter MPM particles, update grid velocities and run refreshed material/rigid
   contact iterations in private velocity storage.
2. Construct `RigidSolveInput` with original rigid poses and the contact solver's
   private rigid velocity buffer. Use the common physics metadata as rigid solve
   metadata; its x field must be the active rigid body count.
3. Run `RigidSolve::prepare_step` to predict once, execute the configured AVBD
   iteration budget and reconstruct velocities once. Poses, velocity and rigid
   histories are still private. Independently reconstruct MPM particles from the
   private contact grid.
4. Merge material and contact failures into the common metadata already carrying
   AVBD failures. No participant has yet published original state.
5. Commit the rigid solver first. It publishes poses and histories only if the
   common gate is clear, and writes integrated velocities into the contact
   solver's private velocity buffer. Then commit the contact solver to copy those
   velocities into original rigid storage, and commit material particles.

The rigid iteration order follows the [webphysics AVBD pipeline](https://github.com/jure/webphysics#avbd-pipeline).
Collision and graph preparation happen once per interval. Each iteration sweeps
the body colors and updates the dual variables. The standalone and coupled paths
share this loop so the scene's rigid iteration count has the same meaning in both.

All publication dispatches are ordered after the shared decision. A material
reconstruction failure rejects prepared rigid poses and histories; a rigid
failure rejects the material proposal. The rigid velocity history block receives
the pre-integration contact-adjusted velocity, as required by the existing AVBD
integration ABI. No CPU state transfer is involved.

This ordering assumes fixed geometry during the preceding contact iterations and
uses the common timestep for both domains. It does not establish contact quality
after AVBD position corrections. That needs interval bounds and/or refreshed
coupling stages, especially for constrained mechanisms. The scene world's
scheduler, common retries, moving-boundary coverage and sustained scenes remain
unfinished.

## Validation scope

Three new fixtures run the full GPU rigid solver alongside the existing APIC
material/contact pipeline, with a dynamic wide box and one material particle.
The accepted case checks body displacement from the material reaction, particle
fields and rigid velocity/history against the reference response. A late invalid
material finish and a rigid speed-limit rejection preserve original particles,
rigid velocities and rigid poses. Both use one common metadata record.

These fixtures have allocated but inactive joint and rigid-contact slots. They
exercise rigid graph setup, integration and primal stages, but do not prove MPM
coupling through active joints or rigid contact chains. The earlier coupled
WebGPU x=256 regression remains open.

The combined fixture needed larger test-executable resource pools: 256 shaders
and pipelines, 8,192 views and 4,096 buffers. Initial native setup attempts
exhausted the view and buffer pools before the new physics assertions ran. Those
logs are retained; the changes affect test resource pools only.

All 68 combined native GPU and WebGPU fixtures passed. The browser audit covered
52,043 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built. This integration reuses existing shader stages. Evidence:
`build/validation/gpu-mpm-avbd-interval/`.
