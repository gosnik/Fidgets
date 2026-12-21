# Resident external forces on elastic nodes

`ElasticSolve::begin(input, forces)` optionally accepts N resident FP32 records
`{force.xyz, 0}` matching the node allocation. Forces are in newtons, not impulses
or accelerations. All payloads must be finite with a zero reserved word, including
fixed-node entries. Buffer sizes and aliases with authoritative state or solver
workspace are rejected before dispatch.

The eight-binding `elastic_predict_forces` kernel computes the velocity kick
`force * dt * inverse_mass`, then forms the inertial prediction using that velocity
and gravity. It writes private prediction/working buffers only. Fixed nodes keep
their positions. Their reaction forces must be accounted for by the coupling
owner; this operator does not create a reaction diagnostic or a contact law.

The force buffer is consumed once by `begin`. Repeated proximal `solve` calls
restart from that same prediction, so forces and gravity do not accumulate again.
Velocity reconstruction, damping, speed/displacement checks, late error merging
and final publication use the existing elastic transaction. Invalid forces set
`invalid_elastic_state`; excessive resulting travel/speed uses the existing
`elastic_step_exceeded` gate. No kinetic state or constraint history publishes
when the shared gate rejects the interval.

`DeformableDomain::predict(dt, gravity, forces)` supplies the CPU reference with
one `float3` per node. It validates the force count and finite inputs before
prediction. The CPU unit check verifies mass-scaled acceleration, fixed support,
invalid inputs and five repeated proximal solves applying the force only once.

Cases 74–83 add 30 GPU checks: free nodes with mixed masses, anchored chains,
tetrahedra, repeated solves, invalid payloads, excessive forcing, late rejection
with populated constraint history, fixed nodes, simultaneous point targets and
zero forces. Capacities cross 128-thread boundaries (up to 260 nodes). The new
checks pass on NVIDIA OpenGL, Mesa llvmpipe and WebGPU. All 252 elastic checks
pass on NVIDIA and WebGPU, and all 18 CPU suites pass. The 30-check WebGPU audit
records 23,237 dispatches with no runtime state/uniform uploads, allocations,
readbacks or waits. Evidence is in `build/validation/gpu-elastic-loads/`.

This supplies the elastic receiving side for DEM coupling. Resident grain/triangle
contact generation, reaction reduction and solver-load routing are now available
as components. The production rigid/elastic/grain transaction still needs to
connect them. A force vector alone does not establish a stable coupled DEM step;
the optional bound check below validates the summed explicit terms.

The full 252-check WebGPU run recorded 2,332,262 dispatches with the same
zero-transfer/allocation/wait invariant. Native Metal and D3D execution remain
unverified; the shader regenerated for all four targets and matched its header.

## Explicit contact stability

`begin(input, forces, stability)` now accepts optional N `{K,D,0,0}` records.
These are sums of conservative contact response times stiffness/damping, in
inverse-seconds-squared and inverse-seconds respectively. They are not raw
spring coefficients: the gate does not multiply by node inverse mass again.
The owning coupling operator must sum every explicit contribution before calling
begin. Implicit XPBD constraints continue to use their own proximal solve.

When bounds are supplied, `settings[1].w` is a finite stability limit in `(0,1]`.
The five-binding `elastic_load_stability` kernel validates all payloads and
requires both `dt*sqrt(2*K) <= limit` and `dt*2*D <= limit` on each dynamic node.
Fixed nodes validate their records but impose no dynamic bound. The kernel
reorders arithmetic to avoid overflowing `2*K` or `2*D` before multiplication
by the timestep. The existing timestep-squared validity gate still applies.

The stability kernel runs after initial settings validation and before prediction;
a second gate propagates its errors before any force kick. Invalid bound values
use `invalid_dem_state`; excessive K/D uses `dem_step_exceeded`; an invalid limit
uses `invalid_elastic_state`. Late failures preserve accepted positions,
velocities and multiplier history. The optional buffer must match the node count
and must not alias forces, authoritative state or solver workspace. Supplying
bounds without forces is rejected. The constant-force API remains available
without bounds; its unused settings word has no effect.

No workspace allocations were added. The extra work is two dispatches per begin
when bounds are present; repeated proximal solves do not reapply forces or rerun
this once-per-interval check. Publication still requires merging other domain
errors into the elastic metadata before commit.

Cases 84–95 add 36 checks across 1/129/257-node capacities (plus the anchored
chain): safe loads, excessive K or D, summed stiffness unsafe despite each half
being safe, invalid bounds/reserved words/limits, fixed supports, repeated
proximal solves, GPU-poisoned bounds after two accepted steps with populated
history, large finite bounds with a small representable timestep and extreme
damping. The shared three-domain driver remains to be connected.

All 288 elastic checks pass on native NVIDIA OpenGL and WebGPU. The new 36 also
pass on Mesa llvmpipe. The full WebGPU audit recorded 2,346,379 dispatches with
zero runtime allocations, state/uniform uploads, readbacks and waits. The live
WebGPU elastic contact tray (scene 19) passed frames, interaction, rebuild and
rendering. Evidence: `build/validation/gpu-elastic-stability/`. Both shaders
regenerated for GLSL/HLSL/Metal/WGSL and matched the checked-in headers; execution
on native Metal and D3D remains unverified.
