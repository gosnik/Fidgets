# GPU acceptance of combined MPM contact energy

The contact trial stage now measures combined kinetic change on the GPU before
local errors are merged into the common gate. This extends the earlier
post-readback diagnostic into a runtime acceptance decision.

Each grid node contributes `0.5*m*dot(v_trial-v, v_trial+v)`. Dynamic rigid bodies
contribute the corresponding linear change and angular change at fixed
orientation, using principal inertia and inverse-rotated angular velocities.
Using differences/products avoids subtracting two independently rounded large
kinetic energies. The calculation uses actual trial velocities, so it includes
rounding in impulse application. Prescribed bodies contribute supplied boundary
work; their velocities remain prescribed. The sum of relaxed dissipation is
carried separately as a lower bound, not reported as measured dissipation.

The per-owner metric is `{kinetic change, prescribed work, dissipation lower
bound, sum of absolute linear/angular changes}`. Metrics and local error records
share a doubled owner workspace; a parallel 128-lane reduction produces paired
error/metric records per group. The final GPU pass merges errors and checks:

`change <= work - lower_bound + 2e-5*(1 + abs(work) + lower_bound + absolute_changes)`.

The additive/relative allowance accommodates FP32 reduction and velocity rounding.
It is an energy allowance per contact iteration, not a world-unit-independent
endurance guarantee. It scales with contact energy changes rather than unrelated
background kinetic energy. Nonfinite metrics reject as `invalid_mpm_state`.
A violated energy bound rejects as `mpm_step_exceeded`. Negative dissipation,
nonfinite work and nonzero prescribed work on a dynamic body are invalid inputs.
If earlier validation already failed, no energy verdict is derived from its
incomplete totals. The existing common-gate commit then preserves both original
velocity buffers on rejection.

Input work and dissipation must come from the validated contact pipeline using
the same endpoint state. This gate does not independently reconstruct prescribed
work or make arbitrary externally supplied accounting trustworthy. It also does
not check positional penetration, travel limits, contact convergence, elastic
potential energy or other solver stages. Those remain responsibilities of the
full common interval. Refreshing contacts between iterations and integrating the
resident MPM world are still unfinished.

## Validation

Seven additional fixtures exercise combined energy gain, accepted dissipative
response, accepted prescribed work, negative dissipation, nonfinite work,
upstream rejection with poisoned grid mass, and an excessive claimed dissipation
bound. They verify exact error flags, preserved common metadata and source
publication: failed proposals leave both velocity buffers bit-exactly unchanged;
accepted proposals publish the trial bits and change grid velocity. These are
in addition to the complete discovered-contact fixtures and independent CPU
energy diagnostics.

The first native run reached the negative-dissipation fixture and reported an
additional energy error from incomplete totals. Energy evaluation now requires
no earlier error. This diagnostic is retained with the final evidence.

All 56 combined native GPU and WebGPU fixtures passed. The browser audit covered
48,121 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built, and the four-language generated header reproduced exactly. Execution
coverage remains native GL and WebGPU. Evidence:
`build/validation/gpu-mpm-contact-energy/`.
