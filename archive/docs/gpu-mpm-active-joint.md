# Material loading of an active GPU AVBD joint

The reusable MPM/AVBD interval now has a fixture with an active translational
joint between a material-loaded box and a fixed anchor. The anchor is represented
as a second rigid body with zero mass and excluded collision shape kind 2, so it
participates in AVBD constraints without creating a second material boundary.

Three cases compare an unrestrained control, an established stiff joint and a
late material failure with that joint active. The joint has finite linear
stiffness 1e8, zero angular stiffness and explicit matching generation/history
with an initialized linear penalty. This validates an established finite joint;
it does not characterize convergence from fresh zero penalty or hard-joint
multipliers.

The accepted loaded joint must keep body displacement below half the control
magnitude, preserve both fixed-anchor pose records exactly, retain particle mass
and reference volume, and carry a nonzero finite reaction. For this finite joint
the reaction is penalty times anchor separation. Its dual multiplier remains
zero by design; the first strengthened assertion incorrectly tested that
multiplier and was corrected after inspecting the solver's finite/hard branch.
Joint history must change on acceptance. A late failed material reconstruction
must preserve original particles, both rigid poses/velocities and all five seeded
joint-history records exactly.

Native control displacement was -3.67904e-5 and constrained displacement was
-7.2852e-7. These are single-interval observations supporting the bounded
restraint test, not a calibration or long-run accuracy claim. Body poses are
corrected after the fixed-geometry material contact solve. Multiple mechanisms,
post-correction contact quality, fresh-joint convergence, rigid contact chains,
retry scheduling and sustained scenes remain unfinished.

All 77 combined native GPU and WebGPU fixtures passed. The browser audit covered
56,468 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits; zero-byte Sokol writes are reported separately. All three test targets
built. This fixture uses existing engine stages and shaders. Evidence:
`build/validation/gpu-mpm-active-joint/`.
