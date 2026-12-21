# Shared GPU-world sieve acceptance

## Elastic opening: CPU reference established

Current velocity-preserving integration was recalibrated with edge compliance
0.0001 and grain density 60. The unchanged CPU gates passed: one/two-second
load sag was 0.00259201/0.00594724 m; small-grain heights were
0.0799102/0.0449084 m and retained-grain heights 0.569726/0.555404 m.
The older results below are historical diagnostics. The old GPU run was stopped
when integration changed; current native and WebGPU sieve acceptance is pending.
See `build/validation/mpm-world-velocity/sieve.log`.


`scenes::elastic_granular_sieve` constructs a 36-node XPBD sheet with a resolved
0.16 m square hole, 48 collision triangles, a fixed outer perimeter, and a catch
floor. No triangle spans the opening. Three independent worlds contain an empty
control, a radius-0.045 grain, or a radius-0.11 grain. They share material and
step settings: 0.000125 s intervals, gravity -4, damping 2, and one retry halving.

The CPU granular suite runs all three worlds for 8,000 and 16,000 intervals
(one and two seconds).
Every interval checks bounded mesh/grain motion, opening-edge lengths between
0.12 and 0.20 m, mesh edge stretch below 15%, and oversized-grain retention above
the moving rim. The small grain must reach the catch floor; the large grain must
have an upward response. The final quarter-second mean rim height must decrease
by more than 0.002 m under the retained grain relative to the empty control.

The complete CPU granular suite passed. Small/large final grain heights were
0.0517391/0.563536 m, retained-grain peak upward speed was 0.479584 m/s, and mean
load sag was 0.00288281 m at one second. At two seconds, small/large heights were
0.0449542/0.565361 m and load sag was 0.00331426 m, with all interval checks passing.
Evidence: `build/validation/cpu-elastic-sieve/suite.log`.
Run just this reference with `fidgets_granular_tests --elastic-sieve`.
Shared-world GPU fixtures 127–129 now construct these same empty/small/large
worlds with operations of 4, 8,000 and 16,000 intervals. Short runs retain CPU/GPU
numerical comparisons; long runs independently enforce the stability and
interaction gates. A test-only shader checks the 36 nodes, all recipe edges,
opening lengths and optional grain each interval, accumulating rim height and
upward response in three resident records. Empty-grain inputs alias read-only
node buffers with explicit zero grain count. Final acceptance alone reads the
metrics. Run all three cases in order so loaded means have their empty controls.
Candidate pools allow 2,048 pairs, exceeding all 1,176 possible pairs among
49 proxies before filtering. These are bounded fixture budgets.

Native, WebGL2 and WebGPU builds, shader reproduction, and browser syntax checks passed.
All nine CPU references used by the GPU harness also passed with surface
warm-starting disabled; see `gpu-harness-reference.log` beside the CPU suite log.
The short empty native GPU case passed; that obsolete run has been stopped.
WebGPU runtime acceptance remains pending. Run the GPU fixtures from the repo root:

```sh
python3 fidgets/tools/run_test.py -- env FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=127 FIDGETS_WORLD_LAST_CASE=129 fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=127 FIDGETS_WORLD_LAST_CASE=129 FIDGETS_WORLD_TIMEOUT_MS=600000 FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright node fidgets/tests/compute_browser.cjs http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

This does not establish endurance,
general mesh self-collision, or broader material operating ranges.

## Fixed rigid opening

Fixture 121 ports the CPU granular sieve geometry into `compute::RigidWorld`:
18 intersecting fixed box bars, a catch floor, and two DEM grains. Bars are 0.04
units wide at 0.2 spacing, leaving 0.16 openings. Grain diameters are 0.09 and
0.22. The shared world uses gravity -4, a 0.0005-second interval, and one allowed
retry halving. No collision group suppresses the intersecting bars.

The three runs cover 0.5, 3 and 6 simulated seconds (1,000, 6,000 and 12,000
accepted intervals). A test-only device dispatch samples every outer interval:

- Both grain positions and velocities must be finite, positions stay within
  x/y ±1.25 and z [0, 1.5], and linear speed stays at most 5.
- The oversized grain's centre must stay above the bar top at z=0.52 throughout.
- The small grain must cross below that height during the run.
- The three- and six-second runs additionally require the small grain below
  z=0.2 and both linear speeds below 0.15 at completion.

The CPU reference independently checks these conditions. The existing short
trajectory/state comparisons, accepted-clock checks and WebGPU residency audit
also apply. Device metrics are read only after submission completes. They do not
feed back into simulation. The 1.5-second exploratory CPU run had residual
speeds 0.319525 and 0.411447; settling is assessed at the established CPU fixture's
three-second horizon and the longer continuation, without changing speed limits.

The fixture exposed rigid narrowphase exhaustion from fixed/fixed bar contacts.
The world now filters rigid pairs with no dynamic participant before narrowphase;
fixed/kinematic combinations are also excluded. Surface candidates and the
separate DEM boundary collision path retain prescribed bodies. These excluded
rigid pairs still consume broadphase candidate capacity. Fixture 122 verifies
fixed/fixed, fixed/kinematic and kinematic/kinematic overlapping boxes with a
single-contact budget, while comparing prescribed motion with the CPU reference.

Run from the repository root:

```sh
python3 fidgets/tools/run_test.py -- env FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=121 FIDGETS_WORLD_LAST_CASE=122 fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=121 FIDGETS_WORLD_LAST_CASE=122 FIDGETS_WORLD_TIMEOUT_MS=600000 FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright node fidgets/tests/compute_browser.cjs http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

This is fixed-sieve acceptance with two grain sizes, not a moving sieve, pile or
basket acceptance result, a ten-minute endurance result, or a throughput claim.

Validation: all six fixtures passed on native NVIDIA OpenGL and WebGPU. The
WebGPU execution audit recorded 26,755,318 dispatches and zero runtime allocations,
uniform/state uploads, readbacks or waits. Native minimum heights were 0.036412343
for the small grain and 0.58160126 for the oversized grain in both settling runs.
All three target builds and generated-header reproduction passed. Evidence is
preserved in `build/validation/gpu-sieve/`, including the original capacity failure
and the exploratory CPU settling diagnostic.

Existing rigid/contact cases 0–10 and surface cases 43–47 passed all 48 checks
on each backend after the filtering change, with their existing capacity-failure,
mask, joint-exclusion, contact-response and surface-reduction assertions intact.

## Prescribed moving sieve

Fixture 124 translates all 18 bars at velocity (0.02, 0, 0), with the catch floor
remaining fixed. The original two grains are still dropped from z=0.9. It uses
world velocity damping rate 2 as explicit dissipation for the interactive
stability target. Runs cover 0.6, 3 and 6 simulated seconds, with the same
per-interval passage, retention and bounded-motion checks as fixture 121.

Every bar must finish within 0.0005 of its prescribed translated position; this
checks the complete moving grid and its preserved openings. At three and six
seconds, the retained grain must move forward by at least one quarter of the
sieve travel, and both grains must satisfy the existing 0.15 final-speed bound.
The small grain must reach the stationary catch floor. CPU reference checks,
GPU state comparisons, accepted clocks and residency audits remain enabled.

An initial undamped run passed the short passage/retention check but failed
three-second transport: the retained grain was at x=0.500147 with forward
velocity 0.201849 after the bars had travelled 0.06. It was still oscillating.
The final fixture adds damping without changing geometry, drop positions or
acceptance limits. Its short run was extended from 0.5 to 0.6 seconds to observe
passage under damped falling motion. The diagnostic is preserved in
`build/validation/gpu-moving-sieve/`; validation results are tracked in the engine
progress log.

Run the commands above with both case selectors set to 124. This covers rigid
prescribed boundary motion. A deforming XPBD sieve, an elastic basket, broad
operating ranges and endurance/performance acceptance remain separate work.

Validation: all three moving-sieve runs passed on native NVIDIA OpenGL and
WebGPU, including strict CPU state comparisons and all 19,200 accepted intervals
per backend. At three/six seconds, the bars travelled 0.06/0.12 and the retained
grain reached x=0.760064/0.820153 on both backends. Native minimum retained height
was 0.58647102 throughout, while the passing grain reached minimum height
0.039911252 and settled on the catch floor. WebGPU recorded 26,227,302 dispatches
with zero runtime allocations, uniform/state uploads, readbacks or waits. All
three target builds and syntax/whitespace checks passed. Final logs are preserved
in `build/validation/gpu-moving-sieve/` alongside the undamped diagnostic.
