# Shared GPU-world elastic basket acceptance

Fixtures 125 (loaded) and 126 (empty) extend the CPU granular load-transfer test
to the shared resident world. They use the existing mixed granular tray recipe:
four radius-0.1 DEM grains, a nine-node/eight-triangle XPBD bowl, and two movable
AVBD supports attached to world springs. The empty control removes only the
grains. Scene forces, mesh, supports and timestep policy are otherwise identical.

The outer timestep is 0.000125 seconds with one permitted common retry halving.
The three operations run 4, 4000 and 24000 accepted intervals: a short numerical
comparison, half-second interaction, and three-second acceptance. The last run
averages mesh-centre and both support heights over intervals 16000–23999 (the
final second). On CPU and GPU independently, removing the grains must raise each
mean height by more than 0.005. Both cases must be run in order in one process;
the final empty control rejects a missing loaded baseline.

Additional acceptance checks:

- Every grain remains above z=1 and within x ±1.2 and y ±1 throughout the run.
- The loaded three-second run records upward grain velocity above 0.01, showing
  response from the basket while retention excludes the lower catch floor.
- The longer runs check every accepted clock, finite/bounded support, node and
  grain motion, and edge distortion using the existing tray stability envelope.
- Short CPU/GPU state comparisons remain; the long runs use independent stability
  and load-transfer gates rather than matching exact trajectories.

The test-only basket metrics use three device records and one dispatch per
interval. They accumulate the selected-window heights, sample counts, retention
flags and maximum upward grain velocity. The generalized tray sampler supports
both four grains and the empty control. In the latter, its unused grain bindings
alias read-only node inputs and its explicit grain count is zero. No host physics
state is uploaded or queried during audited simulation; final measurements are
read only for acceptance.

Pools are sized for this bounded fixture. Both broadphases allow 128 candidates:
15 rigid/surface proxies can produce up to 105 unordered pairs, and 12 grain/face
proxies up to 66. Same-family candidates can be filtered after broadphase, so
counting only desired cross-family contacts is insufficient. An initial smaller
pool rejected at clock zero with error 64; that log is retained. Force/contact
capacities are 16 rigid, 8 rigid/surface, 8 grain/grain, 32 grain/rigid and 32
grain/surface records. This sizing is not a general live-scene capacity guarantee.

Run from the repository root:

```sh
python3 fidgets/tools/run_test.py -- env FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=125 FIDGETS_WORLD_LAST_CASE=126 fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=125 FIDGETS_WORLD_LAST_CASE=126 FIDGETS_WORLD_TIMEOUT_MS=600000 FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright node fidgets/tests/compute_browser.cjs http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

All six native and all six WebGPU checks passed, including CPU and GPU
load-transfer gates, retention and bounded motion. WebGPU empty-minus-loaded
mean heights were 0.0177395/0.00608044/0.0180291 for mesh/supports. Its audit
recorded 273,207,154 dispatches and zero runtime allocations, uniform/state
uploads, readbacks or waits. Detailed
measurements are tracked in the engine progress log. Evidence is
stored under `build/validation/gpu-basket/`. This fixture does not establish broad
material operating ranges, deforming-sieve passage, ten-minute endurance, or
real-time performance. All remaining engine milestones stay in scope.
