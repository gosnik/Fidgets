# Instrumented live world frame-budget probe

`tests/world_frame_budget_browser.cjs` measures a dedicated WebGPU application
window using the standard leftmost/no-focus launcher. The default scene is 21;
pass another scene query explicitly. Ten warmup callbacks precede measurement.

```sh
FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright \
node fidgets/tests/world_frame_budget_browser.cjs \
  http://127.0.0.1:8095/webgpu/fidgets.html?scene=21 \
  /opt/google/chrome/chrome /tmp/fidgets-frame-budget.json
```

`FIDGETS_BENCH_FRAMES` selects 10–600 measured callbacks (default 60).
`FIDGETS_BENCH_TIMESTEP` must match the authored outer timestep (default .000125
for scene 21); the probe does not infer a timestep from step counts. The report
contains frame interval and callback mean/p50/p95/max, accepted outer intervals,
simulated seconds, wall duration and final queue-drain/readback duration.

The fixture pauses RAF scheduling before and after measurement to inspect the
GPU clock. No readbacks or waits occur within measured callbacks. Timer polling
is used by the harness so its own waiting does not add RAF samples. The final
completion duration includes queue drain/readback overhead; it is distinct from
CPU callback time and frame interval, and none is an isolated GPU timer result.
The initial pause may add backlog before resumption; this measures loaded live
submission throughput, not input-to-photon latency or an uninstrumented frame-rate
guarantee. Captured clock buffers have COPY_SRC enabled for this test only.

Do not run this concurrently with another GPU fixture when comparing budgets.
Physics errors fail the probe; a completed report is a measurement, not proof of
long-run stability or the plan's performance gates. Runtime validation passed on the NVIDIA WebGPU live tray. Initial 30-frame
measurements found roughly 545 ms mean frame spacing with the old 64-step budget.
After enabling one retry halving, isolated 60-frame trials compared one and two
outer intervals per frame:

| Budget | Mean frame ms | p95 frame ms | Mean callback ms | Simulated s / completed wall s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 16.724 | 22.5 | 8.165 | .007173 |
| 2 | 32.222 | 57.2 | 15.315 | .007398 |

The live GPU tray now uses budget 1. The two-interval budget gained little
simulation throughput while degrading frame spacing. This improves responsiveness
and enables bounded recovery, but simulated time remains far below real time;
it does not satisfy the plan's throughput gates. Trials warm up by frame count,
not by matching physical state, so these are live scheduling measurements, not
controlled solver speedup claims. Reports, including earlier exploratory runs,
are in `build/validation/gpu-frame-budget/`.

## Compute-pass GPU timestamps

Set `FIDGETS_BENCH_GPU_TIMESTAMPS=1` to request the optional WebGPU timestamp
feature in the diagnostic browser harness. It timestamps compute passes in the
first measured frame and groups their durations by the pipelines used in each
pass. The 4,096-query allocation is created before measurement. Resolution and
readback happen only after RAF is held, outside the reported completion duration.
This mode fails if timestamps are unavailable or the query capacity is exceeded.
It adds profiling overhead; use ordinary runs for throughput comparisons.

All reports also include per-pipeline dispatch counts and primitive-workspace
capacities. A timestamp group containing multiple kernels measures their entire
compute pass, not individual dispatches. Render passes are not timestamped.
These additions are confined to the harness; normal application frames do not
request timestamps, map buffers or wait for the GPU.
