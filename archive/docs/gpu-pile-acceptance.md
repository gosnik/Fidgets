# Shared GPU-world pile acceptance

Fixture 123 drops 27 mixed-size DEM grains in a box built from five fixed rigid
bodies. The inner footprint is 0.8 by 0.8 units; walls are 1.2 high. The initial
three-layer arrangement uses alternating radii 0.08 and 0.10, with small horizontal
layer offsets to avoid perfectly aligned columns. Collision uses the actual box
walls and floor, with no artificial grain supports.

The authored calibration is density 2500, normal/tangential stiffness
80000/32000, normal/tangential contact damping 40/20, and friction 0.6. The world
uses gravity -4, global velocity damping rate 2, a 0.0005-second outer interval,
and up to two retry halvings. Global damping is intentional dissipation for the
interactive stability target, not a claim of energy conservation. This establishes
one operating point; it does not establish an arbitrary material/density range.

Runs cover 32, 12000 and 24000 accepted intervals: a short CPU/GPU numerical
comparison, six-second settling, and twelve-second continuation. Both CPU and
GPU independently check every outer interval:

- Finite position, linear velocity and angular velocity.
- Grain extents within x/y ±0.42, centre height between 0.8 radius and 1.2.
- Maximum of linear speed and angular surface speed (`radius * |omega|`) at most 5.
- Every grain pair's overlap at most 20% of the smaller radius, independently of
  the solver's neighbour/contact generation.

The two long runs require both speed measures below 0.15 throughout their final
1000 intervals (half a second), at least 13 overlapping grain pairs at completion,
and a highest grain centre between 0.25 and 0.7. These distinguish a settled stack
from a single floor layer or a briefly quiet snapshot. Accepted-clock, state-layout,
finite-state and GPU residency checks remain enabled. Long trajectories are
retained as diagnostic differences instead of pass/fail comparisons.

The test-only GPU metrics occupy three records and use one single-lane dispatch
per outer interval. Its all-pairs check is deliberately independent of simulation
neighbours and is limited to this small fixture. It neither feeds back into the
simulation nor requires runtime readbacks. The standard harness reads the final
metrics after audited submission completes.

Initial calibration diagnostics:

- Density 1000, contact damping 200/40, stiffness 20000/8000 and one retry halving
  exceeded the summed damping timestep guard as contacts accumulated.
- Density 2500, damping 40/20, world damping 2 and two halvings removed that initial
  rejection, but stiffness 20000/8000 allowed a radius-0.10 grain to reach centre
  height 0.079989 at interval 754, just beyond the 20% floor-overlap target.
- The fixture stiffness was increased to 80000/32000 while preserving all
  acceptance limits. At three seconds the CPU pile had 32 grain contacts and
  a 0.269952 top height, but still reached speed 0.410940 during its final half
  second. The final runs assess settling at six seconds and continuation to
  twelve seconds with the same half-second speed window and limits. Validation
  results are tracked in the engine progress log.

Run from the repository root:

```sh
python3 fidgets/tools/run_test.py -- env FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=123 FIDGETS_WORLD_LAST_CASE=123 fidgets/build/native/fidgets_compute_tests
FIDGETS_COMPUTE_ONLY=world FIDGETS_WORLD_FIRST_CASE=123 FIDGETS_WORLD_LAST_CASE=123 FIDGETS_WORLD_TIMEOUT_MS=600000 FIDGETS_PLAYWRIGHT_MODULE=/tmp/fidgets-browser/node_modules/playwright node fidgets/tests/compute_browser.cjs http://127.0.0.1:8095/webgpu/fidgets_compute_tests.html /opt/google/chrome/chrome
```

This fixture does not cover a dense production sand tray, a moving sieve or
elastic basket, ten-minute endurance, or real-time throughput.

## Validation results

All three runs passed on native NVIDIA OpenGL and WebGPU, including their
independent CPU reference checks. Peak speed was 1.78398 and maximum grain-pair
overlap was 0.17950013 of the smaller radius in both long runs on both backends.

| Backend | Simulated seconds | Final-window maximum motion speed | Grain contacts | Highest centre |
| --- | ---: | ---: | ---: | ---: |
| Native OpenGL | 6 | 0.000776330 | 40 | 0.274594 |
| Native OpenGL | 12 | 0.000227868 | 40 | 0.274592 |
| WebGPU | 6 | 0.001056515 | 40 | 0.2683813 |
| WebGPU | 12 | 0.000341230 | 40 | 0.2683809 |

The WebGPU audit recorded 121,932,390 dispatches and zero runtime allocations,
uniform/state uploads, readbacks or waits across the three runs. This is a
residency result, not a throughput result. All three target builds, generated
shader reproduction and syntax/whitespace checks passed. Logs, including original
calibration diagnostics, are in `build/validation/gpu-pile/`.

The maximum long CPU/GPU state-component differences (approximately 0.595 native
and 0.366 WebGPU) are retained in those logs as diagnostics. They combine position,
velocity and quaternion components with different units and are not physical
distance/error measures. Bounded motion, contact quality and sustained settling
are the long-run acceptance gates.
