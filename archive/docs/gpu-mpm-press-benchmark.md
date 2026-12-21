# Shared CPU/GPU material press benchmark

`scenes::material_press(bool driven)` provides the same authored compression setup
for the CPU world and resident GPU world. The stationary control and downward
press each run for 1,000 accepted intervals at 1 ms, with no subdivision. This is
a bounded one-second benchmark, not an indefinitely running interactive scene.
The platen continues downward if a caller advances beyond that interval; the separate
[scheduled cycle](gpu-kinematic-schedule.md) now stops and retracts safely; an
interactive press is available as [scene 23](interactive-material-press.md).

## Recipe and acceptance

The material contains 27 APIC/MPM points in a 3×3×3 block, spaced 0.12 apart.
Each has mass 0.13824, reference volume 0.001728, shear parameter 80, volumetric
parameter 1000 and relaxation 0.65. It uses the existing dense 16³ grid with
spacing 0.2 and origin zero. Gravity is zero and damping is 2. A fixed base spans
the material, while a prescribed platen begins at z=2 and moves downward at
0.12 units per second in the driven case. Its centre ends near z=1.88.

GPU fixtures 101 and 102 use 256 material contact slots, eight contact iterations,
and 16 rigid pair/contact slots. The same scene description instantiates the CPU
test, replacing its duplicate authoring code. The existing CPU release phase still
removes the platen and tests another second of bounded volume recovery.

For every GPU interval, a diagnostic compute shader records:

- Accepted clock, common error, particle count and bit-preserved mass/reference volume.
- Finite full particle records, position bounds, minimum/maximum volume ratio J,
  maximum speed and total current material volume.
- Platen contact impulse, angular impulse, dissipation bound, prescribed work and pose.

The single diagnostic invocation reads the 27 particles and writes nine records
per sample (including driver pose and joint diagnostics for the mechanism variant) into a setup-allocated history. Simulation and diagnostic collection
require no CPU observation. Readback occurs only after all 1,000 steps are submitted.
The shader and history are fixture-only; the application does not allocate them.

Acceptance requires every clock interval to publish, no numerical error, J within
[0.2,5], speed below 3, x/y within (1,1.9), and z within (1.3,1.9). Particle centres
must also stay below platen centre minus 0.05. These base/platen allowances permit
up to 0.05 of particle-centre penetration relative to the corresponding planar
face, a quarter of the physical grid spacing. This checks bounded leakage at the
chosen resolution; it does not assert an exact reconstructed contact surface.
The platen trajectory must remain within 0.0001 of its prescribed path.

Driven final volume must be at least one percent below the stationary control,
and accumulated upward reaction and actuator work must be positive. Work must
match 0.12 times accumulated upward reaction within the stated numerical allowance.
Each step checks a nonnegative dissipation bound. These gates prioritize stable
compression and consistent load transfer over CPU/GPU trajectory identity.

## Results and remaining scope

The CPU test passed both compression controls and its release/recovery phase.
Stationary volume was 0.046656; driven volume was 0.0450996, with work 0.57528 and
upward impulse 4.794. Removing the platen recovered volume to 0.0465835 after
another second, within the existing bounded recovery criterion.

Native GPU stationary volume was 0.046656 and driven volume 0.0456634, about 2.1%
compression. Work was 0.430386 and upward impulse 3.58655. Across all driven samples,
minimum J was 0.965532, maximum speed 0.101351 and maximum per-step average platen
force 28.1298. The GPU and CPU use different partitioned contact iteration paths;
these results demonstrate common bounded behaviour, not identical forces or paths.

The subsequent [scheduled cycle](gpu-kinematic-schedule.md) verifies bounded GPU
release/recovery. A [mechanism variant](gpu-mpm-mechanism-press.md) measures
load through a finite-stiffness joint. Live press controls, wider stiffness/rate
sweeps, tighter leakage studies and ten-minute heavy
interaction remain open. The one-second benchmark does not close P5 or the full
unified-engine plan. Production physics kernels were unchanged in this stage.

Run the focused native pair with `FIDGETS_MPM_FIRST_CASE=101` through the standard
`tools/run_test.py` launcher. The browser MPM runner now supports the same start
selector; start at 101 to include the stationary control required by case 102.
The full suite still starts at zero by default. GPU execution tests run serially.

All 103 native GPU and WebGPU MPM fixtures passed. WebGPU driven volume was
0.0456634611, work 0.430383877, impulse 3.58653239, minimum J 0.965533018,
maximum speed 0.101351082 and peak per-step average force 28.1297788. The full
browser audit recorded 7,372,335 dispatches with zero runtime allocations,
uploaded bytes, copies, maps or waits during simulation. Each press fixture used
496,000 dispatches, including its 1,000 diagnostic samples. Zero-byte Sokol writes
are counted separately and transfer no state.

Native/WebGPU/WebGL2 application and MPM fixture targets built. The CPU MPM suite
passed after using the shared recipe and strengthened work/leakage checks. The
diagnostic shader header reproduced byte-for-byte and whitespace checks passed.
WebGL2 MPM GPU fixtures provide build coverage only. Evidence is retained locally
under `build/validation/gpu-mpm-press/`. The development server remains on port 8095;
this benchmark is not added to the interactive catalogue yet.
