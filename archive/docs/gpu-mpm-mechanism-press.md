# Material press driven through an AVBD joint

`scenes::material_mechanism_press(bool coupled)` extends the scheduled press
benchmark with a dynamic platen and a prescribed driver 0.6 units above it.
A joint connects their coincident anchors with linear and angular stiffness 2000.
The driver has no material contact. Its scheduled motion compresses for one second,
holds for 0.25 seconds, retracts for one second and rests for one second.
The benchmark advances 3,250 intervals of 1 ms without host state observation.
Interactive scene 23 uses this same coupled recipe; its replay rebuilds the
material and restarts the authored schedule.

## Load comparison and stability gates

An unloaded control follows the same schedule with platen/material contact masked
out. Comparing against that control separates the material load signal from the
platen's inertia and damping. CPU tests and native/WebGPU cases 106–107 require:

- Every interval accepted with finite, bounded material state and limited leakage.
- Joint anchor separation below 0.025 and final platen height within 0.002 of home.
- Loaded compression volume below 99% of reference, recovery above 101% of compressed
  volume and below 105% of reference.
- Positive material impulse and a compression/hold joint impulse estimate at least
  0.05 above the unloaded control; the control has zero material impulse.
- GPU dynamic-platen contact is not reported as prescribed-boundary work.

The fixture-only GPU diagnostic history now stores nine records per interval,
including driver pose, anchor separation and a post-step joint force estimate.
The estimate uses accepted linear penalty times separation plus the accepted
linear multiplier, matching the joint force sign on the platen. Summing its
vertical component over compression and hold gives a qualitative load measure.
It is not an exact actuator work integral or a complete joint energy audit.
The CPU reference uses configured stiffness times separation; CPU/GPU force
identity is not an acceptance requirement. Stability takes precedence over exact
trajectories and force matching.

The history is allocated at setup and written on GPU alongside stepping. Readback
occurs after all intervals are submitted. No production physics kernel or live
GPU command interface changed for this benchmark.

## Validation

The CPU MPM suite and all 108 native GPU and WebGPU MPM fixtures passed.
The final measured load estimates and volumes were:

| Backend | Unloaded joint impulse estimate | Loaded estimate | Compressed volume | Recovered volume |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0.169403 | 5.74615 | 0.0451825 | 0.0466377 |
| Native GPU | 0.155322 | 4.07696 | 0.0457208 | 0.0466531 |
| WebGPU | 0.155322 | 4.07677 | 0.0457209 | 0.0466551 |

Reference volume is 0.046656. WebGPU material impulse was 4.22789, minimum J
0.969540 and maximum speed 0.147753. The full browser audit recorded 12,316,307
dispatches with zero runtime allocations, uploads, copies, maps or waits during
simulation. Each mechanism fixture used 1,664,000 dispatches. These residency
checks do not establish real-time performance.

Native, WebGPU and WebGL2 application and fixture builds passed. The generated
diagnostic shader header reproduced byte-for-byte, browser syntax and whitespace
checks passed, and the LAN server returned HTTP 200 for scene 22. WebGL2 fixture
coverage is compilation only. Evidence is retained locally in
`build/validation/gpu-mpm-mechanism-press/`.

## Remaining scope

This exercises sustained MPM-to-rigid-to-joint load transfer in one small mechanism.
It does not close gear/lever actuation, all material-pair coupling, repeated heavy
use, ten-minute endurance or practical real-time performance. The full engine
plan remains open. Run the native executable through `tools/run_test.py`; browser
tests use `tests/browser_launch.cjs`. GPU execution tests run serially. Start at
case 106 to include the unloaded baseline needed by case 107.
