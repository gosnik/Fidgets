# Two-second material spring-plate regression

MPM fixture 81 instantiates the same material spring-plate recipe as scene 22.
It schedules opposite 0.15 horizontal plate impulses at outer intervals 500 and
1000, both applied at the authored world point (0, 0, 0.25). The matching CPU
recipe test now uses these authored commands too. No runtime input upload is
required by this replay. Timestep, damping, grid, contact and retry limits are
unchanged from the interactive scene.

The GPU world submits 2,000 outer intervals (two simulated seconds). The final
clock must equal 2,000 with no sticky error, so a stopped/rejected interval cannot
silently pass. Particle metadata must retain 27 particles and no error. Final
state checks require all nine records to be finite, exact retained mass and
reference-volume bits, J in [0.2, 5], speed below 2, particles within the declared
scene bounds and a supported plate. Production finite-state, timestep and contact
validation still runs at every proposal; diagnostic state is read only after the
whole replay. The CPU test additionally checks spatial bounds each interval.
This is boundedness/acceptance evidence, not exact trajectory agreement.

WebGPU passed all 82 MPM fixtures. The sustained case submitted 6,248,000 compute
dispatches with zero runtime allocations, uploaded bytes, copies, maps or waits.
The full suite submitted 6,310,314 dispatches. Framework zero-byte writes remain
reported separately. Final particle z ranged from 0.396442 to 0.568179 and maximum
final speed was 0.0664026.

Native GPU passed the isolated scene, the scene following the retry fixture and
the complete 82-fixture sequence on serial replay. Final particle z ranged from
0.396444 to 0.568182 and maximum final speed was 0.0664009. The initial native run,
started alongside the browser GPU suite, returned an all-zero clock and unchanged
metadata after submission and failed. The cause is not established. The original
failure is retained; later passes do not demonstrate a solver fix or resolve
concurrent-context reliability. Run these graphics suites serially for now and
keep this discrepancy open for investigation.

The complete CPU MPM suite also passed, including the matching two-impulse
recipe. Native, WebGPU and WebGL2 fixture builds passed; WebGL2 build coverage is
not GPU compute execution. `FIDGETS_MPM_FIRST_CASE=81` isolates the native replay;
the default still runs the complete suite. The browser fixture wait allows the
long GPU submission to finish without changing any acceptance criterion.

Two seconds with gentle impulses is below the plan's ten-minute heavy-use gate.
Larger loads, continuous surfaces, broad material coupling and real-time
performance remain unfinished. The coupled WebGPU x=256 regression and the
initial concurrent native anomaly remain open.
Evidence: `build/validation/gpu-mpm-sustained-scene/`.
