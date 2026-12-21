# Scheduled prescribed velocities and material recovery

The shared engine can now stop and retract prescribed rigid boundaries on its own
simulation clock. `SceneDescription::kinematic_velocities` serializes in scene
format 7; formats 1–6 still load with an empty schedule. CPU callers also have
`PhysicsWorld::enqueue_kinematic_velocity`. Commands replace both velocity vectors
at an accepted step boundary and do not teleport the body. Stable same-step order
makes the last replacement win. The CPU transaction snapshots the pending queue;
a rejected interval restores both the body's state and the command. Removing a
target before execution rejects its stale handle, and world reset clears pending
commands. These reuse the existing generation checks and rejected-command counter.

GPU setup merges impulse and prescribed-velocity records into one schedule sorted
by 64-bit step and body. Each three-record entry carries a kind tag: zero for a
dynamic impulse, one for prescribed linear/angular velocity. The existing staging
kernel selects commands using the resident accepted clock, validates the body mode,
and changes private trial velocities. Common publication and root/attempt
checkpoints retain transactional semantics. Retry subdivisions use the existing
first-substep command gate. Setup is the upload boundary; schedule execution adds
no dispatch, allocation, uniform upload, clock readback or CPU dependency.

## Compression, hold, retraction and rest

`scenes::material_press_cycle()` extends the shared press recipe with stops at
steps 1,000 and 2,250 and upward motion starting at step 1,250. The platen compresses
for one second, holds for 0.25 seconds, retracts for one second, then remains still.
The benchmark runs another second at rest, for 3,250 accepted 1 ms intervals total.
The downward and upward speeds are 0.12; the platen returns to z=2.

GPU fixture 103 records every step using the existing resident press diagnostic.
It checks finite full particle state, preserved mass/reference volume, J in
[0.2,5], speed below 3, x/y in (0.9,2), z in (1.3,2.1), and the existing planar
leakage allowance relative to the platen. Every accepted clock and piecewise platen
position is checked, including the stopped final second. Work is compared against
minus prescribed velocity times boundary reaction for each phase, including hold
and upward motion. Final material volume must exceed compressed volume by one
percent while remaining below 1.05 times the reference volume. The CPU world runs
the same authored cycle and checks bounded recovery and a stopped home position.

Native GPU recovered volume was 0.0466431 versus reference volume 0.046656, with
work 0.412688 and accumulated upward impulse 4.48524. Minimum J remained 0.965532,
maximum speed 0.101351 and peak per-step average platen force 28.1298. This is
bounded recovery after one cycle, not ten-minute endurance or exact constitutive
validation. CPU/GPU force and compression differences remain permitted by the
stability-first acceptance policy.

## Command and retry checks

CPU tests verify rejected-step rollback, replay of the preserved command after
removing the failing material domain, last-write ordering, scheduled stop, invalid
motion type, past time, nonfinite input, canonical format-7 round trip and format-6
compatibility. All 20 CPU CTests passed.

GPU fixtures 104–105 schedule two replacements at step zero. An MPM travel-bound
failure must leave the kinematic pose, velocities and clock unchanged. With
subdivision enabled, the same interval must accept, select the last linear velocity
and scheduled angular velocity, and move exactly for the full interval rather than
losing or duplicating the command. Native focused checks passed both cases.

The cycle is an authored benchmark and is not yet an interactive catalogue entry.
The final stop makes it suitable for the next interactive integration, but live
GPU velocity commands, press controls, repeated-cycle/heavy-use acceptance and
mechanism-driven load feedback remain unfinished.

The first full native run reached the retry fixture but exhausted the diagnostic
executable's shader pool. Earlier surface fixtures still owned unused pipelines.
The press fixtures now release those completed surface stages before allocating
retry worlds. The original failure is retained. Pool limits and numerical
acceptance thresholds were not increased to resolve this test-lifecycle failure.
The native rigid-world regression subset (cases 0–12, all three operations) passed,
covering existing impulse scheduling and unchanged rigid mechanisms.

All 106 native GPU and WebGPU MPM fixtures passed after the lifecycle fix. WebGPU
recorded 8,988,307 dispatches with zero runtime allocations, uploaded bytes, copies,
maps or waits during audited execution. The cycle alone used 1,612,000 dispatches
for 3,250 intervals plus diagnostic sampling, and recovered volume to 0.0466431566.
The matching native/WebGPU rigid-world subset passed all 39 case/operation pairs;
the browser recorded 2,052,143 dispatches with no state uploads or readbacks.

All native/WebGPU/WebGL2 application and MPM fixture targets built, and the changed
world shader header reproduced byte-for-byte. All 20 CPU CTests passed. WebGL2
GPU fixtures are build coverage only. Evidence, including the initial native
shader-pool exhaustion and subsequent passes, is retained under
`build/validation/gpu-kinematic-schedule/`.

The rebuilt WebGPU scene 22 passed rendering, interaction and rebuild checks.
The LAN development server remains running on port 8095.
