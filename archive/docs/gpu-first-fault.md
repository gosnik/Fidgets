# Resident first-failure trace

Set `RigidWorldCapacity::trace_faults` at world creation to retain a first-failure
record. It is disabled by default. `RigidWorld::first_fault()` returns two device
records when enabled, or an unallocated storage view when disabled. Normal
stepping never reads the trace on the CPU.

- Record 0: one-based stage, accepted-clock low word, accepted-clock high word,
  observed error mask.
- Record 1: the raw source metadata/error record at that stage.
- All zeros: no failure observed since setup/reset.

The first failing observation wins and survives later failed/no-op intervals.
These are observation points, not separate error codes; a stage can observe an
error propagated from an earlier operation without a more detailed checkpoint.
The source metadata is not cleared or changed by tracing.

| Stage | Observation point |
| ---: | --- |
| 1 | Grain/surface force preparation |
| 2 | Grain/rigid boundary force preparation |
| 3 | Grain integration proposal |
| 4 | Coupled rigid/elastic preparation |
| 5 | Rigid post-solve motion validation |
| 6 | Grain/rigid proposed geometry |
| 7 | Combined contact budget |
| 8 | Grain/deformable proposed geometry |
| 9 | Final shared world gate, including worlds without grains/meshes |

The detailed checkpoints currently cover mixed grain/elastic worlds. Other worlds
use the final shared-gate checkpoint. The reusable `FaultTrace` helper requires
its clock storage to remain allocated for the trace lifetime. It rejects invalid
metadata sizes, stages and direct aliases with its clock/output/parameter buffers.

Setup allocates 32 bytes of records and 2304 bytes of immutable, aligned stage
parameters (2336 resident bytes total). Nine setup-created views select stage
constants without per-step uniforms. Enabled mixed worlds add up to nine bounded
dispatches per interval; disabled worlds add no trace dispatches or buffers.
The kernel reads source metadata and the device clock and writes only the trace.
No floating-point operations, atomics, runtime allocation, upload, readback or
queue wait are required. Graphics-pipeline resources are outside the existing
resident-buffer byte accounting convention.

Native world cases 98–104 validate overlap stages, proposal-only capacity failure,
empty records for accepted controls and a late failure after accepted history.
Case 5 validates the general final-gate fallback. The assertions check stage,
accepted clock and error flags. The tests use paused diagnostic reads after
stepping; production consumers must use an explicit checkpoint or an asynchronous
telemetry path, not a synchronous poll in the simulation loop.

The heavy tray failure reproduces with tracing: stage 4, 5962 accepted intervals,
error 8388608. In this preparation path that error originates in the elastic load
stability kernel, whose summed stiffness/damping criteria require a smaller common
step. The trace leaves the failure interval and measured motion unchanged.
Automatic recovery remains unfinished; tracing does not make this test pass.

The case-103 proposal-capacity fixture was corrected after its trace initially
identified stage 1. It had started within the existing 5 mm contact margin. It now
starts with a 6 mm gap and moves 7 mm during the interval, so new contacts exhaust
the pool specifically at stage 8. The physical travel and overlap limits are
unchanged. The CPU step remains valid.

Use `FIDGETS_WORLD_FIRST_CASE`, inclusive `FIDGETS_WORLD_LAST_CASE`, and
`FIDGETS_WORLD_FIRST_OPERATION` to select diagnostic regressions. Default runs
still execute the complete suite. Evidence: `build/validation/gpu-first-fault/`.


All 24 targeted assertions pass on native NVIDIA and NVIDIA WebGPU. The mixed
WebGPU run records 967,152 dispatches and the fallback run 52,633; both report zero
runtime allocations, state/uniform uploads, readbacks and waits. Native, WebGPU
and WebGL2 builds succeeded. Generated GLSL/HLSL/Metal/WGSL headers reproduce.
The native heavy-push acceptance regression remains failing as described above.
