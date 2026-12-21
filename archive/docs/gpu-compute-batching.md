# Compute pass batching

`ComputeBatch` keeps consecutive compute stages in one Sokol compute pass. A
resident world interval opens a batch after flushing queued commands; the app
also wraps the frame's submitted intervals in an outer batch. Nested batches
close the physical pass only when the outermost scope exits. Rendering and
material surface preparation run after that scope.

Compute stages retain their logical begin/end boundaries through
`begin_compute_pass` and `end_compute_pass`. Outside a batch these map directly
to Sokol. Inside a batch they retain dispatch order without repeatedly opening
encoders, ending passes, or resetting backend binding state. Scope exit closes
an open pass during exception unwinding as well. The API assumes the engine's
single graphics context and render thread.

This changes submission, not physics: dispatches, solver iterations, checkpoints,
retry attempts and acceptance gates remain unchanged. It adds no readbacks,
queue waits, state uploads or runtime GPU allocations. It is not shader fusion
and does not remove the GPU cost of individual dispatches.

`RigidWorldCapacity::batch_compute` defaults to true. For an app A/B benchmark,
`?scene=24&benchmark=1&batch=0` disables both world and frame batching while
retaining the default physics settings. `world_frame_budget_browser.cjs` records
physical compute-pass counts and measures accepted simulation time against wall
time including final GPU completion. Rendering FPS alone is not a speed result.

A 30-frame A/B run on the NVIDIA Blackwell WebGPU adapter used the same 1 ms
timestep, 12 rigid iterations, eight material iterations and one retry level:

| Measurement | Unbatched | Batched |
| --- | ---: | ---: |
| Compute passes per frame, including material display | 1,906 | 5 |
| Mean CPU frame callback | 6.27 ms | 3.68 ms |
| Accepted simulation time | 60 ms | 60 ms |
| Wall time including GPU completion | 786.1 ms | 768.4 ms |
| Simulated seconds per wall second | 0.0763 | 0.0781 |

The CPU callback decreased by about 41%; overall throughput changed little and
at those settings remained well below the 1.0 real-time target. These short runs establish the
submission reduction, not a significant improvement in GPU execution speed.
See `unbatched-final.json` and `batched-final.json` in the evidence directory.

Tuning trials with 4–8 ms timesteps, fewer solver iterations, larger softer grains
and a coarser padded material grid rejected steps. An experimental change to
fixed-boundary contact relaxation failed the sustained press regression and was
reverted. These failed profiles were not adopted. Subsequent fixed-support-only
correction and validated tuning produced the new default described in the
[playground guide](physics-playground.md), which now meets the real-time gate on
the development GPU.
Trial reports and the rejected detail profile are retained under
`build/validation/gpu-sandbox-batching/`.

Validation passed: native and WebGPU world cases 138–146 (27 operations each),
all 137 native MPM fixtures, all 13 browser station interactions, and native,
WebGPU and WebGL2 builds. World and interaction audits retained zero runtime
simulation-state uploads, allocations, readbacks or waits.

## Shared-memory kernel batches and current profile

Small broadphases (<=256 proxies with an unrestricted tree visit budget) now run
validation, Morton ordering, pair counting, prefix scan and pair emission in one
dispatch. Small primitive sorts/scans include their metadata stages. Small rigid
worlds retain poses in shared memory for a complete occupied-color sweep. These
batches preserve ordering and gates, without CPU active-count reads.

The default retains both interval and frame compute-pass batching. Benchmark
`batch=2` retains interval batches while disabling the outer frame batch; `0`
disables both and `1` enables both. Production physics/interaction settings and
completed-work measurements are documented in `physics-playground.md`.
