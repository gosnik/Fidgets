# GPU MPM in the authored world

`RigidWorld` now accepts one authored MPM domain, optionally with sphere/box
rigid bodies and AVBD joints. Setup allocates the transfer, contact and rigid
workspaces and uploads initial state. Each attempt uses `MpmRigidStep` with the
world's trial rigid state, contact cache and common acceptance metadata.
Material dt and gravity are copied from the current attempt settings on device;
there is no host state or timestep query between subdivisions.

Current and previous particles use the nine-record MPM ABI. `mpm_particles()`,
`previous_mpm_particles()` and `mpm_metadata()` expose resident buffers for future
rendering and consumers. `has_mpm()` is immutable setup metadata. Per-world
capacities include `mpm_contacts` (default 4096, maximum 65536) and
`mpm_iterations` (default 8, range 1–32). Solver grid, particle and exhaustive
boundary-visit limits still apply. Empty domains retain one storage slot with
zero active particles. Internal world anchors have excluded collision filters.

A successful attempt publishes material and rigid state under the same error
gate. Material particles, previous particles, metadata and settings join the
world checkpoint; the selected MPM rigid solver supplies joint history to the
existing checkpoint path. On subdivided success, previous particles are restored
from the root snapshot so interpolation spans the whole outer interval. The
accepted clock increments once per outer interval, not once per subdivision.

`mpm_step_exceeded` is now retryable by default. Invalid MPM state and capacity
failures remain terminal. An initial validation run exposed the missing retry
classification: the scheduler stopped immediately on the travel bound. After
adding that classification, the retry fixture's clock expectation was corrected
from two to one to match the existing outer-interval clock contract. Neither
change loosened a physics bound.

Cases 77–80 exercise free material translation, opposite momentum transfer to a
dynamic plate, terminal rejection preserving particles/previous state and clock,
and a travel-bound failure recovered by two half steps. The retry checks level
1, two accepted halves, three attempts, one restart and zero terminal error.
All 81 native GPU and WebGPU MPM fixtures passed. The WebGPU audit recorded
62,314 dispatches with zero runtime allocations, uploaded bytes, copies, maps or
waits. Zero-byte framework writes are counted separately; diagnostic readback
happens after the audited interval. Native application and all three MPM test
targets built successfully. WebGL2 is build coverage only, not GPU compute
execution. Evidence is in `build/validation/gpu-mpm-resident-world/`.

The non-MPM WebGPU smoke suite also passed all six operations in world cases
0–1 (103,514 dispatches, zero runtime allocations, state uploads, readbacks or
waits). Its first run aborted with corrupt shader-descriptor validation during
world setup. Moving the large setup-only rejection probe from local stack storage
to `unique_ptr` resolved the abort; this points to WASM stack pressure in the
fixture, rather than a shader or solver change. The original failure log is
retained. The world shader header was regenerated independently and matched
byte-for-byte; `git diff --check` passed.

This is backend integration, not a playable material scene or endurance result.
Rendering, broad scene calibration, sustained loading and post-AVBD material
contact quality remain open. Multiple MPM domains and MPM combined with elastic
or granular participants are explicitly rejected until two-way coupling exists.
The independent coupled WebGPU x=256 regression remains unresolved. The complete
P0–P9 plan remains active, with stability taking precedence over exact trajectories.

## Combined sandbox extension

The rigid/DEM/MPM sandbox now uses `MpmWorldCoupling` to form one boundary union,
solve material contact, scatter temporary reactions and pass them into the shared
AVBD/DEM attempt. Current/previous material state, contact reactions and grab-patch
history participate in world checkpoints. The physics grid remains fixed; the
sandbox display uses a bounded 25³ surface field and device mesh extraction.
XPBD material interfaces and multiple material domains remain unsupported.
