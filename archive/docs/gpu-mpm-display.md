# Resident material display and spring plate

Scene 22, **Material spring plate**, uses one authored MPM domain with 27 points,
a dynamic AVBD plate attached to a world spring joint, and a fixed catch floor.
The timestep is 1 ms, gravity is -0.2 m/s², material density is 100, shear modulus
8, lambda 45 and relaxation rate 0.65. The bounded 9³ grid has spacing 0.25.
These are deliberately gentle initial settings, not a calibrated slime model.
Both CPU and GPU instantiate the same description. The scene supports rigid
plate picking, side impulses, pause and rebuild; direct particle grips are open.
CPU submission allows up to 32 intervals per frame; GPU submission is separately
bounded for responsiveness while compute dispatch costs are reduced.

`SceneRenderer::device_mpm` draws the existing textured sphere component in one
instanced draw. The vertex shader reads current and previous nine-record particle
state and metadata directly. Each sphere's volume equals reference volume times
accepted J; its radius follows that volume. Interpolation uses accepted previous
positions. Rendering submits the allocated particle capacity, and the shader
masks instances outside the resident active prefix. It deliberately ignores the
last attempt's error and valid-prefix fields so rejection keeps accepted geometry
visible. No particle transform upload, count download or state mirror is needed.
The CPU fallback computes the same particle sizes from the shared CPU state.

This particle view establishes direct rendering of material state. It does not
implement the P5 continuous surface extraction, normals, triangle compaction,
indirect output or transparency preparation. Those deliverables remain open.

Validation:

- Native OpenGL, WebGPU and WebGL2 application builds succeeded. Independent
  regeneration reproduced the display shader header byte-for-byte.
- The native 120-frame API audit reported 380,520 dispatches, 840 draws, zero
  runtime allocations, zero simulation-state uploads and zero compute uniform
  uploads. Rendering/UI still upload their own data. This trace does not measure
  driver waits or GPU timestamps; it used the initial one-interval frame cap.
- The CPU scene accepted 2,000 intervals with two opposite plate impulses and
  checked particle bounds throughout. The existing full MPM CPU suite passed.
- WebGPU browser checks verified accepted clock/metadata and bounded live points,
  pause, interaction and rebuild. Paused image mutations proved rejected material
  remains visible, a zero active prefix hides it, and restoring the prefix restores
  the exact image. Diagnostic buffer access occurs only in this test.
- WebGL2 browser rendering, interaction, pause and rebuild passed. The first
  browser run failed to initialize WebGL while the test forced Vulkan for both
  backends. The launcher now requests the WebGPU/Vulkan flags only for the WebGPU
  page; WebGL2 uses its default graphics path. Original errors are retained.

A 60-frame WebGPU timing probe compared submission caps without changing
physics limits. All sampled intervals were accepted. Clock reads and queue drain
occurred with frame callbacks held, outside the measured callbacks.

| Intervals/frame | Accepted | Mean frame interval | Mean callback | Simulated seconds/wall second |
| --- | ---: | ---: | ---: | ---: |
| 1 | 60 | 16.67 ms | 2.92 ms | 0.059 |
| 4 | 240 | 33.72 ms | 9.70 ms | 0.113 |
| 2 (selected) | 120 | 17.08 ms | 4.22 ms | 0.111 |

The two-interval cap retained nearly the same throughput as four while improving
frame cadence. These short sequential observations are not cross-device
benchmarks. The selected run's final GPU drain was 64.1 ms, indicating work still
queued after callback submission. Simulation remains roughly nine times slower
than real time here. Residency alone does not solve dispatch overhead; reducing
empty retry work, contact/reduction dispatch cost and queue backlog remains
necessary before increasing the frame submission budget.

The subsequent [two-second GPU replay](gpu-mpm-sustained-scene.md) adds accepted-clock
and state checks under two scheduled impulses, with an initial native anomaly
retained for investigation.

Short-run checks do not establish long-run GPU loading, boundary containment
under arbitrary pushes, general-device support or real-time performance. The
full plan and the independent coupled WebGPU x=256 regression remain open.
Evidence: `build/validation/gpu-mpm-display/`.
