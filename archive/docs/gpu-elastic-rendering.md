# Resident elastic visuals

`SceneRenderer::setup_device_elastics()` creates immutable visual topology from
the authored mesh descriptions at a scene upload/reset boundary. It is separate
from `RigidWorld` simulation ownership. Mesh-local indices become global node
indices in the same mesh order used by the world. Clearing or replacing a scene
releases this topology; ordinary frames neither rebuild nor upload it.

`device_elastics(nodes, previous, interpolation)` consumes the authoritative
device buffers directly in the vertex stage. It interpolates current/previous
node positions, positions the existing textured sphere models at the nodes, and
orients/scales rod models between edge endpoints. Collapsed edges are suppressed
before normal construction. Mesh identity selects a stable color palette.
The shader also includes an opaque triangle path using resident node positions
and geometric face normals; the initial mechanism board exercises nodes/edges,
so separate surface rendering validation remains required.

Three bounded instanced draws cover nodes, edges and optional triangles, using
three vertex storage bindings. Topology counts are immutable authoring metadata;
no active-state count, position, normal or generated vertex list is read by the
CPU. Camera, interpolation and visual size constants are the per-draw inputs.
The shader is generated for GLSL430, HLSL5, Metal and WGSL. WebGL2 constructs a
whole CPU world and renders its host nodes/edges with the same component models.

## Elastic mechanism board

Scene 18 (`?scene=18`, native `--scene 18`) uses the same
`scenes::elastic_mechanism_board()` description on CPU and GPU. Four elastic
strands support a rigid platform. Two falling balls transfer their loads through
rigid contacts into those strands. A fifth elastic link connects the platform
to an articulated pendulum. Swing left/right commands act on its weight without
resetting the clock. Pause, orbit, Replay and Rebuild are available.
The same initial conditions are available as
[`elastic-mechanism-board.fscene`](../assets/scenes/elastic-mechanism-board.fscene)
for the headless scene runner and replay tests.

The arm's joint references the actual fixed pivot body. That excludes the
overlapping arm/pivot collider pair through the ordinary joint filter. Replacing
it with a separate world anchor creates contradictory contact and joint demands.
The CPU tests compare loaded and empty platforms and driven/unforced pendulums,
and check fixed supports, joint/interface gaps, containment and accepted time.
The GPU fixture checks 1, 120 and 600 intervals with the same geometric and
bounded-state requirements. It does not require identical chaotic contact
trajectories from different valid CPU/GPU constraint orders.

For this small authored scene, coloring uses at most one round per writable body,
which is the greedy scheduler's worst-case bound. Its simulation still executes
the full local/coupling iteration budget. Production timing is measured by
`tests/webgpu_residency.cjs`; a resident pipeline alone is not evidence of a speedup
or a real-time budget. The common GPU facade, direct picking, convergence masks,
retries, elastic collision surfaces/self-contact, transparent surface ordering,
arbitrary visual attachments and full DEM/MPM interaction remain open.

## Validation

The board's three numerical modes pass on NVIDIA OpenGL, Mesa llvmpipe and
WebGPU. Browser interaction tests cover WebGPU and WebGL2; explicit paused
WebGPU readbacks check accepted state after live impulses. A 600-frame production
audit recorded 1,200 elastic draws, zero state transfers/allocations/waits and
120.6 submitted physics intervals per second. Median/p95/p99 presentation times
were 16.7/66.7/100 ms, so slow-frame performance remains a target. The native
120-frame API trace also confirms no runtime state upload or buffer allocation.
These are desktop prototype measurements, not the plan's complete device matrix.

Logs, screenshots, profiles and source fingerprints are in
`build/validation/gpu-mixed-rendering/`. Native Metal/D3D11 rendering is not yet
runtime-tested. The four-target shader header reproduces with the pinned shader
compiler.
