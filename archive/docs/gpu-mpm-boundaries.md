# Resident GPU MPM boundary discovery

`MpmBoundaryCandidates` discovers occupied MPM grid-node contacts with rigid
spheres and oriented boxes. It uses the existing rigid pose, shape and filter
buffers and the MPM grid velocity/mass buffer. It does not apply impulses or
publish simulation state. The resident world still needs contact packing,
conflict scheduling, opposite grid/rigid response and common acceptance wiring.

## Layout and bounded work

Setup reserves storage for G grid nodes and B rigid body slots. G is at most
262,144; G times B must not exceed 1,048,576. Discovery currently visits every
active body for every grid node, including empty nodes. These are capacity bounds,
not a claim of practical frame time. A spatial acceleration structure remains
necessary for larger worlds.

Grid geometry contains origin.xyz/spacing followed by integer dimensions. Axes
must be between 3 and 128 and their product must match G. Poses contain B position
records followed by B quaternion records, even when fewer bodies are active.
Shapes contain full dimensions.xyz and integer kind (0 sphere, 1 box, 2 excluded
world anchor). Sphere dimensions must agree. Quaternions are scaled before
normalization to avoid overflow from otherwise valid scaled representations.

The material uses category 1, all-mask and group 0. Body category zero or a mask
excluding category 1 skips the pair. Zero-mass grid nodes and world anchors are
excluded. A candidate lies within half a grid spacing of the surface. Penetration
beyond two spacings rejects the discovery interval with `mpm_step_exceeded`;
invalid finite state or geometry reports `invalid_mpm_state`. Upstream body and
material errors remain sticky. Failed output must not be consumed as contacts.

Metadata is `{candidate visits, compacted contact count, error, active bodies}`.
Stable compaction emits `{node, body, original pair index, 1}` in node/body order.
The original pair index addresses the separate normal.xyz/signed-distance buffer;
it is not the compacted index. Results are reused by the next build call.
All discovery, error propagation and compaction run on the GPU, without reading
counts back to the host. Allocations occur during setup only.

## Validation (2026-09-13)

All 49 combined MPM fixtures passed on native OpenGL compute and WebGPU. Twelve
boundary fixtures cover spheres, axis-aligned and rotated boxes, filtering, empty
grid nodes, excluded anchors, excessive penetration, invalid orientation, body
count overflow, upstream errors, nonfinite grid mass and 129 bodies producing 208
contacts. Each performs two builds without host observation. Both backends check
stable owner pairs, analytical normals/distances, error flags and bit-exact
preservation of source grid state and rigid poses, including rejected intervals.

The WebGPU audit observed 47,145 dispatches across the combined suite, with zero
runtime allocations, nonempty uploads, uploaded bytes, copies, maps or waits.
One zero-byte Sokol write per fixture is reported separately. Diagnostic reads
occur after the audited interval. Native, WebGPU and WebGL2 test targets built;
WebGL2 cannot execute this compute stage. Generated shader headers were reproduced
for GLSL, HLSL, Metal and WGSL; execution here covers native GL and WebGPU only.

The initial native attempt exhausted the test executable's default shader pool
before reaching boundary assertions. The test-only shader and pipeline pools were
raised to 128; subsequent runs passed. Logs and reproduction checks are retained
under `build/validation/gpu-mpm-boundaries/`.
