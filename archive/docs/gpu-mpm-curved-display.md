# Continuous GPU material surface in scene 22

Scene 22 now connects accepted MPM particles to the resident volume-field stage,
triangle extraction, stable compaction and direct surface rendering. Surface
preparation runs after simulation and before the scene render pass. The vertex
shader pulls positions and normals from the compacted storage buffer and masks
the unused triangle capacity using resident metadata. It does not download
vertices, triangle counts or field samples. The existing particle display API
remains available; the current WebGL2 CPU fallback still uses that particle view.

The surface uses three visual cells per physics-grid cell, a support radius of
0.75 times physics-grid spacing and isovalue 0.2. Scene 22 therefore uses a 25³
field over its declared MPM domain, with capacity for 165,888 triangles. These
are explicit initial visualization choices, not a calibrated reconstruction of
physical material volume. The initial display was opaque, with a turquoise-to-purple
colour gradient, texture and glossy highlights. The subsequent
[GPU transparency stage](gpu-mpm-transparency.md) adds default translucent
compositing and retains this opaque display as a selectable view.

The renderer owns field/mesh workspaces from scene setup until reset or shutdown.
All construction uploads happen at that boundary. Each render rebuilds the field
and mesh, including while paused, so accepted state after rejection remains
visible and an empty active prefix clears the surface. Rendering itself uploads
only normal camera parameters. Reducing redundant paused work and replacing large
masked draws with an indirect draw remain performance work. The renderer resets
its resource handles explicitly now that it owns noncopyable compute stages.

Fixtures 95–97 join the complete field-to-mesh pipeline for a compact spherical
kernel on a 13³ visual grid. The test derives the analytic isoradius from the
kernel equation and checks all generated vertices within 0.02, unit outward
normals, outward winding, and area/enclosed volume within ten percent of the
analytic sphere. Every undirected edge must have exactly two incident triangles;
there are no permitted domain-boundary edges. Rejected-attempt metadata must
produce the same closed accepted surface. Rebuilding from an empty material
prefix must clear all output. Particle source records stay bit-exact.

The first curved check found unmatched shared edges. The extractor previously
interpolated the same edge in opposite endpoint orders in different tetrahedra,
producing different floating-point results. It now orders endpoints by global
grid-node index before interpolation. The original failure is retained; the
closed-edge check passed without changing its tolerance. The curved surface has
1,656 triangles, area about 0.458022 and enclosed volume about 0.0285516. This
volume belongs to the chosen visual isosurface, not the particle reference volume.

All 98 native GPU and WebGPU MPM fixtures passed. The browser suite recorded
6,310,572 dispatches with zero runtime allocations, uploaded bytes, copies, maps
or waits. Each curved fixture performed two field/mesh builds in 32 dispatches.
Application and fixture targets built for native OpenGL, WebGPU and WebGL2; the
WebGL2 fixture is build coverage only. Independently generated mesh/display
headers matched byte-for-byte. `git diff --check` passed.

A native 120-frame application audit recorded 762,960 dispatches and 840 draws,
zero runtime allocations, zero simulation-state uploads and zero compute-uniform
uploads. Render camera uniforms totalled 40,320 bytes; UI buffer uploads remain
separate. Resident buffer memory was 58,406,800 bytes. This API trace does not
measure driver waits or GPU timestamps.

The 60-frame WebGPU probe accepted 120 physics intervals at the 1 ms authored
timestep. Mean frame spacing was 17.41 ms, mean callback cost 4.13 ms and final
queue drain 4 ms. Observed simulation throughput was 0.107 simulated seconds per
completed wall second. This is a short frame probe, not GPU timestamp profiling
or evidence of real-time simulation. The two-interval submission cap is unchanged.
Both WebGPU and WebGL2 browser interaction/pause/rebuild checks passed; WebGL2
continues to show particles. The inspected WebGPU image shows the continuous
surface, and the active mesh prefix was nonzero with no render error.

Browser image checks verify a nonempty valid resident mesh, visible accepted
geometry after a rejected attempt, disappearance for a zero particle prefix,
exact image restoration, pause, interaction and rebuild. The inspected WebGPU
image shows the joined material block on the spring plate. Broader curved shapes,
self-contact, topology changes and ten-minute heavy interaction are still open.
The prior coupled WebGPU x=256 regression and concurrent native anomaly also
remain unresolved. This work does not complete P5 or the full engine plan.

Evidence: `build/validation/gpu-mpm-curved-display/`.
