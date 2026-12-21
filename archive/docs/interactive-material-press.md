# Interactive material press, scene 23

The catalogue includes the tested shared press cycle. Scene 23 now uses the
[mechanism variant](gpu-mpm-mechanism-press.md): a dynamic platen connected to
a prescribed driver through a finite-stiffness AVBD joint. Material reaction
therefore loads the joint before reaching the driver. It runs compression for
one simulated second, holds for a quarter second, retracts for one second, then
stops the platen. Pause freezes the scene, Replay rebuilds the material and starts
a fresh cycle, and Rebuild works while paused. The camera starts low enough to see
between the plates, with touch orbit enabled. There are no impulse buttons in this scheduled cycle. Freehand platen control and live GPU velocity
commands remain unfinished.

The physical recipe is shared with the CPU/GPU mechanism benchmark. GPU scene
capacity uses 16 rigid pair/contact slots, 256 material contact slots and the
existing pointer stage. A per-frame budget of eight 1 ms intervals bounds command
submission; simulated time can lag wall time. The GPU clock still controls all
scheduled stop/retraction events. CPU/WebGL2 uses the same authored schedule.

GPU display extraction uses a 25³ visual grid over the authored recovery region:
origin (0.6,0.6,0.8), spacing 1.6/24 and support 0.15. This bounded display workspace
covers the observed press/recovery material positions while the physical domain
retains its full 16³ grid. The renderer accepts an optional explicit visual grid,
so visual memory bounds do not require shrinking the physical domain. Surface
field, extraction, compaction, normals and translucent compositing remain resident.
WebGL2 retains the textured particle display.

The new visual range is an authored envelope, not an automatically expanding
surface domain. Broader material travel requires a correspondingly validated
visual configuration. Scene 22 retains its previous automatic visual grid.

The three application targets built. WebGPU scenes 22 and 23 passed startup,
interaction, pause and rebuild checks; WebGL2 scene 23 also passed. The dedicated
scene-23 browser checks require at least 3,250 accepted intervals, a stopped platen
at its home height, finite bounded material, recovered volume and a nonempty GPU
surface after the complete cycle. The earlier 106 native/WebGPU MPM fixtures
remain the physics-kernel evidence; this integration does not change those kernels.

The on-screen WebGPU cycle reached 5,920 accepted intervals with no error, platen
at home, recovered volume 0.0466546329 and 1,436 valid surface triangles. Pause,
rebuild and rendering checks passed. Native OpenGL completed a 120-frame scene-23
audit with 485,760 compute dispatches, 960 draws, zero runtime allocations and
zero simulation-state/compute-uniform uploads. Resident buffer memory was
56,967,840 bytes; camera uniforms and UI uploads remain separate. These are short
integration checks, not ten-minute heavy-use acceptance or a real-time claim.
Evidence is retained under `build/validation/interactive-material-press/`.

## Joint-driven interactive integration

Scene 23 now instantiates `material_mechanism_press(true)`. The driver follows the
resident schedule and the platen responds dynamically through the AVBD joint.
The interactive WebGPU regression checks the separate driver, bounded joint
separation, a completed recovery cycle and the dynamic platen's home tolerance.
WebGPU reached 5,936 accepted intervals with platen z=2.00004077, driver z=2.6,
material volume 0.0466498291 and 1,764 valid surface triangles. WebGPU and WebGL2
startup, interaction, pause/rebuild and rendering checks passed. The initial screenshot showed the separate driver above the plate; the later
connector display described below joins them visually. An on-screen load display
remains unfinished. Tests observe GPU state only while
paused; the application adds no readback.

All three application builds passed. This small mechanism is an interactive
step toward the combined acceptance scene, not the required gear-driven actuator
or five-family assembly. Evidence: `build/validation/interactive-mechanism-press/`.

The native 120-frame audit recorded 501,120 compute dispatches and 960 draws,
with zero runtime allocations, simulation-state uploads or compute-uniform uploads.
Resident buffers used 57,364,832 bytes. These short integration checks do not
establish endurance or real-time performance.

## Resident connector display

A textured gold rod now connects the driver and platen centres. The GPU renderer
uses the existing component rod mesh, accepted/previous body pose buffers and
render uniforms containing the two body indices, diameter and interpolation.
The vertex shader constructs an orthonormal frame along the connector and scales
its length to the current endpoint separation. Coincident endpoints are hidden;
invalid body indices and nonpositive/nonfinite diameters are rejected by the
renderer before drawing. This is visual geometry only; the authored AVBD joint
continues to define the mechanical response.

The CPU/WebGL2 path uses the same endpoints, rod mesh, diameter and gold colour.
The GPU path adds one draw per opaque world pass without new buffers, physics
uploads or state readback. Connector settings are rendering uniforms. This is a
simple visual link, not a model of the spring's detailed geometry or a force gauge.

Validation: all three application builds passed and the generated shader header
reproduced byte-for-byte. WebGPU scenes 17/23 and WebGL2 scene 23 passed browser
checks, including the full press cycle, pause/rebuild and rendering. Screenshots
on both web backends show the attached connector. A native 120-frame audit kept
501,120 compute dispatches and 57,364,832 resident buffer bytes unchanged; draws
rose from 960 to 1,080 and render uniforms from 40,320 to 57,600 bytes. Runtime
allocations, simulation-state uploads and compute-uniform uploads remained zero.
Evidence: `build/validation/resident-mechanism-connector/`.
