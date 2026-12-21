# Resident GPU material transparency

Scene 22 defaults to a translucent generated MPM surface. The **Translucent**
checkbox switches to the existing opaque surface without resetting physics and
remains usable while paused. Native OpenGL and WebGPU use the same render path;
WebGL2 retains the CPU particle display.

The implementation follows the shared-blend-state layout in Listing 4 of
[McGuire and Bavoil, Weighted Blended Order-Independent Transparency (2013)](https://jcgt.org/published/0002/02/09/).
It approximates colour and coverage without sorting triangles. It does not model
refraction or exact layered colour ordering. Fixed equal weights favour bounded,
predictable display; these are rendering choices, not a new physical material law.

## Passes and ownership

1. Render opaque geometry and store its depth.
2. Load that depth, test the material surface against it, and accumulate both
   front and back faces without writing depth. Two attachments use identical
   blending, compatible with the pinned Sokol OpenGL backend's lack of independent
   MRT blend states. RGB adds; alpha multiplies destination by one minus source
   alpha. RGBA16F stores weighted lit colour and remaining transmittance, cleared
   to (0,0,0,1). R16F stores summed alpha-weight, cleared to zero.
3. Load opaque colour and composite a fullscreen triangle. Fetch both accumulation
   texels using framebuffer coordinates, divide colour by summed weight, and use
   one minus remaining transmittance as coverage. Empty pixels contribute nothing.

The surface alpha is 0.35. Lighting and alpha are clamped to [0,1], with a constant
weight of 0.25. Even the extractor's maximum permitted triangle capacity times
this weight stays below the largest finite half float. This prevents overflow
under the current single-surface, single-sample draw bound; additional surfaces
would require a combined bound. Half-float sums still introduce rounding, and
very high layer counts can lose small contributions.

RenderTarget owns the two extra images and their attachment/sample views. They
cost ten bytes per viewport pixel, beyond the existing colour/depth target, and
are allocated on setup, resize or transparency-mode changes. Dimensions retain
the existing 4096-pixel cap. Both formats must support rendering, blending and
sampling; otherwise the opaque GPU view is used. Failed allocation remains a
failed target on cached resize calls rather than being mistaken for readiness.

Surface positions, normals and the active triangle prefix remain on the GPU.
The existing bounded draw masks inactive vertices in the vertex shader; neither
this pass nor the resolve downloads geometry or counts. Steady rendering uploads
camera parameters and UI data, not simulation state. Toggling and resizing are
resource lifecycle operations, outside the steady-state allocation claim.

## Verification and limits

The dedicated WebGPU browser test pauses physics and checks the actual render
pipelines. Reversing submission order of 192-vertex chunks produced an identical
image in the tested view (maximum and mean RGB difference zero; allowed rounding
bounds are maximum three byte levels and mean below 0.2). Restoring order also
restored the original image.

A diagnostic opaque plate placed in front of the material made the image match
an empty material prefix exactly. A depth-disabled control revealed the material,
proving the occlusion comparison exercised the depth test. Restoring body state
restored the image. Opaque/translucent toggles changed/restored the paused image,
and resizing completed without browser errors. Diagnostic buffer reads/writes
and pipeline substitution exist only in the test. The initial test exposed a
checkbox incorrectly disabled during pause; its failure is retained, and moving
that display control outside disabled physics controls fixed it.

Native OpenGL completed a 120-frame application audit: 762,960 compute dispatches,
960 draws, zero runtime allocations, zero simulation-state uploads and zero
compute-uniform uploads. Render uniforms totalled 40,320 bytes; resident buffer
memory was 58,406,800 bytes. Attachment memory is additional. This Sokol API trace
does not measure driver waits or GPU timestamps.

WebGL2 scene 22 passed rendering, interaction and rebuild checks. All three
application targets built, both generated shader headers reproduced byte-for-byte,
and whitespace validation passed. Physics kernels were unchanged in this stage;
the preceding 98-case native/WebGPU MPM results remain the physics evidence.

A 60-frame WebGPU probe accepted 120 intervals at the authored 1 ms timestep.
Mean frame spacing was 17.35 ms, mean callback time 5.16 ms, and final queue drain
3.1 ms. Throughput was 0.107 simulated seconds per completed wall second. This
short probe is not a real-time simulation or endurance claim.

Evidence is saved locally under `build/validation/gpu-mpm-transparency/`.
The renderer currently handles one MPM surface. General transparent object mixing,
CPU continuous surfaces, practical simulation throughput, broader material tests
and the remaining unified-engine milestones remain unfinished.
