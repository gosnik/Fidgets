# Physics playground — primary working scene

Open `fidgets.html` without a scene parameter, `?scene=24`, or native `--scene 24`.
The playground is the default. Previous scene IDs 0–23 remain directly accessible
and appear under **Archived fidgets / regression scenes** in the picker. Their
source recipes and regression fixtures remain intact; archive means a secondary
catalogue, not deletion of test coverage.

## One shared table

The table contains elastic lattice, chain curtain, spring platform, collapsing
tower, linked folding panels, suspension bridge, ball bowl, pendulum sculpture,
soft block press, chain reaction, gears, rainbow grains and a material dish.
Existing mechanical builders append into one `PhysicsWorld`; translated world
anchors move with their station bodies. All assemblies use one accepted clock,
transaction and contact world. Coloured tiles identify areas without collision
filters or independent clocks separating them.

The current elastic lattice and press use AVBD spring networks. Grains use DEM;
the reference dish contains 27 MPM points; the GPU profile uses the larger
48-point slab described below. The same CPU world can exchange rigid/material
and resolved grain/material impulses. The gear constraints retain their registered
history and the spring-platform mounts retain their lateral support model.
No external timing loop or rigid proxy duplicates a material/grain state.

## Real-time GPU interaction profile (2026-09-17)

The normal native-compute/WebGPU launch applies `PlaygroundGpuProfile` to the
exported scene. It uses a 3.75 ms step, one rigid iteration, three material contact
iterations and up to 32 intervals submitted per frame. The profile
uses no retry halvings; rejection, rollback and stability gates remain enabled.
The CPU/WebGL2 reference recipe retains its original settings.

All 225 bodies, 24 grains and 13 stations remain. The GPU dish now starts with
a 0.48 × 0.48 × 0.24 m slab: 48 points on a 0.12 × 0.12 × 0.08 m lattice, replacing the
undersized 27-point sample. Rest volume and mass grow together, preserving
density 100; this is a physical resize, not a render-only scale. The CPU/WebGL2
reference recipe retains its original sample. The grains
are larger (radius 0.56) with scaled contact stiffness and half damping.
Their initial drop is 0.08 m, avoiding an excessive landing overlap at the larger timestep. The material uses
a 13³ grid at 0.10 spacing and sixteenfold elastic moduli. Its vertical origin
is −0.1401, placing a support plane just inside the floor’s half-cell contact
margin rather than on its rounding-sensitive boundary. Dish solids are padded
outward, preserving their inner surfaces. The floor extends beneath the coarse
grid and walls so corner pulls cannot flow around its side faces. Grab stiffness
is 85. Sustained dragging needs the smaller step and softer grab to accommodate
combined grain contact and grab damping. Body identities and the shared
clock/contact world are unchanged.

The material solver reuses contact ownership ordering and endpoint degrees
within each solve. Fixed supports no longer weaken contact response according
to their incident-node count; moving prescribed bodies retain their previous
weighting. Energy accounting and rejection thresholds are unchanged.

With the resized material, the ordinary WebGPU launch completed **25.3575
simulated seconds in 24.5743 wall seconds (1.0319× real time)** over 600 frames
on the RTX 5080, including the final GPU drain. The explicit 1.0× gate passed.
Mean frame interval was 40.87 ms (about 24.5 rendered frames/s); this is not a
60 FPS guarantee. Performance depends on adapter and load. The previous
27-point sample measured 1.0045×; that is historical, not the resized scene.

The larger slab needs higher stiffness to resist excessive compression and
three material contact iterations to keep corner pulls supported. A 108-point,
four-iteration trial was stable in its focused test but measured only 0.81×.
Two-iteration trials and the softer slab failed settling or floor-height checks.
The adopted 48-point layout preserves the same 0.055296 m³ rest volume and
5.5296 mass at density 100, with fewer transfer entries. The 3.75 ms timestep
recovers real-time throughput; grain settings and rejection gates are retained.

The 6 ms / four-rigid-iteration profile previously measured 1.0596× but failed
sustained interaction. Its safer 2 ms / two-iteration replacement measured
0.4994×. Both are superseded. Current gains combine shared-memory broadphase and
color-sweep batching, fused capacity-specialized sort/scan kernels, occupied-color
bounds, and the tested profile above. Frame/interval compute-pass batching stays
enabled. No host state readback selects live work.

GPU rigid travel checks now exempt bodies only when conservative swept bounds
cannot reach any collision-enabled grain. The same condition applies after the
rigid solve; nonfinite motion and nearby-body safety rejection remain enabled.
Hidden pointer anchors do not have colliders and no longer inherit DEM travel
limits. CPU code already had spatial reach checks.

The browser regression now holds each station drag for 120 frames, moves the
pointer 80 pixels horizontally and 50 vertically (8/5 in the initial overview),
and asserts actual selected
object displacement, movement toward the pointer for free rigid/grain/material
objects, accepted clock, release, controls and optional endurance.
Native and WebGPU each passed 126 grain-contact and 180 coupled rigid/grain
operations, including far fast motion and swept-path rejection regression cases.
Evidence: `build/validation/gpu-sandbox-drag/`.
The earlier test only moved 8 pixels for three frames and asserted selection.
See the [Box3D review](box3d-optimization-reference.md) for further optimization
ideas; batching and contact-work reuse remain enabled.

Material pointer impulses now use the exact particle-to-grid stencil and weight
arithmetic used for mass. The previous world-distance calculation could round a
half-cell boundary into support, producing a tiny impulse on an empty node and
rejecting the entire interval (`16777216`). Browser fixture 147 fails with the
old shader and passes with the shared-stencil calculation. Safety checks remain
unchanged. Grab targets also retain a larger grid-edge margin for overshoot, and
the material focus camera looks more directly into the dish to avoid wall
occlusion after settling.

The resized production profile passed all 13 station drags, three alternating
material drags and 600 endurance frames: 15,496 accepted intervals (58.11
simulated seconds), with material heights 0.17746–0.26258 m. Release, nudge,
view, pause, rebuild and resume passed, with zero runtime state uploads,
allocations, maps, readbacks or waits. The same larger, stiffer material also
passed the full sequence at 3.5 ms over 127.708 simulated seconds before the
final timestep adjustment. Native, WebGPU and WebGL2 builds passed. The browser
fixture now guards total material volume and density and saves a focused dish
image after the interaction checks. Current evidence:
`build/validation/material-dish-size/`.

Out-of-tray material drags stop at the supported grid extent without flattening
the retained patch. The stored grab anchor is bounded too, so returning the
cursor does not wait for an invisible target to travel back from outside the
grid. Horizontal and long vertical outside-and-back regressions pass; see
[gpu-world-pointer.md](gpu-world-pointer.md) and
`build/validation/outside-tray-drag/`.

Native GL follow-up: single-point material grab fixture 147 produces no motion
with both the old and corrected shaders. It is currently WebGPU-only; passing
native suites do not establish native single-point material-grab parity.

The preceding optimized-kernel validation passed 2,136 native and 1,243 WebGPU
operations across primitives, broadphase, rigid solve, coupled rigid/grain solve
and combined-world fixtures. Execution audits reported zero state uploads,
allocations, readbacks and waits. Generated shader/header consistency and the
WebGL2 build passed. Evidence: `build/validation/gpu-sandbox-realtime/stable-interaction/`.

## Resident GPU sandbox (2026-09-16)

Compute-capable native and WebGPU builds now export the complete initial recipe
into one resident `RigidWorld`. WebGL2 retains the CPU reference. All 225 authored
bodies, distance springs, mounted supports, retained gear constraints, 24 DEM
grains and 27 MPM points use the same accepted clock and transaction.

The material contact solve uses the union of real rigid and grain boundaries.
Occupied grid nodes bound its candidate allocation; no duplicate physical bodies
or independent material clock are introduced. Temporary boundary gravity kicks
are removed before AVBD/DEM integration to avoid applying gravity twice.

Device picking covers rigid bodies, grains and material volumes. Material grabs
retain their original patch and offsets, applying bounded spring/damping impulses
through the grid. Nudge queues an anchored-joint release, gear angular impulse
and pendulum impulses. Checkpoints include material state, retained patch,
constraint definitions and all existing histories. Body meshes, spring connectors,
grains and the translucent material surface render from device buffers.

The initial GPU version submitted at most two 1 ms intervals, with one retry halving and
retained time debt. This bounded submission work, but was **not a real-time speed
claim**. That version submitted many small compute passes. The broader engine
plan's XPBD–MPM coupling, gear-driven material actuator and five-part acceptance
arrangement are separate from this spring-network sandbox and remain unfinished.

Validation: all 27 new native/WebGPU world operations and 123 joint operations
passed, along with all 137 native MPM fixtures and the 21 CPU suites. The GPU
sandbox browser test grabbed all 13 stations and checked Nudge, pause, rebuild
and resume. Its normal-frame audit reported zero simulation-state uploads,
allocations, maps, readbacks or waits. The full-scene fixtures accepted 64, 256 and
1,000 intervals; these are short runs, not a ten-minute endurance claim.

The initial 30-frame WebGPU measurement on the RTX 5080 completed 30 ms of
simulation in 1.3624 s (2.20% of real time). The 2026-09-17 optimization run
completed the same 30 ms in **967.5 ms (3.10% of real time)**, including the final
queue drain. Mean frame interval fell from 41.8 to 28.9 ms; mean host callback
cost fell from 15.6 to 6.74 ms. This is about 41% higher simulation throughput,
with unchanged timestep, solver iteration count and retry policy. It remains
below real time and does not resolve the original speed problem.

The optimized path fuses small-world force assembly and body solves, combines
error publication, and uses workgroup sorts/scans through 2,048 records.
Dispatches fell from 18,680 to 4,988 per frame. The timing probe records pipeline
counts so subsequent work can target the remaining cost. Native world setup also
refreshes the GL binding cache after allocation; this fixed a material scene
rebuild regression exposed by the new allocation layout.

Validation after optimization: 69 rigid operations and 27 combined-world
operations passed on native GPU and WebGPU, including the 256-slot fused limit,
258-body fallback and full-scene 1,000-interval run. All 137 native MPM cases
passed, including the 2,000-interval material scene after rebuilding. Primitive
coverage passed 1,295 native operations and 399 browser operations; standalone
primal (129), joint (123) and contact (105) operations passed on both backends.
The 13-station browser controls and normal-frame residency audit passed again.
All six modified/generated shader headers reproduce with the pinned compiler.
Native, WebGPU and WebGL2 builds succeeded. Current evidence is in
`build/validation/gpu-sandbox-performance/`.

The subsequent fixed-matrix shader optimization completed those same 30 accepted
intervals in **563.9 ms (5.32% of real time)**, about 72% more throughput than the
967.5 ms run. Mean frame spacing was 16.70 ms and host callback cost 8.05 ms.
The dispatch count remains 4,988 per frame: this gain comes from expanding small
matrix loops into constant-index shader operations, not from fewer physics steps.
All 69 rigid and 27 world operations passed on native GPU and WebGPU; all 137
native material cases and the 13-station interaction/residency audit passed.
The generator has compiled semantic regression checks for conditional/nested
loop expansion. Evidence is in `build/validation/gpu-sandbox-matrix/`.

A two-interval frame budget achieved only 5.64% of real time while increasing mean
frame spacing to 31.96 ms, so that revision retained one interval per frame.
GPU timestamp profiling is now available in the diagnostic timing harness.
Real-time simulation remains unfinished despite the smoother rendering.

The tiled-sort revision replaces per-bit radix scans for capacities through
8,192 with stable 2,048-record tile sorts and at most two merges. At the unchanged
one-interval budget, dispatches fell from 4,988 to 3,851 per frame; host callback
cost fell from 8.05 to 6.60 ms and throughput reached 5.82% of real time.

The live sandbox now uses **two intervals per frame**. A clean 30-frame run
accepted 60 ms in **845.1 ms (7.10% of real time)**, about 33% more throughput than
the preceding default. Mean frame spacing was 25.32 ms (about 39 FPS), with
9.32 ms host callback cost and 7,686 dispatches per frame. This deliberately trades
some rendering smoothness for faster simulation. Timestep, iterations and retry
policy are unchanged; real-time physics remains unfinished.

The sort passed 1,665 native and 769 WebGPU operations, including stable ties,
partial tiles, every key width, empty lists, rejection and dispatch bounds. All
27 combined-world operations passed on each backend, including 1,000 sandbox
intervals. All 137 native material cases and the 13-station browser interaction
and residency checks passed. See `build/validation/gpu-sandbox-sorting/`.

The historical validation notes below describe the earlier CPU implementation.
Current GPU checks are in `tests/gpu_sandbox_browser.cjs` and world fixtures
138–146. Evidence is saved in `build/validation/gpu-sandbox/`.

## Controls and operating range

- **Focus station** selects a close view of any concept; **View** restores the table.
- Orbit with touch/right drag and scroll to zoom. The playground camera supports
  a wider zoom range than individual archived toys.
- Left-click bodies, grains or material to grab them with the shared-world pointer.
- Selection uses ray intersections with the physics geometry; fixed supports and
  dish walls occlude objects behind them. Right-drag or enable orbit mode to orbit.
  Pointer targets advance at simulation boundaries with a speed bound of 2.
  Material grabbing selects a local particle patch and applies bounded spring/damping forces through the MPM grid.
- **Nudge** starts the chain reaction, turns the gears and excites the pendulums.
- **Pause**, **Rebuild** and archive selection remain available after a rejected step.

The CPU clock uses 1 ms intervals, at most 16 submissions per rendered frame,
with a 12 ms wall-time budget checked after each completed interval,
with four permitted timestep halvings. Time debt is retained; this is intentionally
not a real-time performance claim. The material grid has 25³ nodes, spacing 0.04,
and an authored origin around its dish. Grains have radius 0.08, satisfying the
current resolved-grain requirement. Moving material outside its bounded grid can
reject the shared step; automatic grid relocation is not implemented.

## Validation

The initial landing test rejected granular overlap. Its contact stiffness (100)
was too soft for the grain mass/drop height. The recipe now uses normal stiffness
2000, tangent stiffness 800 and damping 15/5. The overlap safeguard was unchanged.
The original failure logs are retained. The same shared scene then passed 10,000
accepted intervals (ten simulated seconds) and bounded rigid-height checks, with
all families present and rebuild restoring the initial clock/material ownership.
The final focused run also checked grain/material height bounds and picked,
dragged and released a settled grain with a positive velocity response and no
physics fault.

Native, WebGPU and WebGL2 applications built. Both WebGPU and WebGL2 browsers passed overview, interaction, pause/rebuild
and rendering checks. The WebGPU screenshot was reviewed. A separate browser
run verified the no-query default route and archived scene-23 URL. All 21 CPU
CTests passed.
This short fixture does not prove arbitrary cross-station heavy manipulation,
ten-minute endurance, energy conservation for the complete arrangement or GPU
residency. Those remain part of the active engine goal.
Evidence: `build/validation/physics-playground/`.

## Interactive playground update

Click or touch the objects themselves to interact. The shared pointer ray tests
rigid shapes, grains and MPM particle volumes, selecting the closest intersection.
There are no grab rings, enlarged invisible click regions or selection overrides.
Fixed supports and dish walls retain normal occlusion. Empty-space dragging or
right-dragging orbits the camera; Focus station supplies close views, with an
overhead view of the material dish for unobstructed picking. The Nudge control
releases the authored chain-reaction trigger.

Material grabbing selects nearby particles within four grid spacings. A critically
damped target controller uses angular frequency 8/s and an explicit acceleration
cap of 10 m/s². Prescribed impulses are distributed through each particle's APIC
stencil before boundary contact, so surrounding material, rigid objects and grains
can respond in the same transaction. Pointer targets are bounded within the
material's supported grid; inputs and duplicate/stale target handles are checked.
These are externally driven forces, not an additional internal coupling law.

The original grain damping (normal 15, tangent 5) caused 377 of the first 1,000
intervals to restart at four subdivisions. Normal damping 5 and tangent damping 1
retained the same contact stiffness and overlap/travel guards, and produced 932
unsubdivided plus 68 two-subdivision intervals in the measured run. Conservative
sphere rejection also avoids distant MPM/rigid signed-distance evaluations.

Native Release measurements for 1,000 intervals: original 3,887 ms; geometric
rejection alone 3,534 ms; calibrated contacts 1,291 ms. Increasing the outer
timestep to 2 ms instead took 15,137 ms because of retries and was rejected.
The scene retains a 1 ms timestep. Browser measurements after raising the frame
budget reached about 52% real time on the actual WebGPU page on this machine;
this is an improvement, not a real-time guarantee. A simulation-speed readout
shows the current achieved rate. This measurement predates the resident GPU route described above.

CPU checks cover ray dragging across the mechanical stations, 10,000 subsequent
stable intervals, material
pointer picking/dragging/lifecycle and prescribed grid-impulse conservation. All
21 CPU suites passed. Browser checks exercise geometry intersections across all 13 stations. WebGPU
canvas readback is used for diagnostic screenshots because this machine’s Vulkan
compositor can return black Playwright screenshots despite valid rendering.

Startup now prefers a high-performance adapter for both probing and Sokol's
otherwise unspecified request, then tries the platform default. This fixes an
observed hybrid-adapter case where the default request returned null but the
high-performance request succeeded. Unavailable WebGPU still redirects to WebGL2.
Diagnostic `?test=1` exposes GPU camera projection and immutable trigger identity;
GPU test readbacks occur only with frame submission held. On the CPU fallback it exposes the clock, achieved rate, fault/held state and
on-demand visible ray samples for browser regression tests. These samples merely
project existing geometry; they cannot change selection or enlarge hit regions.
Evidence: `build/validation/playground-interactive/`.

Direct ray testing also exposed an overly broad CPU grain travel rejection:
remote moving mechanisms were constrained by the smallest grain anywhere in the
world. Pre-step and proposed-motion checks now require conservative swept sphere
reachability before applying that travel bound to a rigid body. Finite-state
checks remain unconditional. Tests accept a remote fast body and reject nearby
fast motion, a swept crossing and a joint-driven crossing created during solving,
with rejected pose/clock preservation. GPU DEM boundary travel used a global guard at that point; the real-time
interaction profile above now includes equivalent bounded reachability. Evidence includes the original browser rejection.

Final direct-ray checks passed on both browser backends across all 13 stations.
The browser test calls the same camera-focus action as the menu, then uses normal
mouse events against real ray intersections. Material picking uses the same
volume-scaled sphere radius as rendering. All 21 CPU suites passed after the
reachability change; the final radius-specific pointer test passed separately.

## CPU cleanup performance

Profiling the shared scene found significant time in retired contact destruction:
the transaction prepended retired forces to linked lists, then destroyed them
from the tail, repeatedly scanning the lists. Commit now destroys them in reverse
insertion order, keeping each removal at the head and preserving active force
order. Grain/rigid queries also reject separated bounding spheres before rotating
into each rigid shape. Collision visit accounting and solver settings are unchanged.

A Release run of 10,000 outer intervals measured 26.12 seconds before and 18.03
seconds after (31% less wall time). Both attempted 27,158 substeps and produced
identical recorded rigid positions/linear velocities, grain positions and material
positions. All 21 CPU suites passed, including transactional rollback and the
interactive playground stability fixture. This measures CPU simulation throughput,
not rendered frame rate; full real-time simulation is still not guaranteed.
The benchmark source and state comparisons are in
`build/validation/playground-performance/`.
