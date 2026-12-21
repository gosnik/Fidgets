# Playable collection

All thirteen scenes are implemented as separate recipes with single-pointer
interaction, pause, camera controls and instant rebuild. Collectible currently
means a selectable toy; progression and unlocks are not part of this iteration.

| Scene | Play | Physics |
| --- | --- | --- |
| Elastic lattice | Choose Cube, Tower, Wide mat, Arch, Ring, Twist, Pyramid, Hourglass, Dome or Helix; pull movable nodes and release | 27–52-node 3D XPBD with distance and tetrahedral volume constraints, shape-specific fixed supports; GPU with CPU fallback |
| Hanging chain curtain | Pull and sweep rows of colourful linked rings | AVBD point joints and contact proxies, damped settling |
| Spring platform | Drop light/heavy balls onto four coiled springs | AVBD springs with compliant lateral mounts and damping, platform tilt and sphere contacts; 18-spawn limit |
| Collapsing tower | Pull blocks or nudge the alternating stack | 21 frictional AVBD blocks; rebuild restores the tower |
| Linked folding shapes | Pull the folded six-panel strip open and twist it | Six dynamic panels with paired-point AVBD hinges, including the hinge to the fixed support; panel contacts |
| Suspension bridge | Pull planks or roll weighted balls across the deck | Hinged AVBD planks with suspension springs and load transfer |
| Ball-and-bowl tray | Drag balls; tilt the translucent bowl on either axis | AVBD spheres with rotational friction and compound concave collision facets |
| Pendulum sculpture | Pull weights or nudge the set | Five AVBD pendulums with different lengths and low damping |
| Soft block press | Lower the transparent platen; pull the blocks | CPU tetrahedral XPBD with volume recovery and kinematic platen contact |
| Chain reaction table | Release the waiting ball, then rebuild | Physical ramp → pivoted lever → pendulum → six dominoes; no scripted event animation |
| Gear board | Turn/reverse either wheel; connect/disconnect; toggle sound | AVBD axles and unwrapped angular ratios, 12:20:12 teeth, synthesized detents |
| Rainbow sand tray | Rake, dig, pour six colours, tilt gravity, enable sieve | Dry DEM spheres, compliant contacts, Coulomb friction and spin; 650 initial / 1,400 maximum grains |
| Slime dish | Pull/fold, poke or twist a patch; release to relax | 1,325 3D APIC/MPM points with viscoelastic stress; glossy reconstructed skin and embedded glitter |

The AVBD cord lab is an additional diagnostic scene. Its specialized GPU AVBD
distance solver does not stand in for rigid contacts or the other material laws.

The **Elastic mechanism board** diagnostic (`?scene=18`) combines a suspended
platform, falling balls, an articulated pendulum and five elastic meshes in one
world. Swing left/right transfers motion through the elastic link. Compute
backends simulate and render its rigid/node state directly on the GPU; WebGL2
uses the same authored scene on the CPU. See [shared elastic visuals](gpu-elastic-rendering.md).

The **Elastic contact tray** (`?scene=19`) adds an eight-triangle elastic bowl,
two floating rigid supports and two differently weighted balls. **Roll left/right**
applies a physical impulse to the heavier ball. Contact loads deform the bowl and
reach both supports through attachments. Shared-edge and vertex contacts are
reduced on GPU before solving; WebGL2 renders and simulates the same recipe on CPU.
Replay and Rebuild restore the balls. In scenes 17–19, drag rigid bodies or
coloured elastic node markers directly. Fixed objects and sheet interiors occlude
objects behind them. Right drag or Orbit with touch moves the camera.
[Picking and drag targets stay resident on GPU](gpu-world-pointer.md); WebGL2
uses the CPU controller.

Scene IDs in `src/collectibles.hpp` are stable and match browser `?scene=0..12`.
All scenes start from deterministic geometry. Rebuild clears grabbed objects,
velocities, warmstarts, particles and spawned balls. Only the active scene steps.
The sand/slime grids and particle budgets are deliberately bounded for WASM.

The visual meshes come from [the Blender component pack](../assets/README.md).
Physics uses boxes, spheres and compound facets, so the visible ring holes and
gear teeth are not individually meshed collision surfaces. Gears transmit motion
through ratio constraints. The bowl is an approximate smooth-shell proxy, not
triangle-mesh collision. Sand tilt changes gravity in tray coordinates; the
rigid bowl actually rotates its collision facets.

The first release supports one active touch or mouse pointer. Slime grips retain
material-point weights so a dragged patch stretches the material. Simultaneous
multi-touch, arbitrary user-authored gear arrangements, calibrated constitutive
parameters and two-way coupling between grain/continuum and rigid solvers remain future
work. GPU DEM/MPM is not implemented; both run on CPU on all graphics backends.
