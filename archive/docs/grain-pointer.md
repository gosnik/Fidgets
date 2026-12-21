# Grain picking and prescribed grips

The CPU shared-world pointer now selects grains using their physical sphere
radius. Rigid bodies, elastic markers, surface triangles and grains participate
in the same nearest-hit query; existing kinds win exact cross-family distance
ties. The hit carries a generation-checked `GrainId` and grain-local grip point.
Pressing preserves the surface grip rather than snapping the grain center.

`PhysicsWorld::set_grain_targets` replaces transient prescribed grain grips at
an idle boundary. A target contains a world point, grain-local anchor, spring
stiffness and damper coefficient. Handles, finite values, coefficients, anchor
radius and duplicate grain entries are validated before replacing any input.
Removing a grain or clearing the world removes its targets. These command inputs
are not part of an authored scene or accepted kinetic state.

Each DEM interval rotates the local grip, computes its point velocity and applies
`F = stiffness * (target - grip) - damping * grip_velocity`. The resulting impulse
and torque enter the same accumulators as contact loads. The conservative
response `1/mass + |arm|²/inertia` contributes to the combined stiffness/damping
stability gate, so unsafe input rejects/retries the complete shared interval.
Boundary reaction diagnostics include the opposing linear and world-origin
angular impulses; spring energy is included in the elastic energy diagnostic.

`WorldPointer` uses the existing speed-limited target and plane projection,
with damping `2*sqrt(stiffness/response)`. Repeating `advance` before an accepted
world interval does not advance the target twice. Release removes its target;
stale or recycled grain handles release safely. Active spring/damper targets
anchor their interaction groups to the world.

The CPU pointer tests cover radius queries, rigid occlusion, no initial snap,
off-centre translation/rotation, repeated updates, linear/angular reaction
balance, invalid input, stiffness rejection with exact kinetic/clock rollback,
release and recycled slots. All 18 CPU suites pass with this path. WebGL2 uses
this CPU implementation through the existing app pointer route.

The [resident GPU grain step](gpu-dem-grain-step.md) evaluates prescribed grip
forces and stability contributions. The [GPU world pointer](gpu-world-pointer.md)
now generates grain candidates and targets on device and connects them through
the shared rigid/grain interval. Scene 20 supports individual grain grabbing on
both WebGPU and CPU/WebGL2. Selection, target and motion share the world gate;
no CPU raycast or physics readback is added to the GPU simulation loop.
