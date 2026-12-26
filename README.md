# Fidgets Physics

For a new game, start with [`fidgets`](world/README.md). Rigid bodies, joints,
characters, sand, slime and soft bodies share one world. Run it on the CPU
or let the CPU and GPU share the work.

| Entry point | What to use it for |
| --- | --- |
| [Rust engine](world/README.md) | Create a world, add bodies and step the simulation. |
| [Bevy plugin](bevy/README.md) | Add physics to a Bevy 0.20 app and draw directly from GPU buffers. |
| [C API](c/README.md) | Call the same engine from C, C++ or another language with a C interface. |
| [Headless GPU engine](#headless-gpu-engine) | Run the original C++ examples ported to Rust in the separate `fidgets-physics` crate. |

## Try the game engine

Run these commands from the repository root. Each crate has its own Cargo manifest.

```sh
# Measure how far stacks of boxes drift on the CPU.
cargo run --locked --release --manifest-path world/Cargo.toml --example stacks

# Walk through a brick wall and watch the rubble fall into sand and slime.
cargo run --locked --release --manifest-path bevy/Cargo.toml --example level
```

The level plays automatically until you press a key. Use WASD or the arrow
keys to walk, Space to jump and G to show the physics shapes. The
[Bevy browser build](bevy/README.md#in-a-browser) requires WebGPU.

### Sharing work between the CPU and GPU

Keep player-controlled bodies on the CPU with `Home::Cpu` when you need
their positions immediately. GPU results can arrive a few steps later.
The [split example](world/examples/split.rs) measures that delay and compares
the split simulation with a CPU-only run.

```sh
cargo run --locked --release --manifest-path world/Cargo.toml --features gpu --example split
```

You can add pins to matter already on the GPU with `World::pin_point`.
Pass `None` to anchor a point in world coordinates or `Some(body)` to anchor
it relative to a body. See [GPU limits](world/README.md#what-is-different-on-the-gpu)
for cases where the engine moves work to the CPU.

### Drawing finer sand in Bevy

Set `FromPhysics::grit` on a [physics material](bevy/README.md#the-gpu) to
draw several smaller grains per simulated particle. The particle count and
collision cost stay the same. Higher values add mesh geometry.

```rust
let mut sand = bevy_fidgets::physics_material(bevy::prelude::StandardMaterial::default());
sand.extension.grit = 7;
```

The default of `0` draws one ball per particle. To change the grain count at
runtime, assign a new material handle. If you construct `FromPhysics` with a
struct literal, add `grit: 0` or use `..Default::default()`.

## Headless GPU engine

The rest of this guide covers `fidgets-physics`, the crate at the repository
root. It ports the [archived C++ engine](archive/README.md) to Rust and
requires a `wgpu` compute adapter.

The [app](#app) is a crate of its own in [`app/`](app/), so the physics crate
needs no windowing library.

```sh
cargo test --locked
cargo run --locked --release --example drop
```

The example runs the independent sphere-and-plane workload. The tests also
exercise articulated bodies, contact observations, and terrain rays. The
`articulated` example times hinged chains and, given a side length, a pile of
boxes: `cargo run --locked --release --example articulated 48`.

The [terrain ray benchmarks](benchmarks/avian/README.md) and
[dynamic body and XPBD chain benchmarks](benchmarks/avian/dynamics.md)
compare this crate with Avian.

## GPU worlds

- `GpuContext::request` selects a headless adapter. `GpuContext::from_device`
  shares a caller's `wgpu` 30.0.2 device and queue, including Bevy 0.20.1's
  render device and queue. `GpuWorld` retains the simpler
  sphere-and-plane path, and `RobotGpuContext` builds the articulated pipelines.
- `RobotWorld::new` takes bodies, colliders, revolute joints and body-pair
  exclusions in stable scene order. Capsules extend along local Y, and a
  capsule with zero half length represents a sphere. Several local colliders
  can share a body, which preserves compound-part IDs and materials.
  Convex toe point clouds cook once at scene creation. The GPU handles the
  hull's runtime contacts and raycasts using its vertices, faces and edges.
  The cooker accepts up to 16,384 input points and 512 hull vertices per collider.
- `RobotWorld::from_scene` takes the same input as a `RobotScene`, plus
  constraints. `PointJoint` covers ball joints, compliant joints and rigid
  welds, and breaks once its angular multiplier exceeds `fracture`.
  `DistanceSpring` acts along a line, `MountedSpring` adds shear resistance and
  damping above a fixed base, and `GearJoint` couples two axles through any
  number of turns. Constrained bodies don't collide with each other until every
  joint between them has broken. `constraint_states` reads back multipliers,
  gear angles and broken joints.
  `ConstraintSettings` holds the AVBD parameters, and its `revolute_warm_start`
  carries hinge multipliers between intervals.
- `RobotScene` also switches on world features. All are off by default.
  - `kinematic_bodies` lists zero-mass bodies that move at their given velocity.
    Contacts, joints and friction see that velocity. Change it with
    `set_kinematic_velocity`, or at a later step with
    `schedule_kinematic_velocity`.
  - `apply_impulse` and `schedule_impulse` take an `Impulse` with linear and
    angular parts and a local or world point.
  - `damping` decays all velocities. `set_damping` and `set_gravity` change
    the running world.
  - `collision_groups` gives each collider an optional group. Members of a
    positive group always collide and members of a negative group never do.
  - `max_step_halvings` rolls a rejected interval back, scheduled impulses
    included, and repeats it with 2, 4, 8… smaller substeps. `step_report`
    reads the level used. One retried interval counts as one completed step.
  - `sleeping` freezes groups of touching or jointed bodies that stay below
    the `Sleeping` limits. `activity` counts them. Tall box stacks sway by a
    few cm/s, so they need higher limits than the defaults.

  Microstep batches refuse worlds that use sleeping, halving or pending commands.
- A scene with more than 256 bodies, 128 joint slots or 16,384 eligible collider
  pairs takes the large-graph path, up to 65,536 bodies, 32,768 joint slots and
  131,072 colliders. A bounding-volume tree on the device then finds the
  pairs in every step. `RobotScene::pair_capacity` reserves room for them, and
  `pair_usage` tells how much was needed. A step that finds more pairs is
  rejected. Smaller scenes keep the faster fixed schedule. Microstep
  batches return `DeviceLimits` on a large world, and averaged contacts
  cost one readback per step.
- `LiveWorld` wraps a `RobotWorld` whose parts change between steps. Insert and
  remove bodies, colliders, joints and constraints, or change collision filters,
  groups and separated pairs. Handles such as `BodyId` stay valid across edits
  and never refer to a later part in the same slot. Edits apply together at the
  next step or snapshot, which takes one to two milliseconds with up to a
  thousand bodies. They build the world anew on the device and carry over
  motion, contact and joint multipliers, soil, fractures, drives and
  scheduled commands. `resume` continues a rejected world.
- `RobotWorld::advance` queues a batch of fixed intervals with resident body,
  joint, and contact data. Use `set_motor` for position control,
  `set_joint_effort` for Hexapod-style torque commands, and `set_wrench` for
  an external force and torque. A rejected interval preserves the last
  accepted body state and contact report until reset.
- `RobotWorld::snapshot` reads back body state, joint angle and rate, accepted
  graph color and round counts, and per-point manifold witnesses, normals,
  relative velocity, normal impulse and mean normal force. `raycast_batch`
  returns the nearest hit per ray on the accepted scene,
  with terrain-only, ignored-body and membership filters.

The API uses SI units, `xyzw` quaternions, and explicit gravity. The default is
Z-up. For Hexapod's Y-up convention use gravity `[0, -9.81, 0]`. Height-field
rows advance along local +Z, columns along +X, and samples give local +Y height
above the collider's grid origin. The query traverses the same triangulated
surface used by terrain contact generation.

## XPBD chains

`XpbdChain::demo` recreates the archived 33-particle chain with pinned ends.
It uses the original XY plane, gravity of −0.8 m/s² along Y, a 1/120 s step,
eight iterations and 0.05 m links. With an existing `GpuContext`:

```rust
let mut chain = XpbdChain::demo(&context)?;
chain.set_grab(Some((16, [0.2, -0.6, 0.0])))?;
chain.advance(240)?;
chain.set_grab(None)?;
chain.advance(120)?;
let state = chain.snapshot()?;
```

For a 3D chain, pass `ChainSettings` and 2–256 ordered `ChainParticle` values
to `XpbdChain::new`. Set inverse mass and velocity to zero to pin a particle.
Each adjacent pair shares the configured rest length and compliance. Use
`set_compliance` to change flexibility at runtime. Zero requests rigid links,
with accuracy dependent on the iteration count. A grab applies a damped
spring to one particle. `reset` releases it and restores the initial state.

Each GPU workgroup solves one independent chain. As in
[`xpbd.glsl`](archive/shaders/xpbd.glsl), the solver alternates even and odd
links, keeping their multipliers across iterations and clearing them each
interval. Workgroup barriers separate the two colors. `accepted_buffer`
exposes the latest positions and velocities without CPU readback. Chains
have no self-collision, rigid-body contact or coupling to the AVBD solver.

## Soft bodies

`SoftWorld` solves edges and tetrahedra with XPBD on the GPU, up to 131,072
nodes and 262,144 constraints. A `SoftBodyDesc` gives nodes, topology and
compliances, and a node of zero mass is fixed. Constraints of one color share
no movable node and run together across as many workgroups as they need.
`SoftWorld::lattice` builds one of the ten archived lattice shapes or the
two-block press:

```rust
let mut world = SoftWorld::lattice(&context, LatticeShape::Arch)?;
world.set_grab(Some((20, [0.4, 0.0, 1.5])))?;
world.advance(120)?;
let state = world.snapshot()?;
```

`set_platen` moves the press plate. Slots reserved in `SoftWorld::new` hold
springs to points (`set_target`) and planes with friction for interpolated
surface points (`set_surface_limit`), whose forces the snapshot returns. A step
that breaks the speed or travel limits is rejected as a whole. Soft bodies
do not collide with themselves, and a `SoftWorld` has no rigid bodies.

`CordWorld` runs the archived translation-only AVBD cord of 33 nodes.

## Grains

`GrainWorld` steps up to 131,072 frictional spheres of mixed sizes (DEM) on the
GPU. Contacts are springs and dampers with Coulomb friction. Each contact keeps
its shear spring from step to step, so grains stick, roll and pile up. Boxes
and spheres around the grains stand still or follow prescribed velocities, and
the snapshot returns the impulse on each:

```rust
let floor = Solid { size: Vec3::new(8.0, 8.0, 1.0), ..Solid::default() };
let mut world = GrainWorld::new(&context, GrainSettings::default(), &[floor])?;
let grain = world.create_grain(&GrainDesc {
    position: Vec3::new(0.0, 0.0, 0.6),
    ..GrainDesc::default()
})?;
world.step(3)?;
let state = world.snapshot(true)?;
```

`GrainLimits` holds capacities and stability limits. A step that is too long for
the stiffness, or would move or press grains too far, is rejected as a whole
with a reason. `advance` then stops until `resume`, while `step` covers one
interval and halves the step after each rejection. If the smallest steps are
rejected too, `step` returns `StepError::Rejected`, and the next call goes on
with the rest of the interval. Grains can be added, removed
and loaded with forces, torques or springs between steps.

## Material points

`MaterialWorld` steps up to 65,536 points of a viscoelastic material, such as
slime, on the GPU (APIC/MPM). Points carry a neo-Hookean strain that relaxes
into flow, and a grid of up to 262,144 nodes moves them. Boxes and spheres push
the material with friction, and `set_target` pulls single points:

```rust
let settings = MaterialSettings::default();
let mut slime = MaterialWorld::new(&context, settings, grid, &points, &[floor])?;
slime.step(3)?;
let mut skin = SurfaceMesher::new(&slime, surface, 100_000)?;
skin.update();
```

`SurfaceMesher` wraps the points in a closed triangle surface for display. Its
buffers can be drawn indirectly without a readback, `SurfaceMesher::from_points`
wraps points from the CPU, and
`MaterialSurface::extract` does the same on the CPU. Steps are rejected and
divided as in a `GrainWorld`.

## Coupled worlds

`CoupledWorld` steps rigid bodies, soft bodies, grains and material points
together on the GPU, so that they push each other:

```rust
let mut world = CoupledWorld::new(&context, &CoupledScene {
    soft: &[CoupledSoftBody { attachments: &pins, ..CoupledSoftBody::new(&cloth) }, CoupledSoftBody::new(&net)],
    grains: Some(GrainSettings::default()),
    material: Some(CoupledMaterial { settings: slime, grid, points: &points }),
    ..CoupledScene::new(RobotScene { bodies: &bodies, colliders: &colliders, ..Default::default() })
})?;
let grain = world.grains().unwrap().create_grain(&description)?;
world.step(3)?;
let state = world.snapshot()?;
```

`SoftAttachment` fastens a node to a point of a body. The surface of the soft
body touches boxes, spheres, capsules and half-spaces with friction, and a sphere
or the ends of a capsule cannot jump through it in one step. Grains touch
colliders and the soft surface, and the material touches colliders and grains.
Material and soft bodies pass through each other, as in the C++ world, which
refuses that pair. Hulls and height fields only touch rigid bodies and must be
listed in `ignored_colliders`.

All parts accept or reject a step together. Rejected worlds freeze until
`resume`, and `step` divides the rest of its interval instead. Rigid and soft
bodies solve in turns, `coupling_iterations` times per step, and
`max_interface_residual` can reject steps that end with a gap between them. Every
turn repeats all rigid and soft iterations, so a coupled step costs much more
than a step of a part alone. Coupled worlds have no sleeping.

Every soft body keeps its own nodes, materials, friction, collision policy and
filter, and targets, attachments, snapshots, contacts and picks name it by its
index. Soft bodies pass through each other, as in the C++ engine. There is one
material domain at most.

`CoupledPointer` drags bodies, soft nodes, grains and material with a mouse ray:
`begin` on press, `move_to` on motion, `advance` before every step and `release`.
`pick` only looks. `cpu::WorldPointer` does the same for a `PhysicsWorld`.

## Scenes

`scene::Scene` reads the `.fscene` files of the C++ engine, versions 1 to 9, and
writes version 9 with the same bytes as its writer. `Scene::instantiate` makes a
`cpu::PhysicsWorld` with the timed commands of the scene, and `SceneWorld` runs
the scene on the GPU:

```rust
let scene = Scene::read(&std::fs::read_to_string("tray.fscene")?)?;
let mut gpu = SceneWorld::new(&context, &scene)?;
gpu.advance(120)?;
```

`SceneWorld::step_count` counts the steps that the world has covered. A step that
stays rejected is an error of `step` and does not count, as in the C++ world. That
world goes back to the start of the step, while this one keeps the accepted part
and covers the rest next time. Steps that `advance` had queued behind a rejection
are lost with `SceneWorld::resume`, and their timed commands wait for the same
steps again. Resume through the `SceneWorld`, not its inner `world`.

The reader is a little stricter than the C++ one: each number must be a whole
word, and names must be UTF-8. `SceneWorld` takes one material at most. Stacked
boxes rest in contact there, while they sink a margin of 1 cm into each other on
the CPU.

`cargo run --release --bin scene_runner -- FILE [STEPS]` steps a scene on the
CPU without a window and prints where everything ends, as JSON. `--canonical`
in place of the steps rewrites the scene. The output equals that of the C++
runner byte for byte.

`cargo run --release --example scene_timing -- FILE...` compares both backends
with real time. On an RTX 5080 the tray and the mechanism board of the C++ app
(steps of 8.33 ms, 4 iterations in 4 turns) take about 0.9 ms and 0.5 ms per
step on the GPU, and its combined playground 0.6 ms per step of 3.75 ms. The
grain and membrane tray needs steps of 0.125 ms and takes 0.7 ms for each, so it
is far from real time on the GPU. All of these small scenes are faster on the
CPU, where that tray runs at 7 times real time. `CoupledWorld::profile_step` tells
how long the GPU spends on each part of a step.

## Views without waiting

`snapshot` waits for the GPU, which a browser forbids and a frame can't afford.
A `Viewer` follows a `CoupledWorld`, `SoftWorld` or `CordWorld` instead:

```rust
if let Some(view) = viewer.poll(&scene.world)? {
    draw(&view);
}
```

Views lag a frame or two behind. `SceneWorld::pick` finds what a mouse ray hits
in a view, and `CoupledPointer::begin_in_view` grabs it there. After a rejected
step `SceneWorld::resume_in_view` continues without a readback, and `advance_divided` takes
the next steps in 2, 4, 8… parts. `release_constraint` lets go of one joint.

Browsers check every indirect dispatch, which can take longer than the
physics. `GpuContext::set_direct_dispatches` has coupled and large worlds
dispatch whole lists, with the same results. It is the default in a browser.

## App

`app/` holds the 25 scenes of the C++ app: the 13 toys, the diagnostic and
coupled scenes and the combined playground.

```sh
cd app
cargo run --release                         # the playground
cargo run --release -- --scene 3            # one of 0 to 24
cargo run --release -- --help               # all options
cargo run --release --features box3d -- --physics box3d
```

Drag to grab, drag with the right button to orbit, scroll to zoom. The
playground runs on the GPU, or on the CPU without compute shaders or with
`--compute off`. The CPU steps all other scenes. Scenes 17 to 23 are so small that it
is faster at them, though their details offer the GPU solver, except for the grain
membrane tray (21), and so does `--solver gpu`. As many steps run per frame as
real time needs, up to a limit of time. After a pull that is too fast for one step the GPU scenes go on in smaller steps.

The feature `box3d` adds [Box3D](https://github.com/erincatto/box3d) as a second
solver for rigid toys. It compiles the C sources in `box3d-sys` and needs CMake and
Clang. As in the C++ app, Box3D refuses the spring platform (sheared
springs) and the gear board (gears).

`cargo run --release --example pace -- [fastest|gpu|cpu] [SCENE...]` plays scenes
off screen like a 60 Hz display and prints their share of real time and what the
physics and the picture of a frame take. On an RTX 5080 and a Core Ultra 7 270K Plus
all coupled scenes and the playground keep real time.

For a browser, build with [Trunk](https://trunkrs.dev) and serve `app/dist`:

```sh
cd app
trunk build
```

The page needs WebAssembly SIMD, which `app/.cargo/config.toml` turns on. It uses WebGPU where the browser has it, else WebGL2 with all physics on
the CPU. It takes the same options in its address, as in `?scene=3&renderer=webgl2`.
`web/build-box3d.sh` builds the page with Box3D, for which it needs Emscripten.

`tests/toys.rs` compares every toy with the C++ app through the same script of
nudges, drops and grabs, in Box3D as well. `tests/scenes.rs` plays, grabs and
draws every scene on both processors, and `node tests/browser.cjs` does it in a
headless Chromium with Playwright.

## CPU solvers

The `cpu` module holds scalar ports in the C++ order of operations. It needs no
GPU. `PhysicsWorld` couples rigid bodies, joints, soft bodies, grains and
material points in one world with step halving, sleeping and stable handles.
`SoftBody`, `ElasticLattice`, `AvbdCord`, `SandTray` and `Slime` stand alone.

## Source correspondence

- `rotation.wgsl` ports the native implicit Euler midpoint, pivoted Newton solve,
  Cayley update and angular momentum reconstruction from `rigid_integration.glsl`.
- The articulated path ports the six-DOF inertial block, scaled Cholesky solve,
  and pose update from `rigid_primal.glsl`. Each body block gathers both joint
  and contact rows at the same trial pose. Contacts use projected normal and
  tangential multipliers, bounded adaptive penalties, and one-to-one warm
  starting from accepted witnesses. Revolute rows use the signed anchor Jacobian from
  `rigid_joints.glsl` and the two-point hinge construction in `avbd_toy.cpp`.
- The native hash-priority coloring assigns the smallest available color to
  each ready writable body using the active union of joint and contact edges.
  Bodies of one color solve in parallel, and color barriers publish poses before
  the next color. The GPU groups active contact points by color and body once
  per step. During each solver iteration, up to 64 lanes evaluate points in
  parallel, including points on the same body. Each body then sums its normal
  and friction rows in their original order within the same dispatch.
- `robot_constraint.wgsl` ports the ramped joint, spring, mount and gear rows of
  `rigid_joints.glsl`. `tests/robot_constraints.rs` compares them with
  trajectories from the archived C++ solver. `tests/reference/generate.sh`
  rebuilds those trajectories with `g++`.
- `soft.wgsl` ports `elastic_solve.glsl` with the floor, platen and pointer of
  `elastic.glsl`, and `cord.wgsl` ports `avbd_cord.glsl`. The C++ lattices
  solve in authoring order and the GPU in color order, so paths differ slightly
  between the two. `tests/soft_bodies.rs` compares the CPU ports with the C++
  output, then the GPU with the CPU port in the same order.
- `grains.wgsl` follows `cpu/grains.rs`, which ports `granular_world.cpp` and
  `coupling/dem_contact.cpp`. In place of the sorted pair lists of the
  `dem_*.glsl` shaders, each grain stores its own contacts and finds their
  history by partner. `tests/grains.rs` compares it with the CPU world.
- `material.wgsl` follows `cpu/mpm.rs`, which ports `solvers/mpm.cpp`, with the
  solids of `mpm_boundaries.glsl`. Points add to the grid in fixed point, not in
  the sorted order of `mpm_transfer.glsl`, so sums conserve momentum and do not
  depend on the order. `surface.wgsl` ports `mpm_surface_field.glsl` and
  `mpm_surface_mesh.glsl`. `tests/material.rs` compares both with the CPU.
- `coupled_surface.wgsl`, `coupled_solids.wgsl` and `coupled_material.wgsl`
  follow `cpu/domains.rs` and `cpu/world.rs`, which port `coupling/*.cpp`. All
  contacts of the soft surface and of the material grid respond at once and share
  the mass of what they touch, where the C++ solves them in sequence. Contact
  forces start cold every step. `tests/coupled.rs` compares the coupled GPU world
  with the CPU world, and `tests/cpu_pointer.rs` compares picks and drags with
  the C++ pointer.
- `scene.rs` ports `scene.cpp` and `scene_world.rs` the setup of
  `compute/rigid_world.cpp`. `tests/scene.rs` compares the text and the runner
  with the C++ output for every archived scene and recipe, and
  `tests/scene_world.rs` compares both backends.
- `cpu/world.rs` ports `PhysicsWorld`. `tests/cpu_world.rs` and
  `tests/cpu_toys.rs` compare it and the two toys with the C++ output.
- `robot_interval.wgsl` follows the retry order of `retry_schedule.glsl` and
  the island rules of `rigid_activity.glsl`. Islands come from a lock-free
  union on the GPU. `tests/robot_features.rs` compares impulses, damping and
  subdivided steps with the C++ `PhysicsWorld`.
- Box contact manifolds use Fidgets' separating axes and face clipping with up
  to eight points per pair. Plane and height-field support can also contribute
  several independent witnesses. GPU motors, torque commands, angular limits,
capsule and convex toe geometry, deformable terrain, and terrain rays extend
the original solver.
  Accepted poses, manifold history, and reports share the interval acceptance gate.

Small worlds use Fidgets' small-graph schedule for up to 256 bodies and 64 colors.
An exhausted color budget rejects the complete step. Topology filters and a GPU
bounding-sphere cull precede the narrow phase. Larger worlds sort collider
centers along a Morton curve, fit a four-way tree of bounds over them and match
the pairs found with the accepted ones to keep contact history. The solver
runs up to 14 parallel colors, then solves the bodies that found none in
sequence. Where bodies have many contacts, a workgroup takes four of them and
evaluates their contacts side by side. With up to 256 bodies on this path, as in most coupled worlds, one
workgroup takes the stages one after the other instead of a dispatch for each,
with the same results. Revolute duals start cold each
interval unless a scene enables warm starting. Some feature contacts, including
capsule pairs, use a single witness. Height-field support uses triangle-face
witnesses and terrain-vertex witnesses for convex hulls. Rays intersect the
actual triangles. Terrain contact searches a 64-cell window per axis based on
the current footprint. Continuous collision detection
remains outside this slice.

## Hexapod integration boundary

Hexapod's RNE launcher selects this crate with `--physics-backend fidgets`.
The adapter maps stable body, joint and collider IDs into RNE, including convex
parts of compound toes. It forwards actuator commands, collision friction
updates, terrain ray queries and contact diagnostics. The crate must be a
sibling checkout of Hexapod.

Select `--ground sand` or `--ground mud` to use RNE's soil presets. On the GPU,
Bekker pressure and the foot's contact patch set the normal bearing limit.
Contact history tracks displaced depth and load-dependent creep. Sinkage adds
bulldozing friction and the firm layer supports the foot at the configured depth.
The model keeps displacement for matched contacts across accepted substeps.
With `--ground variations` or a ground-map PNG, each contact samples a material
in terrain-local coordinates. Terrain raycasts intersect the authored surface.

### Portable guided motion

The [contact crate](contact/src/lib.rs) runs independently of the GPU. Use
`Slider::descend` for a body moving along a single axis under constant gravity.
Height increases away from the support. Supply its starting and ending heights,
positive gravity, restitution and the step duration. The solver assumes a
linearly moving support of effectively infinite mass. It returns the relative
speed at first impact and integrates rebounds over the remaining time. When
stepping a column from the bottom up, use the lower body's two heights as the
next support and set restitution to zero for contacts that should stay together.
Use `Slider::crossing` to handle collision response in your own solver. It
reports the first time of impact, contact height, closing speed and support
speed. `AxisHit::rebound` computes both outgoing speeds along that axis.
Pass the slider mass divided by the support mass. Zero keeps the support
moving at its original speed.

Use [`ball::Ball::collide`](contact/src/ball.rs) at a known contact between
two equal-mass solid spheres or between one sphere and a static surface.
Supply the normal pointing toward the first sphere, restitution and friction.
The method updates linear velocity and spin in radians per second and returns
the closing speed before impact. It uses both spins to compute surface slip.
Pass `None` for a static surface. The caller advances position and orientation
and resolves any initial overlap.

For a solid sphere clipped by a plane, use [`cap::Cap`](contact/src/cap.rs).
Give both halves the original radius. Negate the cut coordinate and the
symmetry axis for the opposite half. The cut coordinate is in radii from
the sphere centre, and the unit axis points toward the retained pole.
`fraction` gives the mass ratio and `centroid` gives the shift of the
mass centre along that axis. The angular momentum and impulse APIs are
per unit mass. Apply the quaternion from `rotate` on the left of the old
orientation and update the world axis before testing contacts.

`Cap::resolve` uses a unit inward plane normal and a signed plane distance.
It handles a pole, curved surface, rim or flat face using a single support
point, with restitution and friction. This is a discrete contact solve.
Use small substeps and resolve each supporting plane after advancing the pose.

For small irregular fragments, use [`solid::Solid`](contact/src/solid.rs).
Supply local vertices and a closed set of outward-facing triangle indices.
The constructor integrates signed tetrahedra to obtain volume, centroid and
the full inertia tensor per unit mass. It assumes a valid closed surface.
Subtract the centroid from the mesh points and place `Motion::center` at
the world-space centroid. Initialise angular momentum with `momentum`
using the same rotation and world angular velocity as the display mesh.

Call `advance` in small fixed steps followed by `resolve` for each plane.
Translation uses constant gravity. Rotation uses a midpoint approximation
with world angular momentum held constant in flight. Contact impulses act at
the touching vertices, including a tangential friction limit.

For two identical unit-mass solids use `resolve_pair` at a shared contact
point in world coordinates. Supply the normal from the second solid toward
the first, restitution and friction. The solver transfers equal and opposite
impulses using the two rotated inertia tensors. It solves for slip along
both tangent axes and limits the tangential impulse by Coulomb friction.
The caller finds the contact and corrects geometric overlap before applying
the impulse. The method returns the magnitude of the normal impulse.

For shrinking debris, pass the same uniform scale to `resolve_scaled`,
`clearance_scaled` and the renderer. The solver scales the contact arm and
inertia while storing angular momentum in the original shape's units.
Changing the scale alone preserves angular speed. At zero scale the fragment
acts as a point with no contact torque.

For a packed bed of equal, unit-mass discs, integrate centre and angle in
small substeps and call `Disc::contact` on nearby pairs in stable order.
Repeat the contact passes for load transfer through a stack. Use `Disc::wall`
with an inward unit normal, penetration and the wall velocity. The tangential
impulse accounts for solid-disc inertia and is limited by Coulomb friction.
These are overlap solvers. Keep travel per substep small relative to the radius.

Use [`hinge::Hinge`](contact/src/hinge.rs) for a rotating capsule with a
fixed pivot. Pass the current pivot-to-tip vector, world angular velocity
in radians per second and the combined radii. The query advances in the
rotating frame using a bound on relative acceleration. Use the returned
centerline velocity for a frictionless rebound. After resolving another
collision, rotate the starting arm by the elapsed time before querying
the remaining interval. Use short motor substeps with constant angular
velocity. For a weight at the free end of a non-colliding arm, use
`sweep_tip` with the combined sphere radii. The query has a 48-iteration limit and a 1e-6 world-unit tolerance.

Use [`post::Post`](contact/src/post.rs) for a cylinder or extruded stadium
from z = 0 to a flat cap. Pass the moving sphere's radius separately.
The closest point can move between the side, rim and cap during a sweep.
For a moving base, subtract its position and velocity before the query.

Use [`panel::Panel`](contact/src/panel.rs) for two-sided rectangular surfaces
such as an inclined ramp or a raised bridge. Supply the centre and two
perpendicular half-extent vectors in world units. Sweep the sphere with its
own radius, adding the panel's half thickness for a rounded slab. Both
faces, the four edge capsules and their corner caps can report a contact.
A sphere approaching from beneath gets a normal pointing away from the
underside. Use short substeps for curved paths or rotating geometry.

Use `sweep_rect` for planar disk contacts with an axis-aligned rectangle.
Pass position and velocity relative to the moving rectangle and its half
extents. To include rounded corners, shrink the half extents by the corner
radius and add it to the disk radius. Advance to the earliest returned
time, separate by any initial penetration along the outward normal, and
use `Hit::rebound` with world velocities before integrating the rest of the step.

For a spring lattice, give each rest pose an `ElasticNode` with displacement
and velocity in world units. Call `link_force` once per connected pair and
accumulate equal and opposite forces from the same substep snapshot. Then
call `advance` on each unit-mass node. The local tether uses backward Euler.
Neighbour forces are explicit, so use smaller substeps for stiff or densely
connected nets. Bubble Orbit uses two 1/120-second steps per gameplay tick.

### Small pipe networks

`fidgets_contact::hydraulics::pressures` solves unit inlet pressure with
per-node outlet conductance. Each pipe appears once, with positive flow
in the order of its endpoints. Use `Pipe::flow` to query branch flow.
A closed valve has zero conductance. Disconnected pipes are unpressurised.
Recompute on topology changes. The dense solver is intended for small
networks. It models steady resistive flow. Animate filling and drainage
separately from the equilibrium solution. For a finite receiver, create a
`fidgets_contact::hydraulics::Reservoir` with its capacity, then call
`advance(inflow, drain, dt)` each tick using the rates from the network or
gameplay. `fraction` is its bounded 0-to-1 fill gauge; `advance` returns the
volume that overflowed during that timestep.

## Licence

MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)),
at your option.

Some parts are by others and keep their own licence: the solver and contacts that
were ported from AVBD Demo3D by Chris Giles, also in `archive/third_party/avbd`,
and the font Karla in the app. [THIRD_PARTY.md](THIRD_PARTY.md) lists the files
and has the notices.
