# bevy_fidgets

Physics for [Bevy](https://bevy.org) 0.20: rigid bodies, joints, characters,
sand, slime and soft bodies. It is one world. The CPU and the GPU that draws
share the work, and what the GPU moves is drawn without a detour through the
CPU.

```rust
use bevy::prelude::*;
use bevy_fidgets::prelude::*;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, PhysicsPlugin::default()))
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn(Collider::half_space());
    commands.spawn((
        RigidBody::Dynamic,
        Collider::ball(0.5),
        Transform::from_xyz(0.0, 3.0, 0.0),
    ));
}
```

The crate isn't on crates.io. Name it by its path, and keep `world/` next to it.

## Examples

| | |
| --- | --- |
| `cargo run --release --example toys` | A motor, a chain, a sensor, contact events, and a click that pushes. Start here. |
| `cargo run --release --example level` | A character walks up stairs and through a brick wall. The rubble falls into sand and slime. |

`-- --pictures <folder>` runs either without a window, saves a picture for each
second and tells how long the frames took.

## What there is

| Component | What it does |
| --- | --- |
| `RigidBody` | Dynamic, kinematic or fixed. The physics writes its `Transform`. If you write it, the body jumps there; a kinematic one moves there and pushes. |
| `Collider` | A shape with density, friction and restitution, on the entity of the body or below it. Alone it stands still in the world. |
| `Velocity`, `BodyOptions` | Read or set the velocity; damping, locked axes, mass, and which processor computes the body. |
| `Joint` | Connects two bodies: weld, ball, hinge, slider, distance, mount or gear, with limits, motors and a load at which it breaks. |
| `Matter` | Sand, slime, or a soft body. |
| `Character` | A capsule that walks, climbs steps, jumps and pushes. `CharacterState` tells what it did. |

`Physics` is the resource for the rest: rays, moving shapes, overlaps, the
closest point, pushes, the points of matter, and with `world()` the engine
itself. `ContactBegan`, `ContactStayed`, `ContactEnded`, `SensorEntered`,
`SensorLeft` and `JointBroke` are messages. A collider sends those about contacts
only with `events(true)`.

The physics steps in `FixedPostUpdate`, 64 times a second unless you change
`Time<Fixed>`. Steer it from `FixedUpdate`. In between, `Transform` shows each
body between its last two poses; `NoInterpolation` turns that off.

To see what the physics sees, switch the gizmos `PhysicsGizmos` on.

## The GPU

By default the physics compares and lets the GPU work if that saves time.
`PhysicsPlugin::gpu` settles it, or leaves the GPU alone with `None`.

Give things that the GPU may move a `PhysicsMaterial`, which is a
`StandardMaterial` that follows the physics where it is:

```rust
MeshMaterial3d(materials.add(physics_material(StandardMaterial::default())))
```

`Matter` needs no mesh of its own. Give it such a material, and the skin of a
soft body or the grains appear. Slime is drawn as balls close to each other,
not as a smooth surface. `Unwatched` saves the time to tell the CPU where the
points are, if only the picture needs them.

## In a browser

`web/build.sh` builds the example level into `web/dist`. It needs WebGPU; there
is no WebGL. The program has 67 MB before compression, most of it Bevy.

## Limits

- Add the plugin after Bevy's own, so that it finds the GPU that draws.
- Entities take part from the step after they were spawned. Until then `Physics`
  doesn't know them.
- Bodies on the GPU are seen a few steps late by the CPU: by queries, messages,
  gizmos, and any material but `PhysicsMaterial`. What the player steers, and
  what the game asks about all the time, belongs on the CPU with
  `BodyOptions::home(Home::Cpu)`. Characters always are there.
- `PhysicsMaterial` draws no meshes with skins or morph targets, and matter has
  no texture coordinates.
- Round shapes that are scaled unevenly become hulls of up to 62 corners. A
  compound with turned parts can only be scaled evenly.
- What differs between the processors, the README of the engine tells in
  [`world/`](../world/README.md#what-is-different-on-the-gpu).

## Tests

```sh
cargo test --no-default-features --test plugin
cargo test --test draw           # needs a GPU
node tests/browser.cjs <folder>  # needs web/dist, Playwright and Chrome
```

## Licence

MIT or Apache-2.0, at your option. [`THIRD_PARTY.md`](../THIRD_PARTY.md) lists
what is by others.
