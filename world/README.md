# fidgets

Physics for games: rigid bodies, joints, sand, slime and soft bodies in one
world that a CPU and a GPU compute together.

```rust
use fidgets::{Body, Collider, Settings, Shape, Vec3, World};

let mut world = World::new(Settings::default())?;
let ground = world.add_body(Body::fixed())?;
world.add_collider(ground, Collider::new(Shape::half_space(Vec3::Y)?))?;
let ball = world.add_body(Body::dynamic().position(Vec3::new(0.0, 2.0, 0.0)))?;
world.add_collider(ball, Collider::new(Shape::ball(0.5)?))?;
for _ in 0..120 {
    world.step(1.0 / 60.0)?;
}
```

Y is up, and units are meters, kilograms and seconds. `World::step` gives the
same result for any number of threads.

## With a GPU

Build with the feature `gpu`, and hand the world a device:

```rust
let pipelines = Arc::new(Pipelines::new(&device));
world.use_gpu(&device, &queue, &pipelines, GpuOptions::default())?;
```

Nothing else changes. `GpuOptions::processor` says who computes what has no
`Home` of its own:

- `Auto`, the default, starts on the CPU. When its steps take more than a
  millisecond, it tries the GPU for ten steps and stays with what was faster.
  A browser can't measure the GPU, so there it changes over once a step takes
  more than 4 ms.
- `Cpu` and `Gpu` settle it.

`Body::home` does so for one body. What the player steers and what the game
asks about in every frame belongs on the CPU (`Home::Cpu`). Debris that is
only to be seen can be a `Home::Effect`: the GPU never sends it back, and it is
drawn from the buffers of `World::gpu`.

### How both sides meet

Bodies of the CPU have ghosts on the GPU, which start each step where the body
does. What touches them there, and what doesn't happen on the CPU, comes back
as a change of velocity and place a few steps later. Nothing is made up or
left out, so momentum is kept, and loads rest: 100 kg on 1 kg stands still,
either way around, with news 1 to 4 steps late.

News usually take one step. `GpuInfo::delay` tells. Once they are four steps
late and bodies of both sides may meet, the step waits for the GPU. A browser
can't wait; news older than 15 steps are lost there, and `GpuInfo::missed`
counts them. `GpuOptions::delay` fixes the number of steps, so that a run
repeats itself.

### What is different on the GPU

Some things the GPU can't do. The world computes these bodies on the CPU
without being asked, along with everything that is joined to them, and
`World::why_on_cpu` says why:

- bodies with locked axes,
- cylinders, cones, and hulls of more than 64 corners, or 16 around a face, on
  bodies that move by forces.

A triangle mesh or height field on a *kinematic* body keeps the whole world
on the CPU, and so does more than 65,535 bodies, extra colliders and triangles
together. `GpuInfo::refused` says so.

What the GPU computes differs in these points:

- Poses, events and answers to rays are as old as `GpuInfo::delay` says.
- `World::contacts` lists pairs of two GPU bodies only if one of the colliders
  has `Collider::events`, and `World::contact_points` is empty for them.
- It has single precision only. Free tumbling keeps energy within 2 % and
  angular momentum within 1.1 % over 30 s (CPU: 0.2 % and 0.001 %). Only a
  needle that spins about its own length does worse (its axis drifted by 23 %).
- Cylinders, cones and fine hulls of CPU bodies meet bodies of the GPU as
  hulls with 16 sides or up to 60 corners, within 1 % of the radius for the
  round ones. So a wheel among debris rolls less smoothly.
- A CPU body under a heavy load of the GPU reports up to 0.07 m/s although it
  stays where it is.
- `World::matter_load` knows nothing in worlds of more than 4,096 bodies.
- Joints between CPU bodies break by what the CPU knows, so a load on the GPU
  counts only as its last news said.
- 2,048 fast bodies per step are kept from passing through things.
  `GpuStatus::lost_fast` counts the rest.

## Threads

The feature `threads`, on by default, spreads steps over the cores.
`Settings::threads` limits them.

## With Bevy or C

[`bevy/`](../bevy/README.md) has a plugin for Bevy, and [`c/`](../c/README.md) a
C interface.

## Licence

MIT or Apache-2.0, at your option. [THIRD_PARTY.md](THIRD_PARTY.md) tells where
ideas and libraries come from.
