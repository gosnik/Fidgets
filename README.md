# Fidgets Physics

Fidgets is a Rust physics engine for games. Rigid bodies, joints, characters,
sand, slime and soft bodies share one world. Run the simulation on the CPU
or split the work between the CPU and GPU.

| Entry point | What to use it for |
| --- | --- |
| [Rust engine](world/README.md) | Create a world, add bodies and step the simulation. |
| [Bevy plugin](bevy/README.md) | Add physics to a Bevy 0.20 app and draw directly from GPU buffers. |
| [C API](c/README.md) | Call the same engine from C, C++ or another language with a C interface. |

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

## Licence

Choose either the [MIT licence](LICENSE-MIT) or the
[Apache License 2.0](LICENSE-APACHE). See [third-party notices](THIRD_PARTY.md)
for components covered by separate licences.
