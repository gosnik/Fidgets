# Benchmarks against Avian

See [Dynamic bodies and XPBD chains](dynamics.md) for moving bodies. This page
is about ray casts against a terrain. Both measure the crate `fidgets-physics`
at the root of this repository.

Run from the root of the repository:

```sh
cargo run --release --locked --manifest-path benchmarks/avian/Cargo.toml
```

Measured 2026-12-23 on a Core Ultra 7 270K Plus and RTX 5080 (Vulkan, driver
595.112.07), Rust 1.98.1, Avian 0.8.0, Bevy 0.20.1 and Fidgets at cb7e307.
Each cell is the median of three release runs in **microseconds per complete
batch**. Each run takes the median of 21 timed windows after warmup, and
repeats the same rays in every window. Other programs were using the computer,
and the GPU times varied by up to 1.6 times between runs.

| 512 m terrain | Avian serial | Avian 16 workers | Fidgets GPU |
|---|---:|---:|---:|
| One oblique ray | 0.241 | — | 76.430 |
| One vertical ray | 0.165 | — | 47.998 |
| 16 vertical rays | 2.656 | — | 63.352 |
| 1,024 vertical rays | 171.635 | 33.361 | 105.562 |
| 4,096 vertical rays | 688.762 | 80.528 | 165.194 |

## What the measurements include

- Avian calls Collider::cast_ray directly on the known terrain. The parallel
  variant distributes contiguous chunks over Bevy's compute pool. Fidgets
  calls RobotWorld::raycast_batch including allocation, upload, dispatch,
  waiting and CPU readback of full hits. Rays and terrain are prepared
  before timing. Rendering and startup are excluded.
- Both colliders use the same 257 × 257 heights of generated hills. The
  largest difference in ray distance between the engines was 0.000015 m.
  The benchmark stops if it reaches 1 mm.
- Avian's static FixedPostUpdate schedule took 62.1 µs and Fidgets advance
  plus synchronous snapshot took 66.2 µs. These measure framework overhead
  with default solver settings and different bookkeeping. A static terrain
  query needs no Fidgets step. Neither timing measures moving bodies.
