# Dynamic bodies and XPBD chains at 20 ticks a second

[Benchmark source](src/bin/dynamics.rs) · [All runs in microseconds](dynamics.csv)

## Findings

For moving stacks, Fidgets first won the median synchronized tick at 4,096
boxes and won all three runs at 6,144 and above. Streaming first won the
median at 2,048 and all three runs at 3,072. Full snapshots never won
through 65,536. At 49,152 boxes a full snapshot pushed the tick over 50 ms.

Independent sphere debris has much cheaper contacts. Tiny batches were
noisy. From eight spheres onward Fidgets won all three resident trials,
and from 16 onward it won all three with snapshots. These results do not
apply to debris that must collide with other debris.

Fidgets won every single-chain trial, from three to 256 particles. For
33-particle chains, the advantage reversed as submissions multiplied.
The resident median favored Fidgets through eight ropes and Avian from 12.
With readback the change was between three and four. Treat the boundary
as approximate. Three and four ropes each had mixed readback results.
For many cosmetic ropes, benchmark packing multiple chains into a single
GPU dispatch before committing to a backend.

### Wall time per tick in milliseconds

| Scene | Avian | Resident | Streamed | Readback |
|---|---:|---:|---:|---:|
| 128 boxes | 0.602 | 5.204 | 5.189 | 7.621 |
| 1,024 boxes | 1.986 | 4.451 | 3.461 | 4.971 |
| 2,048 boxes | 3.809 | 4.494 | 3.625 | 5.755 |
| 3,072 boxes | 4.506 | 4.633 | 3.869 | 6.547 |
| 4,096 boxes | 5.114 | 4.770 | 3.953 | 6.835 |
| 6,144 boxes | 7.032 | 5.035 | 4.233 | 9.017 |
| 8,192 boxes | 8.613 | 5.219 | 4.473 | 10.502 |
| 12,288 boxes | 11.712 | 5.879 | 5.005 | 13.872 |
| 16,384 boxes | 14.930 | 6.617 | 5.652 | 21.165 |
| 32,768 boxes | 24.711 | 11.391 | 10.742 | 45.126 |
| 49,152 boxes | 34.136 | 15.715 | 14.905 | 60.048 |
| 65,536 boxes | 44.171 | 22.965 | 21.240 | 87.386 |
| 1 × 3 particles | 0.065 | 0.044 | 0.025 | 0.045 |
| 1 × 33 particles | 0.118 | 0.046 | 0.025 | 0.047 |
| 1 × 128 particles | 0.170 | 0.048 | 0.027 | 0.052 |
| 1 × 256 particles | 0.247 | 0.054 | 0.033 | 0.056 |
| 2 × 33 particles | 0.140 | 0.070 | 0.049 | 0.092 |
| 3 × 33 particles | 0.155 | 0.094 | 0.073 | 0.148 |
| 4 × 33 particles | 0.174 | 0.118 | 0.097 | 0.201 |
| 8 × 33 particles | 0.254 | 0.215 | 0.256 | 0.426 |
| 12 × 33 particles | 0.308 | 0.313 | 0.333 | 0.721 |
| 16 × 33 particles | 0.394 | 0.409 | 0.419 | 0.870 |
| 32 × 33 particles | 0.726 | 0.796 | 0.839 | 2.088 |
| 128 × 33 particles | 2.468 | 3.523 | 3.456 | 9.362 |
| 1 sphere | 0.076 | 0.073 | 0.045 | 0.118 |
| 4 spheres | 0.088 | 0.073 | 0.044 | 0.071 |
| 8 spheres | 0.112 | 0.072 | 0.046 | 0.072 |
| 16 spheres | 0.161 | 0.073 | 0.045 | 0.071 |
| 256 spheres | 0.669 | 0.077 | 0.050 | 0.078 |
| 4,096 spheres | 3.210 | 0.073 | 0.049 | 0.138 |

## Reproduce

From the Fidgets root, run each command three times.
The second command covers 16,384 through 65,536 boxes. Use `--chains` or
`--debris` in place of `--extended` for either smaller subset.

```sh
cargo run --release --locked --manifest-path benchmarks/avian/Cargo.toml --bin dynamics
cargo run --release --locked --manifest-path benchmarks/avian/Cargo.toml --bin dynamics -- --extended
```

## Method

Measured December 22, 2026 on a Core Ultra 7 270K Plus and GeForce RTX 5080
(Vulkan, driver 595.112.07), Rust 1.98.1, Fidgets d6a285a, Avian 0.8.0,
Bevy 0.20.1. These are headless workloads. No rendering or startup costs are
timed.

Each world starts fresh. Six warmup ticks precede 31 timed ticks. Each tick
advances 50 ms with six 1/120 s substeps, Y up, gravity −9.81 m/s² and
sleeping disabled. Avian runs Bevy's FixedPostUpdate schedule once per tick
with six solver substeps. Fidgets runs six complete steps per tick, so its
rigid contact detection also runs six times. Solver internals differ.
The reported values are medians across three process runs.

- **Avian** measures median CPU time per tick until state is available in ECS.
- **Resident** measures median Fidgets wall time per tick, waiting for GPU
  completion with device.poll and copying no state to the CPU.
- **Streamed** measures Fidgets throughput. It queues the same ticks without
  intermediate waits and divides total wall time, including the final GPU
  wait, by 31. This is an optimistic throughput estimate for independent
  visual effects. It does not predict single-tick latency.
- **Readback** measures median Fidgets wall time with a synchronous public
  snapshot each tick. RobotWorld includes contact reports and unpacking.
  XpbdChain has one submission and one snapshot per chain. This measures the
  current APIs, including overhead beyond the bytes needed for rendering.

All modes check elapsed simulation time or accepted step counts. Final GPU
snapshots for validation are outside the timed windows. The harness checks
finite positions and compares every final position across Fidgets modes
(1 mm tolerance) and across engines (10 cm sanity bound). The CSV records
the maximum difference across engines. This is a motion check, not a test
of equal solver accuracy.

## Workloads

- **Boxes** use RobotWorld AVBD with eight iterations and Avian dynamic
  cuboids. Unit-mass 30 cm cubes drop 8 cm and slide at 1.5 m/s in
  two-high stacks on a frictionless static floor. Body contacts stay enabled.
  Large Fidgets worlds request four pair slots per body, subject to device
  limits. The extended run uses a wider grid to keep every stack on the floor.
  Irregular rubble, dense piles and sleeping objects will behave differently.
- **Debris** uses the specialized GpuWorld sphere-plane solver. Unit-mass
  spheres of radius 15 cm roll independently with friction 0.5. Avian uses a
  flat static box with collision layers excluding sphere-sphere contacts.
- **Chains** have pinned ends, 10 cm links, 1 kg interior masses, compliance
  0.0001 m/N and no collisions. Fidgets uses one XPBD iteration per substep
  to match Avian's single distance-joint pass, instead of the eight in the
  Fidgets demo. Implicit and exponential damping coefficients are converted
  for the same per-step decay. Avian uses colliderless rigid bodies and
  distance joints in one world. Fidgets uses a separate XpbdChain per rope.
  Total particle count includes both anchors per chain.
