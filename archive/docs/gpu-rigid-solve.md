# Combined resident rigid solve

`compute/rigid_solve.*` executes a joint/contact AVBD interval on the GPU. Both
domains contribute to the same six-DOF block before each primal solve. One graph
colors their union, so a contact introduced between joint-connected assemblies
cannot create an unprotected simultaneous update. This is a reusable rigid
driver used by the authored rigid adapter and the rigid–elastic domain driver;
the common `PhysicsWorld` GPU facade remains pending.

## Ownership and call sequence

`step(input)` remains the complete rigid interval. Its staged form is
`begin(input)`, repeated `iterate(input, external_forces)`,
`prepare_finish(input)`, and `commit(input)`. Begin builds the union graph and
predicts once. Iterate updates joint/contact duals after each color sweep;
preparation validates proposed velocities without publishing state. Other domains
may then merge errors before the common body/joint/contact-history commit.
Submission phase and input allocation identity are checked throughout.

Optional external forces use seven SoA records per body in the primal Hessian/
gradient layout. They are evaluated at the current pose before each sweep and
added only for bodies selected by that color. A non-finite or excessive sum
rejects the interval. Unary attachment terms with frozen elastic endpoints need
no additional rigid graph edges; arbitrary pair forces still require graph edges.
The [rigid–elastic driver](gpu-rigid-elastic-attachments.md) uses this staged API.

`setup({body_capacity, joint_capacity, contact_capacity, max_colors, max_rounds,
iterations}, optional_joint_history)` retains all workspaces. Capacities must be
positive; zero active bodies/constraints are supported. Limits are inherited from
the component solvers: 131,072 bodies, 65,536 joints, 65,536 contacts, 64 colors,
256 coloring rounds and 256 primal/dual iterations. The contact working buffer
must also fit `16 + 12 * contact_capacity + 2 * body_capacity <= 1,048,576`
records. Thus all individual maxima cannot necessarily be chosen together.
Compute and eight storage bindings per stage are required.

`RigidSolveInput` borrows distinct allocations for:

| Input | Records | Contract |
| --- | --- | --- |
| Poses | 2N | Positions and quaternions, as in rigid integration |
| Velocities | 3N | Linear, angular and previous linear velocity; motion mode in linear.w |
| Properties | N | Mass and principal inertia; zero mass for fixed/prescribed bodies |
| Joint edges | J | Body endpoints, nonzero generation, opaque word |
| Joint definitions | 3J | Anchors, linear/angular stiffness, torque arm and fracture threshold |
| Joint metadata | 1 | Active body count, active joint count, sticky error, opaque word |
| Contact cache | 11C | Prepared `ContactCache::working()` ABI |
| Contact metadata | 1 | Active body count, active contact count, sticky error, opaque word |
| Integration settings | 2 | Timestep/gravity and rotation/velocity acceptance limits |
| Primal settings | 1 | Timestep and block-solve acceptance limits |
| Joint settings | 1 | Alpha, linear/angular penalty growth, gamma |
| Contact settings | 1 | Alpha, penalty growth, gamma, stick threshold |
| Physics metadata | 1 | Active body count, valid body count, sticky error, opaque word |

The caller generates geometry and prepares the contact cache before `step()`;
the cache's graph metadata supplies the contact count. After `step()`, call
`ContactCache::commit()` with the same physics metadata. The joint/contact input
metadata is not overwritten with color counts. The physics metadata's x/w fields
remain unchanged; y becomes zero on failure or the accepted active count.

All input storage sizes are exact. Host validation rejects aliases and invalid
allocations before submitting the interval. Device validation requires both
domain body counts to match the physics body count and checks each active count
against its capacity. Prediction and primal timesteps must be bit-identical;
otherwise the interval fails with `invalid_rigid_state`. The component stages
retain their existing numeric and topology checks.

## Device pass sequence

1. Check the common timestep and import upstream errors. Copy the two domain
   counts into private metadata and calculate the union count.
2. Derive writable flags from body mass, extract contact body endpoints, and
   concatenate active joints followed by active contacts into the union pool.
3. Build/color the union graph. Build each domain's sorted adjacency and ranges
   without coloring it. Supply union colors with domain-local arc indices to both
   force assemblers.
4. Initialize both constraint stages at original poses, then predict integration
   once. This preserves contact C0 and the common inertial target.
5. For each bounded iteration and color, assemble joint and contact blocks at
   the same current pose. Verify that their complete selected-property records
   agree, add the 21 Hessian and six gradient entries, reduce numeric errors,
   and execute **one** primal solve. Mass and world inertia are added once by
   that primal stage. After all colors, update both domains' dual variables.
6. Reconstruct/check velocities and accept poses and velocities together. Commit
   joint history and stage contact lambda/penalty/stick only through the same
   gate. The caller then commits the prepared contact cache.

Unselected force blocks may contain old data in a component workspace. The
combiner never reads those records: agreeing zero property masks produce zero
output. An upstream error also masks the entire combine pass, preserving the
original error rather than adding spurious mask discrepancies. For selected
bodies, each input and sum must be finite with absolute magnitude at most 2^60;
the unused 28th scalar is zero. A mismatched mask reports `invalid_index`, and
an invalid block reports `invalid_rigid_state`, before any primal commit.

General-path global dependencies use separate dispatches. Runtime methods allocate no
buffers/views, upload no state/uniforms, perform no readback or wait, and never
call `sg_commit`. CPU loops submit configured bounds; active counts, colors and
errors stay on device. Buffer access declarations conservatively retain the
OpenGL storage hazards required by the existing compute stages.

The first implementation owns three graph workspaces and sorts each domain in
addition to the union. Domain coloring is skipped via
`ConstraintSchedule::build_adjacency()`. This keeps the existing solver arc ABI
and avoids an unvalidated scheduling alternative, but costs scratch memory and
dispatches. Static joint adjacency caching or splitting union adjacency is a
subsequent optimization to measure. `resident_bytes()` includes every nested
workspace. Allocation pools must accommodate these coexisting stages; the full
fixture executable reserves 512 buffers, 2,048 views and 256 shaders/pipelines.

## Validation and limits

`rigid_solve_fixture.*` provides 21 cases in three modes (63 checks), including
135 bodies and 135 total constraints, joint-only/contact-only/free-body cases,
mass contrast, hard joints, friction, prescribed motion and 32 accepted intervals.
The reference invokes the retained CPU `AvbdStages`, `Joint` and `Manifold`
equations with the same union color ordering. It compares position/orientation,
all velocity fields and both histories, and checks force cones, isolated assembly
linear momentum, fixed-body bits, reserved words and rejection rollback.

An appearance fixture first solves the two-edge joint graph. A test-only compute
producer then changes the active contact count and snapshots the old graph
metadata. The next interval rebuilds the union: the path's two colors become the
triangle's three. It uses no execution-time host upload or count readback. This
fixture supplies contact witnesses; it does not establish collision-detection
coverage or a complete world contact lifecycle.

Failure cases include insufficient union colors, invalid joint generation,
invalid contact normal, excessive counts, disagreeing body counts, upstream
errors, invalid mass, timestep disagreement and late velocity rejection. The
last case preserves both histories and every pose/velocity word after solving.

The fixtures do not prove ten-minute mixed-material stability, mobile/native
Metal/D3D11 parity, or a GPU performance advantage. The driver's acceptance scope
is one rigid interval: world time, commands, retry/subdivision, other material
domains and topology edits are not transactional yet. General hinges, gears,
motors/limits, restitution, CCD, changing-timestep warm-history policy, global
XPBD surface contact, picking, sleeping and common-world construction remain
required by P3 and the wider plan. The separate rigid–elastic driver now supplies
attachment coupling, and the authored rigid adapter supplies resident transforms.

## Shared-memory color sweep for small worlds

For at most 256 bodies, the fused solver retains all poses in 8 KiB of workgroup
memory throughout one color sweep. It evaluates the canonical equations in the
same order and reduces the common error gate before each color writes poses.
The pack stage finds the highest occupied color on the device; later empty
colors are skipped. Scratch selection/force output is still cleared when the
configured final color would have been empty. Successful earlier colors remain
visible if a later color fails, matching the former per-color dispatch behavior.

The common error reduction uses another 1 KiB. State is published once after
the sweep, and constraint dual/history updates retain their existing ordering.
No storage-buffer barrier inside a workgroup or CPU color-count readback is
needed. `tools/generate_rigid_color_shader.py` remains the source of the adapted
canonical equations. Larger worlds and external-force solves retain the
existing multi-dispatch path.

## Skipping unused colors in the multi-dispatch solver

The fallback solver uses the union graph’s GPU-resident color count to skip
work after the last occupied color. This adapts the GPU-generated scheduling
used by [webphysics](https://github.com/jure/webphysics/blob/main/src/physics/gpu/avbdState.ts).
Both backends preserve color order, run color zero to validate inputs on an
empty graph, and clear exported scratch when the last configured color is empty.

OpenGL generates indirect dispatch arguments once per prepared interval and
reuses them across solver iterations. Empty colors launch zero workgroups.
On WebGPU, automatic mode issues ordinary direct dispatches. Each sweep
copies the current primal settings and a GPU-computed enable flag into an
aligned record for each color. Assembly, force combination, external loads
and primal pose updates exit early for unused colors. The existing error
checks and dual update still run. This requires no CPU readback. The fused
workgroup solver already bounds its own color loop on the GPU.

For comparisons, set `RigidWorldCapacity::color_dispatch` to
`ColorDispatchPolicy::direct` for the fixed-budget fallback or
`ColorDispatchPolicy::indirect` for GPU-generated indirect arguments.
Setting `indirect_dispatch` to false forces the direct baseline across the world.

### Tower benchmark

The native OpenGL benchmark used an RTX 5080 (NVIDIA 595.99.02), 321 bodies
(320 dynamic), 16 configured colors and 12 iterations. Each run used the same
binary with the fused solver disabled. The harness used 120 warmup steps,
600 measured steps and three repeats, and timed physics separately from rendering.

| Native simulation time | Fixed budget | Skip unused colors |
| --- | ---: | ---: |
| Median completed step | 7.148 ms | 4.936 ms |
| 95th percentile completed step | 8.501 ms | 6.382 ms |
| Median GPU timeline | 7.062 ms | 4.757 ms |
| Median host submission | 1.864 ms | 2.021 ms |

Both configurations accepted 3,600 timed intervals and reported zero sticky
errors. Submitted dispatches rose from 6,782,400 to 6,829,200 because argument
generation and scratch clearing add commands. The gain comes from avoiding
workgroups in the unused color passes. The 16-color command buffer used 768 bytes. To reproduce, build
`fidgets_gpu_box3d_benchmark` and run each policy from the repository root.

```sh
for indirect in 0 1; do
  python3 fidgets/tools/run_test.py -- fidgets/build/box3d-native/fidgets_gpu_box3d_benchmark \
    --workload tower_321 --steps 600 --warmup 120 --repeats 3 \
    --fused-limit 0 --retry-halvings 0 --indirect "$indirect"
done
```

For the rendered WebGPU comparison, the app loaded the same 321-body tower
in a benchmark build with fusion disabled, 12 iterations, zero retries and
one simulation tick per rendered frame. Each run used the same camera, an
1100 × 800 browser viewport and 120 measured frames. Paused GPU reads before
and after measurement reported three occupied colors out of 16 in both runs.
Both advanced 120 ticks with zero reported schedule errors.

| Rendered WebGPU time | Direct fallback | Indirect colors |
| --- | ---: | ---: |
| Median frame interval | 16.7 ms | 231.4 ms |
| 95th percentile frame interval | 17.3 ms | 451.4 ms |
| Median frame callback | 1.2 ms | 1.4 ms |

This original comparison used the explicit indirect policy. A subsequent
Vulkan WebGPU microbenchmark on the same RTX 5080 timed 512 empty shader
dispatches on the GPU. Median time was 0.024 ms for direct dispatches,
2.107 ms for zero-workgroup indirect dispatches and 2.106 ms for nonzero
indirect dispatches. Adding a GPU pass to write the indirect arguments gave
2.110 ms. Emptying the grid therefore saved almost none of the indirect
command cost on this stack. Dawn can insert GPU work to validate or transform
indirect dispatch arguments. The measurements isolate the command overhead
without attributing the entire rendered slowdown to a specific driver stage.
[Dawn compute pass encoder](https://dawn.googlesource.com/dawn/%2B/cc14a14dfeceaca0a594cd7a49242f22e5a2dafe/src/dawn/native/ComputePassEncoder.cpp)

### Rendered WebGPU rerun with shader guards

The rerun used Chrome 158.0.8127.88 on the RTX 5080 with the same tower,
camera, viewport, color budget and iteration count. All three policies ran
from one binary. The frame rows give the median of the per-run percentiles
(four fixed-budget runs, three guarded runs and one legacy indirect run).
GPU compute time is the mean of 120 timestamped physics passes in a separate
run per policy, with a second timestamp run for shader guards.

| 321-body tower | Fixed budget | GPU shader guards | Legacy indirect |
| --- | ---: | ---: | ---: |
| Median rendered frame interval | 16.7 ms | 16.7 ms | 239.5 ms |
| 95th percentile frame interval | 17.4 ms | 17.4 ms | 484.3 ms |
| Mean physics compute pass | 7.29 ms | 6.79–7.36 ms | 12.55 ms |

Every run accepted 120 ticks in 120 measured frames. Paused reads in the
timestamp runs reported three occupied colors and zero world and schedule
errors for all policies. The indirect run spent a median of 1.4 ms in the
frame callback and waited another 579 ms for the queue to drain after the
last frame. The guarded solver recovered the display cadence. Its GPU pass
time was close to the fixed-budget baseline on this tower.

Direct and guarded comparisons started from identical poses and velocities
at tick 8. Two direct runs also produced different final states at tick 128.
In a matched direct/guarded pair the maximum absolute differences across pose
and velocity components were 0.00105 and 0.188, respectively. The two direct
controls differed by 2.42 and 10.50. The rigid fixtures provide a separate
CPU-reference check. [Per-run results](benchmarks/gpu-webgpu-tower-colors-2026-11-28.json)
