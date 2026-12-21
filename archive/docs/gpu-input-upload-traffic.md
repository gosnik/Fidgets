# Rigid input upload traffic

Each impulse or constraint release occupies three 16-byte records. A flush includes a 16-byte header per packet, and the first packet checks that the entire flush fits in the resident queue before appending anything. An idle step sends no input. Pointer input has its own 96-byte packet.

On OpenGL and WebGPU, exact groups of 1, 4, 8, 16 or 32 commands fit in a single uniform write. An irregular tail appends its occupied records to a 12 KiB input buffer and sends a 16-byte uniform with the source offset. Each flush in the same frame appends to a distinct slice. If the buffer fills before the next graphics frame, the uploader splits the remainder into exact uniform packets. Backends without this staging path also use exact uniform packets. No simulation-state upload, readback or allocation is needed during a flush.

| Event in one flush | Previous uniform bytes | Current uniform bytes | Current storage bytes | WebGPU bytes including alignment¹ | Upload dispatches |
|---|---:|---:|---:|---:|---:|
| Idle | 0 | 0 | 0 | 0 | 0 |
| Pointer begin, move or release | 96 | 96 | 0 | 256 | 1 |
| One impulse or constraint release | 1,552 | 64 | 0 | 256 | 1 |
| 3 impulses | 1,552 | 16 | 144 | 400 | 1 |
| 8 impulses | 1,552 | 400 | 0 | 512 | 1 |
| 16 impulses | 1,552 | 784 | 0 | 1,024 | 1 |
| 31 impulses | 1,552 | 16 | 1,488 | 1,744 | 1 |
| 32 impulses | 1,552 | 1,552 | 0 | 1,792 | 1 |
| 33 impulses | 3,104 | 1,616 | 0 | 2,048 | 2 |
| 256 impulses | 12,416 | 12,416 | 0 | 14,336 | 8 |

¹ The WebGPU column gives the expected bytes with 256-byte uniform alignment and available staging space. Staged command records are already aligned for queue writes. The previous native payload follows directly from the old 1,552-byte fixed packet. These figures count application uploads and exclude driver command buffers and rendering.

The native input fixture measures Sokol uniform and buffer upload bytes separately. It also checks command ordering across multiple flushes in one frame and verifies that an overflowing flush leaves the previous 255 resident commands intact.

```sh
FIDGETS_GPU_OPT_ONLY=input python3 fidgets/tools/run_test.py -- \
  fidgets/build/box3d-native/fidgets_gpu_optimization_tests
```

The WebGPU world fixtures independently intercept queue writes. Set `FIDGETS_WORLD_TRAFFIC_REPORT=1` when running the world browser suite to print observed uniform and staging bytes per case. Case 15 sends individual impulses, case 19 includes a 35-command flush, and case 53 exercises pointer input.

On hardware WebGPU, the intercepted queue writes measured 256 bytes for a single impulse. The previous fixed packet occupied 1,792 bytes after alignment, so the reduction was 85.7%. The native upload fell from 1,552 to 64 bytes (95.9%). Pointer begin, move and release transferred 768 bytes total over 32 WebGPU steps, with zero input bytes during idle steps. A 35-command burst transferred 2,048 uniform bytes and 144 staging bytes (2,192 total, previously 3,584). The audited interaction windows recorded zero simulation-state uploads, allocations, waits or readbacks. These measurements count bytes submitted through the graphics API. [Native counters and hardware WebGPU queue measurements](benchmarks/gpu-interaction-traffic-2026-11-27.json).
