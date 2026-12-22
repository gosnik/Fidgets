# fidgets for C

The engine of [`world/`](../world/README.md) behind a C interface, for C, C++ and
every language that can call C.

```c
#include "fidgets.h"

FidgetsWorld *world = fidgets_world_new(NULL);
FidgetsBody body = fidgets_default_body(FIDGETS_DYNAMIC);
body.pose.position.y = 3;
FidgetsBodyId ball = fidgets_add_body(world, &body);
FidgetsShape *shape = fidgets_ball(0.5f);
fidgets_add_collider(world, ball, shape, NULL);
fidgets_shape_free(shape);

for (int i = 0; i < 60; ++i)
    fidgets_world_step(world, 1.0f / 60);

FidgetsBodyState state;
if (!fidgets_body_state(world, ball, &state))
    puts(fidgets_error());
fidgets_world_free(world);
```

[`include/fidgets.h`](include/fidgets.h) describes everything: bodies, shapes,
joints, sand, slime, soft bodies, characters, events, rays and other queries.
[`examples/tour.c`](examples/tour.c) uses all of it and checks the results.

```sh
cargo build --release
cc examples/tour.c -Iinclude -Ltarget/release -lfidgets_c -lm -o target/tour
LD_LIBRARY_PATH=target/release target/tour
```

`target/release` then has a shared and a static library. Without the GPU, build
with `--no-default-features`.

- Mistakes come back as `false`, 0 or `NULL`, and `fidgets_error` says what was
  wrong. A name that is no longer valid is such a mistake, but a pointer to
  something that was freed isn't noticed.
- The GPU is a device of the library's own. Its results come back to the CPU, as
  a C program has no way yet to draw from them.
- It was tried on Linux with gcc, as C and as C++, and under valgrind.
- Nothing is stable yet. `FIDGETS_VERSION` counts up when something changes its
  meaning.

## Licence

MIT or Apache-2.0, at your option. [`THIRD_PARTY.md`](../THIRD_PARTY.md) lists
what is by others.
