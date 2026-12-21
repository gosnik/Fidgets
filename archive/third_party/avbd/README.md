# AVBD reference adaptation

Source: https://github.com/savant117/avbd-demo3d

Pinned revision: `7701bd427d55ca5d03ea1fdf331912ded9169f4b`

The CPU solver, body/force/constraint/contact implementation and math header were
adapted from `source/` at this revision. The upstream MIT license is in `LICENSE`;
the individual copyright and permission notices are preserved in every file.
The SDL/OpenGL app, scenes and renderer are not included.

Local changes:

- Removed Windows and OpenGL includes from `solver.h` so physics can compile
  without platform or graphics dependencies.
- Wrapped solver and math symbols in `fidgets::avbd`.
- Kept `std::abs` scalar overloads visible alongside vector overloads after namespacing.
- Disabled copying of the owning `Solver` to prevent double destruction.
- Changed `Rigid::constrainedTo` to walk the body's `nextA`/`nextB` adjacency links
  instead of also visiting unrelated forces through the global `next` list.
- Normalized trailing whitespace.
- Added optional sphere mass/inertia, ray picking, sphere/sphere and sphere/OBB
  contacts. Sphere contact anchors refresh each substep to avoid stale anchors
  when curved surfaces roll.
- Skipped static/static broadphase pairs.
- Allowed `Spring::bodyA == nullptr` to represent a world-space spring anchor.

The application chooses stronger stabilization (`alpha = 0.85`) for its small
contact-rich scenes. Hinges are pairs of point joints; gear ratios are implemented
as an additional application-side AVBD force in `src/gear_constraint.hpp`.

The math types retain upstream's alias-based component views. The library is
compiled with `-fno-strict-aliasing` on GCC/Clang. The solver retains its serial
CPU block updates and quadratic broadphase; this is not a GPU AVBD port.

Keep future changes documented here and test them with `fidgets_avbd_tests`.
