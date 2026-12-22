# Where ideas and code come from

No source code of another engine is included in this crate.

## Ideas

- The solver follows the published method of soft constraints with substeps and
  a relaxing pass: Erin Catto, "Solver2D",
  <https://box2d.org/posts/2024/02/solver2d/>.
- Two choices came from reading the source of Box3D (MIT, © 2025 Erin Catto;
  `contact_solver.c` and `physics_world.c`, as shipped with the `box3d-sys`
  crate): friction is solved only in the pass without bias, and the stiffness
  of contacts is limited to an eighth of the substep rate. They were written
  anew here; nothing was copied.

## Libraries

| Crate | Licence | Used for |
| --- | --- | --- |
| parry3d | Apache-2.0 | Shapes, contact manifolds, bounding volume trees |
| glam | MIT or Apache-2.0 | Vectors, matrices and quaternions |
| wide | Zlib, Apache-2.0 or MIT | Four numbers at once |
| foldhash | Zlib | Hashing pairs of colliders |
| thiserror | MIT or Apache-2.0 | The error type |
