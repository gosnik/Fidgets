# GPU isosurface triangles and stable compaction

`MpmSurfaceMesh` extracts a visual triangle mesh from a resident scalar field and
its gradients. It accepts the field/metadata/geometry ABI from `MpmSurfaceField`.
Setup fixes grid dimensions and a positive isovalue. It allocates all output,
scratch and compaction storage; build has no host count query or runtime upload.

Each Cartesian cell is split into six tetrahedra around the same lower-to-upper
body diagonal. The six corner sequences are (0,1,3,7), (0,3,2,7), (0,2,6,7),
(0,6,4,7), (0,4,5,7), (0,5,1,7), where corner bits encode x/y/z. Neighbouring
cells therefore split shared faces consistently. Samples equal to the isovalue
belong to the high-density side. Crossed edges use linear interpolation; each
tetrahedron emits at most two triangles. Exact zero-area float triangles are
omitted, including collapsed intersections at exact-isovalue grid vertices.

Triangle winding faces from the high-density side toward the low-density side.
Normals use normalized negative interpolated field gradients. A zero gradient
uses the outward face normal. This reconstructs the piecewise linear sampled
field; it does not claim the triangles exactly represent the underlying smooth
particle kernel or the material's physical boundary.

The resident sequence is:

1. Validate field metadata and matching geometry; reset mesh metadata.
2. Generate two fixed triangle slots per tetrahedron plus validity/error flags.
3. Merge local extraction errors into the common render error word.
4. Use the existing stable prefix-scan compaction to select active triangle slots.
5. Gather compacted vertices and clear the complete unused output tail.

Each vertex has two FP32 records: `(position.xyz, 1)` and `(unit_normal.xyz, 0)`.
Three vertices form a triangle. Mesh metadata is `(triangle capacity, active
triangles, error, 0)`. All triangles outside the active prefix are zeroed, enabling
a later bounded masked draw without count download. No indirect rendering or
transparency sorting is implemented by this stage itself.

The output bound is 12 triangles per cell and six records per triangle. Setup
requires at most 262,144 field nodes, dimensions 2–128 and at most 2²⁰ records in
each vertex allocation (14,563 cells at most). Input/workspace aliases and storage
shape mismatches are rejected on the host before dispatch. Device-side geometry
mismatch, invalid field prefix, nonfinite samples/interpolation/geometry or normal
length reports `invalid_mpm_state`. Upstream field errors propagate. Any error
invalidates the whole mesh and clears its output, so partially generated valid
triangles cannot escape. These are render errors; physics is not modified.

Dynamic field/material bindings use conservative read/write declarations to
participate in the pinned OpenGL backend's hazard tracking across reuse, although
these kernels do not mutate source fields or particles. Immutable geometry and
settings remain read-only. Extraction writes local error flags; the separate
error merge avoids a WGSL compiler restriction encountered with nested-loop
atomic error exits. All targets use the same stages and no host workaround.

Fixtures 88–94 use analytic axial and diagonal planes, a multicell grid, empty
space, upstream error, NaN field data, geometry mismatch, exact-isovalue vertices
and zero-gradient normal fallback. They check analytic total area, vertex
positions on the plane, unit outward normals, winding, nondegenerate triangles,
shared-edge incidence, input bit preservation and fully cleared unused output.
The diagonal cut produces 60 triangles with area 0.66√3; axial cuts produce eight
triangles with area one. Both tests permit unmatched edges only at grid-domain
boundaries. Each fixture builds twice to exercise workspace reuse.

All 95 native GPU and WebGPU MPM fixtures passed. The browser audit recorded
6,310,476 dispatches with zero runtime allocations, uploaded bytes, copies, maps
or waits. Each new fixture made two builds in 18 dispatches. Native, WebGPU and
WebGL2 test targets built; WebGL2 is compile coverage rather than GPU compute
execution. Independent regeneration reproduced both the mesh and adjusted field
shader headers byte-for-byte. `git diff --check` passed. These GPU tests ran
serially; the earlier concurrent native anomaly is still not explained.

The subsequent [curved-surface integration](gpu-mpm-curved-display.md) connects
particle fields to the mesh and renderer, and fixes shared-edge endpoint ordering.
Broader closed surfaces, transparency preparation and practical performance remain open.
This is a P5 implementation stage, not completion of the continuous slime view
or the full physics-engine plan.
Evidence: `build/validation/gpu-mpm-surface-mesh/`.
