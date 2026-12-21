# Resident volume field for MPM surface extraction

`MpmSurfaceField` is the render-only field stage for continuous material surfaces.
It consumes accepted nine-record MPM particles and the material active count.
It neither modifies physical state nor participates in the physics acceptance
clock. The field grid and support radius are explicit setup parameters, so a
visual mesh can have a different resolution from the simulation transfer grid.

For particle volume V = reference_volume × J, support radius h and displacement
d from the particle, its field contribution is

```
q = dot(d,d) / h²
phi = V × 315/(64πh³) × (1-q)³      when q < 1, otherwise 0
grad(phi) = -6 × V × 315/(64πh³) × d/h² × (1-q)²
```

The radial kernel integrates to one before multiplication by volume. The output
stores `(phi, gradient.x, gradient.y, gradient.z)` at each grid node, x fastest.
Outward normals follow the negative gradient. Isovalue selection, normalization
of interpolated normals and topology construction belong to the next surface
extraction stage. This smooth field is a visual approximation, not a replacement
for the APIC transfer kernel or material contact geometry.

Setup allocates field, metadata and three geometry records once. The geometry
records contain origin/spacing, grid dimensions/particle capacity and kernel
normalization/gradient coefficient/squared support. Build has three dispatches:
initialize metadata, gather each node's contributions in particle-index order,
and finalize the valid prefix or clear the entire field on failure. There are no
float atomics, runtime allocations, uniforms, uploads, readbacks or host count
queries. Metadata is `(node count, valid nodes, error, active particles)`.

The initial portable implementation deliberately bounds its exhaustive gather:
2–128 nodes per axis, at most 262,144 nodes, at most 65,536 particle slots, and at
most 2²⁴ node/particle visits. Finite positive spacing/support and representable
kernel constants are required. Larger material workloads need a spatial index or
sorted active-neighbour gather before this limit is raised.

The material metadata's previous-attempt error is ignored: accepted particles
remain available for rendering after a rejected simulation interval. An invalid
active count reports capacity error 1. Invalid position/mass/volume or a nonfinite
field reports `invalid_mpm_state` (16777216) in this separate render metadata.
Any error clears every field node and sets the valid prefix to zero; consumers
must honor that prefix. A later valid build starts fresh. Empty material clears
the field normally. Shape/alias validation rejects workspace and input aliasing
before dispatch.

Fixtures 82–87 cover one particle, overlapping unequal-volume particles, empty
material after an occupied build, accepted state with rejected-attempt metadata,
active-count overflow and a NaN particle. They compare density against a double
precision CPU calculation and gradients against central finite differences of
that density function. They also check source bit preservation and whole-field
clearing. The test's initial particle-packing attempt used a transfer grid whose
boundary excluded the particle stencil; moving the fixture transfer grid origin
corrected that setup error without changing the surface equations or tolerances.

All 88 native GPU and WebGPU fixtures passed, including the two-second material
world replay. The browser audit recorded 6,310,350 dispatches, zero runtime
allocations, uploaded bytes, copies, maps or waits; each surface fixture performs
two builds in six dispatches. Native, WebGPU and WebGL2 fixture targets built.
WebGL2 is build coverage only. Independent generation reproduced the shader
header byte-for-byte and `git diff --check` passed. These runs were serial; the
prior concurrent native anomaly remains unexplained.

This stage does not yet generate a surface mesh or change the playable view.
The separate [GPU triangle extractor](gpu-mpm-surface-mesh.md) now implements
planar-tested extraction and compaction. Connecting curved particle fields to
that stage, rendering and transparency preparation remains open. It advances the P5 surface path without completing P5 or the full
engine plan. Evidence: `build/validation/gpu-mpm-surface-field/`.
