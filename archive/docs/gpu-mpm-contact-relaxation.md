# Stable simultaneous GPU MPM contact proposals

`MpmContactRelax` accepts validated isolated contact-law responses and their
compacted grid/body owners. Three GPU passes clear endpoint degrees, count them
with integer atomics and scale responses. There is no floating-point atomic sum,
host count readback or runtime allocation. Work is linear in allocated endpoint
and contact counts. Setup limits are 65,536 contacts, 262,144 grid nodes and
65,536 bodies; these are capacity bounds, not performance guarantees.

For contact e joining grid node g and body b, the weight is
`a_e = 1 / max(degree(g), degree(b))`. All three response records are multiplied
by this same weight. Grid/body linear impulses remain opposite, angular impulse
retains the common contact point, and prescribed-boundary work receives the same
scale. No contacts are dropped. Fixed bodies have degree zero: a fixed support
cannot couple the velocities of its incident grid nodes. Dynamic and kinematic
bodies retain full degree counting. Motion mode, not zero mass alone, identifies
a fixed support; prescribed moving boundaries keep their previous weighting. Multiple relaxation
calls recompute degrees rather than accumulating them unless the caller explicitly
uses `prepare_degrees` for a frozen pair list. The composed contact solver prepares
those degrees once after boundary discovery and reuses them while velocities and
impulses iterate. Pair ownership and body motion modes remain fixed in this scope.
Every new solve/retry prepares again. Degree reuse itself does not alter weights.

## Why this favors stability

At each dynamic endpoint, incident weights sum to at most one. The simultaneous
velocity after applying weighted impulses is consequently a convex combination
of its original velocity and the velocities obtained from each isolated contact.
Kinetic energy is convex in linear and angular velocity for positive mass and
inertia at fixed orientation. Summing the endpoint convexity bounds gives:

`combined kinetic-energy change <= sum(a_e * isolated energy change)`.

The contact law includes prescribed-boundary work in its energy balance. Thus
scaled dissipation is a **lower bound** on combined dissipation, not an exact
measurement. Actual combined kinetic change and prescribed work must be measured
when applying the result. This argument assumes each isolated contact used the
same endpoint state and inertia and passed its contact-law validation. It does
not cover pose changes, other concurrently applied forces, stale proposals or
arbitrary external impulse buffers. Floating-point validation remains necessary.

This is under-relaxation: crowded contacts can need more iterations to prevent
penetration. Repack and reevaluate from updated endpoint velocities between
iterations. Do not repeatedly apply stale impulses. World integration must retain
deep-embedding rejection and common acceptance/retry checks; this weighting alone
does not establish contact quality or scene endurance.

## Contract and validation

Input metadata is the exchange stage's `{count, valid count, error, opaque}`.
Invalid owner indices or predicates add a sticky error. Excess valid count
reports capacity overflow. Failed intervals produce zero response records; the
metadata error flag remains authoritative. Packing and the exchange law are
responsible for physical-state validation before this stage. Input responses and
owner pairs remain unchanged. The output has the same three-record layout as the
exchange stage, with the dissipation interpretation above.

The boundary fixtures now run two relaxation calls after discovery, packing and
exchange. Native and browser checks compare all output records against expected
endpoint-degree weights, including inactive and rejected records. The WebGPU
harness also aggregates actual GPU impulses diagnostically, checks opposite
linear impulses and evaluates simultaneous linear/angular kinetic change against
prescribed work minus the dissipation lower bound. This diagnostic aggregation
occurs after the residency audit; GPU response application is not implemented by
this test. Cases include 208 contacts sharing two grid nodes across 129 bodies,
with static, dynamic and kinematic modes.

Resident reduction/application, iteration scheduling, common acceptance and
shared-world integration remain unfinished.

All 49 combined fixtures passed on native GPU and WebGPU. The browser audit
recorded 47,325 dispatches with zero runtime allocations, uploaded bytes, copies,
maps or waits; one zero-byte Sokol write per fixture is reported separately.
Native, WebGPU and WebGL2 test targets built. The generated GLSL/HLSL/Metal/WGSL
header reproduced exactly; execution coverage is native GL and WebGPU only.
Evidence is retained under `build/validation/gpu-mpm-contact-relaxation/`.
