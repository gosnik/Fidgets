# Resident surface force transfer and reduction

`compute/SurfaceReactions` maps a force at a triangle contact to equal-and-opposite
owner loads. It consumes the six-record `SurfaceNarrowphase` contact ABI and
produces both individual contributions and summed owner forces/torques. Every
intermediate, count and reduction remains resident on the GPU.

`setup(samples, contacts)` allocates the retained workspaces. Both capacities must
be positive; samples are limited to half `Primitives::max_capacity`, contacts to
one sixth. Compute and eight storage bindings are required. The stage owns six
compute kernels plus the existing radix-sort and segmented-reduction modules.

`evaluate(contacts, current, forces, metadata)` accepts distinct allocations:

- Six records per allocated contact, with the narrowphase identities, sample
  indices, barycentric weights and reconstructed triangle witness.
- Two records per allocated sample: positions followed by orientations.
- One force.xyz/unused record per allocated contact, directed onto the rigid or
  grain sample. The producer is responsible for the material/contact law.
- One shared `{activeProxies, contactCount, stickyErrors, activeSamples}` record.

For force F at triangle witness p and grain/body center x, the four contributions
are F and `(p-x) cross F` for the grain/body, and `-weight[k] * F` with zero nodal
torque for each triangle vertex. Using the same physical point for both sides
conserves world angular momentum, including when the surface is penetrated.
This matches the CPU granular contact convention. Fixed nodes retain their
reaction; their owning solver must distinguish support reactions from kicks.

`keys`, `linear` and `angular` each contain four records per allocated contact.
Keys are `{sampleOwner, contributionIndex, 0, 0}`; force and torque records have
zero w. `metadata` reports `{4C capacity, activeContributions, stickyErrors, 0}`.
The stage sorts by owner using only the bits needed for the configured sample
capacity, then reduces the force and torque channels with one reused reduction
workspace. `owner_forces` and `owner_torques` each contain one record per sample;
owners without contributions are explicitly zeroed every evaluation. No floating
atomics, CPU counts, state uploads, uniform updates or readbacks are used.

Invalid prefixes, active indices/weights/forces, nonfinite torques and reduction
errors propagate to the shared gate. Failure invalidates both contact and
contribution prefixes. Outputs remain trial data, potentially partially written;
the caller must merge all domain errors before publishing motion or history.
Input allocations cannot alias one another or exposed stage workspaces.

The 86 surface cases run in three modes, including resident geometry edits and
updates through bounds/broadphase. They verify contribution identities, force and
torque values, linear/world-angular momentum balance, shared-owner sums, empty
owners, repeated evaluation, zero forces and nonfinite forces in a later workgroup.
Browser readbacks occur only after the audited interval.

This implements force distribution and reduction. The shared grain/elastic driver
still needs DEM material/kinematic packing, stable friction-history identity and
deduplication, combined stability bounds, load routing and common acceptance.
The original thirteen collectibles and the full P0–P9 plan remain in scope.


## Optional per-owner stability bounds

`evaluate` accepts an optional pair of resident buffers: one K/D/zero/zero record
per allocated contact (the `SurfaceDem::response` ABI) and one sample
velocity.xyz/inverse-mass record per allocated sample. Both must be supplied or
both omitted. Counts and all input/workspace aliases are checked before dispatch.
The sample inverse masses must describe the same owners as the contact geometry.

A separate kernel assigns each contact's complete K/D bound to the grain/body
and each positively weighted dynamic node. It does not multiply by barycentric
weights again: the contact response already includes squared weights, matching
the conservative CPU DEM bound. Fixed owners retain their force reactions but
receive zero K/D. Zero-weight vertices receive zero K/D. The existing sorted keys
and reduction workspace accumulate a third channel into `owner_stability`, one
K/D/zero/zero record per sample. Omitting the input clears this output, even after
a previous evaluation with bounds. The extra resident storage is `16 * (4C + S)`
bytes; no buffers are allocated during evaluation.

Negative/nonfinite bounds, nonzero reserved words and invalid sample inverse
masses reject the common contact prefix. These loads remain trial values. The
future shared world driver must add other contact/target contributions and apply
its timestep criterion before accepting motion or history. Per-owner summation
alone does not provide that complete stability gate.

The surface fixture compares owner sums with the CPU bound mapping, including
multiple contacts sharing a grain, fixed supports, zero-weight vertices and
repeated evaluation. Cases 82–85 add malformed bounds/inverse masses in a later
workgroup and switching off the optional channel after it previously held data.
