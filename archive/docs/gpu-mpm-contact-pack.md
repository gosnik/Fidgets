# GPU MPM contact packing

`MpmContactPack` connects `MpmBoundaryCandidates` to
`MpmRigidExchangeStage`. Three resident GPU passes initialize metadata, gather
grid geometry and gather rigid state into the contact law's eight-record ABI.
No discovered count is read by the CPU. Setup reserves eight records per contact
plus one metadata record; capacity is between 1 and 65,536 contacts.

Inputs are compacted owner pairs, uncompacted normals, discovery metadata,
grid velocity/mass and geometry, and existing rigid-world buffers: 2B poses,
3B velocities, B mass/principal-inertia records and at least B material records.
Velocity record w stores the integer motion mode. Static bodies supply zero
velocity and mass; kinematic bodies supply prescribed linear/angular velocity and
zero mass; dynamic bodies retain velocity, mass and principal inertia. Friction
comes from the body's material record. Grid-node world position is the common
contact point, matching the CPU coupling operator.

Preparation translates discovery metadata's contact count in y into exchange
metadata's count in x. Upstream errors remain sticky and disable packing. Excess
contact count rejects before any active contact is read. Gather passes check
owner and normal indices, grid dimensions and motion mode. Inactive contact slots
are zeroed each call. The exchange stage subsequently validates physical fields,
normalization, finite values and admissible response, then publishes valid count.
Packing alone does not certify those physical fields. Callers must honor the
shared error flag and run exchange validation before consuming responses.

Host checks reject incompatible allocation shapes and aliases. Inputs remain
read-only; output storage is reused on the next call. Multiple contacts touching
the same grid node or body still need conflict scheduling and conservative
application. These isolated proposals must not simply be summed as a completed
world solver. Common acceptance, retry and world integration remain unfinished.

## Validation

The boundary fixtures now execute discovery twice, packing twice and contact-law
evaluation, without host observation between stages. Expected packed records
cover static, dynamic and kinematic bodies, rotated poses, mass/inertia ordering,
friction, source grid state, contact position and normals, including inactive
slots. Contact impulses, opposite body impulses, angular impulses, dissipation
and prescribed work are compared with the CPU supplied-contact operator. The
129-body fixture supplies 208 contacts with all three motion modes.

An initial WebGPU run exposed `meta` as a reserved WGSL member name, despite
successful shader generation and native execution. Renaming the member to
`metadata` fixed shader creation. The browser harness now prints device errors
immediately, preserving their cause even if a later assertion stops the suite.

All 49 combined fixtures passed on native GPU and WebGPU. The WebGPU audit
recorded 47,253 dispatches with zero runtime allocations, nonempty uploads,
uploaded bytes, copies, maps or waits. Diagnostic reads occur after the audit;
one zero-byte Sokol write per fixture is tracked separately. Native, WebGPU and
WebGL2 targets built, and the four-language generated header reproduced exactly.
WebGL2 only has build coverage for this compute stage. Evidence is retained under
`build/validation/gpu-mpm-contact-pack/`.
