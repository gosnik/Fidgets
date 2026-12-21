# GPU MPM contact trial velocities

`MpmContactApply` computes private grid and rigid velocity proposals from dense
owner impulses. Its `propose` method does not change input state or publish an accepted interval.
Its two proposal kernels are followed by a parallel error reduction and a GPU
merge into the contact metadata. There are no runtime allocations, uploads or
host decisions based on GPU counts.

For each occupied grid node, velocity becomes `v + J/m`. Mass bits are copied
unchanged. An empty node is retained and rejects nonzero linear impulse. Dynamic
rigid linear velocity receives `J/m`; angular velocity receives the world-space
inverse-inertia response to summed angular impulse, using the body's normalized
orientation and positive principal inertia. Quaternion normalization first scales
by the largest component. Static and kinematic body records are copied exactly.
Motion flags, angular-record padding and the third block of prior linear
velocities are preserved; positions and orientations are untouched.

Inputs use the existing ABI: G grid velocity/mass records, 2B poses, 3B rigid
velocity records, B mass/principal-inertia records, and G+B linear/angular owner
records. Setup limits are G <= 262,144 and B <= 65,536. Trial buffers have G and
3B records; error workspaces have 2*(G+B) and 2*ceil((G+B)/128) records. Eight storage
bindings are needed by the rigid kernel. Host allocation/alias checks reject
incompatible inputs before dispatch.

Nonfinite grid state, mass, impulse or proposed velocity rejects the trial.
Dynamic rigid state additionally requires finite positive mass/inertia, a valid
orientation and finite linear/angular response. Existing upstream errors remain
sticky; a failed upstream interval copies source bits into trial buffers without
attempting response. New local failures may leave a mixture of copied and proposed
records, which must not be consumed when the metadata error flag is set. Errors
clear the contact valid count. The source buffers remain intact on all paths.
Static/kinematic state validity is established by the upstream world/packing
stages; this stage deliberately preserves their supplied state.

Repeated calls recompute from the supplied source, so they do not accumulate an
impulse twice accidentally. Refreshed solver iterations require explicit use of
accepted trial state as new input through separate storage. The API rejects using
its own output as input. Common proposal acceptance, energy/travel validation,
iteration storage scheduling and resident-world publication remain unfinished.
This stage alone is not an accepted world step or a scene endurance guarantee.

## Validation

The boundary pipeline fixtures now run two trial applications after two owner
reductions. Native and WebGPU tests compare all trial velocity records against
independent mass/inertia application of GPU owner totals. The rotated-box fixture
now uses a dynamic body with anisotropic inertia. Tests check bit-exact mass,
motion/history preservation and original source state, including rejected
intervals. Existing owner-sum, contact-response, opposite-impulse and simultaneous
energy diagnostics remain enabled. Readbacks are confined to post-audit test
observation.

All 49 combined fixtures passed on native GPU and WebGPU. The browser audit
recorded 48,045 dispatches with zero runtime allocations, uploaded bytes, copies,
maps or waits; one zero-byte Sokol write per fixture is reported separately.
Native, WebGPU and WebGL2 test targets built. The four-language shader header
reproduced exactly; execution coverage is native GL and WebGPU only. Evidence is
under `build/validation/gpu-mpm-contact-application/`.

## Explicit common-gate publication

The stage now also exposes `merge_errors(metadata, world_gate)` and
`commit(nodes, velocities, metadata, world_gate)`. Proposal generation still
leaves source state intact. Merge atomically ORs local errors into the external
common gate and preserves its other fields. Repeated merges are idempotent.
Every participating solver must merge before any participant publishes.

Commit checks both local and common error fields on the GPU. Only when both are
zero does it copy the G grid and 3B rigid trial records back to their original
source allocations. Both copies use the same decision in one dispatch; no host
error readback or copy command is involved. All consumers must be ordered after
that dispatch. A rejected commit writes neither source; an accepted commit
copies trial bits exactly. Positions, orientations and particle material state
are outside this velocity commit and need their own participation in the common
transaction.

Host command-state checks require a current proposal, matching metadata, original
source allocations and the same gate used for merge. They reject publication
before merge, duplicate publication, input/workspace gate aliases and changing
the gate after merging. A new proposal resets command state. These checks do not
validate other solvers' participation: the enclosing world scheduler owns that
ordering and must not mutate source state, trial buffers or clear error flags
between proposal, merge and commit.

The boundary fixtures exercise successful publication of both states with 129
bodies/208 contacts, rejection by an externally seeded common error despite a
locally valid proposal, and propagation of all existing local rejection cases.
They verify untouched common count/opaque fields, repeated merges, premature and
duplicate commit rejection, bit-exact accepted trial publication and unchanged
rejected source state. Some fixtures deliberately remain proposal-only.

This supplies the transaction mechanism, not full world acceptance policy.
Runtime combined energy/travel checks, refreshed contact iterations and resident
world integration remain unfinished. Existing energy evidence is diagnostic,
not yet a GPU acceptance decision.

Common-gate validation passed all 49 combined native/WebGPU fixtures, including
nontrivial rejected grid and rigid proposals. The WebGPU audit recorded 48,079
dispatches with zero runtime allocations, uploaded bytes, copies, maps or waits.
All three test targets built and the four-language shader header reproduced
exactly. Evidence: `build/validation/gpu-mpm-contact-common-gate/`.


The [runtime combined energy gate](gpu-mpm-contact-energy.md) now validates the
contact kinetic/work balance before common publication. Travel checks, refreshed
iterations and resident-world scheduling remain unfinished.
