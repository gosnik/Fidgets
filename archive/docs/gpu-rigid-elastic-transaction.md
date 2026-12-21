# Deferred rigid/elastic publication with external loads

`RigidElasticStep::prepare` computes the complete AVBD/XPBD interval in private
working buffers. `commit(input)` publishes it after merging final errors. The
existing `step` API calls these two methods consecutively, preserving the ordinary
world path. The split lets a mixed-world owner prepare other solvers and combine
their errors before any motion or persistent history is published.

Prepare accepts the existing rigid constraints, static/dynamic surface slots and
optional node targets. Two additional optional inputs supply N external node
force/0 records and N summed K/D/0/0 records, using `ElasticSolve::begin`'s ABI.
Forces enter elastic prediction once; interface iterations refine the same
interval. With bounds present, elastic settings supply the explicit stability
limit. The existing attachments and surface coupling transfer the resulting load
to rigid bodies through their iterative interface solve.

All input sizes and aliases are checked before dispatch. The input Storage objects
must stay alive at their original allocations through commit. Only error flags
may change between the two phases. Preparing twice, committing without prepare,
committing twice, or committing with replacement authoritative buffers raises a
host-side lifecycle error before dispatch. Shutdown discards an outstanding trial.
The owner can inspect existing working/diagnostic accessors between phases, but
cannot change proposed state after preparation.

Commit merges rigid, elastic, joint and contact error flags before the first
publication. Attachment and surface finish gates then merge their errors,
including the dynamic surface producer's metadata. Only after all these gates
have run does commit publish elastic nodes, attachment history, surface history,
rigid history and body state. This catches a constraint producer rejecting after
prepare; leaving that check until the rigid commit could otherwise publish
elastic state before discovering the rigid rejection.

Preparation retains only allocation identities/references on the CPU, not a
mirror of simulated state. No workspace buffers were added. All interval work
remains resident GPU dispatches. The new four-binding final gate has a single
writer; recycled stage bindings use writable views for OpenGL hazard tracking.

Cases 87–97 extend the coupled fixture with external forces, valid/invalid
stability bounds, invalid force payloads, loaded mixed assemblies and deferred
publication. GPU snapshots before and after prepare compare all authoritative
motion and elastic/attachment/surface/joint/contact histories bitwise. Late error
injections target elastic, rigid, joint, contact and dynamic surface metadata
after preparation and after two accepted intervals. The joint/contact variants
use assemblies with those actual constraints. An independent CPU interface solve
includes the external forces in its one-time elastic prediction.

This enables the combined driver's publication boundary. Production DEM boundary
kicks and grain proposals still need composing with this deferred rigid/elastic
step, alongside surface generation/load routing, energy accounting and the full
P4 acceptance scenes. It does not yet enable authored three-domain GPU worlds.

The 294-check native NVIDIA regression passed. The final 33 deferred/load checks,
including strengthened nonzero-history assertions, passed on NVIDIA, Mesa
llvmpipe and WebGPU. Their WebGPU audit recorded 9,379,357 dispatches with zero
runtime buffer allocations, state/uniform uploads, readbacks or waits.

The WebGPU full attempt passed legacy cases 0–86 and new cases through 93, then
stopped on an overly specific fixture assertion: a jointed assembly had separated
from its surface, so requiring a nonzero surface dual was incorrect. The late
joint/contact tests now require nonzero joint/contact numerical history instead;
the exact comparisons still cover every state/history buffer. The final focused
33 checks passed. The full 294 WebGPU combination was not repeated as one run.

Both modified shaders regenerated identically for GLSL/HLSL/Metal/WGSL. Native,
WebGPU and WebGL2 apps rebuilt. Live WebGPU scenes 18 and 19 passed frames,
interaction, rebuild and rendering; the server remains on port 8095. Evidence:
`build/validation/gpu-rigid-elastic-transaction/`. Native Metal/D3D execution and
P7 performance gates remain unverified; residency does not establish frame rate.
