# Transactional CPU stepping

`PhysicsWorld::step()` now saves its mutable CPU state before applying commands
or predicting motion. It commits only after the solve, velocity finalisation and
finite-state/history and configured interface checks succeed. A rejected attempt
restores the clock interval entry state before bounded smaller-step retries.
Exhaustion or a non-retryable exception restores that same state and propagates. This is an in-process
transaction, not a portable checkpoint file or a GPU recovery implementation.

## Saved state and ownership

`world_step.*` captures rigid poses, predictions, velocities, mass properties and
body/force list links; registered force histories; XPBD nodes and edge/tetrahedron
multipliers; attachment state; surface contact IDs, features, interpolation and
history; managed constraint slots; queued commands, clock and rejection counters;
and the last collision/coupling diagnostics. Surface contact sequence allocation
is restored, so an aborted patch does not consume a persistent identity.

Inactive AVBD forces and unseen surface cache forces are unlinked but retained
during the tentative step. Successful completion deletes them through their normal
destructors. Rollback deletes newly generated forces, restores original links and
histories, and restores original contact ownership and managed handles. This
preserves force identity and warm-start state even when the failed attempt retired
an existing manifold, surface patch or broken joint.

All snapshot allocations finish before stepping starts. Retirement allocates its
ownership slot before unlinking a force. Restoration reuses existing contact
capacity, copies back fixed-size domain history and swaps saved queues/metadata.
BVH scratch is invalidated for rebuilding; saved diagnostic counters are restored.
Its candidate sorting preserves solve order when the tree is rebuilt.

The snapshot uses explicit field copies, not copies of polymorphic force objects.
Opaque byte images preserve uninitialised reference scratch without evaluating it
as a float. Vtables and destructors are not copied. These images belong to the
current process/ABI and must never be used as a scene-file or device-state layout.

## Force adapters and edits

The engine registers exact-type history adapters for AVBD joints, springs,
manifolds and collision exclusions, plus its attachment and surface-contact
adapters. `AvbdToy` separately registers gear history and mounted-spring history,
keeping game-specific classes out of the generic world implementation.

Reference extensions use `register_reference_history<T>(capture, validate)`.
Capture and validation must be observational. Capture returns a complete,
non-throwing restore callable; validation checks
committed mutable history. The restore callable must not allocate or mutate
external state. Unknown exact types fail before command consumption or prediction;
there is no base-class fallback that silently misses derived history.

These are trusted C++ solver extensions. They may stamp response and update their
declared history; they must not delete participants, alter list links or perform
external side effects during a tentative step. Raw pointer misuse or an incorrect
custom restore callable cannot be made transactional by this adapter. Public
world topology/configuration edits and recursive stepping are rejected during
capture as well as solving. Boundary edits remain supported through the normal world API.

## Clock, commands and failure policy

`advance()` retains newly supplied elapsed time if a step fails. Already accepted
steps in that call remain committed, while the failed step and later backlog are
unconsumed. The caller can correct the cause and call `advance(0)` to resume.
Queued impulses and rejected-command counts are restored with a failed step;
the authored command log is not changed by stepping.

`WorldConfig::max_step_halvings` defaults to 3 and accepts 0–8. Each attempt
replays the whole clock interval using 1, 2, 4, … equally sized substeps. Every
attempt starts from the same checkpoint, and applies the interval's queued
impulses once. The clock/command step advances once only after all its substeps
succeed. Retired forces remain alive across the complete attempt, so a failure
in a later substep can restore forces retired by an earlier one. Future commands
remain at their original clock boundaries. This deliberately favours simple
atomic ownership over preserving successful prefixes inside a rejected interval.

Only `StepRejected` triggers subdivision: non-finite state/history, unresolved
sphere sweeps, a configured interface residual violation, or an angular
prediction accuracy/convergence failure. The [rotation predictor](rigid-rotation.md)
uses the same interval rollback and subdivision schedule. Programming, missing
adapter, ownership, capacity and allocation errors restore and propagate without
retrying. A smaller step cannot resolve a storage capacity limit. The largest
schedule permits at most 511 attempted physical substeps per clock interval;
the default permits at most 15. `max_substeps` still bounds clock intervals per
`advance()`, not these internal attempts. No elapsed time is dropped.

`max_interface_residual` is an absolute distance in metres. A positive value
requires both the final interface primal/friction residual and the final elastic
interface displacement update to be at most that limit, at **every** accepted
physical substep. Zero (the compatibility default) reports residuals without
rejecting finite solves. This local check is not an energy, global solver error
or penetration bound. A configured residual limit and iteration budget must be
validated for the intended geometry, mass and stiffness range.

Each smaller step predicts/integrates once, finalises velocity once and uses its
own damping decay. Attachment penalties are recomputed from mass and actual
`dt²`; their scaled dual starts cold each substep. XPBD proximal multipliers start
from the same substep prediction for each outer solve. Surface scaled duals are
rescaled by old/new penalty to retain a compatible force estimate. AVBD joint,
gear and rigid contact multipliers represent force estimates and retain their
normal warm-start policy; they are not multiplied by an impulse timestep ratio.
Returning to the next clock interval restores the configured full timestep.
Custom history adapters must also be valid under timestep changes.

`last_step_report()` exposes attempts, attempted/committed physical substeps,
subdivision level, acceptance and last rejection reason. This diagnostic survives
rollback; physical/contact/command counters do not. Clear/reset resets it.
`AvbdToy` catches exhausted numerical attempts, retains the last interval boundary
and backlog, and pauses without accumulating new wall-clock time. The UI displays
the cause and offers **Retry physics**; **Rebuild** resets the scene. Other errors
still propagate instead of being relabelled as a numerical fault.

Both WASM builds explicitly enable C++ exception catching and stack unwinding at
compilation and linking using `-fexceptions`. Emscripten disables catching by
default; a successful normal browser run does not prove failure recovery works.
See the [official exception documentation](https://emscripten.org/docs/porting/exceptions.html).
The portable JavaScript exception implementation supports existing WASM browser
targets; its overhead must be included in subsequent performance measurements.

Full-world CCD, refreshed nonlinear collision geometry, energy/penetration gates,
a calibrated operating-range policy and GPU-resident retry remain unfinished.
Uniform subdivision alone cannot detect an impact the collision path never reports.

## Validation and GPU boundary

The `transactions` CTest injects failures during initialisation, primal solving,
dual solving and final validation, plus a non-finite response and a forbidden
in-step edit. It checks exact original rigid/force field images and linked-list
order, XPBD state, contact IDs/history, retired joint handles, new-contact cleanup,
command replay, rejection counters and backlog. A failure on the second step of
an `advance()` call preserves its first accepted step. Resuming after rejection
matches a clean trajectory within 1e-6. Unknown force types are rejected before
initialisation, and capture callbacks cannot mutate the command queue.

Timestep-dependent fault injection compares a retried interval with four clean
small steps, including off-centre/future/stale commands, translating/rotating
kinematic bodies, elastic attachments and surface identity/history. A late-small-
step failure restores original rigid/surface contacts and a retired joint. A real
one-iteration attachment fixture rejects a finite large-step residual, succeeds
with subdivision, and matches its small-step reference. An unattainable residual
limit exhausts and restores. Collectible tests exercise pause, explicit recovery,
backlog and rebuild, and reject unexpected scene faults.

The same transaction and collectible fixtures compile to standalone Node/WASM
executables for both toolchains. CI runs them alongside the normal native suite,
so exception unwinding is tested in WASM rather than inferred from native tests.

CPU snapshots currently allocate and copy per step. Their cost must be profiled
and pooled as the CPU reference grows. The GPU version must instead retain rollback
buffers, history, retirement lists, failure flags and bounded retry scheduling on
the device. This work introduces no GPU readback or hidden CPU physics island and
does not complete the plan's GPU residency or general failure gates.
