# Resident state checkpoints

`compute::StateCheckpoint` saves an explicitly enumerated set of storage buffers
and restores them when a resident metadata record has a nonzero error lane (z).
It is a rollback building block, not an adaptive world solver.

Setup allocates one equal-sized backup per source and one 16-byte predicate
record. Source objects must outlive the checkpoint and retain their allocations.
Empty sources, duplicate allocations, restore before save and changed source
allocations are rejected on the host before dispatch. No simulation contents are
read on the host. Saving again replaces the checkpoint.

`save()` submits one copy dispatch per source. `restore_if_failed()` first copies
the error record into private storage, then submits one conditional copy per
source. This latch is necessary when the error record is itself restored before
other buffers. A zero error leaves all source records unchanged. Copies preserve
all bits, including NaN payloads and integer history keys. Recycled bindings use
read/write storage declarations for OpenGL ordering; there are no atomics or
runtime allocations, uploads, readbacks, uniforms or waits.

Resident memory is `16 * (1 + sum(source record counts))` bytes. Snapshot and
restore bandwidth scales with the selected state; the primitive does not imply
that full-world retries will meet a frame budget. The caller must enumerate all
accepted state, histories, command consumption, clocks and interpolation data
needed for its transaction. Scratch can be excluded only if it is recomputed
before consumption. Source topology cannot change across a checkpoint.

World fixture 108 tests the primitive on independent synthetic records alongside
a mixed-world run: 1-record active restoration, 129-record inactive restoration,
and 257-record active restoration with the predicate restored first. It checks
exact bit patterns and restore-before-save rejection. This proves the primitive's
copy/gating behavior, not completeness of a world checkpoint inventory. The world inventory and integrated retry tests below extend coverage.

## World inventory and replay

`RigidWorld::checkpoint_state()` enumerates motion and render history, accepted
AVBD/XPBD/DEM histories and keys, persistent error metadata, the accepted clock,
live resident commands, common timestep settings, and optional pointer selection
and resident commands. Empty material domains are omitted. Collision scratch,
trial motion, force buffers and schedules are recomputed before consumption.
The first-fault diagnostic is deliberately outside the restored simulation state.

This API covers device state at complete-step boundaries. It does not capture
pending host commands. A production retry owner must snapshot after command upload
and exclude new input until its outer transaction finishes; it must also preserve
the outer accepted clock and avoid reapplying impulses at every subdivision.
The live GPU membrane tray now enables this transaction mechanism with one
retry halving and a measured per-frame submission budget.

`RigidWorld::flush_commands()` uploads pending impulse and pointer packets without
advancing physics or consuming resident input. `step()` calls it automatically;
explicit calls with no new input submit no work. A checkpoint owner calls it before
`save()` so restoring the snapshot also restores unconsumed resident commands.
No host queue restoration is needed when input remains frozen until completion.

Fixtures 109–111 capture real coupled worlds, execute intervening work, restore
and replay against an independent four-step CPU result. They cover restoration
to initial state, restoration with established history, and restoration after an
injected elastic failure. Every enumerated buffer is additionally compared bit
for bit immediately before capture and after restoration. These fixtures use no
pointer or queued impulses, so those transaction paths and changing-step/nested
retry scheduling still require separate acceptance evidence.

Fixtures 112–113 add an off-centre live impulse and a coalesced grain press/move.
They flush twice, capture, execute two intervals, restore and replay four intervals
against the CPU oracle, also comparing the inventory exactly at restoration.
Pointer selection/command serials are checked. This verifies command replay after
whole-step rewind. Fixtures 119–120 in [GPU retry scheduling](gpu-retry-schedule.md)
extend coverage to accepted subdivisions of an outer interval.
