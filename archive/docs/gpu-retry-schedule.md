# Resident interval retry schedule

`compute::RetrySchedule` is the device control portion of a whole-interval retry.
`RigidWorld` enables it for nonzero scene retry halvings. Setup supplies a root timestep, at most six
halvings and a retryable-error mask. The default mask includes DEM, elastic, MPM and
rigid step-limit failures and interface-residual failures. Capacity and invalid
state errors terminate immediately, including combinations with retryable bits.

The owner calls `begin()` once per outer interval and submits a fixed maximum of
`2^(max_halvings + 1) - 1` prepare/solve/finish slots. `prepare()` publishes timestep,
active, first-subdivision and last-subdivision flags. The owner must mask inactive
physics work, apply one-shot commands only at the first subdivision, and publish
outer time only after the whole interval succeeds. `finish(metadata)` inspects
only the resident error lane. A successful subdivision advances its index; a
successful final subdivision marks the whole interval accepted. A retryable
failure increases the halving level and restarts subdivision zero. Exhaustion or
a nonretryable error marks the interval failed. Later schedule slots are inactive.

After every failed active attempt, the owner must restore its root checkpoint
using `rewind()` before the next `prepare()`, including on terminal failure.
Previously accepted subdivisions of that failed level are discarded. The rewind
predicate is cleared at the next prepare, so it must be consumed promptly.
Snapshot capture must follow command upload. The schedule retains observed error
bits for diagnostics while a successful interval has no terminal error.

Six records (96 bytes) hold immutable configuration, progress, attempt flags and
rewind metadata. Begin uses one dispatch; each submitted slot uses two control
dispatches in addition to solver/checkpoint work. There are no runtime allocations,
uniform/state uploads, readbacks or waits. A CPU submission counter enforces the
static upper bound; it never reads GPU progress or decides a retry.

Fixtures 114–115 exercise immediate success, a failure after an accepted half-step
followed by four successful quarter-steps, exhaustion, and three fatal error
combinations. They validate exact timestep bits, subdivision indices, command/time
flags, bounded attempt/restart counts, terminal errors and masking after completion.
Errors are synthesized by a test shader; these are control-flow tests, not proof
of successful physics recovery.

## World transaction

The world flushes pending input and saves a root checkpoint before scheduling.
Each slot saves an additional per-attempt checkpoint. Active failures restore the
root, discarding all earlier subdivisions in that trial. Inactive slots run with
an internal high-bit rejection marker and restore their per-attempt checkpoint;
they cannot overwrite an already accepted result. First-fault tracing ignores
this internal marker. Real failed attempts remain available as diagnostics even
when subsequent retries succeed.

Authored commands are disabled after the first subdivision; live packets are
consumed by its acceptance. Root restoration recovers them for a restarted trial.
Pointer selection advances on accepted subdivisions with their current timestep.
Only the last subdivision increments the outer clock. Final publication restores
render previous positions from the root checkpoint and returns the integration
settings to the authored timestep. Exhaustion retains the root state and reports
the terminal error.

Fixtures 116–120 cover actual coupled recovery from rejected full/half steps to
four successful quarter-steps, exhausted overlap recovery, fatal contact capacity,
once-only authored/live impulses and pointer input. Final states are compared
with CPU physics and outer clocks/render history are checked. The bounded path
still submits masked solver passes and checkpoint copies after success; it adds
two full state backups plus schedule/guard storage. This is a correctness baseline,
not a demonstrated real-time performance improvement. Full retry bandwidth,
long-run/platform acceptance and dispatch-cost reduction remain required.

The authored mixed-tray recipe has a submission ceiling of 64 steps at
`.000125` seconds, or .008 simulated seconds per rendered frame. The app now
overrides the live GPU tray to one outer interval per frame and one retry halving,
following [frame-budget measurements](gpu-frame-budget-probe.md). It retains and
displays queued simulation time. This improves input/render responsiveness but
cannot deliver real-time physics throughput; that remains required performance
work. The CPU fallback retains its existing submission/recovery policy.
