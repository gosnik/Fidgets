# Collision filtering and CPU interaction groups

The CPU world supports collision policy on rigid bodies and deformable domains,
and reports connected responsive assemblies from current constraints and contacts.
These engine APIs are independent of the renderer.

## Collision policy

`BodyDesc::filter` and `DeformableDesc::filter` use `CollisionFilter`:

- `category`: 32-bit membership bits; default `1`.
- `mask`: 32-bit accepted categories; default `UINT32_MAX`.
- `group`: signed 32-bit override; default `0`.

Normally both `(a.category & b.mask)` and `(b.category & a.mask)` must be nonzero.
Matching nonzero groups override masks: positive allows, negative excludes.
Different groups use masks. Group values identify sets, not priorities.
This only filters supported collision types; it does not enable disabled surface
modes or bypass existing rigid mechanical candidate exclusions. It does not
disable joints, springs, grabs or attachments, which have explicit lifecycles.

```cpp
BodyDesc ball;
ball.shape = Shape::sphere;
ball.filter = {2, 1, 0}; // Category 2 accepts category 1 boundaries.
auto ball_id = world.create_body(ball);
world.set_collision_filter(ball_id, {2, 0, 0}); // Disable ordinary contacts.
```

`collision_filter(id)` and `set_collision_filter(id, filter)` accept either a
`BodyId` or `DeformableId`, checking ownership and generation. Setters are CPU
edits between steps. They immediately unlink newly excluded rigid manifolds and
surface cache entries so old multipliers cannot continue applying force.
Re-enabling a pair permits new narrowphase; it does not restore discarded history.

Rigid filters are resolved once per body through the reverse handle registry,
then applied before narrowphase. Surface filters are checked before triangle-tree
traversal. Removal/reset/reuse maintain the registry and do not inherit old filters.
Unregistered rigid bodies inserted through the migration solver reference are
rejected rather than silently bypassing world policy.

Version 2 scenes contain initial rigid filters; version 1 loads defaults.
Runtime filter edits are not yet timestamped commands in the impulse replay log.
Deformable serialisation and live checkpoints remain unfinished.
See [the scene format](scene-format.md).

## Connected assemblies

`PhysicsWorld::interaction_groups()` computes a fresh CPU graph view. A group
contains dynamic bodies, responsive deformable domains, fixed/prescribed boundary
bodies, fixed boundary domains, and a world-anchor flag. Lists contain generation-
checked IDs in deterministic current-slot order. Duplicate boundaries are removed.
Group list indices are not persistent handles: connections can merge and split.

Mechanical forces, rigid manifolds, attachments and active surface multipliers
connect responsive participants. Retained rigid contacts within the contact margin
conservatively connect even when reaction is zero. Ignore-collision forces and
broken joints do not connect. Surface and attachment adapters use their actual mesh
participant rather than their null AVBD endpoint being mistaken for a world anchor.

Fixed and kinematic objects are boundaries, not connecting vertices. Two boxes on
one floor remain separate groups; a spring between them joins them. A shared
prescribed driver also remains a boundary, while a freely moving shared support
connects its loads. Removing contacts or constraints splits the next snapshot.

Each deformable domain is currently one graph vertex if any node has positive
inverse mass. Fixed nodes in such a domain mark a world anchor; fully fixed domains
are boundaries. This is conservative at domain granularity: disconnected pieces
inside one authored domain are not independently partitioned. World-anchor joints
and grabs also set the anchor flag.

This graph describes known interactions, not future collision connectivity. It
does not yet control solver scheduling, sleeping, timesteps, rollback or backend
selection. The whole world still selects one backend at creation. GPU groups must
be constructed and consumed on the device as contacts and topology change.

## Verification and ownership

The `interactions` CTest covers mask symmetry and group overrides; cached rigid
and surface invalidation; exclusions before response; explicit joint/attachment
preservation; fixed/kinematic shared boundaries; spring merge/removal; world
anchors; ignore forces; responsive/fixed/partly fixed domains; foreign/stale IDs;
removal/reset/reuse; and version 1/2 compatibility with numeric range rejection.
The headless scene runner reports the resulting group count in JSON.

Grouping applies no second response. AVBD owns rigid manifolds; the world owns
shared surface/attachment multipliers, distributed through existing XPBD targets.
General ownership across DEM, MPM and later fluids/fields remains unfinished.
No GPU simulation or transfer path changes in this increment.

The staged solver delegates retirement of inactive forces to the world's
[transaction layer](transactional-stepping.md). This
invalidates managed handles for internally broken joints before deletion;
otherwise a deleted force could remain discoverable through its old slot.
The retirement regression checks group splitting, handle invalidation, harmless
repeated removal and generation-safe slot reuse.
