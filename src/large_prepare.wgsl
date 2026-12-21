// The broad phase lists new pairs every interval and finds their old slots.
fn contact_slot_count() -> u32 { return pair_count() * ROBOT_MANIFOLD_CAPACITY; }
fn contact_history(pair: u32) -> u32 { return table(stage.pair_history, pair); }
fn keep_contact(first: u32, history: u32) -> bool {
    if (history == 0xffffffffu || robot_observations[history].ids.z == 0u) { return false; }
    for (var i = 0u; i < ROBOT_MANIFOLD_CAPACITY; i += 1u) {
        robot_contacts[first + i] = robot_observations[history + i];
    }
    return true;
}
