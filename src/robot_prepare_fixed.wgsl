// Every pair of a small graph keeps its manifold slots for good.
fn contact_slot_count() -> u32 { return arrayLength(&robot_contacts); }
fn contact_history(pair: u32) -> u32 { return pair * ROBOT_MANIFOLD_CAPACITY; }
fn keep_contact(first: u32, history: u32) -> bool { return robot_contacts[first].ids.z != 0u; }
