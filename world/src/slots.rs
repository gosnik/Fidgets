//! Storage whose handles never refer to a later occupant.

#[derive(Clone, Debug)]
pub(crate) struct Slots<T> {
    entries: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self { entries: Vec::new(), free: Vec::new() }
    }
}

impl<T> Slots<T> {
    pub fn insert(&mut self, value: T) -> (u32, u32) {
        if let Some(slot) = self.free.pop() {
            let entry = &mut self.entries[slot as usize];
            entry.1 = Some(value);
            return (slot, entry.0);
        }
        // Never zero, so that a handle of only zeros names nothing.
        self.entries.push((1, Some(value)));
        (self.entries.len() as u32 - 1, 1)
    }

    pub fn remove(&mut self, slot: u32, generation: u32) -> Option<T> {
        let entry = self.entries.get_mut(slot as usize)?;
        if entry.0 != generation {
            return None;
        }
        let value = entry.1.take()?;
        entry.0 = entry.0.wrapping_add(1).max(1);
        self.free.push(slot);
        Some(value)
    }

    pub fn get(&self, slot: u32, generation: u32) -> Option<&T> {
        let entry = self.entries.get(slot as usize)?;
        (entry.0 == generation).then_some(entry.1.as_ref()).flatten()
    }

    pub fn get_mut(&mut self, slot: u32, generation: u32) -> Option<&mut T> {
        let entry = self.entries.get_mut(slot as usize)?;
        if entry.0 == generation { entry.1.as_mut() } else { None }
    }

    /// The occupant of a slot that is known to be in use.
    pub fn at(&self, slot: u32) -> &T {
        self.entries[slot as usize].1.as_ref().expect("the slot is in use")
    }

    pub fn at_mut(&mut self, slot: u32) -> &mut T {
        self.entries[slot as usize].1.as_mut().expect("the slot is in use")
    }

    pub fn generation(&self, slot: u32) -> u32 {
        self.entries[slot as usize].0
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, &T)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| Some((slot as u32, entry.1.as_ref()?)))
    }

    pub fn len(&self) -> usize {
        self.entries.len() - self.free.len()
    }

    /// One more than the largest slot ever used.
    pub fn span(&self) -> usize {
        self.entries.len()
    }
}
