//! Brings results back from the GPU without waiting for them.

use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use wgpu::BufferUsages as Usage;

const WAITING: u8 = 0;
const READY: u8 = 1;
const LOST: u8 = 2;

struct Slot {
    buffer: wgpu::Buffer,
    /// The step that the copy is from, while it is on its way.
    step: Option<u64>,
    state: Arc<AtomicU8>,
}

/// Copies of a buffer that arrive some steps later.
#[derive(Default)]
pub(crate) struct Readback {
    slots: Vec<Slot>,
    copied: Option<usize>,
}

impl Readback {
    /// More steps than this are never on their way.
    const MOST: usize = 8;

    /// Copy the buffer at the end of the step. Skipped while too many copies
    /// are on their way.
    pub fn copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::Buffer,
        size: u64,
        step: u64,
    ) {
        let free = self
            .slots
            .iter()
            .position(|slot| slot.step.is_none() && slot.buffer.size() >= size)
            .or_else(|| {
                // Buffers from before the world grew are of no use.
                self.slots.retain(|slot| slot.step.is_some() || slot.buffer.size() >= size);
                (self.slots.len() < Self::MOST).then(|| {
                    self.slots.push(Slot {
                        buffer: device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("Fidgets readback"),
                            size,
                            usage: Usage::MAP_READ | Usage::COPY_DST,
                            mapped_at_creation: false,
                        }),
                        step: None,
                        state: Default::default(),
                    });
                    self.slots.len() - 1
                })
            });
        if let Some(at) = free {
            let slot = &mut self.slots[at];
            slot.step = Some(step);
            encoder.copy_buffer_to_buffer(from, 0, &slot.buffer, 0, size);
            self.copied = Some(at);
        }
    }

    /// Ask for the copy, once the commands that make it were submitted.
    pub fn request(&mut self) {
        let Some(at) = self.copied.take() else { return };
        let slot = &mut self.slots[at];
        slot.state.store(WAITING, Ordering::Release);
        let state = slot.state.clone();
        slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            state.store(if result.is_ok() { READY } else { LOST }, Ordering::Release);
        });
    }

    /// Hand over the copies that arrived, the oldest first.
    pub fn receive(&mut self, mut take: impl FnMut(u64, &[u8])) {
        loop {
            let ready = |slot: &&mut Slot| {
                slot.step.is_some() && slot.state.load(Ordering::Acquire) != WAITING
            };
            let Some(slot) = self.slots.iter_mut().filter(ready).min_by_key(|slot| slot.step)
            else {
                return;
            };
            let step = slot.step.take().unwrap_or(0);
            if slot.state.swap(WAITING, Ordering::AcqRel) == READY {
                if let Ok(bytes) = slot.buffer.slice(..).get_mapped_range() {
                    take(step, &bytes);
                }
                slot.buffer.unmap();
            }
        }
    }
}
